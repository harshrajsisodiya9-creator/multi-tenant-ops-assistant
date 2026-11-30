"""Retrieval-only A/B of retrieval configurations on the golden set.

Configurations (``--configs``, the first one is the baseline):

    pgvector         Postgres pgvector + full-text/pg_trgm, local bge-small-en-v1.5
    pinecone         Pinecone, same local bge-small-en-v1.5 vectors (migration target)
    pinecone-hosted  Pinecone with a Pinecone-hosted embedding model
                     (EMBEDDING_PROVIDER=pinecone, e.g. llama-text-embed-v2)

Runs app.hybrid_search.search_hybrid (unchanged parameters) per configuration for
every golden question and scores the top-k with the *same* function the golden
runner uses (Eval.run_rag_eval.evaluate_retrieval). No LLM is called, so the
comparison is deterministic apart from latency.

It also records, per question, how the first-stage candidate lists compare with
the baseline (vector top-40, keyword top-40, whether the trigram fallback fired)
and per-stage latency, so a quality difference can be traced to its stage.

Usage (Postgres up, KB ingested, Pinecone backfilled for the tenant):
    python -m scripts.compare_retrieval_backends --tenant-id <uuid> [--repeats 3]
    python -m scripts.compare_retrieval_backends --configs pgvector pinecone

Exit codes: 0 ok; 2 setup problem.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import func, select

import app.hybrid_search as hs
from app import pinecone_store as ps
from app.database import SessionLocal
from app.knowledgebase import embed_text
from app.models import Chunk
from Eval.golden import DEFAULT_ANNOTATIONS, DEFAULT_DATASET, PROJECT_DIR, load_golden, sha256_file
from Eval.run_rag_eval import DEFAULT_K_VALUES, DEFAULT_TENANT_ID, evaluate_retrieval

CONFIGS = {
    "pgvector": (ps.BACKEND_PGVECTOR, ps.PROVIDER_LOCAL),
    "pinecone": (ps.BACKEND_PINECONE, ps.PROVIDER_LOCAL),
    "pinecone-hosted": (ps.BACKEND_PINECONE, ps.PROVIDER_PINECONE),
}


def _use(config: str) -> None:
    ps.settings.vector_backend, ps.settings.embedding_provider = CONFIGS[config]


def _describe(config: str) -> dict:
    _use(config)
    if config == "pgvector":
        return {"backend": "pgvector", "embedding_model": ps.EMBEDDING_MODEL_NAME, "embedding": "local"}
    hosted = ps.integrated_embedding()
    return {
        "backend": "pinecone",
        "index": ps.active_index_name(),
        "embedding_model": ps.active_embedding_model(),
        "embedding": "pinecone-hosted" if hosted else "local",
        "dimension": ps.settings.pinecone_embed_dimension if hosted else ps.EMBEDDING_DIMENSION,
    }


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 2)


def _timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t


def _first_stage(config: str, db, tenant_id: UUID, question: str) -> dict:
    backend, _provider = CONFIGS[config]
    if backend == ps.BACKEND_PINECONE:
        if ps.integrated_embedding():
            emb, t_embed = None, 0.0  # Pinecone embeds inside the search request
        else:
            emb, t_embed = _timed(embed_text, question)
        sink: dict = {}
        vec, t_vec = _timed(hs._pinecone_vector_search, tenant_id, emb, hs.VECTOR_CANDIDATES, sink, question)
        (kw_hits, fallback), t_kw = _timed(ps.keyword_search, tenant_id, question, hs.BM25_CANDIDATES)
        kw = [(h.id, h.score) for h in kw_hits]
    else:
        emb, t_embed = _timed(embed_text, question)
        vec, t_vec = _timed(hs._vector_search, db, tenant_id, emb, hs.VECTOR_CANDIDATES)
        kw, t_kw = _timed(hs._bm25_search, db, tenant_id, question, hs.BM25_CANDIDATES)
        # _bm25_search only reports the fallback via trace metadata; recompute it.
        q = func.plainto_tsquery("english", question)
        fallback = not db.execute(
            select(Chunk.id).where(Chunk.tenant_id == tenant_id).where(Chunk.content_tsv.op("@@")(q)).limit(1)
        ).first()
    return {
        "vector_ids": [str(i) for i, _ in vec],
        "keyword_ids": [str(i) for i, _ in kw],
        "used_trigram_fallback": fallback,
        "latency_ms": {"embed": _ms(t_embed), "vector": _ms(t_vec), "keyword": _ms(t_kw)},
    }


def _overlap(a: list[str], b: list[str], k: int | None = None) -> dict:
    a, b = (a[:k], b[:k]) if k else (a, b)
    sa, sb = set(a), set(b)
    return {
        "same_order": a == b,
        "jaccard": round(len(sa & sb) / len(sa | sb), 4) if sa | sb else 1.0,
        "len": [len(a), len(b)],
    }


def _agg(values) -> dict:
    vals = [v for v in values if v is not None]
    return {"mean": round(sum(vals) / len(vals), 4) if vals else None, "n": len(vals)}


def _pct(values, p) -> float | None:
    vals = sorted(values)
    if not vals:
        return None
    return round(vals[min(len(vals) - 1, int(round(p / 100 * (len(vals) - 1))))], 2)


def _run_config(config, db, tenant_id, items, corpus, k_values, repeats) -> dict:
    _use(config)
    hs.search_hybrid(db, tenant_id, items[0].question)  # warm-up: models, connections
    per_item = []
    for item in items:
        timings, chunks = [], []
        for _ in range(repeats):
            chunks, t = _timed(hs.search_hybrid, db, tenant_id, item.question)
            timings.append(t)
        matches = [
            {"chunk_id": c.id, "source_document_id": c.source_document_id,
             "chunk_index": c.chunk_index, "content": c.content}
            for c in chunks
        ]
        ranked, retrieval = evaluate_retrieval(item, matches, corpus, k_values)
        stage = _first_stage(config, db, tenant_id, item.question)
        per_item.append({
            "id": item.id,
            "category": item.category,
            "top_chunk_ids": [str(c.id) for c in chunks],
            "top_grades": [r["grade"] for r in ranked],
            "retrieval": retrieval,
            "search_hybrid_ms": [_ms(t) for t in timings],
            **stage,
        })
        print(f"[{config}] {item.id} top={per_item[-1]['top_chunk_ids']} "
              f"median={statistics.median(timings) * 1000:.0f}ms fallback={stage['used_trigram_fallback']}",
              flush=True)
    applicable = [r for r in per_item if r["retrieval"]["applicable"]]
    summary = {"items_evaluated": len(applicable), "mrr": _agg(r["retrieval"]["mrr"] for r in applicable)}
    for k in k_values:
        for name in ("recall", "complete_evidence", "ndcg"):
            summary[f"{name}@{k}"] = _agg(r["retrieval"][f"{name}@{k}"] for r in applicable)
    medians = [statistics.median(r["search_hybrid_ms"]) for r in per_item]
    summary["latency_ms"] = {
        "search_hybrid_p50": _pct(medians, 50),
        "search_hybrid_p95": _pct(medians, 95),
        "search_hybrid_mean": round(statistics.mean(medians), 2),
        **{f"{s}_p50": _pct([r["latency_ms"][s] for r in per_item], 50) for s in ("embed", "vector", "keyword")},
        **{f"{s}_p95": _pct([r["latency_ms"][s] for r in per_item], 95) for s in ("vector", "keyword")},
    }
    summary["trigram_fallback_count"] = sum(r["used_trigram_fallback"] for r in per_item)
    by_category: dict[str, list] = {}
    for r in applicable:
        by_category.setdefault(r["category"], []).append(r)
    summary["by_category"] = {
        cat: {"n": len(rows), "recall@5": _agg(r["retrieval"]["recall@5"] for r in rows),
              "mrr": _agg(r["retrieval"]["mrr"] for r in rows)}
        for cat, rows in sorted(by_category.items())
    }
    return {"config": _describe(config), "summary": summary, "items": per_item}


def _agreement(base_items, other_items) -> dict:
    per_item = []
    for a, b in zip(base_items, other_items):
        applicable = a["retrieval"]["applicable"]
        per_item.append({
            "id": a["id"],
            "final_top5": _overlap(a["top_chunk_ids"], b["top_chunk_ids"]),
            "vector_top40": _overlap(a["vector_ids"], b["vector_ids"]),
            "vector_top10": _overlap(a["vector_ids"], b["vector_ids"], 10),
            "keyword_top40": _overlap(a["keyword_ids"], b["keyword_ids"]),
            "keyword_top10": _overlap(a["keyword_ids"], b["keyword_ids"], 10),
            "fallback_agrees": a["used_trigram_fallback"] == b["used_trigram_fallback"],
            "mrr_delta": round(b["retrieval"]["mrr"] - a["retrieval"]["mrr"], 4) if applicable else None,
            "recall@5_delta": round(b["retrieval"]["recall@5"] - a["retrieval"]["recall@5"], 4) if applicable else None,
        })

    def frac(key, sub="same_order"):
        return round(sum(x[key][sub] for x in per_item) / len(per_item), 4)

    return {
        "final_top5_identical": frac("final_top5"),
        "vector_top40_identical_order": frac("vector_top40"),
        "vector_top10_identical_order": frac("vector_top10"),
        "vector_top40_mean_jaccard": round(statistics.mean(x["vector_top40"]["jaccard"] for x in per_item), 4),
        "vector_top10_mean_jaccard": round(statistics.mean(x["vector_top10"]["jaccard"] for x in per_item), 4),
        "keyword_top40_mean_jaccard": round(statistics.mean(x["keyword_top40"]["jaccard"] for x in per_item), 4),
        "keyword_top10_mean_jaccard": round(statistics.mean(x["keyword_top10"]["jaccard"] for x in per_item), 4),
        "fallback_agreement": round(sum(x["fallback_agrees"] for x in per_item) / len(per_item), 4),
        "per_item": per_item,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tenant-id", default=DEFAULT_TENANT_ID)
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS),
                        help="configurations to run; the first is the baseline (default: all)")
    parser.add_argument("--repeats", type=int, default=3, help="timed search_hybrid runs per question per config")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    tenant_id = UUID(args.tenant_id)
    k_values = list(DEFAULT_K_VALUES)

    items = load_golden(DEFAULT_DATASET, DEFAULT_ANNOTATIONS)
    original = (ps.settings.vector_backend, ps.settings.embedding_provider)
    db = SessionLocal()
    results: dict[str, dict] = {}
    try:
        corpus_rows = db.execute(
            select(Chunk.source_document_id, Chunk.content).where(Chunk.tenant_id == tenant_id)
        ).all()
        corpus = [(r.source_document_id, r.content) for r in corpus_rows]
        if not corpus:
            print(f"No chunks in Postgres for tenant {tenant_id}", file=sys.stderr)
            return 2
        for config in args.configs:
            if CONFIGS[config][0] != ps.BACKEND_PINECONE:
                continue
            _use(config)
            try:
                count = len(ps.list_record_ids(tenant_id))
            except (ps.PineconeConfigError, ps.PineconeIndexMismatchError) as error:
                print(f"[{config}] {error}", file=sys.stderr)
                return 2
            if count != len(corpus):
                env = "EMBEDDING_PROVIDER=pinecone " if config == "pinecone-hosted" else ""
                print(f"[{config}] index {ps.active_index_name()} has {count} records for the tenant, "
                      f"Postgres {len(corpus)}; run `{env}python -m scripts.pinecone_backfill --create-index` first",
                      file=sys.stderr)
                return 2

        for config in args.configs:
            results[config] = _run_config(config, db, tenant_id, items, corpus, k_values, args.repeats)
    finally:
        ps.settings.vector_backend, ps.settings.embedding_provider = original
        db.close()

    baseline = args.configs[0]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tenant_id": str(tenant_id),
        "dataset_sha256": sha256_file(DEFAULT_DATASET),
        "annotations_sha256": sha256_file(DEFAULT_ANNOTATIONS),
        "repeats": args.repeats,
        "baseline": baseline,
        "pipeline": {
            "vector_candidates": hs.VECTOR_CANDIDATES, "bm25_candidates": hs.BM25_CANDIDATES,
            "rrf_k": hs.RRF_K, "rerank_pool": hs.RERANK_POOL, "top_k": hs.DEFAULT_LIMIT,
            "rerank_model": hs.RERANK_MODEL_NAME,
        },
        "configs": {c: results[c]["config"] for c in args.configs},
        "summary": {c: results[c]["summary"] for c in args.configs},
        "agreement_vs_baseline": {
            c: _agreement(results[baseline]["items"], results[c]["items"]) for c in args.configs[1:]
        },
        "items": {c: results[c]["items"] for c in args.configs},
    }
    out = args.output or str(
        PROJECT_DIR / "Eval" / "reports" / f"backend_comparison_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    print(f"\n=== retrieval on the golden set (baseline: {baseline}; same pipeline params) ===")
    print(f"  {'metric':22s}" + "".join(f"{c:>18s}" for c in args.configs))
    for metric in ["mrr"] + [f"{n}@{k}" for k in k_values for n in ("recall", "ndcg", "complete_evidence")]:
        vals = [results[c]["summary"][metric]["mean"] for c in args.configs]
        cells = [f"{vals[0]:18.4f}"] + [f"{v:10.4f} ({v - vals[0]:+.3f})" for v in vals[1:]]
        print(f"  {metric:22s}" + "".join(cells))
    for c in args.configs:
        print(f"  latency[{c}] {results[c]['summary']['latency_ms']}  fallback={results[c]['summary']['trigram_fallback_count']}")
    for c, agr in report["agreement_vs_baseline"].items():
        print(f"  agreement[{c} vs {baseline}]: { {k: v for k, v in agr.items() if k != 'per_item'} }")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
