"""Offline tests for the Pinecone retrieval backend (no network, no API key).

An in-memory fake stands in for ``index.documents`` and implements the parts of
the Pinecone Documents API this app uses: namespaces, dense cosine search,
text search with ``$match_all``, metadata filters ($eq/$in/$and), fetch
(missing ids omitted), delete by id/filter, update, list, delete_namespace and
LSN response headers. Live behaviour is covered by
tests/test_pinecone_integration.py.
"""
from __future__ import annotations

import math
import re
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pinecone import NotFoundError
from pinecone.models.documents.document import Document
from pinecone.models.response_info import ResponseInfo

import app.hybrid_search as hs
import app.knowledgebase as kb
from app import pinecone_store as ps
from app.models import Chunk

DIM = ps.EMBEDDING_DIMENSION


# ---------------------------------------------------------------------------
# Fake Pinecone document index
# ---------------------------------------------------------------------------


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _trigrams(text: str) -> set[str]:
    # Index-side analysis of an ngram(3,3) field as observed on live Pinecone:
    # per-word, unpadded grams. The query side is NOT n-grammed (see FakeDocuments.search).
    out = set()
    for word in _tokens(text):
        out.update(word[i : i + 3] for i in range(len(word) - 2))
    return out


def _matches_filter(doc: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(_matches_filter(doc, c) for c in cond):
                return False
            continue
        value = doc.get(key)
        for op, arg in cond.items():
            if op == "$eq" and value != arg:
                return False
            if op == "$in" and value not in arg:
                return False
            if op == "$gte" and not (value is not None and value >= arg):
                return False
            if op == "$match_all" and not _tokens(arg) <= _tokens(value or ""):
                return False
    return True


def _cos(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


class FakeDocuments:
    def __init__(self, index: "FakeIndex"):
        self.ix = index

    def _ns(self, namespace):
        return self.ix.data.setdefault(namespace, {})

    def _info(self, **headers):
        return ResponseInfo(raw_headers={k: str(v) for k, v in headers.items()})

    def _visible(self, namespace):
        docs = self._ns(namespace)
        return {k: v for k, v in docs.items() if k not in self.ix.hidden}

    def upsert(self, *, namespace, documents):
        self.ix.calls.append(("upsert", namespace, len(documents)))
        if self.ix.fail_upsert:
            raise RuntimeError("pinecone down")
        for d in documents:
            self._ns(namespace)[d["_id"]] = dict(d)
        self.ix.lsn += 1
        return SimpleNamespace(upserted_count=len(documents),
                               response_info=self._info(**{"x-pinecone-request-lsn": self.ix.lsn}))

    def search(self, *, namespace, score_by, top_k, include_fields=None, filter=None):
        self.ix.calls.append(("search", namespace, type(score_by[0]).__name__, filter))
        self.ix.search_count += 1
        clause = score_by[0]
        scored = []
        for doc_id, doc in self._visible(namespace).items():
            if not _matches_filter(doc, filter):
                continue
            if hasattr(clause, "values"):
                score = _cos(clause.values, doc[clause.field])
            elif type(clause).__name__ == "EmbedQuery":
                # Stand-in for the hosted model: token Jaccard similarity in [0, 1].
                q, d = _tokens(clause.query), _tokens(doc[clause.field])
                score = len(q & d) / len(q | d) if q | d else 0.0
            else:
                field = clause.fields[0]
                if field == ps.TRIGRAM_FIELD:
                    score = len(_tokens(clause.query) & _trigrams(doc[field]))
                else:
                    score = len(_tokens(clause.query) & _tokens(doc[field]))
                if score == 0:
                    continue
            scored.append((score, doc_id, doc))
        scored.sort(key=lambda x: (-x[0], x[1]))
        fields = include_fields or []
        matches = [
            Document({"_id": i, "_score": s, **{f: d[f] for f in fields if f in d}})
            for s, i, d in scored[:top_k]
        ]
        reconciled = self.ix.lsn if self.ix.search_count > self.ix.lag_searches else 0
        return SimpleNamespace(matches=matches, response_info=self._info(**{"x-pinecone-max-indexed-lsn": reconciled}))

    def fetch(self, *, namespace, ids, include_fields=None):
        docs = self._visible(namespace)
        return SimpleNamespace(documents={
            i: Document({"_id": i, **{f: docs[i][f] for f in (include_fields or docs[i]) if f in docs[i]}})
            for i in ids if i in docs
        })

    def delete(self, *, namespace, ids=None, filter=None, delete_all=False):
        self.ix.calls.append(("delete", namespace, ids, filter))
        docs = self._ns(namespace)
        doomed = list(docs) if delete_all else (ids or [k for k, v in docs.items() if _matches_filter(v, filter)])
        for k in doomed:
            docs.pop(k, None)
        return SimpleNamespace(matched_records=len(doomed) if filter else None)

    def update(self, *, namespace, documents):
        for patch in documents:
            if patch["_id"] in self._ns(namespace):
                self._ns(namespace)[patch["_id"]].update({k: v for k, v in patch.items() if k != "_id"})

    def list(self, *, namespace):
        return [SimpleNamespace(id=k) for k in sorted(self._visible(namespace))]


class FakeIndex:
    def __init__(self):
        self.data: dict[str, dict[str, dict]] = {}
        self.calls: list = []
        self.lsn = 0
        self.search_count = 0
        self.lag_searches = 0  # searches before LSN reconciles
        self.hidden: set[str] = set()  # ids not yet visible
        self.fail_upsert = False
        self.documents = FakeDocuments(self)

    def delete_namespace(self, *, name):
        if name not in self.data:
            raise NotFoundError()
        del self.data[name]


@pytest.fixture(autouse=True)
def _local_embedding_provider(monkeypatch):
    """Tests never depend on EMBEDDING_PROVIDER from .env; `hosted` opts in."""
    monkeypatch.setattr(ps.settings, "embedding_provider", ps.PROVIDER_LOCAL)


@pytest.fixture
def fake(monkeypatch):
    index = FakeIndex()
    monkeypatch.setattr(ps, "get_index", lambda: index)
    monkeypatch.setattr(ps.settings, "vector_backend", ps.BACKEND_PINECONE)
    monkeypatch.setattr(ps.settings, "pinecone_namespace_prefix", "")
    monkeypatch.setattr(ps.settings, "embedding_provider", ps.PROVIDER_LOCAL)
    return index


@pytest.fixture
def hosted(fake, monkeypatch):
    """Same fake index, with EMBEDDING_PROVIDER=pinecone (integrated inference)."""
    monkeypatch.setattr(ps.settings, "embedding_provider", ps.PROVIDER_PINECONE)
    monkeypatch.setattr(ps.settings, "pinecone_embed_model", "llama-text-embed-v2")
    monkeypatch.setattr(ps.settings, "pinecone_embed_dimension", 384)
    return fake


def _vec(seed: int) -> list[float]:
    # Deterministic, distinct unit-ish vectors.
    return [math.sin(seed * 7.13 + i * 0.37) for i in range(DIM)]


_next_id = iter(range(1000, 10**6))


def _chunk(tenant, doc="refund_policy", idx=0, content="refunds are issued within 7 days", seed=None, cid=None):
    cid = cid if cid is not None else next(_next_id)
    return Chunk(id=cid, tenant_id=tenant, source_document_id=doc, chunk_index=idx,
                 content=content, embedding=_vec(seed if seed is not None else cid))


# ---------------------------------------------------------------------------
# Configuration and mapping
# ---------------------------------------------------------------------------


def test_index_config_matches_ingestion_embedding_model(monkeypatch):
    monkeypatch.setattr(ps.settings, "embedding_provider", ps.PROVIDER_LOCAL)
    assert ps.EMBEDDING_MODEL_NAME == kb.EMBEDDING_MODEL_NAME
    assert ps.EMBEDDING_DIMENSION == kb.EMBEDDING_DIMENSION == Chunk.__table__.c.embedding.type.dim
    fields = ps.index_schema()["fields"]
    assert fields[ps.DENSE_FIELD] == {"type": "dense_vector", "dimension": 384, "metric": "cosine"}
    assert fields[ps.TEXT_FIELD]["full_text_search"] == {"language": "en", "stemming": True, "stop_words": True}
    assert fields[ps.TRIGRAM_FIELD]["full_text_search"] == {"ngram": {"min_gram": 3, "max_gram": 3}}


def test_default_backend_is_pgvector():
    assert ps.PineconeSettings(_env_file=None).vector_backend == ps.BACKEND_PGVECTOR


def test_invalid_backend_is_rejected(monkeypatch):
    monkeypatch.setattr(ps.settings, "vector_backend", "faiss")
    with pytest.raises(RuntimeError, match="VECTOR_BACKEND"):
        ps.is_enabled()


def test_missing_api_key_gives_clear_error(monkeypatch):
    ps.get_client.cache_clear()
    monkeypatch.setattr(ps.settings, "pinecone_api_key", "")
    with pytest.raises(ps.PineconeConfigError, match="PINECONE_API_KEY"):
        ps.get_client()
    ps.get_client.cache_clear()


def test_namespace_is_canonical_tenant_uuid_with_prefix(monkeypatch):
    tid = uuid4()
    assert ps.namespace_for(str(tid).upper()) == str(tid)
    monkeypatch.setattr(ps.settings, "pinecone_namespace_prefix", "staging-")
    assert ps.namespace_for(tid) == f"staging-{tid}"
    with pytest.raises(ValueError):
        ps.namespace_for("../other-tenant")


def test_document_round_trip_preserves_metadata_fields():
    tid = uuid4()
    chunk = _chunk(tid, doc="shipping_policy_domestic", idx=3, content="Standard shipping is free over $50", cid=77)
    doc = ps.build_document(chunk)
    assert doc["_id"] == "77" and doc["chunk_id"] == 77 and doc["tenant_id"] == str(tid)
    assert doc[ps.TEXT_FIELD] == doc[ps.TRIGRAM_FIELD] == chunk.content
    assert doc["embedding_model"] == "BAAI/bge-small-en-v1.5"
    # Pinecone stores numbers as float64; mapping back must restore ints.
    returned = Document({**{k: doc[k] for k in ps.RETURN_FIELDS}, "_id": "77", "chunk_index": 3.0, "chunk_id": 77.0})
    back = ps.to_chunk(returned, tid)
    assert (back.id, back.tenant_id, back.source_document_id, back.chunk_index, back.content) == (
        77, tid, "shipping_policy_domestic", 3, chunk.content)


def test_build_document_rejects_wrong_dimension_and_unflushed_rows():
    tid = uuid4()
    with pytest.raises(ValueError, match="384"):
        ps.build_document(Chunk(id=1, tenant_id=tid, source_document_id="d", chunk_index=0, content="x", embedding=[0.1] * 1024))
    with pytest.raises(ValueError, match="flush"):
        ps.build_document(Chunk(tenant_id=tid, source_document_id="d", chunk_index=0, content="x", embedding=[0.1] * DIM))


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def test_upsert_batches_and_returns_highest_lsn(fake):
    tid = uuid4()
    chunks = [_chunk(tid, idx=i) for i in range(200)]
    lsn = ps.upsert_chunks(tid, chunks)
    sizes = [c[2] for c in fake.calls if c[0] == "upsert"]
    assert sizes == [96, 96, 8]
    assert lsn == 3
    assert len(fake.data[str(tid)]) == 200


def test_upsert_refuses_chunks_of_another_tenant(fake):
    with pytest.raises(ValueError, match="do not belong"):
        ps.upsert_chunks(uuid4(), [_chunk(uuid4())])
    assert fake.data == {}


def test_upsert_is_idempotent_by_chunk_id(fake):
    tid = uuid4()
    c = _chunk(tid, cid=5)
    ps.upsert_chunks(tid, [c])
    ps.upsert_chunks(tid, [c])
    assert list(fake.data[str(tid)]) == ["5"]


def test_delete_document_update_and_delete_tenant(fake):
    tid = uuid4()
    ps.upsert_chunks(tid, [_chunk(tid, doc="a", idx=0, cid=1), _chunk(tid, doc="a", idx=1, cid=2), _chunk(tid, doc="b", cid=3)])
    assert ps.delete_document(tid, "a") == 2
    assert ps.list_record_ids(tid) == ["3"]

    ps.update_chunk_metadata(tid, 3, {"category": "shipping"})
    assert fake.data[str(tid)]["3"]["category"] == "shipping"
    with pytest.raises(ValueError, match="protected"):
        ps.update_chunk_metadata(tid, 3, {"tenant_id": str(uuid4())})

    ps.delete_tenant(tid)
    assert str(tid) not in fake.data
    ps.delete_tenant(tid)  # missing namespace is a no-op


# ---------------------------------------------------------------------------
# Reads: semantic, keyword, missing, empty, filters, isolation
# ---------------------------------------------------------------------------


def test_dense_search_ranks_by_cosine_and_returns_chunks(fake):
    tid = uuid4()
    chunks = [_chunk(tid, idx=i, seed=i, cid=100 + i) for i in range(5)]
    ps.upsert_chunks(tid, chunks)
    hits = ps.dense_search(tid, _vec(3), top_k=3)
    assert [h.id for h in hits][0] == "103"
    assert hits[0].score == pytest.approx(1.0)
    assert isinstance(hits[0].chunk, Chunk) and hits[0].chunk.id == 103 and hits[0].chunk.chunk_index == 3
    assert len(hits) == 3


def test_dense_search_rejects_wrong_query_dimension(fake):
    with pytest.raises(ValueError, match="dims"):
        ps.dense_search(uuid4(), [0.1] * 1024, top_k=5)


def test_keyword_search_full_text_first_then_trigram_fallback(fake):
    tid = uuid4()
    ps.upsert_chunks(tid, [
        _chunk(tid, idx=0, content="overnight shipping is unavailable to hawaii", cid=1),
        _chunk(tid, idx=1, content="refunds over 200 need manager approval", cid=2),
    ])
    hits, fallback = ps.keyword_search(tid, "overnight hawaii", top_k=40)
    assert not fallback and [h.id for h in hits] == ["1"]
    # Not every term present in any chunk -> full-text stage empty -> trigram fallback.
    hits, fallback = ps.keyword_search(tid, "overnite shippng to hawai", top_k=40)
    assert fallback and hits[0].id == "1"
    assert ps.keyword_search(tid, "   ", top_k=40) == ([], False)


def test_query_trigrams_are_per_word_distinct_and_unpadded():
    assert ps.query_trigrams("Gunn gun!") == "gun unn"
    assert ps.query_trigrams("REC-002") == "rec 002"
    assert ps.query_trigrams("a to I") == ""


def test_trigram_stage_sends_query_trigrams_not_raw_text(fake):
    tid = uuid4()
    ps.upsert_chunks(tid, [_chunk(tid, content="percussion massage gun", cid=1)])
    sent = []
    real = fake.documents.search
    fake.documents.search = lambda **kw: sent.append(kw["score_by"][0].query) or real(**kw)
    hits = ps.trigram_search(tid, "percusion", top_k=5)
    assert sent == ["per erc rcu cus usi sio ion"]
    assert [h.id for h in hits] == ["1"]
    sent.clear()
    assert ps.trigram_search(tid, "a I", top_k=5) == [] and sent == []  # nothing to search


def test_fulltext_stage_uses_match_all_and_tenant_filter(fake):
    tid = uuid4()
    ps.fulltext_search(tid, "refund approval", top_k=40)
    _, ns, clause, flt = fake.calls[-1]
    assert ns == str(tid) and clause == "TextQuery"
    assert flt == {"$and": [{"content": {"$match_all": "refund approval"}}, {"tenant_id": {"$eq": str(tid)}}]}


def test_metadata_filter_restricts_results(fake):
    tid = uuid4()
    ps.upsert_chunks(tid, [_chunk(tid, doc="a", seed=1, cid=1), _chunk(tid, doc="b", seed=1, cid=2)])
    hits = ps.dense_search(tid, _vec(1), top_k=10, filter={"source_document_id": {"$eq": "b"}})
    assert [h.chunk.source_document_id for h in hits] == ["b"]


def test_missing_records_and_empty_results(fake):
    tid = uuid4()
    assert ps.fetch_chunks(tid, []) == {}
    assert ps.dense_search(tid, _vec(1), top_k=5) == []  # namespace never written
    assert ps.keyword_search(tid, "anything", top_k=5) == ([], True)
    ps.upsert_chunks(tid, [_chunk(tid, cid=10)])
    got = ps.fetch_chunks(tid, [10, 11, 12])
    assert list(got) == ["10"] and got["10"].id == 10


def test_tenant_isolation_by_namespace(fake):
    t1, t2 = uuid4(), uuid4()
    ps.upsert_chunks(t1, [_chunk(t1, content="tenant one secret refund policy", seed=1, cid=1)])
    ps.upsert_chunks(t2, [_chunk(t2, content="tenant two refund policy", seed=1, cid=2)])
    assert [h.id for h in ps.dense_search(t1, _vec(1), 10)] == ["1"]
    assert [h.id for h in ps.dense_search(t2, _vec(1), 10)] == ["2"]
    assert [h.id for h in ps.keyword_search(t2, "secret refund", 10)[0]] == ["2"]  # via fallback, still t2 only
    assert ps.fetch_chunks(t2, [1]) == {}


def test_foreign_record_in_namespace_is_never_returned(fake):
    """Defence in depth: a record that somehow landed in the wrong namespace is
    excluded by the tenant_id filter and, failing that, by the post-check."""
    t1, intruder = uuid4(), uuid4()
    ps.upsert_chunks(t1, [_chunk(t1, seed=1, cid=1)])
    fake.data[str(t1)]["99"] = {**ps.build_document(_chunk(intruder, seed=1, cid=99))}
    assert [h.id for h in ps.dense_search(t1, _vec(1), 10)] == ["1"]
    assert ps.to_chunk(Document({"_id": "99", **{k: fake.data[str(t1)]["99"][k] for k in ps.RETURN_FIELDS}}), t1) is None
    assert ps.fetch_chunks(t1, [99]) == {}


# ---------------------------------------------------------------------------
# Hybrid retrieval wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def hybrid_env(fake, monkeypatch):
    tid, other = uuid4(), uuid4()
    rows = [
        _chunk(tid, doc="shipping", idx=0, content="overnight shipping is not available to hawaii or alaska", seed=1, cid=1),
        _chunk(tid, doc="refund", idx=0, content="refunds over 200 dollars require manager approval", seed=2, cid=2),
        _chunk(tid, doc="catalog", idx=0, content="massage gun sku rec 002 has a one year warranty", seed=3, cid=3),
    ]
    ps.upsert_chunks(tid, rows)
    ps.upsert_chunks(other, [_chunk(other, content="overnight shipping hawaii other tenant", seed=1, cid=50)])
    monkeypatch.setattr(hs, "embed_text", lambda q: _vec(1))
    fused_inputs = []
    real_fuse = hs._rrf_fuse
    monkeypatch.setattr(hs, "_rrf_fuse", lambda lists, k=hs.RRF_K: fused_inputs.append(lists) or real_fuse(lists, k))
    monkeypatch.setattr(hs, "_cross_encoder_rerank", lambda q, pool, limit: pool[:limit])
    return SimpleNamespace(tid=tid, other=other, fused_inputs=fused_inputs)


def test_search_hybrid_pinecone_uses_both_signals_and_preserves_return_type(hybrid_env):
    result = hs.search_hybrid(db=None, tenant_id=hybrid_env.tid, question="overnight hawaii", limit=2)
    vector_list, keyword_list = hybrid_env.fused_inputs[-1]
    assert vector_list and keyword_list, "hybrid must fuse a non-empty dense and keyword list"
    assert all(isinstance(d, float) for _, d in vector_list)  # cosine distance
    assert vector_list[0] == ("1", pytest.approx(0.0))
    assert keyword_list[0][0] == "1"
    assert [c.id for c in result] == [1, 2]
    assert all(isinstance(c, Chunk) and c.tenant_id == hybrid_env.tid for c in result)
    assert {"id", "source_document_id", "chunk_index", "content"} <= set(vars(result[0]))


def test_search_hybrid_pinecone_never_crosses_tenants(hybrid_env):
    result = hs.search_hybrid(db=None, tenant_id=hybrid_env.tid, question="overnight shipping hawaii other tenant", limit=10)
    assert 50 not in {c.id for c in result}
    assert all(c.tenant_id == hybrid_env.tid for c in result)


def test_search_hybrid_pinecone_empty_tenant_and_blank_question(hybrid_env):
    assert hs.search_hybrid(db=None, tenant_id=uuid4(), question="overnight hawaii") == []
    assert hs.search_hybrid(db=None, tenant_id=hybrid_env.tid, question="  ") == []


def test_answer_question_shape_unchanged_on_pinecone(hybrid_env, monkeypatch):
    monkeypatch.setattr(hs, "generate_answer", lambda question, context: "No overnight to Hawaii.")
    out = hs.answer_question(db=None, tenant_id=hybrid_env.tid, question="overnight hawaii", limit=2)
    assert out["matches_found"] == 2 and out["answer"] == "No overnight to Hawaii."
    assert set(out["top_matches"][0]) == {"chunk_id", "source_document_id", "chunk_index", "content"}
    assert out["top_matches"][0]["chunk_id"] == 1
    empty = hs.answer_question(db=None, tenant_id=uuid4(), question="overnight hawaii")
    assert empty["matches_found"] == 0 and empty["top_matches"] == []


def test_pgvector_backend_never_touches_pinecone(monkeypatch):
    monkeypatch.setattr(ps.settings, "vector_backend", ps.BACKEND_PGVECTOR)
    monkeypatch.setattr(ps, "get_index", MagicMock(side_effect=AssertionError("pinecone used")))
    monkeypatch.setattr(hs, "embed_text", lambda q: _vec(1))
    monkeypatch.setattr(hs, "_vector_search", lambda db, t, e, n: [])
    monkeypatch.setattr(hs, "_bm25_search", lambda db, t, q, n: [])
    assert hs.search_hybrid(db=MagicMock(), tenant_id=uuid4(), question="hello") == []


def test_dense_only_search_similar_chunks_on_pinecone(fake, monkeypatch):
    tid = uuid4()
    ps.upsert_chunks(tid, [_chunk(tid, seed=1, cid=1), _chunk(tid, seed=2, cid=2)])
    monkeypatch.setattr(kb, "embed_text", lambda q: _vec(2))
    assert [c.id for c in kb.search_similar_chunks(db=None, tenant_id=tid, question="q", limit=1)] == [2]


# ---------------------------------------------------------------------------
# Ingestion: dual write ordering and failure handling
# ---------------------------------------------------------------------------


class _FakeModel:
    def embed(self, texts):
        return [_vec(len(t)) for t in texts]


@pytest.fixture
def ingest_env(fake, monkeypatch):
    monkeypatch.setattr(kb, "get_embedding_model", lambda: _FakeModel())
    monkeypatch.setattr(ps.settings, "pinecone_visibility_timeout", 5)
    events: list[str] = []
    db = MagicMock()
    added: list[Chunk] = []
    db.add.side_effect = lambda row: added.append(row)

    def flush():
        events.append("flush")
        for i, row in enumerate(added):
            row.id = row.id or 500 + i

    db.flush.side_effect = flush
    db.commit.side_effect = lambda: events.append("commit")
    db.rollback.side_effect = lambda: events.append("rollback")
    real_upsert = ps.upsert_chunks
    monkeypatch.setattr(ps, "upsert_chunks", lambda t, rows: events.append("upsert") or real_upsert(t, rows))
    return SimpleNamespace(db=db, events=events, fake=fake)


TEXT = "Refunds over $200 require manager approval. " * 30


def test_index_document_writes_postgres_then_pinecone_and_waits(ingest_env):
    tid = uuid4()
    n = kb.index_document(ingest_env.db, tid, "refund_policy", TEXT)
    assert n > 1
    assert ingest_env.events == ["flush", "upsert", "commit"]
    stored = ingest_env.fake.data[str(tid)]
    assert len(stored) == n
    assert sorted(d["chunk_index"] for d in stored.values()) == list(range(n))
    assert any(c[2] == "DenseVectorQuery" for c in ingest_env.fake.calls if c[0] == "search")  # visibility wait ran


def test_index_document_rolls_back_postgres_when_pinecone_fails(ingest_env):
    ingest_env.fake.fail_upsert = True
    with pytest.raises(RuntimeError, match="pinecone down"):
        kb.index_document(ingest_env.db, uuid4(), "doc", TEXT)
    assert ingest_env.events == ["flush", "upsert", "rollback"]
    assert "commit" not in ingest_env.events


def test_index_document_removes_pinecone_records_when_commit_fails(ingest_env):
    tid = uuid4()
    ingest_env.db.commit.side_effect = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        kb.index_document(ingest_env.db, tid, "doc", TEXT)
    assert ingest_env.events[-1] == "rollback"
    assert ingest_env.fake.data[str(tid)] == {}


def test_index_document_pgvector_backend_commits_only(ingest_env, monkeypatch):
    monkeypatch.setattr(ps.settings, "vector_backend", ps.BACKEND_PGVECTOR)
    kb.index_document(ingest_env.db, uuid4(), "doc", TEXT)
    assert ingest_env.events == ["commit"]
    assert ingest_env.fake.data == {}


def test_index_document_empty_text_writes_nothing(ingest_env):
    assert kb.index_document(ingest_env.db, uuid4(), "doc", "   ") == 0
    assert ingest_env.events == [] and ingest_env.fake.calls == []


# ---------------------------------------------------------------------------
# Write visibility and index validation
# ---------------------------------------------------------------------------


def test_wait_until_visible_polls_until_ids_and_lsn_are_reconciled(fake):
    tid = uuid4()
    rows = [_chunk(tid, cid=1), _chunk(tid, cid=2)]
    lsn = ps.upsert_chunks(tid, rows)
    fake.hidden = {"2"}
    fake.lag_searches = fake.search_count + 4
    receipt = ps.WriteReceipt.from_chunks(rows, lsn)

    calls = {"n": 0}
    real_search = fake.documents.search

    def search(**kw):
        calls["n"] += 1
        if calls["n"] == 3:
            fake.hidden = set()
        return real_search(**kw)

    fake.documents.search = search
    assert ps.wait_until_visible(tid, receipt, timeout=5, poll_interval=0) is True
    assert calls["n"] > 3


def test_wait_until_visible_times_out_without_raising(fake):
    tid = uuid4()
    rows = [_chunk(tid, cid=1)]
    lsn = ps.upsert_chunks(tid, rows)
    fake.hidden = {"1"}
    assert ps.wait_until_visible(tid, ps.WriteReceipt.from_chunks(rows, lsn), timeout=0.05, poll_interval=0.01) is False


def test_ensure_index_rejects_incompatible_existing_index(monkeypatch):
    client = MagicMock()
    client.indexes.exists.return_value = True
    client.indexes.describe.return_value = SimpleNamespace(
        host="h", schema={"fields": {"embedding": {"type": "dense_vector", "dimension": 1024, "metric": "dotproduct"}}})
    monkeypatch.setattr(ps, "get_client", lambda: client)
    with pytest.raises(ps.PineconeIndexMismatchError, match="1024"):
        ps.ensure_index()
    client.indexes.exists.return_value = False
    with pytest.raises(ps.PineconeConfigError, match="does not exist"):
        ps.ensure_index(create=False)
    client.indexes.create.assert_not_called()


def test_ensure_index_creates_with_expected_schema(monkeypatch):
    client = MagicMock()
    client.indexes.exists.return_value = False
    client.indexes.describe.return_value = SimpleNamespace(host="h", schema=ps.index_schema())
    monkeypatch.setattr(ps, "get_client", lambda: client)
    ps.ensure_index(create=True)
    kwargs = client.indexes.create.call_args.kwargs
    assert kwargs["schema"] == ps.index_schema()
    assert kwargs["deployment"]["deployment_type"] == "managed"


# ---------------------------------------------------------------------------
# EMBEDDING_PROVIDER=pinecone (Pinecone-hosted embedding model)
# ---------------------------------------------------------------------------


def test_invalid_embedding_provider_is_rejected(monkeypatch):
    monkeypatch.setattr(ps.settings, "embedding_provider", "openai")
    with pytest.raises(RuntimeError, match="EMBEDDING_PROVIDER"):
        ps.integrated_embedding()


def test_default_embedding_provider_is_local():
    assert ps.PineconeSettings(_env_file=None).embedding_provider == ps.PROVIDER_LOCAL


def test_hosted_schema_uses_integrated_embed_field_on_its_own_index(hosted):
    fields = ps.index_schema()["fields"]
    assert ps.DENSE_FIELD not in fields
    assert fields[ps.EMBED_FIELD] == {
        "type": "string",
        "embed": {"model": "llama-text-embed-v2", "dimension": 384, "metric": "cosine"},
        "store_text": False,
    }
    assert {ps.TEXT_FIELD, ps.TRIGRAM_FIELD} <= set(fields)  # keyword path unchanged
    assert ps.active_index_name() == ps.settings.pinecone_integrated_index_name != ps.settings.pinecone_index_name
    assert ps.active_embedding_model() == "llama-text-embed-v2"


def test_hosted_document_sends_text_not_vector(hosted):
    tid = uuid4()
    chunk = Chunk(id=5, tenant_id=tid, source_document_id="d", chunk_index=0, content="refund window is 30 days")
    doc = ps.build_document(chunk)  # no local embedding needed
    assert ps.DENSE_FIELD not in doc
    assert doc[ps.EMBED_FIELD] == doc[ps.TEXT_FIELD] == chunk.content
    assert doc["embedding_model"] == "llama-text-embed-v2"


def test_hosted_semantic_search_sends_question_text(hosted):
    tid = uuid4()
    ps.upsert_chunks(tid, [
        _chunk(tid, content="overnight shipping to hawaii is unavailable", cid=1),
        _chunk(tid, content="refunds over 200 need approval", cid=2),
    ])
    hits = ps.semantic_search(tid, "overnight shipping hawaii", None, top_k=5)
    assert [h.id for h in hits][0] == "1" and 0 < hits[0].score <= 1
    _, ns, clause, flt = [c for c in hosted.calls if c[0] == "search"][-1]
    assert clause == "EmbedQuery" and flt == {"tenant_id": {"$eq": str(tid)}}


def test_provider_mismatched_calls_fail_loudly(hosted, monkeypatch):
    with pytest.raises(ValueError, match="semantic_search"):
        ps.dense_search(uuid4(), _vec(1), top_k=5)
    monkeypatch.setattr(ps.settings, "embedding_provider", ps.PROVIDER_LOCAL)
    with pytest.raises(ValueError, match="dense_search"):
        ps.embed_search(uuid4(), "q", top_k=5)
    with pytest.raises(ValueError, match="requires a query embedding"):
        ps.semantic_search(uuid4(), "q", None, top_k=5)


def test_hosted_search_hybrid_skips_local_embedding_and_fuses_both_signals(hosted, monkeypatch):
    tid = uuid4()
    ps.upsert_chunks(tid, [
        _chunk(tid, doc="shipping", content="overnight shipping is not available to hawaii", cid=1),
        _chunk(tid, doc="refund", content="refunds over 200 dollars require manager approval", cid=2),
    ])
    monkeypatch.setattr(hs, "embed_text", MagicMock(side_effect=AssertionError("local embedding used")))
    fused = []
    real_fuse = hs._rrf_fuse
    monkeypatch.setattr(hs, "_rrf_fuse", lambda lists, k=hs.RRF_K: fused.append(lists) or real_fuse(lists, k))
    result = hs.search_hybrid(db=None, tenant_id=tid, question="overnight hawaii", limit=5)
    vector_list, keyword_list = fused[-1]
    assert vector_list and keyword_list
    assert result[0].id == 1 and all(isinstance(c, Chunk) for c in result)


def test_hosted_search_similar_chunks_skips_local_embedding(hosted, monkeypatch):
    tid = uuid4()
    ps.upsert_chunks(tid, [_chunk(tid, content="massage gun warranty one year", cid=7)])
    monkeypatch.setattr(kb, "embed_text", MagicMock(side_effect=AssertionError("local embedding used")))
    assert [c.id for c in kb.search_similar_chunks(db=None, tenant_id=tid, question="massage gun warranty", limit=3)] == [7]


def test_hosted_wait_until_visible_probes_with_embed_query(hosted):
    tid = uuid4()
    rows = [Chunk(id=1, tenant_id=tid, source_document_id="d", chunk_index=0, content="refund window thirty days")]
    lsn = ps.upsert_chunks(tid, rows)
    assert ps.wait_until_visible(tid, ps.WriteReceipt.from_chunks(rows, lsn), timeout=2, poll_interval=0) is True
    assert any(c[2] == "EmbedQuery" for c in hosted.calls if c[0] == "search")


def test_hosted_ensure_index_validates_model_and_dimension(hosted, monkeypatch):
    client = MagicMock()
    client.indexes.exists.return_value = True
    wrong = {"fields": {ps.EMBED_FIELD: {"type": "string", "embed": {"model": "multilingual-e5-large", "dimension": 1024, "metric": "cosine"}},
                        ps.TEXT_FIELD: {}, ps.TRIGRAM_FIELD: {}}}
    client.indexes.describe.return_value = SimpleNamespace(host="h", schema=wrong)
    monkeypatch.setattr(ps, "get_client", lambda: client)
    with pytest.raises(ps.PineconeIndexMismatchError, match="multilingual-e5-large.*1024"):
        ps.ensure_index()
    client.indexes.exists.assert_called_with(ps.settings.pinecone_integrated_index_name)
    # A BYO index (dense_vector field) is also refused in hosted mode.
    byo = {"fields": {ps.DENSE_FIELD: {"type": "dense_vector", "dimension": 384, "metric": "cosine"},
                      ps.TEXT_FIELD: {}, ps.TRIGRAM_FIELD: {}}}
    client.indexes.describe.return_value = SimpleNamespace(host="h", schema=byo)
    with pytest.raises(ps.PineconeIndexMismatchError, match="integrated embedding"):
        ps.ensure_index()


def test_index_clients_are_cached_per_active_index(monkeypatch):
    client = MagicMock()
    client.index.side_effect = lambda name: SimpleNamespace(name=name)
    monkeypatch.setattr(ps, "get_client", lambda: client)
    monkeypatch.setattr(ps, "ensure_index", lambda create=False: None)
    monkeypatch.setattr(ps, "_indexes", {})
    local = ps.get_index()
    monkeypatch.setattr(ps.settings, "embedding_provider", ps.PROVIDER_PINECONE)
    hosted_ix = ps.get_index()
    assert local.name == ps.settings.pinecone_index_name
    assert hosted_ix.name == ps.settings.pinecone_integrated_index_name
    assert ps.get_index() is hosted_ix
