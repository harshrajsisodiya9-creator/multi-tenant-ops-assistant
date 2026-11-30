# Pinecone retrieval backend

The FAQ RAG pipeline (`app.hybrid_search`) can serve first-stage retrieval from
Pinecone instead of pgvector/Postgres full-text search. It is switched by one
environment variable and is **off by default** (`VECTOR_BACKEND=pgvector`).

Status (2026-11-28): validated live for tenant `f67e4814…` (93 chunks).
- Retrieval quality on the golden set is **identical** to pgvector: recall@5 0.8704,
  MRR 0.7593, NDCG@5 0.7843.
- **Retrieval latency is about 3× higher**, from network round trips; see
  [Results](#results-2026-11-28). That is the open item before switching production.
- Do not remove the pgvector path until the [Validation checklist](#validation-checklist)
  is fully green.

An experimental second mode, `EMBEDDING_PROVIDER=pinecone`, embeds with a Pinecone-hosted
model (`llama-text-embed-v2`). See [Hosted embeddings](#hosted-embeddings-embedding_providerpinecone).

## What changed and what did not

| Layer | pgvector backend (default) | Pinecone backend |
|---|---|---|
| Chunk system of record | Postgres `chunks` | Postgres `chunks` (unchanged) |
| Chunking | `RecursiveCharacterTextSplitter` 500/100 | same |
| Embedding | FastEmbed `BAAI/bge-small-en-v1.5`, 384-d, in-process | same vectors, stored in Pinecone too |
| Dense search | `ORDER BY embedding <=> q LIMIT 40` (exact) | Pinecone dense field, cosine, top 40 |
| Keyword search | `plainto_tsquery` + `ts_rank`, top 40; `pg_trgm` fallback | `$match_all` + BM25, top 40; 3-gram BM25 fallback |
| Fusion | RRF, k=60, pool 35 | same code |
| Rerank | `Xenova/ms-marco-MiniLM-L-6-v2` → top 5 | same code |
| Generation, prompts, LangGraph nodes, API shapes | — | unchanged |

Relational data (tenants, customers, orders, refunds, operation log) and the
`chunks` table stay in Postgres. Only the two retrieval queries move.

Code:
- `app/pinecone_store.py` (new): settings, index schema, upsert/fetch/update/delete,
  dense/full-text/trigram search, write-visibility wait.
- `app/hybrid_search.py`: `_pinecone_vector_search` / `_pinecone_bm25_search`
  (same LangSmith trace names and score semantics as the Postgres ones) and a branch in
  `search_hybrid`. RRF, reranking and the `list[Chunk]` return type are untouched.
- `app/knowledgebase.py`: `index_document` also writes to Pinecone when enabled;
  `search_similar_chunks` (dense-only path) is routed the same way.
- `scripts/pinecone_backfill.py`, `scripts/compare_retrieval_backends.py` (new).

## Why Pinecone

- Managed, serverless ANN index that scales independently of the OLTP database. Vector
  and full-text queries no longer compete with order/refund transactions for Postgres CPU.
- Namespaces give per-tenant physical partitioning. A query only scans its tenant's data, so
  cost and latency scale with that tenant's size, and offboarding is one `delete_namespace`.
- The schema-based ("document") index has native BM25 full-text search with stemming,
  stop words and n-grams next to the dense field. That lets the current hybrid design
  (dense + lexical → RRF) move over without a second search system and without
  client-side BM25 encoders.

What pgvector still does better here: exact (not approximate) KNN, transactional
read-your-writes with the chunk rows, and no extra network hop or vendor. At 93 chunks
per tenant none of that is a bottleneck; the move is about tenancy isolation and
growth, not current latency.

## Index configuration

One serverless **document index** (Pinecone SDK ≥ 10 Documents API; created by
`scripts/pinecone_backfill.py --create-index`):

```python
{"fields": {
  "embedding":       {"type": "dense_vector", "dimension": 384, "metric": "cosine"},
  "content":         {"type": "string", "full_text_search": {"language": "en", "stemming": True, "stop_words": True}},
  "content_trigram": {"type": "string", "full_text_search": {"ngram": {"min_gram": 3, "max_gram": 3}}},
}}
```

- Deployment: managed, `aws` / `us-east-1` (the only region on the Starter plan).
- Schema can't change after creation. Changing dimension or metric means a new index.
- On startup of any Pinecone operation, `ensure_index()` checks the live schema
  (dense field 384-d cosine, both text fields). If it doesn't match, it refuses to read or
  write (`PineconeIndexMismatchError`), so ingestion and retrieval can't drift onto
  incompatible embeddings.

Record (one per Postgres chunk):

| Field | Value | Use |
|---|---|---|
| `_id` | `str(chunks.id)` | idempotent upserts; maps 1:1 to a Postgres row |
| `embedding` | the stored 384-d vector | dense search |
| `content`, `content_trigram` | chunk text (duplicated) | full-text / trigram search; `content` is returned |
| `tenant_id` | tenant UUID | filter + post-check |
| `source_document_id`, `chunk_index`, `chunk_id` | as in Postgres | returned; filterable |
| `embedding_model` | `BAAI/bge-small-en-v1.5` | provenance |

Pinecone stores numbers as float64; they are converted back to `int` when mapped to
`Chunk`, so `top_matches[*].chunk_id` / `chunk_index` keep their types.

## Embedding strategy

**Chosen: bring your own embeddings (A).** The existing FastEmbed model produces every
vector, at ingestion and at query time. The backfill copies the vectors **already stored in
Postgres**, so Pinecone holds bit-identical (float32) vectors. Any quality difference is
therefore down to the search engine, not the model.

Pinecone integrated inference (B) was evaluated and not used for the migration:

| | A. BYO `bge-small-en-v1.5` | B. Pinecone-hosted model |
|---|---|---|
| Same vectors as baseline | yes | no. `bge-small-en-v1.5` is not hosted |
| 384 dims | yes | only `llama-text-embed-v2` (384/512/768/1024/2048); a different model, so vectors aren't comparable |
| Languages | English | `multilingual-e5-large` (1024-d) is multilingual |
| Query path | local CPU (~24 ms p50 measured) | network call to Pinecone inference |
| Ingestion | app embeds, upserts ≤96 docs/request | Pinecone embeds on upsert (96 docs/request) |
| Free tier | no embedding quota | 5M embedding tokens/month (10M promo to 2026-12-31); blocked when exhausted |
| Image / ops | model already baked into the Docker image | no local model needed |

B is implemented as an opt-in experiment on its own index. It is not the default; see
[Hosted embeddings](#hosted-embeddings-embedding_providerpinecone). Never mix models
within one index or namespace.

### Hosted embeddings (`EMBEDDING_PROVIDER=pinecone`)

With `VECTOR_BACKEND=pinecone` and `EMBEDDING_PROVIDER=pinecone`:
- **Index:** a separate index, `PINECONE_INTEGRATED_INDEX_NAME` (default
  `multitenant-kb-llama384`). Its schema replaces the `embedding` vector field with
  `content_embed: {"type": "string", "embed": {"model": "llama-text-embed-v2",
  "dimension": 384, "metric": "cosine"}, "store_text": false}`. `content` and
  `content_trigram` are unchanged, so the keyword path is identical.
- **Ingestion:** chunk text is sent; Pinecone embeds it with `input_type=passage`.
  Postgres still stores the local `bge-small-en-v1.5` vector, because the column is NOT NULL
  and pgvector remains the rollback path. So the local model still runs at ingestion until
  pgvector is retired.
- **Query:** `search_hybrid` skips the local `embed_text` call. The dense stage sends
  `EmbedQuery(question)`, and Pinecone embeds it (`input_type=query`) inside the same search
  request, so there's no extra round trip.
- **Guard:** `ensure_index()` checks the live index's hosted model, dimension and metric
  against the settings, and refuses a BYO index in hosted mode and vice versa.
- **Quota:** each query costs ~20 embedding tokens, and a full ingest of this KB ~12k.
  On the Starter plan (5M tokens/month), exhausting the quota **blocks** embedding. Queries
  would then fail, and there is no local fallback, because the vectors are incompatible.
  Production use needs a paid plan or acceptance of that failure mode.

Measured result: no gain at the pipeline level, and a worse dense first stage. See
[Results](#results-2026-11-28). Keep `EMBEDDING_PROVIDER=local`.

## Semantic, keyword and hybrid retrieval

The Postgres "BM25" signal is not BM25:
- It is `plainto_tsquery('english', q)`: every non-stop-word stem must be present (AND).
- It is ranked by `ts_rank`, which has no IDF.
- When nothing matches it falls back to `pg_trgm` `similarity(content, q) > 0.05`.

Measured on the golden set (tenant `f67e4814…`), the full-text stage matched **zero**
chunks for 19 of 20 questions. For those questions the keyword signal fed into RRF is
in practice the trigram ranking. The Pinecone backend reproduces that two-stage
behaviour rather than swapping in plain BM25:

1. **Dense:** `DenseVectorQuery` on `embedding`, top 40, filter `tenant_id`. Score is cosine
   similarity, and `1 - score` is logged as `cosine_distance`, exactly what pgvector reports.
2. **Keyword, stage 1:** `TextQuery` (BM25) on `content`. The filter is
   `{"content": {"$match_all": q}}` (all terms required, the `plainto_tsquery` semantics),
   plus the tenant filter. Top 40.
3. **Keyword, stage 2 (only if stage 1 is empty):** `TextQuery` (BM25) on `content_trigram`
   with character 3-grams, the stand-in for `pg_trgm`. Top 40. The trace metadata
   `used_trigram_fallback` is preserved.

   Pinecone n-grams the *stored* text of an ngram field but matches the *query* as whole
   words. This was verified live: `percussion` matched nothing, while `erc` matched. So
   `query_trigrams()` splits the question into distinct per-word trigrams client-side, as
   `pg_trgm` does, and sends those as the query terms. Without this, only 3-letter words
   (`gun`, `can`, `get`) ever matched.
4. **Fusion and rerank:** unchanged code. RRF (k=60) over the two lists → pool of 35 →
   cross-encoder → top 5.

Both signals are always queried, so hybrid retrieval really is hybrid. Pinecone allows only
one vector clause per search request, and a vector clause can't be combined with a text
clause. That is why the dense and keyword searches are two requests fused client-side, the
same structure as the Postgres implementation. They run sequentially, as before.

Options considered for keyword search:
- **Pinecone native full-text search (chosen):** server-side BM25 with English stemming and
  stop words. `$match_all` reproduces the AND semantics, and n-grams cover the trigram
  fallback. No extra dependency, and no per-tenant IDF statistics to maintain.
- **Sparse vectors with `pinecone-sparse-english-v0`:** a learned sparse model. Its term
  weighting and expansion differ from lexical matching, so it would change retrieval
  semantics.
- **Client-side BM25 sparse vectors (`pinecone-text`):** a new dependency, plus a per-tenant
  fitted vocabulary/IDF that goes stale on every ingest.

Known semantic differences (none can be removed without changing the Postgres behaviour):
- `ts_rank` vs BM25 ordering within stage 1 (BM25 has IDF and length normalisation).
- `pg_trgm` is Jaccard similarity over padded word trigrams with a 0.05 threshold. Stage 2
  is BM25 over unpadded 3-grams with no threshold. Both match nearly every chunk at this
  corpus size (68–93 of 93 per question), but the order of the 40 differs. Measured: mean
  top-40 Jaccard 0.71 vs Postgres.
- Pinecone's tokenizer and stemmer are not Postgres's Snowball `english` configuration.
  Measured: on q19, Postgres full-text matched 1 chunk and Pinecone `$match_all` matched 0,
  so Pinecone used the fallback. The fallback fired on 19/20 questions on Postgres and
  20/20 on Pinecone.
- Dense search: Pinecone returned the **same top-40 set** as exact pgvector KNN on all 20
  questions. The order differed only at near-ties (cosine distance differences ~1e-4, from
  Pinecone's internal score precision) on 10/20 questions within the top 40, and 3/20
  within the top 10.

## Tenant isolation and metadata

- **Namespace per tenant:** `PINECONE_NAMESPACE_PREFIX + <tenant UUID>`. The UUID is
  canonicalised, so malformed input raises. Every read, write and delete is
  namespace-scoped.
- **Defence in depth:** every search also filters `tenant_id $eq <tenant>`, and every returned
  record is checked again (`to_chunk`). A mismatch is dropped and logged at ERROR level.
  `upsert_chunks` refuses chunks whose `tenant_id` differs from the target tenant.
- Offboarding: `pinecone_store.delete_tenant(tenant_id)` drops the namespace.
- Starter plan: 100 namespaces per index, and 5 indexes per project. Above 100 tenants you
  need a paid plan (Builder: 1,000; Standard: 100,000).
- Metadata filters (`$eq`, `$in`, `$gte`, `$and`, …) are available through the optional `filter=`
  argument of `dense_search` / `keyword_search`. The production pipeline uses only the tenant
  filter, as before.

## Consistency and failure handling

- **Write order** (`index_document`): Postgres `flush` (assigns ids, checks
  `uq_chunks_tenant_document_chunk`) → Pinecone upsert → Postgres `commit`. If the Pinecone
  upsert fails, Postgres rolls back. If the commit fails, the just-written Pinecone records
  are deleted (best effort; a failure there is logged, and `pinecone_backfill --prune`
  reconciles). Errors propagate to the caller as before.
- **Eventual consistency:** Pinecone applies writes asynchronously. To keep the old
  read-after-write behaviour of `POST /documents`, ingestion waits up to
  `PINECONE_VISIBILITY_TIMEOUT` seconds (default 60; `0` disables the wait) until both
  checks pass:
  - a filtered dense search returns every new id;
  - a search response's `x-pinecone-max-indexed-lsn` has reached the upsert's committed
    LSN, which covers the full-text fields. Fetch is not used for this, because it doesn't
    report an LSN and fetch/search visibility can differ.

  On timeout the ingest still succeeds, and the chunks appear later.
- Deletes and metadata updates are eventually consistent too (the backfill waits for
  `--prune` deletes before verifying).

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `VECTOR_BACKEND` | `pgvector` | `pgvector` or `pinecone`; any other value fails at import |
| `PINECONE_API_KEY` | — | required when `VECTOR_BACKEND=pinecone`; never commit it |
| `PINECONE_INDEX_NAME` | `multitenant-kb` | lowercase letters, digits, hyphens |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | used only on index creation |
| `PINECONE_NAMESPACE_PREFIX` | empty | lets several environments share one index (`staging-`) |
| `PINECONE_REQUEST_TIMEOUT` | `30` | seconds per request |
| `PINECONE_VISIBILITY_TIMEOUT` | `60` | ingestion's read-after-write wait |
| `EMBEDDING_PROVIDER` | `local` | `local` (FastEmbed `bge-small-en-v1.5`) or `pinecone` (hosted; experimental) |
| `PINECONE_EMBED_MODEL` | `llama-text-embed-v2` | hosted model, `EMBEDDING_PROVIDER=pinecone` only |
| `PINECONE_EMBED_DIMENSION` | `384` | one the model supports (llama: 384/512/768/1024/2048) |
| `PINECONE_INTEGRATED_INDEX_NAME` | `multitenant-kb-llama384` | index for hosted mode; rename when model/dimension change |

In ECS, add `PINECONE_API_KEY` as a secret the same way as `DATABASE_URL` (see
`AWS_CHANGES.md`) before setting `VECTOR_BACKEND=pinecone` there.

## Setup, ingestion and evaluation

```bash
pip install -r requirements-dev.txt            # adds pinecone>=10.3,<11
docker compose up -d                           # Postgres stays required
# .env: PINECONE_API_KEY=...  (leave VECTOR_BACKEND=pgvector until validated)

# 1. Create the index and copy existing chunks (stored vectors, no re-embedding),
#    then verify ids, content, metadata and vectors match Postgres.
python -m scripts.pinecone_backfill --create-index --prune

# 2. New documents: with VECTOR_BACKEND=pinecone, POST /documents and
#    scripts/ingest_*.py write Postgres + Pinecone. With pgvector they write Postgres
#    only; rerun step 1 to catch Pinecone up.

#    Hosted-embedding experiment: fill its own index (Pinecone embeds the text).
EMBEDDING_PROVIDER=pinecone python -m scripts.pinecone_backfill --create-index --prune

# 3. Retrieval-only A/B on the golden set: deterministic, no LLM.
#    Configs: pgvector (baseline), pinecone, pinecone-hosted; --configs to pick.
python -m scripts.compare_retrieval_backends --tenant-id f67e4814-c4bf-421b-94d8-0d5894703816

# 4. Full golden eval (unchanged runner) on each backend.
VECTOR_BACKEND=pgvector python -m Eval.run_rag_eval --tenant-id f67e4814-c4bf-421b-94d8-0d5894703816 \
    --output Eval/reports/rag_eval_pgvector_<date>.json
VECTOR_BACKEND=pinecone python -m Eval.run_rag_eval --tenant-id f67e4814-c4bf-421b-94d8-0d5894703816 \
    --output Eval/reports/rag_eval_pinecone_<date>.json
VECTOR_BACKEND=pinecone EMBEDDING_PROVIDER=pinecone python -m Eval.run_rag_eval \
    --tenant-id f67e4814-c4bf-421b-94d8-0d5894703816 --output Eval/reports/rag_eval_pinecone-hosted_<date>.json

# Tests
pytest tests/test_pinecone_store.py                                # offline, runs in CI
RUN_PINECONE_INTEGRATION=1 pytest tests/test_pinecone_integration.py -v   # live, both providers
```

The golden runner is unchanged. It reads the evidence corpus from Postgres, which is
still the system of record. Its `config.retrieval_pipeline` block does **not** record
which backend or embedding model served the run: in hosted mode it still reports
`bge-small-en-v1.5`. Name the output file by configuration, as above.
`compare_retrieval_backends` records the configuration explicitly.

## Results (2026-11-28)

Tenant `f67e4814…`, 20-question golden set (18 with grade-2 evidence), unchanged pipeline
parameters. Reports: `Eval/reports/backend_comparison_20261128T125502Z.json` (retrieval-only),
`rag_eval_pinecone_20261128.json` and `rag_eval_pinecone-hosted_20261128.json` (full runner).
The baseline is `rag_eval_20261127T192332Z.json`. Its retrieval is reproduced exactly by
pgvector today (20/20 identical top-5).

**Final retrieval (top 5 after RRF and rerank):**

| | pgvector | Pinecone (bge vectors) | Pinecone-hosted (llama-384) |
|---|---|---|---|
| Recall@1 / @3 / @5 | 0.4722 / 0.8056 / 0.8704 | identical | identical |
| MRR | 0.7593 | identical | identical |
| NDCG@1 / @3 / @5 | 0.6852 / 0.7474 / 0.7843 | identical | identical |
| Complete-evidence@5 | 0.7778 | identical | identical |
| Same top-5 as pgvector | — | 17/20 (differences at ranks 4–5) | 16/20 |

**First-stage lists on their own** (a diagnostic: what each signal contributes before
RRF and rerank):

| | pgvector | Pinecone (bge) | Pinecone-hosted (llama-384) |
|---|---|---|---|
| Dense recall@5 / @10 / @20 | 0.898 / 0.917 / 0.963 | identical | 0.852 / 0.944 / 0.944 |
| Dense MRR | 0.861 | identical | **0.744** |
| Keyword recall@5 / @10 / @20 | 0.750 / 0.824 / 0.926 | 0.620 / 0.889 / 0.982 | same as Pinecone (bge) |
| Keyword MRR | 0.506 | 0.615 | same |

The rerank pool (35 of 93 chunks) is large enough that the cross-encoder evens out the
first-stage differences. That is why a weaker dense model (llama-384) still gives identical
final metrics. This golden set therefore cannot reward a better embedding model at this
corpus size.

**Generation** (full runner; no judge): key-fact recall 0.836 baseline / 0.817 Pinecone /
0.797 hosted; abstentions 1/3, 2/3, 2/3; false abstentions 0 everywhere; numeric grounding
1.0 everywhere. Every per-question difference occurred where the top-5 context was
identical to the baseline. So it is Groq run-to-run variance (temperature 0 is not
deterministic), not a retrieval effect.

**Retrieval latency** (`search_hybrid`, median of 3 runs per question, measured from a
developer machine to `us-east-1`):

| | pgvector | Pinecone (bge) | Pinecone-hosted |
|---|---|---|---|
| `search_hybrid` p50 / p95 | 456 / 660 ms | 1514 / 2431 ms | 1340 / 1531 ms |
| local query embedding p50 | 15 ms | 14 ms | 0 (in Pinecone) |
| dense stage p50 | 3 ms | 312 ms | 352 ms |
| keyword stage p50 | 13 ms | 585 ms | 579 ms |

The keyword stage costs two sequential requests on 20/20 questions: full-text returns
nothing, then the trigram fallback runs. All Pinecone stages are dominated by network
round trips (~290 ms each from here), and the same holds for end-to-end runner latency.
A service running in `us-east-1` would see far less of this. Possible mitigations, none
applied, since each changes the request pattern:
- run dense and keyword concurrently;
- issue full-text and trigram concurrently and take the full-text result when it's
  non-empty (same results, one extra search on the 1/20 questions where full-text
  matches);
- deploy the API in the index's region.

## Validation checklist

Required before switching production to `VECTOR_BACKEND=pinecone` and before removing any
pgvector code. Status as of 2026-11-28, tenant `f67e4814…` only:

1. ✅ `pinecone_backfill` reports `parity OK (ids, content, metadata, vectors)`. ⬜ Every
   other tenant still needs a backfill before cut-over.
2. ✅ `test_pinecone_integration.py`: 18/18 (both providers).
3. ✅ `compare_retrieval_backends`:
   - the vector top-40 *set* is identical on every question; order differs only at
     near-ties;
   - recall@5, MRR and NDCG@5 are equal to pgvector;
   - keyword-stage differences are documented above.
4. ✅ Golden eval on Pinecone: retrieval identical to `rag_eval_20261127T192332Z.json`
   (recall@5 0.8704, MRR 0.7593, NDCG@5 0.7843). Generation differences are LLM variance.
5. ⬜ Latency: about 3× slower `search_hybrid` from a developer machine. Re-measure from
   the deployed region, and decide on the mitigations above, before cut-over.

Only after that: drop the `embedding` and `content_tsv` columns, the GIN index and
`pg_trgm`/`vector` usage in a new Alembic migration, and remove `_vector_search` /
`_bm25_search`. Keep the `chunks` table as the content system of record.
