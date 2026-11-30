"""Live Pinecone tests. Opt-in: they need network, an API key and the indexes.

    RUN_PINECONE_INTEGRATION=1 pytest tests/test_pinecone_integration.py -v

Every test runs once per embedding provider:
  * local    -- the BYO index; real BAAI/bge-small-en-v1.5 vectors from FastEmbed;
  * pinecone -- the integrated-inference index; Pinecone embeds the text
                (costs a few thousand embedding tokens per run).
Each run writes to two throw-away namespaces (``itest-<random>-<tenant uuid>``)
on the provider's index (created if missing) and deletes them afterwards.
"""
from __future__ import annotations

import os
import time
from uuid import uuid4

import pytest

from app import pinecone_store as ps

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_PINECONE_INTEGRATION") != "1" or not ps.settings.pinecone_api_key,
    reason="set RUN_PINECONE_INTEGRATION=1 and PINECONE_API_KEY to run live Pinecone tests",
)

DOCS_A = [
    ("shipping_policy_domestic", "Overnight shipping is not available for addresses in Hawaii, Alaska or Puerto Rico. "
     "Those orders ship with 2-day air instead."),
    ("refund_policy", "Refunds over $200 require manager approval before they are issued. "
     "Smaller refunds are processed automatically within 5 business days."),
    ("product_catalog", "The Recovery Pro percussion massage gun (SKU REC-002) includes a 1-year limited warranty "
     "covering motor defects."),
    ("subscription_policy", "If a subscription payment fails three times in a row, the subscription is paused and the "
     "customer is emailed a link to update the card."),
]
DOCS_B = [
    ("refund_policy", "Tenant B secret: refunds are store credit only, never cash, and require a receipt."),
]


def _until(predicate, timeout=60.0, interval=1.0):
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() >= deadline:
            return value
        time.sleep(interval)


@pytest.fixture(scope="module", params=[ps.PROVIDER_LOCAL, ps.PROVIDER_PINECONE])
def live(request):
    from app.knowledgebase import get_embedding_model
    from app.models import Chunk

    original = (ps.settings.pinecone_namespace_prefix, ps.settings.embedding_provider)
    ps.settings.embedding_provider = request.param
    ps.settings.pinecone_namespace_prefix = f"itest-{uuid4().hex[:8]}-"
    ps.reset_index_cache()
    ps.ensure_index(create=True)
    model = get_embedding_model()
    tenant_a, tenant_b = uuid4(), uuid4()
    next_id = iter(range(9_000_000, 9_100_000))

    def make(tenant, docs):
        vectors = list(model.embed([text for _, text in docs]))
        return [
            Chunk(id=next(next_id), tenant_id=tenant, source_document_id=doc, chunk_index=0,
                  content=text, embedding=[float(v) for v in vec])
            for (doc, text), vec in zip(docs, vectors)
        ]

    rows_a, rows_b = make(tenant_a, DOCS_A), make(tenant_b, DOCS_B)
    try:
        for tenant, rows in ((tenant_a, rows_a), (tenant_b, rows_b)):
            lsn = ps.upsert_chunks(tenant, rows)
            assert ps.wait_until_visible(tenant, ps.WriteReceipt.from_chunks(rows, lsn), timeout=120)

        def search(tenant, text, k, filter=None):
            vec = None if ps.integrated_embedding() else [float(v) for v in list(model.embed([text]))[0]]
            return ps.semantic_search(tenant, text, vec, k, filter)

        yield {"a": tenant_a, "b": tenant_b, "rows_a": rows_a, "rows_b": rows_b,
               "provider": request.param, "search": search}
    finally:
        ps.delete_tenant(tenant_a)
        ps.delete_tenant(tenant_b)
        ps.settings.pinecone_namespace_prefix, ps.settings.embedding_provider = original
        ps.reset_index_cache()


def _doc_of(hits):
    return [h.chunk.source_document_id for h in hits]


def test_index_schema_is_compatible(live):
    model = ps.ensure_index()
    assert model.host


def test_semantic_retrieval_finds_paraphrase(live):
    hits = live["search"](live["a"], "Can I get next-day delivery to Honolulu?", 4)
    assert _doc_of(hits)[0] == "shipping_policy_domestic"
    assert 0 < hits[0].score <= 1.0
    assert hits[0].chunk.id == live["rows_a"][0].id


def test_keyword_retrieval_requires_every_term_with_stemming(live):
    hits, fallback = ps.keyword_search(live["a"], "refunds manager approval", 40)
    assert not fallback and _doc_of(hits) == ["refund_policy"]
    hits, fallback = ps.keyword_search(live["a"], "refunded approvals", 40)  # stemmed forms
    assert not fallback and _doc_of(hits) == ["refund_policy"]


def test_keyword_trigram_fallback_when_not_all_terms_match(live):
    hits, fallback = ps.keyword_search(live["a"], "percusion masage gunn warrenty", 40)
    assert fallback
    assert _doc_of(hits)[0] == "product_catalog"


def test_hybrid_retrieval_uses_both_signals(live, monkeypatch):
    import app.hybrid_search as hs

    monkeypatch.setattr(ps.settings, "vector_backend", ps.BACKEND_PINECONE)
    seen = []
    real_fuse = hs._rrf_fuse
    monkeypatch.setattr(hs, "_rrf_fuse", lambda lists, k=hs.RRF_K: seen.append(lists) or real_fuse(lists, k))
    result = hs.search_hybrid(db=None, tenant_id=live["a"], question="What happens after three failed subscription payments?", limit=2)
    vector_list, keyword_list = seen[-1]
    assert vector_list and keyword_list
    assert result[0].source_document_id == "subscription_policy"
    assert all(c.tenant_id == live["a"] for c in result)


def test_tenant_isolation(live):
    query = "refunds store credit receipt secret"
    assert "Tenant B" not in " ".join(h.chunk.content for h in live["search"](live["a"], query, 10))
    hits_b = live["search"](live["b"], query, 10)
    assert [h.chunk.tenant_id for h in hits_b] == [live["b"]]
    keyword_a, _ = ps.keyword_search(live["a"], "Tenant secret store credit", 40)
    assert all("Tenant B" not in h.chunk.content for h in keyword_a)
    assert ps.fetch_chunks(live["a"], [live["rows_b"][0].id]) == {}


def test_metadata_filter(live):
    hits = live["search"](live["a"], "shipping to Hawaii", 10, {"source_document_id": {"$eq": "refund_policy"}})
    assert _doc_of(hits) == ["refund_policy"]
    hits = live["search"](live["a"], "shipping to Hawaii", 10,
                          {"source_document_id": {"$in": ["product_catalog", "refund_policy"]}})
    assert set(_doc_of(hits)) == {"product_catalog", "refund_policy"}


def test_fetch_missing_and_empty_namespace(live):
    known = live["rows_a"][1].id
    got = ps.fetch_chunks(live["a"], [known, 123456789])
    assert list(got) == [str(known)] and got[str(known)].content == live["rows_a"][1].content
    empty_tenant = uuid4()
    assert live["search"](empty_tenant, "anything", 5) == []
    assert ps.keyword_search(empty_tenant, "anything", 5)[0] == []


def test_update_then_delete_document(live):
    target = live["rows_a"][3]
    ps.update_chunk_metadata(live["a"], target.id, {"reviewed": True})
    query = "failed subscription payment"
    assert _until(lambda: _doc_of(live["search"](live["a"], query, 5, {"reviewed": {"$eq": True}})) == ["subscription_policy"])

    ps.delete_document(live["a"], "subscription_policy")
    assert _until(lambda: "subscription_policy" not in _doc_of(live["search"](live["a"], query, 10)))
    assert _until(lambda: ps.fetch_chunks(live["a"], [target.id]) == {})
