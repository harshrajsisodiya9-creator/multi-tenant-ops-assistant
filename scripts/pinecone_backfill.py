"""Copy the Postgres ``chunks`` table into Pinecone and verify parity.

Postgres remains the system of record. This script upserts every chunk of the
selected tenants into the tenant's Pinecone namespace using the embedding
already stored in Postgres (no re-embedding, so vectors are identical to what
the pgvector backend searches), waits until the writes are searchable, then
checks that both stores hold exactly the same records.

With EMBEDDING_PROVIDER=pinecone it fills the hosted-embedding index instead:
only text is sent and Pinecone embeds it (vector parity is then not checked).

Usage:
    python -m scripts.pinecone_backfill --create-index           # all tenants with chunks
    EMBEDDING_PROVIDER=pinecone python -m scripts.pinecone_backfill --create-index
    python -m scripts.pinecone_backfill --tenant-id <uuid> --prune
    python -m scripts.pinecone_backfill --verify-only

--prune deletes Pinecone records whose chunk no longer exists in Postgres.
Exit codes: 0 = in sync; 1 = parity check failed; 2 = configuration error.
"""
from __future__ import annotations

import argparse
import math
import sys
from uuid import UUID

from sqlalchemy import select

from app import pinecone_store as ps
from app.database import SessionLocal
from app.models import Chunk

VECTOR_TOLERANCE = 1e-5  # float32 round-trip


def _tenants_with_chunks(db) -> list[UUID]:
    return list(db.execute(select(Chunk.tenant_id).distinct()).scalars().all())


def _pg_chunks(db, tenant_id: UUID) -> list[Chunk]:
    return list(
        db.execute(select(Chunk).where(Chunk.tenant_id == tenant_id).order_by(Chunk.id)).scalars().all()
    )


def verify(tenant_id: UUID, rows: list[Chunk], check_vectors: bool = True) -> list[str]:
    problems: list[str] = []
    pg_ids = {ps.record_id(r.id) for r in rows}
    pc_ids = set(ps.list_record_ids(tenant_id))
    if missing := sorted(pg_ids - pc_ids, key=int):
        problems.append(f"{len(missing)} chunks missing in Pinecone: {missing[:10]}")
    if extra := sorted(pc_ids - pg_ids, key=int):
        problems.append(f"{len(extra)} Pinecone records not in Postgres (use --prune): {extra[:10]}")

    index = ps.get_index()
    namespace = ps.namespace_for(tenant_id)
    fields = ps.RETURN_FIELDS + ([ps.DENSE_FIELD] if check_vectors else [])
    by_id = {ps.record_id(r.id): r for r in rows}
    ids = sorted(pg_ids & pc_ids, key=int)
    for start in range(0, len(ids), ps.MAX_IDS_PER_REQUEST):
        batch = ids[start : start + ps.MAX_IDS_PER_REQUEST]
        docs = index.documents.fetch(namespace=namespace, ids=batch, include_fields=fields).documents
        for doc_id in batch:
            doc, row = docs.get(doc_id), by_id[doc_id]
            if doc is None:
                problems.append(f"{doc_id}: listed but not fetchable")
                continue
            expected = {
                "content": row.content,
                "source_document_id": row.source_document_id,
                "chunk_index": row.chunk_index,
                "chunk_id": row.id,
                "tenant_id": str(row.tenant_id),
            }
            for key, want in expected.items():
                got = doc.get(key)
                if isinstance(want, int) and isinstance(got, float):
                    got = int(got)
                if got != want:
                    problems.append(f"{doc_id}: {key} differs ({got!r} != {want!r})")
            if check_vectors:
                vec = doc.get(ps.DENSE_FIELD)
                if vec is None:
                    problems.append(f"{doc_id}: dense vector not returned by fetch")
                else:
                    diff = max(abs(a - float(b)) for a, b in zip(vec, row.embedding))
                    if len(vec) != len(row.embedding) or diff > VECTOR_TOLERANCE or math.isnan(diff):
                        problems.append(f"{doc_id}: embedding differs (max abs diff {diff:.2e})")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tenant-id", action="append", type=UUID, help="repeatable; default: every tenant with chunks")
    parser.add_argument("--create-index", action="store_true", help="create the index if it does not exist")
    parser.add_argument("--prune", action="store_true", help="delete Pinecone records missing from Postgres")
    parser.add_argument("--verify-only", action="store_true", help="skip the upsert; only check parity")
    parser.add_argument("--skip-vector-check", action="store_true")
    parser.add_argument("--visibility-timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    try:
        model = ps.ensure_index(create=args.create_index)
    except (ps.PineconeConfigError, ps.PineconeIndexMismatchError) as error:
        print(error, file=sys.stderr)
        return 2
    hosted = ps.integrated_embedding()
    dims = ps.settings.pinecone_embed_dimension if hosted else ps.EMBEDDING_DIMENSION
    print(f"index {ps.active_index_name()} host={model.host} "
          f"embedding={ps.active_embedding_model()} ({'Pinecone-hosted' if hosted else 'local, copied from Postgres'}) "
          f"dense={dims}d/{ps.DENSE_METRIC} namespace_prefix={ps.settings.pinecone_namespace_prefix!r}")
    # Hosted embeddings are generated by Pinecone, so there is nothing in Postgres to compare them to.
    check_vectors = not args.skip_vector_check and not hosted

    failed = False
    db = SessionLocal()
    try:
        tenants = args.tenant_id or _tenants_with_chunks(db)
        for tenant_id in tenants:
            rows = _pg_chunks(db, tenant_id)
            print(f"\ntenant {tenant_id}: {len(rows)} chunks in Postgres -> namespace {ps.namespace_for(tenant_id)}")
            if not rows:
                continue
            if not args.verify_only:
                lsn = ps.upsert_chunks(tenant_id, rows)
                print(f"  upserted {len(rows)} (lsn_committed={lsn})")
                if args.prune:
                    stale = set(ps.list_record_ids(tenant_id)) - {ps.record_id(r.id) for r in rows}
                    if stale:
                        ps.delete_chunks(tenant_id, stale)
                        print(f"  pruned {len(stale)} stale records")
                receipt = ps.WriteReceipt.from_chunks(rows, lsn)
                visible = ps.wait_until_visible(tenant_id, receipt, timeout=args.visibility_timeout)
                print(f"  searchable: {visible}")
                if args.prune and stale:
                    # list() is eventually consistent too; give the deletes time to land.
                    import time

                    deadline = time.monotonic() + args.visibility_timeout
                    while stale & set(ps.list_record_ids(tenant_id)) and time.monotonic() < deadline:
                        time.sleep(1)
            problems = verify(tenant_id, rows, check_vectors=check_vectors)
            if problems:
                failed = True
                print("  PARITY FAILED:")
                for p in problems[:50]:
                    print(f"    - {p}")
            else:
                print("  parity OK (ids, content, metadata" + (", vectors" if check_vectors else "") + ")")
    finally:
        db.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
