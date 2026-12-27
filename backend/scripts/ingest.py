"""Idempotent ingestion CLI: PDFs -> clean chunks -> ChromaDB + BM25 index.

Safe to run repeatedly: unchanged PDFs (same SHA-256 hash) are skipped so data is
never duplicated. Pass --force to rebuild everything from scratch, and --include-raw
to also build the un-deduplicated baseline index used in Phase 4 ablations.

Usage (from project root):
    python backend/scripts/ingest.py
    python backend/scripts/ingest.py --force --include-raw
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.config import settings
from backend.app.services.chunking import chunk_document
from backend.app.services.document_loader import load_all_pdfs
from backend.app.services.preprocessing import clean_document
from backend.app.services.retriever import build_bm25_index
from backend.app.services.vector_store import VectorStore


def _ingest_collection(
    cleaned_docs: list,
    collection_name: str,
    bm25_path: pathlib.Path,
    chunks_jsonl: pathlib.Path,
    dedup_faqs: bool,
    force: bool,
) -> None:
    store = VectorStore(persist_dir=settings.vector_db_path, collection_name=collection_name)
    all_chunks = []
    any_indexed = False

    for cdoc in cleaned_docs:
        chunks = chunk_document(cdoc, chunk_size=700, overlap=100, dedup_faqs=dedup_faqs)
        all_chunks.extend(chunks)
        status, count = store.upsert_document_chunks(
            source=cdoc.source,
            file_hash=cdoc.file_hash,
            chunks=chunks,
            force=force,
        )
        print(f"  [{collection_name}] {cdoc.source}: {status} ({count} chunks written)")
        if status == "indexed":
            any_indexed = True

    chunks_jsonl.parent.mkdir(parents=True, exist_ok=True)
    chunks_jsonl.write_text(
        "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in all_chunks),
        encoding="utf-8",
    )

    # Always ensure BM25 stays in sync with ChromaDB
    if any_indexed or not bm25_path.exists():
        stored = store.get_all_chunks()
        build_bm25_index(stored, bm25_path)
        print(f"  [{collection_name}] BM25 index rebuilt: {len(stored)} chunks -> {bm25_path.name}")
    else:
        print(f"  [{collection_name}] BM25 index already up to date -> {bm25_path.name}")

    print(f"  [{collection_name}] Total chunks in ChromaDB: {store.count()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FinBase ChromaDB + BM25 index.")
    parser.add_argument("--force", action="store_true", help="Re-index even if PDF hashes match.")
    parser.add_argument(
        "--include-raw",
        action="store_true",
        help="Also build the raw (no FAQ dedup) index for Phase 4 comparison.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading PDFs from: {settings.data_dir}")
    print(f"Embedding model:   {settings.embedding_model}")
    print(f"Vector store path: {settings.vector_db_path}\n")

    raw_docs = load_all_pdfs(settings.data_dir)
    cleaned_docs = [clean_document(d) for d in raw_docs]

    _ingest_collection(
        cleaned_docs=cleaned_docs,
        collection_name=settings.collection_name,
        bm25_path=settings.bm25_path,
        chunks_jsonl=settings.chunks_path,
        dedup_faqs=True,
        force=args.force,
    )

    if args.include_raw:
        raw_bm25 = settings.vector_db_path / "bm25_raw.pkl"
        _ingest_collection(
            cleaned_docs=cleaned_docs,
            collection_name=settings.raw_collection_name,
            bm25_path=raw_bm25,
            chunks_jsonl=settings.chunks_raw_path,
            dedup_faqs=False,
            force=args.force,
        )

    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
