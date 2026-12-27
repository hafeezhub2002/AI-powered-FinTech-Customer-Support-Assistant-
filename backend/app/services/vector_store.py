"""Persistent ChromaDB vector store with idempotent hash-based upserts.

Using cosine distance ('hnsw:space': 'cosine') means:
    similarity = 1.0 - distance
so higher similarity (closer to 1.0) always means a better match.
"""

from __future__ import annotations

import pathlib
from typing import Any
import chromadb

from backend.app.config import settings
from backend.app.services.chunking import Chunk
from backend.app.services.embeddings import embed_documents


class VectorStore:
    """Small wrapper around a persistent ChromaDB collection."""

    def __init__(
        self,
        persist_dir: pathlib.Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.persist_dir = pathlib.Path(persist_dir or settings.vector_db_path)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def get_indexed_file_hashes(self) -> dict[str, str]:
        """Return {source_filename: sha256_hash} for documents already in the collection."""
        if self.collection.count() == 0:
            return {}
        data = self.collection.get(include=["metadatas"])
        hashes: dict[str, str] = {}
        for meta in data.get("metadatas") or []:
            if meta and meta.get("source") and meta.get("file_hash"):
                hashes[str(meta["source"])] = str(meta["file_hash"])
        return hashes

    def upsert_document_chunks(
        self,
        source: str,
        file_hash: str,
        chunks: list[Chunk],
        force: bool = False,
        batch_size: int = 64,
    ) -> tuple[str, int]:
        """Idempotently index one PDF's chunks.

        Returns (status, chunk_count), where status is 'skipped' or 'indexed'.
        """
        existing_hashes = self.get_indexed_file_hashes()
        if not force and existing_hashes.get(source) == file_hash:
            return "skipped", 0

        # Remove stale chunks for this source file before inserting the new version
        if source in existing_hashes:
            self.collection.delete(where={"source": source})

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            ids = [c.chunk_id for c in batch]
            metas = [c.to_chroma_metadata() for c in batch]
            vectors = embed_documents(texts)
            self.collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metas,
                embeddings=vectors,
            )

        return "indexed", len(chunks)

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run cosine similarity search and return normalized hit dicts."""
        total = self.collection.count()
        if total == 0:
            return []
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        res = self.collection.query(**kwargs)

        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        hits: list[dict[str, Any]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            hits.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "metadata": meta,
                    "vector_score": round(float(1.0 - dist), 4),
                }
            )
        return hits

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Fetch all stored chunks (used to build the matching BM25 index)."""
        if self.collection.count() == 0:
            return []
        data = self.collection.get(include=["documents", "metadatas"])
        return [
            {"chunk_id": cid, "text": doc, "metadata": meta}
            for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]
