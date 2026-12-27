"""Hybrid retrieval combining ChromaDB vector search + BM25 via Reciprocal Rank Fusion.

Why hybrid search?
- Vector search catches paraphrases ("closing my loan early" -> "foreclosure").
- BM25 catches exact financial tokens ("U69", "T+2", "Form 15H", "18% GST", "24 months").
- Reciprocal Rank Fusion (RRF) merges the two ranked lists using only ranks:
      RRF(d) = 1 / (k + rank_vector) + 1 / (k + rank_bm25)
  so we never have to guess how to scale cosine similarity against raw BM25 scores.

Note: We also preserve the raw cosine `vector_score` on every hit so downstream refusal
logic can check true semantic relevance against a tuned threshold.
"""

from __future__ import annotations

import pathlib
import pickle
import re
from dataclasses import dataclass
from typing import Any
from rank_bm25 import BM25Okapi

from backend.app.config import settings
from backend.app.services.embeddings import embed_query
from backend.app.services.vector_store import VectorStore

# Keep alphanumeric words, percentages, rupee numbers, and tokens like 'T+2' / 'U69'
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+./-][a-z0-9]+)*%?")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that preserves financial codes like U69, T+2, 18%, 6.2."""
    return _TOKEN_RE.findall(text.lower().replace(",", ""))


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    score: float = 0.0  # score used for ordering (mode-dependent)


def build_bm25_index(chunks: list[dict[str, Any]], out_path: pathlib.Path) -> None:
    """Build and save a BM25Okapi index mirroring the chunks in ChromaDB."""
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenized = [tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    payload = {"bm25": bm25, "chunks": chunks}
    with out_path.open("wb") as f:
        pickle.dump(payload, f)


class HybridRetriever:
    """Search across ALL documents using vector, BM25, or hybrid (RRF) ranking."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        bm25_path: pathlib.Path | None = None,
        rrf_k: int | None = None,
    ) -> None:
        self.vector_store = vector_store or VectorStore()
        self.bm25_path = pathlib.Path(bm25_path or settings.bm25_path)
        self.rrf_k = rrf_k if rrf_k is not None else settings.rrf_k
        self._bm25: BM25Okapi | None = None
        self._chunks: list[dict[str, Any]] = []
        self._load_bm25()

    def _load_bm25(self) -> None:
        if self.bm25_path.exists():
            with self.bm25_path.open("rb") as f:
                payload = pickle.load(f)
            self._bm25 = payload["bm25"]
            self._chunks = payload["chunks"]

    def _is_allowed(self, meta: dict[str, Any], include_boilerplate: bool) -> bool:
        if include_boilerplate:
            return True
        return meta.get("content_type") != "boilerplate"

    def _bm25_search(
        self,
        query: str,
        pool_size: int,
        include_boilerplate: bool,
    ) -> list[dict[str, Any]]:
        if self._bm25 is None or not self._chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[dict[str, Any]] = []
        for idx in ranked_indices:
            sc = float(scores[idx])
            if sc <= 0:
                break
            ch = self._chunks[idx]
            if not self._is_allowed(ch["metadata"], include_boilerplate):
                continue
            hits.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "text": ch["text"],
                    "metadata": ch["metadata"],
                    "bm25_score": round(sc, 4),
                }
            )
            if len(hits) >= pool_size:
                break
        return hits

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: str = "hybrid",
        include_boilerplate: bool = False,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks across all 6 PDFs by default."""
        k = top_k if top_k is not None else settings.top_k
        pool = max(k * 4, 20)

        # Optional metadata filter (NOT forced by default!)
        where: dict[str, Any] | None = None
        if not include_boilerplate and category:
            where = {"$and": [{"content_type": {"$ne": "boilerplate"}}, {"category": category}]}
        elif not include_boilerplate:
            where = {"content_type": {"$ne": "boilerplate"}}
        elif category:
            where = {"category": category}

        vec_hits: list[dict[str, Any]] = []
        bm25_hits: list[dict[str, Any]] = []

        if mode in ("vector", "hybrid"):
            q_vec = embed_query(query)
            vec_hits = self.vector_store.query(q_vec, n_results=pool, where=where)

        if mode in ("bm25", "hybrid"):
            bm25_hits = self._bm25_search(query, pool_size=pool, include_boilerplate=include_boilerplate)
            if category:
                bm25_hits = [h for h in bm25_hits if h["metadata"].get("category") == category]

        if mode == "vector":
            return [
                RetrievedChunk(
                    chunk_id=h["chunk_id"],
                    text=h["text"],
                    metadata=h["metadata"],
                    vector_score=h["vector_score"],
                    score=h["vector_score"],
                )
                for h in vec_hits[:k]
            ]

        if mode == "bm25":
            return [
                RetrievedChunk(
                    chunk_id=h["chunk_id"],
                    text=h["text"],
                    metadata=h["metadata"],
                    bm25_score=h["bm25_score"],
                    score=h["bm25_score"],
                )
                for h in bm25_hits[:k]
            ]

        # Hybrid: merge using Reciprocal Rank Fusion (RRF)
        merged: dict[str, RetrievedChunk] = {}
        for rank, h in enumerate(vec_hits, start=1):
            cid = h["chunk_id"]
            item = merged.setdefault(
                cid,
                RetrievedChunk(chunk_id=cid, text=h["text"], metadata=h["metadata"]),
            )
            item.vector_score = h["vector_score"]
            item.rrf_score += 1.0 / (self.rrf_k + rank)

        for rank, h in enumerate(bm25_hits, start=1):
            cid = h["chunk_id"]
            item = merged.setdefault(
                cid,
                RetrievedChunk(chunk_id=cid, text=h["text"], metadata=h["metadata"]),
            )
            item.bm25_score = h["bm25_score"]
            item.rrf_score += 1.0 / (self.rrf_k + rank)

        # Backfill vector_score for BM25-only hits so callers always have honest cosine context
        ranked = sorted(merged.values(), key=lambda x: x.rrf_score, reverse=True)
        for item in ranked:
            item.rrf_score = round(item.rrf_score, 6)
            item.score = item.rrf_score
        return ranked[:k]

    def max_vector_similarity(self, query: str, include_boilerplate: bool = False) -> float:
        """Return the highest cosine similarity across all allowed chunks (for refusal check)."""
        where = None if include_boilerplate else {"content_type": {"$ne": "boilerplate"}}
        q_vec = embed_query(query)
        hits = self.vector_store.query(q_vec, n_results=1, where=where)
        return hits[0]["vector_score"] if hits else 0.0
