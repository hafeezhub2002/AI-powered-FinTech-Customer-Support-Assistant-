"""Lightweight ONNX embedding wrapper using fastembed (BAAI/bge-small-en-v1.5).

Why fastembed instead of sentence-transformers?
- Runs on ONNX Runtime instead of PyTorch, using far less RAM and disk.
- Fits comfortably inside Render's 512 MB free-tier container.
- BAAI/bge-small-en-v1.5 produces 384-dimensional vectors with strong retrieval quality.
"""

from __future__ import annotations

from functools import lru_cache
from fastembed import TextEmbedding

from backend.app.config import settings


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str | None = None) -> TextEmbedding:
    """Load the ONNX embedding model once and reuse it across all requests."""
    name = model_name or settings.embedding_model
    return TextEmbedding(model_name=name)


def embed_documents(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    """Embed document chunks into normalized float vectors."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    return [vec.tolist() for vec in model.embed(texts)]


def embed_query(query: str, model_name: str | None = None) -> list[float]:
    """Embed a single user question with the same model used for indexing."""
    model = get_embedding_model(model_name)
    # fastembed's query_embed applies the recommended BGE query instruction if supported
    if hasattr(model, "query_embed"):
        return next(iter(model.query_embed([query]))).tolist()
    return next(iter(model.embed([query]))).tolist()
