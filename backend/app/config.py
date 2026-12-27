"""Central configuration loaded from environment variables (.env).

All knobs (model name, paths, top-k, relevance threshold, limits) live here so
nothing important is hardcoded across modules.
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass
from dotenv import load_dotenv

# Project root: .../finbase-customer-support-assistant
ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
# override=True ensures local .env wins over stale OS env vars; in Docker/Render there is no .env file.
load_dotenv(ROOT_DIR / ".env", override=True)


def _path(env_name: str, default_rel: str) -> pathlib.Path:
    raw = os.getenv(env_name, default_rel)
    p = pathlib.Path(raw)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.8-flash")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    data_dir: pathlib.Path = _path("DATA_DIR", "backend/data")
    vector_db_path: pathlib.Path = _path("VECTOR_DB_PATH", "backend/vector_store")
    chunks_path: pathlib.Path = _path("CHUNKS_PATH", "backend/data/chunks.jsonl")
    chunks_raw_path: pathlib.Path = _path("CHUNKS_RAW_PATH", "backend/data/chunks_raw.jsonl")
    bm25_path: pathlib.Path = _path("BM25_PATH", "backend/vector_store/bm25.pkl")

    collection_name: str = os.getenv("CHROMA_COLLECTION", "finbase_chunks")
    raw_collection_name: str = os.getenv("CHROMA_RAW_COLLECTION", "finbase_chunks_raw")

    top_k: int = int(os.getenv("TOP_K", "5"))
    # Safety-net cosine threshold for totally off-topic queries (Phase 4 measured answered min=0.7353,
    # while domain-adjacent not_found like 'home loan' scored 0.768-0.784, handled by LLM prompt rule)
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.65"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))

    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))
    max_question_chars: int = int(os.getenv("MAX_QUESTION_CHARS", "1000"))

    allowed_origins: tuple[str, ...] = tuple(
        o.strip()
        for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if o.strip()
    )


settings = Settings()
