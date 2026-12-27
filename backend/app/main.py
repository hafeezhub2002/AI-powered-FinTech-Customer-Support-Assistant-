"""FastAPI entry point serving both the /api/* endpoints and the built React UI.

Single-service design (ideal for Render free tier):
- /api/health, /api/chat, DELETE /api/conversations/{id} handle RAG requests.
- frontend/dist is served statically from the same origin, giving one public URL.
"""

from __future__ import annotations

import logging
import pathlib
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import ROOT_DIR, settings
from backend.app.routes.chat import router as chat_router
from backend.app.services.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("finbase")

FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize ChromaDB, BM25, and the RAG pipeline once at startup."""
    logger.info("Initializing FinBase RAG pipeline (model=%s)...", settings.llm_model)
    pipeline = RAGPipeline()
    app.state.pipeline = pipeline
    logger.info("Ready. Indexed chunks=%d", pipeline.retriever.vector_store.count())
    yield


app = FastAPI(
    title="FinBase RAG Customer Support Assistant",
    description="Grounded customer support API backed by six FinBase policy PDFs.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def safe_global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Never leak stack traces or API keys to callers."""
    logger.error("Unhandled server error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "answer": "An unexpected server error occurred. Please try again later.",
            "status": "error",
            "sources": [],
            "latency_ms": 0,
        },
    )


app.include_router(chat_router)

# Serve built React static files when frontend/dist exists
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST.resolve())):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    def dev_root() -> dict[str, str]:
        return {
            "message": "FinBase API is running. Build frontend/ to serve the UI here, or visit /docs."
        }
