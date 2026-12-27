# Stage 1: Build the React + Vite frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python 3.11 backend serving both /api/* and frontend/dist
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache \
    DATA_DIR=/app/backend/data \
    VECTOR_DB_PATH=/app/backend/vector_store \
    CHUNKS_PATH=/app/backend/data/chunks.jsonl \
    BM25_PATH=/app/backend/vector_store/bm25.pkl \
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
    LLM_MODEL=gemini-3.8-flash \
    TOP_K=5 \
    RELEVANCE_THRESHOLD=0.65

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ ./backend/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Pre-download the ONNX embedding model and build ChromaDB + BM25 at BUILD time
# so both survive Render free-tier restarts with zero persistent disk.
RUN mkdir -p /opt/fastembed_cache /app/backend/vector_store && \
    python backend/scripts/ingest.py --force

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
