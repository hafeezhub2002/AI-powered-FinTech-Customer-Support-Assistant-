"""REST API routes for FinBase Customer Support Assistant."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.config import settings
from backend.app.schemas.chat_schema import ChatRequest, ChatResponse, HealthResponse

router = APIRouter(prefix="/api", tags=["chat"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Report service health, indexed chunk count, and active LLM model."""
    pipeline = request.app.state.pipeline
    count = pipeline.retriever.vector_store.count()
    return HealthResponse(status="ok", indexed_chunks=count, model=settings.llm_model)


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Answer a customer question grounded in the six FinBase PDFs."""
    pipeline = request.app.state.pipeline
    return pipeline.answer_question(
        question=payload.question,
        conversation_id=payload.conversation_id,
    )


@router.delete("/conversations/{conversation_id}")
def reset_conversation(conversation_id: str, request: Request) -> dict[str, object]:
    """Clear in-memory chat history for one conversation session."""
    pipeline = request.app.state.pipeline
    existed = pipeline.memory.reset(conversation_id)
    return {"status": "ok", "conversation_id": conversation_id, "cleared": existed}
