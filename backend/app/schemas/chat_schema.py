"""Pydantic request, response, and structured LLM output schemas."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

ChatStatus = Literal["answered", "not_offered", "not_found", "error"]
LLMStatus = Literal["answered", "not_offered", "not_found"]


class ChatRequest(BaseModel):
    question: str = Field(..., description="Customer support question")
    conversation_id: str | None = Field(
        default=None,
        description="Optional session ID for multi-turn follow-up questions",
    )


class SourceItem(BaseModel):
    document: str
    section: str
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    status: ChatStatus
    sources: list[SourceItem] = Field(default_factory=list)
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    model: str


class LLMOutput(BaseModel):
    """Structured JSON schema enforced on the Gemini response."""

    answer: str = Field(
        ...,
        description="Grounded, concise answer using ONLY the retrieved context chunks.",
    )
    status: LLMStatus = Field(
        ...,
        description=(
            "'answered' if context supports the answer, "
            "'not_offered' if context explicitly states FinBase does not offer this service, "
            "'not_found' if the information is absent from the context."
        ),
    )
    used_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Exact chunk IDs from the provided context that support the answer.",
    )
