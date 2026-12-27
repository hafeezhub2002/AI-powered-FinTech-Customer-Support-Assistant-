"""End-to-end FinBase RAG pipeline orchestrating retrieval, LLM, verification, and memory."""

from __future__ import annotations

import time

from backend.app.config import settings
from backend.app.schemas.chat_schema import ChatResponse
from backend.app.services.llm_service import GeminiLLMService, LLMServiceError
from backend.app.services.memory import ConversationMemory, rewrite_followup_query
from backend.app.services.retriever import HybridRetriever
from backend.app.services.verifier import (
    build_sources,
    filter_valid_chunks,
    find_ungrounded_numbers,
)

NOT_FOUND_MESSAGE = (
    "I couldn't find that information in the provided FinBase knowledge base. "
    "Please contact FinBase customer support for clarification."
)


class RAGPipeline:
    """Plain Python RAG orchestrator: easy to read, test, and explain."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        llm: GeminiLLMService | None = None,
        memory: ConversationMemory | None = None,
        top_k: int | None = None,
        relevance_threshold: float | None = None,
        mode: str = "hybrid",
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.llm = llm or GeminiLLMService()
        self.memory = memory or ConversationMemory()
        self.top_k = top_k if top_k is not None else settings.top_k
        self.relevance_threshold = (
            relevance_threshold if relevance_threshold is not None else settings.relevance_threshold
        )
        self.mode = mode

    def answer_question(
        self,
        question: str,
        conversation_id: str | None = None,
    ) -> ChatResponse:
        t0 = time.perf_counter()

        def _ms() -> int:
            return int((time.perf_counter() - t0) * 1000)

        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return ChatResponse(
                answer="Please enter a question about FinBase products or policies.",
                status="error",
                sources=[],
                latency_ms=_ms(),
            )
        if len(cleaned_q) > settings.max_question_chars:
            return ChatResponse(
                answer=f"Please keep your question under {settings.max_question_chars} characters.",
                status="error",
                sources=[],
                latency_ms=_ms(),
            )

        # Step 1: If history exists, rewrite follow-up into a standalone query for retrieval
        history = self.memory.get_history(conversation_id)
        search_query = rewrite_followup_query(
            cleaned_q,
            history,
            self.llm.rewrite_query if history else None,
        )

        # Step 2: Retrieve across ALL 6 PDFs (no forced category filter)
        try:
            max_sim = self.retriever.max_vector_similarity(search_query)
            if max_sim < self.relevance_threshold:
                self.memory.add_turn(conversation_id, cleaned_q, NOT_FOUND_MESSAGE)
                return ChatResponse(
                    answer=NOT_FOUND_MESSAGE,
                    status="not_found",
                    sources=[],
                    latency_ms=_ms(),
                )
            chunks = self.retriever.retrieve(
                search_query,
                top_k=self.top_k,
                mode=self.mode,
                include_boilerplate=False,
            )
        except Exception:
            return ChatResponse(
                answer="Sorry, I couldn't search the knowledge base right now. Please try again shortly.",
                status="error",
                sources=[],
                latency_ms=_ms(),
            )

        if not chunks:
            return ChatResponse(
                answer=NOT_FOUND_MESSAGE,
                status="not_found",
                sources=[],
                latency_ms=_ms(),
            )

        # Step 3: Call Gemini with structured JSON output
        try:
            llm_out = self.llm.generate_answer(cleaned_q, chunks)
        except LLMServiceError as exc:
            return ChatResponse(
                answer=str(exc),
                status="error",
                sources=[],
                latency_ms=_ms(),
            )

        # Step 4: Validate cited chunk IDs (reject any hallucinated/unknown IDs)
        valid_chunks, _rejected = filter_valid_chunks(llm_out.used_chunk_ids, chunks)

        # If model refused as not_found, return cleanly with no citations
        if llm_out.status == "not_found":
            self.memory.add_turn(conversation_id, cleaned_q, llm_out.answer)
            return ChatResponse(
                answer=llm_out.answer,
                status="not_found",
                sources=[],
                latency_ms=_ms(),
            )

        # If model answered / not_offered without any valid chunk IDs, fail safe
        if not valid_chunks:
            return ChatResponse(
                answer=NOT_FOUND_MESSAGE,
                status="not_found",
                sources=[],
                latency_ms=_ms(),
            )

        # Step 5: Numeric grounding check — retry ONCE if any number/percentage isn't in cited chunks
        ungrounded = find_ungrounded_numbers(llm_out.answer, valid_chunks)
        if ungrounded:
            retry_note = (
                f"Your previous draft included numbers not found in the cited chunks: {ungrounded}. "
                "Rewrite using ONLY numbers and percentages that literally appear in the cited chunks, "
                "or return status='not_found' if the exact answer cannot be stated without inventing numbers."
            )
            try:
                retry_out = self.llm.generate_answer(cleaned_q, chunks, extra_instruction=retry_note)
                retry_valid, _ = filter_valid_chunks(retry_out.used_chunk_ids, chunks)
                if retry_out.status == "not_found":
                    self.memory.add_turn(conversation_id, cleaned_q, retry_out.answer)
                    return ChatResponse(
                        answer=retry_out.answer,
                        status="not_found",
                        sources=[],
                        latency_ms=_ms(),
                    )
                if retry_valid and not find_ungrounded_numbers(retry_out.answer, retry_valid):
                    llm_out = retry_out
                    valid_chunks = retry_valid
                else:
                    # Still ungrounded after retry -> refuse safely instead of risking a hallucinated number
                    safe_msg = (
                        "I found related policy sections, but I could not verify every figure directly "
                        "against the cited text. Please check the FinBase policy document or contact support."
                    )
                    return ChatResponse(
                        answer=safe_msg,
                        status="not_found",
                        sources=build_sources(retry_valid or valid_chunks),
                        latency_ms=_ms(),
                    )
            except LLMServiceError as exc:
                return ChatResponse(
                    answer=str(exc),
                    status="error",
                    sources=[],
                    latency_ms=_ms(),
                )

        sources = build_sources(valid_chunks)
        self.memory.add_turn(conversation_id, cleaned_q, llm_out.answer)
        return ChatResponse(
            answer=llm_out.answer,
            status=llm_out.status,
            sources=sources,
            latency_ms=_ms(),
        )
