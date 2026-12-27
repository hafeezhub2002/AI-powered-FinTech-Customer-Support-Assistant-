"""Phase 5 verification script: tests every guardrail in RAGPipeline.

Runs completely offline using a FakeLLM stub (no API key needed) and REAL
ChromaDB + BM25 retrieval across all 6 PDFs.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.schemas.chat_schema import LLMOutput
from backend.app.services.llm_service import LLMServiceError
from backend.app.services.pipeline import RAGPipeline
from backend.app.services.retriever import HybridRetriever
from backend.app.services.verifier import find_ungrounded_numbers, filter_valid_chunks


class FakeLLM:
    def __init__(self) -> None:
        self.calls = []

    def rewrite_query(self, history_text: str, question: str) -> str:
        self.calls.append(("rewrite", question))
        if "senior" in question.lower():
            return "What is the Fixed Deposit interest rate for senior citizens on a 1-year FD?"
        return question

    def generate_answer(self, question: str, chunks, extra_instruction: str = "") -> LLMOutput:
        self.calls.append(("generate", question, bool(extra_instruction)))
        q = question.lower()
        if "rate limit" in q:
            raise LLMServiceError("The AI service is temporarily rate-limited (429). Please wait a moment and try again.")
        if "bitcoin" in q or "crypto" in q:
            exc_chunk = next(c for c in chunks if c.metadata["content_type"] == "exclusion")
            return LLMOutput(
                answer="FinBase does not offer cryptocurrency trading or Bitcoin/Ethereum wallets.",
                status="not_offered",
                used_chunk_ids=[exc_chunk.chunk_id],
            )
        if "home loan" in q:
            return LLMOutput(
                answer="I couldn't find information about 30-year home loans in the FinBase knowledge base.",
                status="not_found",
                used_chunk_ids=[],
            )
        if "fake_id" in q:
            return LLMOutput(
                answer="Minimum FD deposit is ₹1,000.",
                status="answered",
                used_chunk_ids=["NON_EXISTENT_ID_999", chunks[0].chunk_id],
            )
        if "hallucinate" in q:
            if not extra_instruction:
                return LLMOutput(
                    answer="The foreclosure charge is 9.99% plus 28% GST.",
                    status="answered",
                    used_chunk_ids=[chunks[0].chunk_id],
                )
            return LLMOutput(
                answer="The foreclosure charge is 3% of the outstanding principal plus 18% GST.",
                status="answered",
                used_chunk_ids=[chunks[0].chunk_id],
            )
        if "cancellation" in q:
            tbl = next(c for c in chunks if c.metadata.get("has_unclear_value"))
            return LLMOutput(
                answer="The source table shows ₹1,00,0 + accrued interest + 18% GST Extra, but ₹1,00,0 appears unclear/truncated. Please confirm with FinBase support.",
                status="answered",
                used_chunk_ids=[tbl.chunk_id],
            )
        if "senior" in q:
            return LLMOutput(
                answer="Senior citizens aged 60 and above earn 8.00% p.a. on a 1 to 2-year Fixed Deposit.",
                status="answered",
                used_chunk_ids=[chunks[0].chunk_id],
            )
        return LLMOutput(
            answer="The minimum Fixed Deposit amount is ₹1,000.",
            status="answered",
            used_chunk_ids=[chunks[0].chunk_id],
        )


def main() -> None:
    retr = HybridRetriever()
    llm = FakeLLM()
    pipe = RAGPipeline(retriever=retr, llm=llm)

    cases = [
        ("empty_input", "", "s1"),
        ("answered_fd", "What is the minimum FD deposit?", "s1"),
        ("follow_up_rewrite", "What about senior citizens?", "s1"),
        ("unknown_id_rejected", "What is the minimum FD deposit? fake_id", "s2"),
        ("numeric_retry_fixed", "hallucinate foreclosure fee in 18 months", "s3"),
        ("broken_value_safe", "What is the loan cancellation fee during the cooling period?", "s4"),
        ("not_offered_crypto", "Can I trade Bitcoin or cryptocurrency on FinBase?", "s5"),
        ("not_found_domain", "Does FinBase offer a 30-year home loan?", "s6"),
        ("off_topic_threshold", "What is the recipe for chocolate chip cookies and weather in Paris?", "s7"),
        ("rate_limit_429", "Trigger rate limit", "s8"),
    ]

    print("=== PHASE 5 PIPELINE & GUARDRAIL VERIFICATION ===\n")
    for name, q, cid in cases:
        res = pipe.answer_question(q, conversation_id=cid)
        srcs = [(s.document, s.section.split(":")[0], f"p{s.page}") for s in res.sources]
        print(f"[{name:<22}] status={res.status:<11} | latency={res.latency_ms:>4}ms | sources={srcs}")
        print(f"   answer: {res.answer}")

    # Direct unit checks on numeric normalizer (Indian commas + trailing .0)
    print("\n=== DIRECT VERIFIER CHECKS ===")
    hits = retr.retrieve("foreclosure charge in 18 months GST", top_k=3)
    print("  '3.0%' vs '3%' ungrounded:", find_ungrounded_numbers("Charge is 3.0% plus 18% GST.", hits))
    print("  '9.99%' ungrounded:", find_ungrounded_numbers("Charge is 9.99% plus 28% GST.", hits))
    valid, rejected = filter_valid_chunks(["BOGUS_ID", hits[0].chunk_id], hits)
    print("  unknown ID rejected:", rejected, "| kept:", [v.chunk_id for v in valid])
    print("\n  LLM calls made:", llm.calls)


if __name__ == "__main__":
    main()
