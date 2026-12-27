"""Quick Phase 3 smoke test comparing hybrid vs vector-only retrieval."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.services.retriever import HybridRetriever

r = HybridRetriever()
queries = [
    "What is the foreclosure charge if I close my personal loan in 18 months? Is GST extra?",
    "My UPI payment failed and money was deducted. When will I get my refund?",
    "Why did my UPI payment fail with error code U69?",
    "Does FinBase offer Bitcoin or cryptocurrency trading?",
    "What is the loan cancellation fee during the cooling period?",
    "Does FinBase provide a 30-year home loan?",
]

for q in queries:
    print(f"\nQ: {q}")
    print(f"  max_cosine_sim = {r.max_vector_similarity(q):.4f}")
    print("  [HYBRID top-3]:")
    for h in r.retrieve(q, top_k=3, mode="hybrid"):
        m = h.metadata
        print(
            f"    {m['source']} S{m['section_number']} (p{m['page_start']}, {m['content_type']}) "
            f"| rrf={h.rrf_score:.4f} vec={h.vector_score:.3f} bm25={h.bm25_score:.2f}"
        )
    print("  [VECTOR top-3]:")
    for h in r.retrieve(q, top_k=3, mode="vector"):
        m = h.metadata
        print(
            f"    {m['source']} S{m['section_number']} (p{m['page_start']}, {m['content_type']}) "
            f"| vec={h.vector_score:.3f}"
        )
