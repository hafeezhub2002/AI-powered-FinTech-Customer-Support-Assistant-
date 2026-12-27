"""Integration tests for ChromaDB + BM25 + hybrid RRF retrieval."""

from backend.app.services.retriever import HybridRetriever


def test_hybrid_retrieves_foreclosure_policy_and_gst_table():
    r = HybridRetriever()
    hits = r.retrieve("foreclosure charge in 18 months plus GST", top_k=5, mode="hybrid")
    pairs = {(h.metadata["source"], str(h.metadata["section_number"])) for h in hits}
    assert ("sample_5.pdf", "6.2") in pairs
    assert ("sample_5.pdf", "21") in pairs


def test_hybrid_retrieves_exact_upi_error_code_u69():
    r = HybridRetriever()
    hits = r.retrieve("Why did my UPI payment fail with error code U69?", top_k=5, mode="hybrid")
    assert any("U69" in h.text for h in hits)


def test_boilerplate_excluded_by_default():
    r = HybridRetriever()
    hits = r.retrieve("Wealth Portfolio Risk Standards 12", top_k=5, mode="hybrid")
    assert all(h.metadata.get("content_type") != "boilerplate" for h in hits)


def test_exclusion_section_found_for_crypto():
    r = HybridRetriever()
    hits = r.retrieve("Does FinBase offer Bitcoin or cryptocurrency?", top_k=5, mode="hybrid")
    assert any(
        h.metadata["source"] == "sample_1.pdf" and h.metadata["content_type"] == "exclusion"
        for h in hits
    )
