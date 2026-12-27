"""Unit tests for citation validation and Indian-number grounding checks."""

from backend.app.services.retriever import RetrievedChunk
from backend.app.services.verifier import (
    build_sources,
    extract_numbers,
    filter_valid_chunks,
    find_ungrounded_numbers,
    normalize_number,
)


def _chunk(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        text=text,
        metadata={
            "source": "sample_5.pdf",
            "section_number": "6.2",
            "section_title": "Foreclosure Charges & Rules",
            "page_start": 3,
        },
    )


def test_indian_comma_and_decimal_normalization():
    assert normalize_number("₹1,00,000") == "100000"
    assert normalize_number("₹50,00,000") == "5000000"
    assert normalize_number("3.0%") == "3%"
    assert "100000" in extract_numbers("Limit is ₹1,00,000 per day.")


def test_numeric_grounding_accepts_equivalent_formats():
    c = _chunk("c1", "Foreclosure charge is 3% prior to 24 months plus 18% GST.")
    assert find_ungrounded_numbers("The fee is 3.0% before 24 months + 18% GST.", [c]) == []


def test_numeric_grounding_flags_invented_numbers():
    c = _chunk("c1", "Foreclosure charge is 3% prior to 24 months.")
    assert "9.99%" in find_ungrounded_numbers("The fee is 9.99% plus 28% GST.", [c])
    assert "28%" in find_ungrounded_numbers("The fee is 9.99% plus 28% GST.", [c])


def test_unknown_chunk_ids_rejected():
    c1 = _chunk("real_1", "Text")
    valid, rejected = filter_valid_chunks(["fake_999", "real_1", "real_1"], [c1])
    assert [v.chunk_id for v in valid] == ["real_1"]
    assert rejected == ["fake_999"]


def test_build_sources_uses_real_backend_metadata():
    c1 = _chunk("real_1", "Document: Personal Loans\nSection 6.2: Foreclosure\n3% before 24 months.")
    srcs = build_sources([c1])
    assert len(srcs) == 1
    assert srcs[0].document == "sample_5.pdf"
    assert srcs[0].section == "Section 6.2: Foreclosure Charges & Rules"
    assert srcs[0].page == 3
    assert "3% before 24 months." in srcs[0].snippet
