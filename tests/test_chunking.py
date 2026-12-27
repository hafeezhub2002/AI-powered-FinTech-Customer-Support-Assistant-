"""Unit tests verifying cleaned chunks, table headers, real headings, and IDs."""

import json
import pathlib

CHUNKS_PATH = pathlib.Path("backend/data/chunks.jsonl")


def _load_chunks():
    return [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_zero_mangled_rupee_symbols_in_chunks():
    import re
    chunks = _load_chunks()
    assert len(chunks) > 0
    for ch in chunks:
        assert "\u25a0" not in ch["text"], f"Leftover ■ in {ch['chunk_id']}"
        assert not re.search(r"(?<![A-Za-z0-9])I\d", ch["text"]), f"Leftover I+digit in {ch['chunk_id']}"


def test_table_rows_repeat_column_headers():
    chunks = _load_chunks()
    fc = next(
        c for c in chunks
        if c["source"] == "sample_5.pdf"
        and c["content_type"] == "table"
        and "Foreclosure Charge (< 24 Months)" in c["text"]
    )
    assert "Standard Charge:" in fc["text"]
    assert "18% GST Extra" in fc["text"]


def test_faq_keeps_real_section_heading_and_alternate_clause_codes():
    chunks = _load_chunks()
    faq = next(
        c for c in chunks
        if c["source"] == "sample_5.pdf"
        and c["content_type"] == "faq"
        and "18 months" in c["text"]
    )
    # Answer text mistakenly cites Section 4.2, but metadata must keep real Section 23!
    assert faq["section_number"] == "23"
    assert len(faq["clause_codes"]) == 10
    assert len(faq["faq_ids"]) == 10


def test_exactly_one_canonical_standard_per_pdf():
    chunks = _load_chunks()
    by_src = {}
    for c in chunks:
        if c["content_type"] == "standard_canonical":
            by_src.setdefault(c["source"], set()).add(c["section_number"])
    assert len(by_src) == 6
    for src, secs in by_src.items():
        assert len(secs) == 1, f"{src} had multiple canonical standards: {secs}"


def test_chunk_ids_are_unique():
    chunks = _load_chunks()
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
