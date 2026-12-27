"""Phase 2 runner: Extract, clean, and chunk all 6 PDFs, save JSONL, and print samples.

Run from the project root:
    python backend/scripts/run_phase2.py
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.services.chunking import chunk_document
from backend.app.services.document_loader import load_all_pdfs
from backend.app.services.preprocessing import clean_document

DATA_DIR = ROOT / "backend" / "data"
CLEAN_OUT = DATA_DIR / "chunks.jsonl"
RAW_OUT = DATA_DIR / "chunks_raw.jsonl"


def main() -> None:
    docs = load_all_pdfs(DATA_DIR)
    all_clean_chunks = []
    all_raw_chunks = []
    total_zapf = 0

    print("=== PHASE 2 EXTRACTION, CLEANING & CHUNKING REPORT ===\n")
    for raw_doc in docs:
        total_zapf += raw_doc.zapf_replacements
        cleaned = clean_document(raw_doc)
        clean_chunks = chunk_document(cleaned, chunk_size=700, overlap=100, dedup_faqs=True)
        raw_chunks = chunk_document(cleaned, chunk_size=700, overlap=100, dedup_faqs=False)

        all_clean_chunks.extend(clean_chunks)
        all_raw_chunks.extend(raw_chunks)

        counts = collections.Counter(c.content_type for c in clean_chunks)
        active = sum(v for k, v in counts.items() if k != "boilerplate")
        unclear_chunks = [c for c in clean_chunks if c.has_unclear_value]

        print(f"--- {raw_doc.source} ({raw_doc.document_code}) ---")
        print(f"  ZapfDingbats 'I' -> '₹' fixes: {raw_doc.zapf_replacements} | Other Zapf chars: {raw_doc.other_zapf_chars}")
        print(f"  Tables extracted: {len(raw_doc.tables)} | FAQ conflicts: {cleaned.faq_conflicts}")
        print(f"  Raw chunks (no FAQ dedup): {len(raw_chunks)} | Deduped chunks: {len(clean_chunks)} ({active} active + {counts['boilerplate']} boilerplate)")
        print(f"  By content_type: {dict(counts)}")
        if unclear_chunks:
            print(f"  Unclear currency flags: {[(c.chunk_id, c.section_number, c.unclear_values, c.content_type) for c in unclear_chunks[:3]]}")
        print()

    CLEAN_OUT.write_text(
        "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in all_clean_chunks),
        encoding="utf-8",
    )
    RAW_OUT.write_text(
        "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in all_raw_chunks),
        encoding="utf-8",
    )

    total_by_type = collections.Counter(c.content_type for c in all_clean_chunks)
    active_total = sum(v for k, v in total_by_type.items() if k != "boilerplate")
    print(f"TOTAL ZapfDingbats 'I' -> '₹' fixes across all PDFs: {total_zapf}")
    print(f"TOTAL raw chunks (no FAQ dedup): {len(all_raw_chunks)}")
    print(f"TOTAL clean chunks: {len(all_clean_chunks)} ({active_total} active + {total_by_type['boilerplate']} boilerplate)")
    print(f"Saved: {CLEAN_OUT.relative_to(ROOT)} and {RAW_OUT.relative_to(ROOT)}\n")

    # Show 1 sample of each key content_type
    samples = {
        "policy": next(c for c in all_clean_chunks if c.source == "sample_5.pdf" and c.section_number == "6.2"),
        "table_foreclosure": next(c for c in all_clean_chunks if c.source == "sample_5.pdf" and c.content_type == "table" and "Foreclosure" in c.text),
        "table_upi_matrix": next(c for c in all_clean_chunks if c.source == "sample_2.pdf" and c.content_type == "table" and "P2P UPI" in c.text),
        "faq_deduped": next(c for c in all_clean_chunks if c.source == "sample_5.pdf" and c.content_type == "faq" and "18 months" in c.text),
        "exclusion": next(c for c in all_clean_chunks if c.content_type == "exclusion"),
        "standard_canonical": next(c for c in all_clean_chunks if c.source == "sample_6.pdf" and c.content_type == "standard_canonical"),
        "unclear_loan_cancel": next(c for c in all_clean_chunks if c.source == "sample_5.pdf" and c.has_unclear_value),
        "unclear_tap_limit": next(c for c in all_clean_chunks if c.source == "sample_4.pdf" and c.content_type == "table" and c.has_unclear_value),
    }
    print("=== SAMPLE CHUNKS ===")
    for label, ch in samples.items():
        print(f"\n[{label}] id={ch.chunk_id} | page={ch.page_start}-{ch.page_end} | type={ch.content_type} | clauses={len(ch.clause_codes)} | unclear={ch.unclear_values}")
        print(ch.text)


if __name__ == "__main__":
    main()
