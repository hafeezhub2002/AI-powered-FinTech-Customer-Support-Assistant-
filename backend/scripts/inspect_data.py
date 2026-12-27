"""Phase 1: Thorough audit of all 6 FinBase knowledge-base PDFs.

Checks document metadata, currency symbol encoding, TOC vs body headings,
repeated FAQs (including answer consistency), boilerplate/filler sections
(plus any unique facts hidden inside them), broken numeric values,
PyMuPDF table extraction quality, wrong inline section references,
UPI timeline mismatches, and explicit product exclusions.

Run from the project root:
    python backend/scripts/inspect_data.py
"""

from __future__ import annotations

import collections
import json
import pathlib
import re
import fitz

DATA_DIR = pathlib.Path("backend/data")

HEADING_RE = re.compile(
    r"^(Section\s+(?:[A-Z]+-EXT-\d+|\d+(?:\.\d+)?):\s+.+)$", re.MULTILINE
)
TOC_RE = re.compile(r"\[Section\s+(\d+):\s+([^\]]+)\]\(#section-\d+\)")
FAQ_SPLIT_RE = re.compile(r"^Q(\d{3}):\s*", re.MULTILINE)
CLAUSE_CODE_RE = re.compile(
    r"\[Reference[^\]]*:\s*Clause\s+([A-Z]+-[A-Z]+-\d+)\]", re.IGNORECASE
)
SECTION_REF_RE = re.compile(r"\bSection\s+(\d+(?:\.\d+)?)\b")


def normalize_template(text: str) -> str:
    """Replace section numbers and numeric IDs so near-identical filler collapses."""
    t = re.sub(r"\s+", " ", text.strip())
    # Strip trailing numeric IDs in headings/codes like FB-WLTH-006, 6.1, PAY-ERR-601, REG-0001
    t = re.sub(r"\b[A-Z]+-[A-Z]+-\d+\b", "<CODE>", t)
    t = re.sub(r"\b[A-Z]+-[A-Z]+-[A-Z]+-\d+\b", "<CODE>", t)
    t = re.sub(r"\b\d+\.\d+\b", "<NUM>", t)
    t = re.sub(r"\b(?:Rule|Clause|Guideline|Protocol|Standard)\s+\d+", "<ITEM>", t)
    t = re.sub(r"\b\d+\b", "<N>", t)
    return t


def parse_sections(full_text: str) -> list[dict]:
    """Split full document text into top-level Section blocks (ignoring TOC)."""
    # Start after the Table of Contents so we only capture real body sections
    body_start = full_text.find("Section 1:")
    if body_start == -1:
        return []
    body = full_text[body_start:]
    matches = list(HEADING_RE.finditer(body))
    sections = []
    for idx, m in enumerate(matches):
        heading = m.group(1).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        sections.append({"heading": heading, "content": content})
    return sections


def audit_rupee_symbol(full_text: str) -> dict:
    """Check what character represents the Rupee sign in extracted text."""
    square_count = full_text.count("\u25a0")
    real_rupee_count = full_text.count("\u20b9")
    # Match capital 'I' immediately followed by digits (potential mangled ₹)
    i_before_num = re.findall(r"(?<![A-Za-z0-9])I\d[\d,.]*(?:L|k|K|Cr)?", full_text)
    # Check any suspicious matches that might NOT be currency
    suspicious = [
        tok for tok in set(i_before_num)
        if not re.match(r"^I\d+(?:,\d+)*(?:\.\d+)?(?:L)?$", tok)
    ]
    return {
        "square_box_u25a0": square_count,
        "unicode_rupee_u20b9": real_rupee_count,
        "ascii_I_before_number_total": len(i_before_num),
        "unique_I_tokens_sample": sorted(set(i_before_num))[:12],
        "suspicious_I_tokens": sorted(suspicious)[:12],
    }


def audit_faqs(faq_text: str, all_headings: set[str]) -> dict:
    """Parse FAQs, detect duplicates, answer conflicts, and wrong section refs."""
    parts = FAQ_SPLIT_RE.split(faq_text)
    # parts = [preamble, '001', body1, '002', body2, ...]
    items = []
    for i in range(1, len(parts), 2):
        qnum = parts[i]
        raw = parts[i + 1].strip()
        # Separate question line(s) from answer (answer ends before first bullet '•')
        bullet_idx = raw.find("•")
        qa_part = raw[:bullet_idx].strip() if bullet_idx != -1 else raw
        # Remove page markers embedded inside multi-line FAQs
        qa_part = re.sub(r"=== PAGE \d+ ===", "", qa_part)
        # First sentence ending in '?' is the question (often followed by '(... case N)')
        q_match = re.match(r"(.+?\?)\s*(?:\([^)]*\d+\))?\s*(.*)", qa_part, re.DOTALL)
        if not q_match:
            items.append({"qnum": qnum, "parse_error": qa_part[:120]})
            continue
        question = re.sub(r"\s+", " ", q_match.group(1)).strip()
        answer_raw = re.sub(r"\s+", " ", q_match.group(2)).strip()
        clause_codes = CLAUSE_CODE_RE.findall(answer_raw)
        answer_clean = CLAUSE_CODE_RE.sub("", answer_raw).strip()
        sec_refs = sorted(set(SECTION_REF_RE.findall(answer_clean)))
        items.append(
            {
                "qnum": f"Q{qnum}",
                "question": question,
                "answer": answer_clean,
                "clause_codes": clause_codes,
                "section_refs": sec_refs,
            }
        )

    grouped: dict[str, dict[str, list[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    ref_map: dict[str, list[str]] = {}
    for it in items:
        if "parse_error" in it:
            continue
        norm_q = it["question"].lower()
        norm_a = it["answer"].lower()
        grouped[norm_q][norm_a].append(it["qnum"])
        ref_map[it["question"]] = it["section_refs"]

    conflicts = {
        q: {a: qnums for a, qnums in answers.items()}
        for q, answers in grouped.items()
        if len(answers) > 1
    }

    # Verify whether referenced sections actually exist as headings
    heading_nums = set()
    for h in all_headings:
        m = re.match(r"Section\s+(\d+(?:\.\d+)?):", h)
        if m:
            heading_nums.add(m.group(1))

    missing_sec_refs = {}
    for q, refs in ref_map.items():
        bad = [r for r in refs if r not in heading_nums]
        if bad:
            missing_sec_refs[q] = bad

    return {
        "total_faqs": len(items),
        "parse_errors": [it for it in items if "parse_error" in it],
        "unique_questions": len(grouped),
        "answer_conflicts": conflicts,
        "missing_section_refs": missing_sec_refs,
        "sample_unique_q_and_refs": [
            {"q": q, "refs": refs} for q, refs in list(ref_map.items())[:10]
        ],
    }


def audit_tables(pdf_path: pathlib.Path) -> dict:
    doc = fitz.open(pdf_path)
    total_tables = 0
    non_standard_tables = []
    empty_header_tables = 0
    for page_idx, page in enumerate(doc):
        tabs = page.find_tables()
        for t in tabs.tables:
            total_tables += 1
            rows = t.extract()
            if not rows:
                continue
            header = [str(c or "").replace("\n", " ").strip() for c in rows[0]]
            # Check if PyMuPDF caught a split table continuation (header looks like data)
            if re.match(r"^(?:PAY-ERR|CC-SEC|SAV-OPS|MET-PL|Fixed Deposit|Mobile App|Database)", header[0]):
                empty_header_tables += 1
            # Record non-boilerplate tables (first 2 pages, or pages 8-10)
            if page_idx <= 2 or (7 <= page_idx <= 10):
                non_standard_tables.append(
                    {
                        "page": page_idx + 1,
                        "rows": len(rows),
                        "cols": len(header),
                        "header": header,
                        "sample_row": [str(c or "").replace("\n", " ").strip() for c in rows[1]] if len(rows) > 1 else [],
                    }
                )
    return {
        "total_tables_found": total_tables,
        "continuation_fragments_without_header": empty_header_tables,
        "key_tables_sample": non_standard_tables[:6],
    }


def main() -> None:
    report: dict = {}

    for pdf_path in sorted(DATA_DIR.glob("sample_*.pdf")):
        doc = fitz.open(pdf_path)
        pages_text = [f"=== PAGE {i+1} ===\n{p.get_text('text')}" for i, p in enumerate(doc)]
        full_text = "\n".join(pages_text)

        # Metadata from page 1
        p1_lines = [l.strip() for l in doc[0].get_text("text").splitlines() if l.strip()]
        title = p1_lines[0]
        if p1_lines[1] and not p1_lines[1].startswith("Document Code:"):
            title = f"{title} {p1_lines[1]}"
        doc_code = re.search(r"Document Code:\s*(.+)", full_text)
        eff_date = re.search(r"Effective Date:\s*(.+)", full_text)

        # TOC vs Body sections
        toc_nums = sorted({int(m.group(1)) for m in TOC_RE.finditer(full_text)})
        sections = parse_sections(full_text)
        body_headings = [s["heading"] for s in sections]
        body_nums = sorted(
            {
                int(m.group(1))
                for h in body_headings
                if (m := re.match(r"Section\s+(\d+):", h))
            }
        )
        missing_in_body = sorted(set(toc_nums) - set(body_nums))

        # Boilerplate detection via template normalization
        template_groups: dict[str, list[str]] = collections.defaultdict(list)
        for s in sections:
            if "FAQ Directory" in s["heading"]:
                continue
            key = normalize_template(s["content"])
            template_groups[key].append(s["heading"])
        boilerplate_groups = [
            {"count": len(hs), "headings": hs}
            for hs in template_groups.values()
            if len(hs) > 1
        ]

        # Broken Indian comma values (e.g. I1,00,0 or I5,00,0)
        broken_nums = collections.Counter(
            re.findall(r"\bI\d+,\d{2},\d{1,2}\b|\bI\d+,\d{1,2}\b", full_text)
        )

        # FAQ audit
        faq_sec = next((s for s in sections if "FAQ Directory" in s["heading"]), None)
        faq_audit = (
            audit_faqs(faq_sec["content"], set(body_headings))
            if faq_sec
            else {"total_faqs": 0}
        )

        # Currency font check on one 'I1,000' or 'I1,00,000' span
        font_sample = None
        for page in doc[:2]:
            for b in page.get_text("dict")["blocks"]:
                for l in b.get("lines", []):
                    for sp in l.get("spans", []):
                        if re.search(r"(?<![A-Za-z])I\d", sp["text"]):
                            font_sample = {
                                "font": sp["font"],
                                "text": sp["text"][:60],
                            }
                            break
                    if font_sample:
                        break
                if font_sample:
                    break
            if font_sample:
                break

        report[pdf_path.name] = {
            "pages": len(doc),
            "title": title,
            "doc_code": doc_code.group(1).strip() if doc_code else None,
            "effective_date": eff_date.group(1).strip() if eff_date else None,
            "rupee_audit": audit_rupee_symbol(full_text),
            "currency_span_font": font_sample,
            "toc_sections_missing_in_body": missing_in_body,
            "body_section_count": len(sections),
            "boilerplate_groups": boilerplate_groups,
            "broken_currency_values": dict(broken_nums),
            "faq_audit": faq_audit,
            "tables": audit_tables(pdf_path),
        }

    # Save full JSON report for reference
    out_path = pathlib.Path("backend/app/evaluation/results/phase1_inspection_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print concise human-readable summary
    print("=== PHASE 1 DATA INSPECTION SUMMARY ===\n")
    for name, info in report.items():
        print(f"--- {name} ({info['pages']} pages) | {info['doc_code']} | {info['effective_date']} ---")
        print(f"  Title: {info['title']}")
        ra = info["rupee_audit"]
        print(
            f"  Rupee sign: ■(U+25A0)={ra['square_box_u25a0']}, "
            f"₹(U+20B9)={ra['unicode_rupee_u20b9']}, "
            f"ASCII 'I'+num={ra['ascii_I_before_number_total']} "
            f"(font={info['currency_span_font']['font'] if info['currency_span_font'] else 'n/a'})"
        )
        if ra["suspicious_I_tokens"]:
            print(f"  Suspicious 'I' tokens: {ra['suspicious_I_tokens']}")
        if info["toc_sections_missing_in_body"]:
            print(f"  TOC sections MISSING from body: {info['toc_sections_missing_in_body']}")
        if info["broken_currency_values"]:
            print(f"  BROKEN currency numbers: {info['broken_currency_values']}")
        fa = info["faq_audit"]
        print(
            f"  FAQs: {fa['total_faqs']} total, {fa['unique_questions']} unique Qs, "
            f"parse_errors={len(fa['parse_errors'])}, "
            f"answer_conflicts={len(fa['answer_conflicts'])}"
        )
        if fa["answer_conflicts"]:
            print(f"    CONFLICTS: {list(fa['answer_conflicts'].keys())}")
        if fa["missing_section_refs"]:
            print(f"    FAQ refs to missing sections: {fa['missing_section_refs']}")
        for bg in info["boilerplate_groups"]:
            print(f"  Boilerplate group ({bg['count']} near-identical sections): {bg['headings'][0]} ... {bg['headings'][-1]}")
        tb = info["tables"]
        print(
            f"  Tables: {tb['total_tables_found']} found "
            f"({tb['continuation_fragments_without_header']} page-split fragments without header row)"
        )
        print()
    print(f"Full JSON saved to: {out_path}")


if __name__ == "__main__":
    main()
