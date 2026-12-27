"""PDF extraction using PyMuPDF with exact font-aware Rupee fixing and table detection.

Two important FinBase PDF quirks handled here:
1. The Rupee symbol visually renders as '■', but in PyMuPDF get_text('text') it comes
   out as ASCII 'I' in the ZapfDingbats font. Replacing only ZapfDingbats 'I' spans
   with '₹' fixes every currency amount without touching normal English 'I' characters.
2. Tables are extracted via PyMuPDF's find_tables() using their bounding boxes so flat
   table text isn't double-indexed, and page-split continuation tables inherit headers.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
from dataclasses import dataclass, field
import fitz

CATEGORY_MAP: dict[str, str] = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}

# Patterns that identify a continuation table fragment missing its header row
_CONTINUATION_FIRST_CELL_RE = re.compile(
    r"^(?:PAY-ERR-|CC-SEC-|SAV-OPS-|MET-PL-|Fixed Deposit \(|Mobile App VAPT|Database Access)"
)


@dataclass
class ExtractedTable:
    page: int
    headers: list[str]
    rows: list[list[str]]
    is_continuation: bool = False


@dataclass
class ExtractedDocument:
    source: str
    category: str
    title: str
    document_code: str
    effective_date: str
    file_hash: str
    page_count: int
    # List of (page_num, text_with_table_markers)
    pages: list[tuple[int, str]] = field(default_factory=list)
    tables: dict[str, ExtractedTable] = field(default_factory=dict)
    zapf_replacements: int = 0
    other_zapf_chars: list[str] = field(default_factory=list)


def compute_file_hash(pdf_path: pathlib.Path) -> str:
    """Return SHA-256 hex digest of a PDF file for idempotent ingestion."""
    h = hashlib.sha256()
    with pdf_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_span_text(span: dict) -> tuple[str, int, list[str]]:
    """Extract text from a PyMuPDF span, turning ZapfDingbats 'I' into '₹'."""
    font = span.get("font", "")
    text = span.get("text", "")
    if "ZapfDingbats" in font:
        replacements = text.count("I")
        others = sorted({ch for ch in text if ch != "I" and not ch.isspace()})
        fixed = text.replace("I", "₹")
        return fixed, replacements, others
    return text, 0, []


def _rect_overlaps_table(block_bbox: tuple[float, ...], table_bbox: tuple[float, ...]) -> bool:
    """Return True if a text block sits mostly inside a detected table region."""
    bx0, by0, bx1, by1 = block_bbox
    tx0, ty0, tx1, ty1 = table_bbox
    ix0 = max(bx0, tx0)
    iy0 = max(by0, ty0)
    ix1 = min(bx1, tx1)
    iy1 = min(by1, ty1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    barea = max((bx1 - bx0) * (by1 - by0), 1e-6)
    return (inter / barea) >= 0.4


def _clean_cell(cell: str | None) -> str:
    """Clean cell text extracted by find_tables() (handles ZapfDingbats 'I' too)."""
    if cell is None:
        return ""
    s = re.sub(r"\s+", " ", str(cell)).strip()
    return s


def _fix_table_cell_currency(cell_text: str, page: fitz.Page, cell_bbox: tuple[float, ...] | None) -> str:
    """Replace ZapfDingbats 'I' inside a table cell using span font info when possible."""
    if not cell_text:
        return ""
    if cell_bbox is not None:
        # Read directly from spans inside this cell rect for exact font-aware conversion
        clip = fitz.Rect(cell_bbox)
        parts: list[str] = []
        d = page.get_text("dict", clip=clip)
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                for sp in line.get("spans", []):
                    t, _, _ = _extract_span_text(sp)
                    parts.append(t)
                parts.append(" ")
        rebuilt = re.sub(r"\s+", " ", "".join(parts)).strip()
        if rebuilt:
            return rebuilt
    # Fallback only if bbox wasn't available: replace 'I' right before a number
    return re.sub(r"(?<![A-Za-z0-9])I(?=\d)", "₹", cell_text)


def _extract_doc_metadata(doc: fitz.Document, source: str) -> tuple[str, str, str]:
    """Read title, document code, and effective date from page 1."""
    p1_text = doc[0].get_text("text")
    lines = [l.strip() for l in p1_text.splitlines() if l.strip()]
    title = lines[0] if lines else source
    if len(lines) > 1 and not lines[1].startswith("Document Code:"):
        title = f"{title} {lines[1]}"
    code_match = re.search(r"Document Code:\s*(.+)", p1_text)
    date_match = re.search(r"Effective Date:\s*(.+)", p1_text)
    doc_code = code_match.group(1).strip() if code_match else "UNKNOWN"
    eff_date = date_match.group(1).strip() if date_match else "UNKNOWN"
    return title, doc_code, eff_date


def load_pdf(pdf_path: pathlib.Path) -> ExtractedDocument:
    """Load one PDF into an ExtractedDocument with clean text and structured tables."""
    source = pdf_path.name
    doc = fitz.open(pdf_path)
    title, doc_code, eff_date = _extract_doc_metadata(doc, source)

    result = ExtractedDocument(
        source=source,
        category=CATEGORY_MAP.get(source, "general"),
        title=title,
        document_code=doc_code,
        effective_date=eff_date,
        file_hash=compute_file_hash(pdf_path),
        page_count=len(doc),
    )

    last_headers: list[str] = []
    table_counter = 0

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        found_tables = page.find_tables().tables

        # Extract tables with exact bboxes and currency-fixed cells
        page_table_entries: list[tuple[str, tuple[float, ...]]] = []
        for tbl in found_tables:
            raw_rows = tbl.extract()
            if not raw_rows:
                continue
            cell_rows = tbl.rows  # has .cells bbox list matching raw_rows
            fixed_rows: list[list[str]] = []
            for r_idx, raw_r in enumerate(raw_rows):
                bboxes = cell_rows[r_idx].cells if r_idx < len(cell_rows) else [None] * len(raw_r)
                fixed_r = [
                    _fix_table_cell_currency(_clean_cell(c), page, bboxes[c_idx] if c_idx < len(bboxes) else None)
                    for c_idx, c in enumerate(raw_r)
                ]
                fixed_rows.append(fixed_r)

            first_cell = fixed_rows[0][0] if fixed_rows and fixed_rows[0] else ""
            is_cont = (
                bool(last_headers)
                and len(fixed_rows[0]) == len(last_headers)
                and bool(_CONTINUATION_FIRST_CELL_RE.match(first_cell))
            )

            if is_cont:
                headers = list(last_headers)
                data_rows = fixed_rows
            else:
                headers = fixed_rows[0]
                data_rows = fixed_rows[1:]
                last_headers = headers

            if not data_rows:
                continue

            table_counter += 1
            marker = f"[[TABLE_{table_counter}]]"
            result.tables[marker] = ExtractedTable(
                page=page_num,
                headers=headers,
                rows=data_rows,
                is_continuation=is_cont,
            )
            page_table_entries.append((marker, tbl.bbox))

        # Collect text blocks (outside table bboxes) + table markers, sorted top-to-bottom
        items: list[tuple[float, str]] = []
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            bbox = block["bbox"]
            if any(_rect_overlaps_table(bbox, t_bbox) for _, t_bbox in page_table_entries):
                continue
            block_lines: list[str] = []
            for line in block.get("lines", []):
                parts: list[str] = []
                for sp in line.get("spans", []):
                    fixed, repl_count, others = _extract_span_text(sp)
                    result.zapf_replacements += repl_count
                    if others:
                        result.other_zapf_chars.extend(others)
                    parts.append(fixed)
                line_text = "".join(parts).strip()
                if line_text:
                    block_lines.append(line_text)
            if block_lines:
                items.append((bbox[1], "\n".join(block_lines)))

        for marker, t_bbox in page_table_entries:
            items.append((t_bbox[1], f"\n{marker}\n"))

        items.sort(key=lambda pair: pair[0])
        page_text = "\n".join(text for _, text in items)
        result.pages.append((page_num, page_text))

    result.other_zapf_chars = sorted(set(result.other_zapf_chars))
    return result


def load_all_pdfs(data_dir: pathlib.Path) -> list[ExtractedDocument]:
    """Load all sample_*.pdf files sorted by filename."""
    return [load_pdf(p) for p in sorted(data_dir.glob("sample_*.pdf"))]
