"""Document-aware chunking with table row serialization, FAQ integrity, and rich metadata.

Rules:
- Prefix every chunk with document title and REAL section heading (never FAQ-text refs).
- Turn every table row into a self-contained line that repeats column headers:
    Foreclosure Charge (< 24 Months) | Charge: 3.0% of outstanding principal | Tax: 18% GST Extra
- Keep each FAQ question + answer intact in one chunk with alternate clause codes in metadata.
- Only split long prose sections (chunk_size=700 chars, overlap=100 chars).
- Deterministic chunk IDs so re-running ingestion never duplicates records.
- Flag any chunk containing malformed currency numbers (e.g. '₹1,00,0', '₹5,00,0').
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field

from backend.app.services.document_loader import ExtractedTable
from backend.app.services.preprocessing import CleanedDocument, find_unclear_currency_values

TABLE_MARKER_RE = re.compile(r"\[\[TABLE_(\d+)\]\]")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    document_title: str
    document_code: str
    effective_date: str
    category: str
    page_start: int
    page_end: int
    section_number: str
    section_title: str
    content_type: str  # policy, table, faq, exclusion, standard_canonical, boilerplate
    clause_codes: list[str] = field(default_factory=list)
    faq_ids: list[str] = field(default_factory=list)
    has_unclear_value: bool = False
    unclear_values: list[str] = field(default_factory=list)
    file_hash: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def to_chroma_metadata(self) -> dict:
        """Chroma metadata only allows str/int/float/bool (no lists)."""
        return {
            "source": self.source,
            "document_title": self.document_title,
            "document_code": self.document_code,
            "effective_date": self.effective_date,
            "category": self.category,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section_number": self.section_number,
            "section_title": self.section_title,
            "content_type": self.content_type,
            "clause_codes": ",".join(self.clause_codes),
            "faq_ids": ",".join(self.faq_ids),
            "has_unclear_value": self.has_unclear_value,
            "unclear_values": ",".join(self.unclear_values),
            "file_hash": self.file_hash,
        }


def _make_chunk_id(source: str, section_number: str, content_type: str, idx: int, text: str) -> str:
    """Create a deterministic, human-readable chunk ID."""
    digest = hashlib.sha256(f"{source}|{section_number}|{content_type}|{idx}|{text}".encode("utf-8")).hexdigest()[:8]
    stem = source.replace(".pdf", "")
    sec = section_number.replace(" ", "_")
    return f"{stem}_s{sec}_{content_type[:3]}_{idx}_{digest}"


def _format_table_row(headers: list[str], row: list[str]) -> str:
    """Turn one table row into a self-contained line repeating column headers."""
    parts: list[str] = []
    for i, val in enumerate(row):
        clean_val = val.strip()
        if not clean_val:
            continue
        col = headers[i].strip() if i < len(headers) else f"Col {i+1}"
        # Keep the first column concise as the row label, repeat header for every remaining column
        if i == 0:
            parts.append(clean_val)
        else:
            parts.append(f"{col}: {clean_val}")
    return " | ".join(parts)


def _split_long_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Simple readable recursive splitter on paragraphs -> lines -> sentences -> spaces."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer breaking on paragraph, newline, sentence end, or space
            split_at = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, start + chunk_size // 3, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at != -1:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _prefix(doc: CleanedDocument, section_number: str, section_title: str) -> str:
    return f"Document: {doc.title}\nSection {section_number}: {section_title}\n"


def _build_table_chunks(
    doc: CleanedDocument,
    section_number: str,
    section_title: str,
    page_start: int,
    table: ExtractedTable,
    parent_content_type: str,
    chunk_size: int,
    next_idx: list[int],
) -> list[Chunk]:
    """Convert a table into self-contained row chunks grouped up to chunk_size chars."""
    prefix = _prefix(doc, section_number, section_title)
    row_lines = [_format_table_row(table.headers, r) for r in table.rows]
    row_lines = [rl for rl in row_lines if rl]
    if not row_lines:
        return []

    # Boilerplate table chunks keep content_type='boilerplate' so filtering excludes them too
    ctype = "boilerplate" if parent_content_type == "boilerplate" else "table"

    groups: list[str] = []
    current_lines: list[str] = []
    current_len = len(prefix)
    for rl in row_lines:
        add_len = len(rl) + 1
        if current_lines and (current_len + add_len > chunk_size):
            groups.append("\n".join(current_lines))
            current_lines = [rl]
            current_len = len(prefix) + add_len
        else:
            current_lines.append(rl)
            current_len += add_len
    if current_lines:
        groups.append("\n".join(current_lines))

    out: list[Chunk] = []
    for g in groups:
        full_text = f"{prefix}{g}"
        unclear = find_unclear_currency_values(full_text)
        idx = next_idx[0]
        next_idx[0] += 1
        out.append(
            Chunk(
                chunk_id=_make_chunk_id(doc.source, section_number, ctype, idx, full_text),
                text=full_text,
                source=doc.source,
                document_title=doc.title,
                document_code=doc.document_code,
                effective_date=doc.effective_date,
                category=doc.category,
                page_start=table.page or page_start,
                page_end=table.page or page_start,
                section_number=section_number,
                section_title=section_title,
                content_type=ctype,
                has_unclear_value=bool(unclear),
                unclear_values=unclear,
                file_hash=doc.file_hash,
            )
        )
    return out


def chunk_document(
    doc: CleanedDocument,
    chunk_size: int = 700,
    overlap: int = 100,
    dedup_faqs: bool = True,
) -> list[Chunk]:
    """Turn a CleanedDocument into a list of Chunk objects ready for embedding."""
    chunks: list[Chunk] = []
    counter = [0]

    for sec in doc.sections:
        prefix = _prefix(doc, sec.section_number, sec.section_title)
        # Split section body around [[TABLE_N]] markers so prose and tables stay cleanly separated
        parts = TABLE_MARKER_RE.split(sec.text)
        # parts = [prose, '1', prose, '2', prose, ...]
        for i, part in enumerate(parts):
            if i % 2 == 1:
                marker = f"[[TABLE_{part}]]"
                tbl = doc.tables.get(marker)
                if tbl:
                    chunks.extend(
                        _build_table_chunks(
                            doc,
                            sec.section_number,
                            sec.section_title,
                            sec.page_start,
                            tbl,
                            sec.content_type,
                            chunk_size,
                            counter,
                        )
                    )
                continue

            prose = part.strip()
            if not prose:
                continue
            budget = max(chunk_size - len(prefix), 250)
            pieces = _split_long_text(prose, chunk_size=budget, overlap=overlap)
            for piece in pieces:
                full_text = f"{prefix}{piece}"
                unclear = find_unclear_currency_values(full_text)
                idx = counter[0]
                counter[0] += 1
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(doc.source, sec.section_number, sec.content_type, idx, full_text),
                        text=full_text,
                        source=doc.source,
                        document_title=doc.title,
                        document_code=doc.document_code,
                        effective_date=doc.effective_date,
                        category=doc.category,
                        page_start=sec.page_start,
                        page_end=sec.page_end,
                        section_number=sec.section_number,
                        section_title=sec.section_title,
                        content_type=sec.content_type,
                        has_unclear_value=bool(unclear),
                        unclear_values=unclear,
                        file_hash=doc.file_hash,
                    )
                )

    # Emit FAQs under their REAL heading (Section 23: ...), NEVER FAQ-text section numbers
    faq_list = doc.faqs if dedup_faqs else doc.raw_faqs
    faq_prefix = _prefix(doc, doc.faq_section_number, doc.faq_section_title)
    for faq in faq_list:
        full_text = f"{faq_prefix}Q: {faq.question}\nA: {faq.answer}"
        unclear = find_unclear_currency_values(full_text)
        idx = counter[0]
        counter[0] += 1
        chunks.append(
            Chunk(
                chunk_id=_make_chunk_id(doc.source, doc.faq_section_number, "faq", idx, full_text),
                text=full_text,
                source=doc.source,
                document_title=doc.title,
                document_code=doc.document_code,
                effective_date=doc.effective_date,
                category=doc.category,
                page_start=faq.page_start,
                page_end=faq.page_end,
                section_number=doc.faq_section_number,
                section_title=doc.faq_section_title,
                content_type="faq",
                clause_codes=faq.clause_codes,
                faq_ids=faq.faq_ids,
                has_unclear_value=bool(unclear),
                unclear_values=unclear,
                file_hash=doc.file_hash,
            )
        )

    return chunks
