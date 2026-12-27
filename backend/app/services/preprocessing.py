"""Cleaning, section parsing, FAQ deduplication, boilerplate detection, and broken-value flagging.

Design principles (no hardcoded answers!):
- Fix '■' -> '₹' before digits (defense-in-depth alongside document_loader's ZapfDingbats fix).
- Strip markdown '**' bold markers that leaked into PDF text.
- Detect malformed Indian-comma currency values (like '₹1,00,0' or '₹5,00,0') and FLAG them
  without ever guessing what the number should be.
- Group repeated near-identical 'Standards N' / 'Extended Operational Protocol' sections.
  Keep ONE canonical copy of each 'Standards' group (because unique facts like UPI error code
  U69 and the ₹2,000 2FA rule live inside them) and tag the duplicate copies + EXT annexures
  as 'boilerplate' so retrieval can exclude or compare them cleanly.
- Deduplicate FAQs by normalized (question, answer) and preserve alternate clause codes in
  metadata. If two FAQs ever share a normalized question with DIFFERENT answers, do NOT merge.
"""

from __future__ import annotations

import collections
import difflib
import re
from dataclasses import dataclass, field

from backend.app.services.document_loader import ExtractedDocument

HEADING_RE = re.compile(
    r"^(Section\s+(?:[A-Z]+-EXT-\d+|\d+(?:\.\d+)?):\s+.+)$", re.MULTILINE
)
SUBHEADING_RE = re.compile(r"^(\d+\.\d+\s+[A-Z][^\n]{3,90})$", re.MULTILINE)
PAGE_TAG_RE = re.compile(r"<<PAGE:(\d+)>>")
FAQ_SPLIT_RE = re.compile(r"^Q(\d{3}):\s*", re.MULTILINE)
CLAUSE_CODE_RE = re.compile(
    r"\[Reference[^\]]*:\s*Clause\s+([A-Z]+-[A-Z]+-\d+)\]", re.IGNORECASE
)
# Matches malformed Indian-comma currency values like ₹1,00,0 or ₹5,00,0
BROKEN_CURRENCY_RE = re.compile(r"₹\d+(?:,\d+)+(?![\d,])")
VALID_RUPEE_COMMA_RE = re.compile(r"^₹\d{1,3}(?:,\d{2})*,\d{3}$|^₹\d{1,3},\d{3}$")


@dataclass
class ParsedSection:
    section_number: str
    section_title: str
    page_start: int
    page_end: int
    text: str
    content_type: str  # "policy", "exclusion", "standard_canonical", "boilerplate", "faq_directory"


@dataclass
class DedupedFAQ:
    question: str
    answer: str
    faq_ids: list[str]
    clause_codes: list[str]
    page_start: int
    page_end: int
    duplicate_count: int
    has_conflict: bool = False


@dataclass
class CleanedDocument:
    source: str
    category: str
    title: str
    document_code: str
    effective_date: str
    file_hash: str
    sections: list[ParsedSection] = field(default_factory=list)
    faqs: list[DedupedFAQ] = field(default_factory=list)
    raw_faqs: list[DedupedFAQ] = field(default_factory=list)  # kept for Phase 4 ablation
    faq_section_number: str = "23"
    faq_section_title: str = "FAQ Directory"
    faq_conflicts: list[str] = field(default_factory=list)
    tables: dict = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Apply safe text cleanup without changing any financial values."""
    # Defense-in-depth: replace '■' with '₹' only when immediately before a digit
    t = re.sub(r"\u25a0(?=\d)", "₹", text)
    # Remove literal markdown bold markers '**' left in the PDF text
    t = t.replace("**", "")
    # Normalize non-breaking spaces and trailing spaces on lines
    t = t.replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def join_wrapped_lines(text: str) -> str:
    """Join lines that were hard-wrapped by PDF layout while keeping bullets, headings & markers."""
    lines = text.splitlines()
    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            out.append("")
            continue
        is_structural = (
            line.startswith("•")
            or line.startswith("[[TABLE_")
            or line.startswith("<<PAGE:")
            or bool(re.match(r"^\d+\.\s", line))
            or bool(re.match(r"^\d+\.\d+\s", line))
            or bool(re.match(r"^Q\d{3}:", line))
        )
        if not out or out[-1] == "" or is_structural or out[-1].startswith("[[TABLE_"):
            out.append(line)
        else:
            prev = out[-1]
            # Keep previous line separate if it ends like a heading or colon-label
            if prev.endswith(":") or prev.startswith("<<PAGE:"):
                out.append(line)
            else:
                out[-1] = f"{prev} {line}"
    return "\n".join(out).strip()


def find_unclear_currency_values(text: str) -> list[str]:
    """Detect broken comma-formatted rupee amounts like '₹1,00,0' or '₹5,00,0'. Never guesses."""
    bad: list[str] = []
    for m in BROKEN_CURRENCY_RE.findall(text):
        if not VALID_RUPEE_COMMA_RE.match(m):
            if m not in bad:
                bad.append(m)
    return bad


def _normalize_template(text: str) -> str:
    """Collapse section numbers, IDs, page breaks, and split table markers so filler copies match."""
    t = PAGE_TAG_RE.sub(" ", text)
    # Collapse one or more table markers (a page break can split one table into two markers)
    t = re.sub(r"\[\[TABLE_\d+\]\]", " <TABLE> ", t)
    t = re.sub(r"(?:<TABLE>\s*)+", " <TABLE> ", t)
    t = re.sub(r"\s+", " ", t.strip())
    t = re.sub(r"\b[A-Z]+-[A-Z]+-[A-Z]+-\d+\b", "<CODE>", t)
    t = re.sub(r"\b[A-Z]+-[A-Z]+-\d+\b", "<CODE>", t)
    t = re.sub(r"\b(?:Rule|Clause|Guideline|Protocol|Standard)\s+\d+(?:\.\d+)?", "<ITEM>", t)
    t = re.sub(r"\b\d+\b", "<N>", t)
    return t


def _split_heading_number_title(heading: str) -> tuple[str, str]:
    m = re.match(r"^Section\s+([A-Z]+-EXT-\d+|\d+(?:\.\d+)?):\s+(.+)$", heading)
    if m:
        return m.group(1), m.group(2).strip()
    return "0", heading.strip()


def _page_range(text: str, default_page: int) -> tuple[int, int]:
    pages = [int(p) for p in PAGE_TAG_RE.findall(text)]
    if not pages:
        return default_page, default_page
    return min(pages), max(pages)


def _strip_page_tags(text: str) -> str:
    cleaned = PAGE_TAG_RE.sub("", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _parse_faqs(faq_text: str, default_page: int) -> tuple[list[DedupedFAQ], list[DedupedFAQ], list[str]]:
    """Parse FAQ directory into both raw (all 100) and deduplicated (10 unique) lists."""
    # Track page number per character offset so each FAQ gets its real page range
    raw_items: list[DedupedFAQ] = []
    current_page = default_page
    parts = FAQ_SPLIT_RE.split(faq_text)
    # parts[0] may contain page tags before Q001
    for p in PAGE_TAG_RE.findall(parts[0]):
        current_page = int(p)

    for i in range(1, len(parts), 2):
        qnum = f"Q{parts[i]}"
        body = parts[i + 1]
        p_tags = [int(p) for p in PAGE_TAG_RE.findall(body)]
        p_start = current_page
        p_end = max([current_page] + p_tags)
        if p_tags:
            current_page = p_tags[-1]

        # Cut off the 4 repetitive boilerplate bullets after the answer
        bullet_idx = body.find("•")
        qa_part = body[:bullet_idx] if bullet_idx != -1 else body
        qa_part = _strip_page_tags(qa_part)
        qa_part = clean_text(qa_part)

        m = re.match(r"(.+?\?)\s*(?:\([^)]*\d+\))?\s*(.*)", qa_part, re.DOTALL)
        if not m:
            continue
        question = re.sub(r"\s+", " ", m.group(1)).strip()
        answer_raw = re.sub(r"\s+", " ", m.group(2)).strip()
        clause_codes = CLAUSE_CODE_RE.findall(answer_raw)
        answer_clean = CLAUSE_CODE_RE.sub("", answer_raw).strip()
        answer_clean = re.sub(r"\s+\.", ".", answer_clean)
        answer_clean = re.sub(r"\.{2,}", ".", answer_clean)

        raw_items.append(
            DedupedFAQ(
                question=question,
                answer=answer_clean,
                faq_ids=[qnum],
                clause_codes=clause_codes,
                page_start=p_start,
                page_end=p_end,
                duplicate_count=1,
            )
        )

    # Group by normalized question to detect both exact duplicates and conflicting answers
    by_q: dict[str, dict[str, list[DedupedFAQ]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for item in raw_items:
        nq = re.sub(r"\s+", " ", item.question.lower()).strip()
        na = re.sub(r"\s+", " ", item.answer.lower()).strip()
        by_q[nq][na].append(item)

    deduped: list[DedupedFAQ] = []
    conflicts: list[str] = []
    for nq, answers_map in by_q.items():
        has_conflict = len(answers_map) > 1
        if has_conflict:
            conflicts.append(nq)
        for group in answers_map.values():
            first = group[0]
            all_ids = [fid for g in group for fid in g.faq_ids]
            all_codes = list(dict.fromkeys(c for g in group for c in g.clause_codes))
            deduped.append(
                DedupedFAQ(
                    question=first.question,
                    answer=first.answer,
                    faq_ids=all_ids,
                    clause_codes=all_codes,
                    page_start=min(g.page_start for g in group),
                    page_end=max(g.page_end for g in group),
                    duplicate_count=len(group),
                    has_conflict=has_conflict,
                )
            )
    return deduped, raw_items, conflicts


def clean_document(doc: ExtractedDocument) -> CleanedDocument:
    """Clean one ExtractedDocument, split into real sections, tag boilerplate, dedup FAQs."""
    # Stitch pages with inline <<PAGE:N>> tags so we always know exact page start/end
    stitched = "\n".join(f"<<PAGE:{pnum}>>\n{ptext}" for pnum, ptext in doc.pages)
    # Skip the Table of Contents by starting at the real 'Section 1:' body heading
    body_start = stitched.find("Section 1:")
    if body_start == -1:
        body_start = 0
    body = stitched[body_start:]

    matches = list(HEADING_RE.finditer(body))
    cleaned_doc = CleanedDocument(
        source=doc.source,
        category=doc.category,
        title=doc.title,
        document_code=doc.document_code,
        effective_date=doc.effective_date,
        file_hash=doc.file_hash,
        tables=doc.tables,
    )

    # First pass: collect top-level sections and detect the page immediately before each heading
    raw_sections: list[tuple[str, str, str, int, int]] = []
    running_page = 1
    for idx, m in enumerate(matches):
        # Update running_page from tags before this heading
        prev_end = matches[idx - 1].end() if idx > 0 else 0
        for p in PAGE_TAG_RE.findall(body[prev_end:m.start()]):
            running_page = int(p)
        heading = m.group(1).strip()
        sec_num, sec_title = _split_heading_number_title(heading)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        sec_raw = body[start:end]
        p_start, p_end = _page_range(sec_raw, running_page)
        p_start = running_page  # heading starts on running_page
        raw_sections.append((sec_num, sec_title, sec_raw, p_start, max(p_start, p_end)))
        tags_in_sec = [int(p) for p in PAGE_TAG_RE.findall(sec_raw)]
        if tags_in_sec:
            running_page = tags_in_sec[-1]

    # Second pass: detect boilerplate template groups (excluding FAQ directory)
    template_seen: list[tuple[str, str]] = []
    for sec_num, sec_title, sec_raw, p_start, p_end in raw_sections:
        if "FAQ Directory" in sec_title:
            cleaned_doc.faq_section_number = sec_num
            cleaned_doc.faq_section_title = sec_title
            deduped_faqs, raw_faqs, conflicts = _parse_faqs(sec_raw, p_start)
            cleaned_doc.faqs = deduped_faqs
            cleaned_doc.raw_faqs = raw_faqs
            cleaned_doc.faq_conflicts = conflicts
            continue

        # Extended Operational Protocol annexures are pure governance filler
        if "-EXT-" in sec_num or "Extended Operational Protocol" in sec_title:
            content_type = "boilerplate"
        elif "Exclusions & Unsupported" in sec_title or "Explicit Product Exclusions" in sec_title:
            content_type = "exclusion"
        else:
            tmpl = _normalize_template(sec_raw)
            is_dup = any(
                tmpl == prev or difflib.SequenceMatcher(None, tmpl, prev).ratio() >= 0.90
                for prev, _ in template_seen
            )
            if is_dup:
                content_type = "boilerplate"
            else:
                template_seen.append((tmpl, sec_num))
                # Keep one canonical copy of repeated 'Standards' sections clearly labeled
                content_type = (
                    "standard_canonical" if re.search(r"\bStandards\s+\d+$", sec_title) else "policy"
                )

        # Further split subsections like "1.1 ...", "4.2 ..." inside regular policy sections
        sec_body = _strip_page_tags(sec_raw)
        sec_body = join_wrapped_lines(clean_text(sec_body))

        if content_type == "policy":
            sub_matches = list(SUBHEADING_RE.finditer(sec_body))
            if sub_matches:
                # Any intro text before the first subsection stays under the parent section
                intro = sec_body[:sub_matches[0].start()].strip()
                if intro:
                    cleaned_doc.sections.append(
                        ParsedSection(
                            section_number=sec_num,
                            section_title=sec_title,
                            page_start=p_start,
                            page_end=p_end,
                            text=intro,
                            content_type="policy",
                        )
                    )
                for s_idx, sm in enumerate(sub_matches):
                    sub_head = sm.group(1).strip()
                    s_parts = sub_head.split(" ", 1)
                    sub_num = s_parts[0]
                    sub_title = s_parts[1].strip() if len(s_parts) > 1 else sec_title
                    s_start = sm.end()
                    s_end = sub_matches[s_idx + 1].start() if s_idx + 1 < len(sub_matches) else len(sec_body)
                    sub_text = sec_body[s_start:s_end].strip()
                    if sub_text:
                        cleaned_doc.sections.append(
                            ParsedSection(
                                section_number=sub_num,
                                section_title=sub_title,
                                page_start=p_start,
                                page_end=p_end,
                                text=sub_text,
                                content_type="policy",
                            )
                        )
                continue

        if sec_body:
            cleaned_doc.sections.append(
                ParsedSection(
                    section_number=sec_num,
                    section_title=sec_title,
                    page_start=p_start,
                    page_end=p_end,
                    text=sec_body,
                    content_type=content_type,
                )
            )

    return cleaned_doc
