"""Citation verification and numeric/currency grounding checks.

Two safeguards built right into the backend (independent of the LLM):
1. Unknown chunk ID rejection — only IDs that were ACTUALLY retrieved are allowed.
   Citations (document, real section heading, page, snippet) are built purely from
   backend metadata, never from text inside the LLM answer or FAQ body.
2. Numeric grounding check — extracts every number, percentage, and rupee amount
   from the answer (handling '₹' and Indian commas like '1,00,000' == '100000' and
   trailing zeros like '3.0%' == '3%') and flags any number absent from the cited chunks.
"""

from __future__ import annotations

import re
from backend.app.schemas.chat_schema import SourceItem
from backend.app.services.retriever import RetrievedChunk

# Matches Indian/standard numbers with optional ₹ prefix and optional % suffix
_NUM_TOKEN_RE = re.compile(r"₹?\s*\d+(?:,\d+)*(?:\.\d+)?%?")
# Strip harmless markdown list numbering at the start of a line ("1. ", "2. ")
_LIST_PREFIX_RE = re.compile(r"(?m)^\s*\d+\.\s+")


def normalize_number(raw: str) -> str:
    """Normalize a number token so '₹1,00,000', '100000', and '3.0%' compare cleanly."""
    s = raw.strip().replace("₹", "").replace(",", "").replace(" ", "")
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    try:
        val = float(s)
        # Drop unnecessary trailing .0 (so '3.0' matches '3')
        norm = str(int(val)) if val.is_integer() else f"{val:g}"
    except ValueError:
        norm = s
    return f"{norm}%" if is_pct else norm


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numbers and percentages from text (ignoring list bullets '1. ')."""
    cleaned = _LIST_PREFIX_RE.sub("", text)
    found: set[str] = set()
    for m in _NUM_TOKEN_RE.findall(cleaned):
        norm = normalize_number(m)
        if norm:
            found.add(norm)
    return found


def filter_valid_chunks(
    used_chunk_ids: list[str],
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[list[RetrievedChunk], list[str]]:
    """Keep only chunk IDs that exist in retrieved_chunks; return (valid, rejected)."""
    by_id = {ch.chunk_id: ch for ch in retrieved_chunks}
    valid: list[RetrievedChunk] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for cid in used_chunk_ids:
        if cid in seen:
            continue
        seen.add(cid)
        if cid in by_id:
            valid.append(by_id[cid])
        else:
            rejected.append(cid)
    return valid, rejected


def find_ungrounded_numbers(answer: str, cited_chunks: list[RetrievedChunk]) -> list[str]:
    """Return numbers/percentages in `answer` that do NOT appear in `cited_chunks`.

    Also handles section references like '3.0%' matching '3%' and bare '3' matching '3.0'.
    """
    if not answer.strip():
        return []
    source_text = "\n".join(ch.text for ch in cited_chunks)
    source_nums = extract_numbers(source_text)
    # Also allow matching the bare numeric value when source says '3%' or '3.0%'
    source_bare = {n.rstrip("%") for n in source_nums}

    ungrounded: list[str] = []
    for num in sorted(extract_numbers(answer)):
        bare = num.rstrip("%")
        if num in source_nums or bare in source_bare:
            continue
        ungrounded.append(num)
    return ungrounded


def build_sources(chunks: list[RetrievedChunk], snippet_chars: int = 260) -> list[SourceItem]:
    """Construct deduplicated, verified SourceItem citations strictly from backend metadata."""
    sources: list[SourceItem] = []
    seen: set[tuple[str, str, int]] = set()
    for ch in chunks:
        m = ch.metadata
        doc = str(m.get("source", ""))
        section_label = f"Section {m.get('section_number', '?')}: {m.get('section_title', '')}".strip()
        page = int(m.get("page_start", 1))
        dedup_key = (doc, section_label, page)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        # Trim the doc/section prefix from the displayed snippet so users read the actual policy text
        lines = ch.text.splitlines()
        body = "\n".join(lines[2:]).strip() if len(lines) > 2 and lines[0].startswith("Document:") else ch.text
        snippet = body[:snippet_chars].strip()
        if len(body) > snippet_chars:
            snippet += "..."
        sources.append(
            SourceItem(
                document=doc,
                section=section_label,
                page=page,
                snippet=snippet,
            )
        )
    return sources
