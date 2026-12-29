"""Two chunking strategies compared in the project.

fixed   : sliding character windows (default 400 chars, 80 overlap) within pages.
section : one drug-label section, bounded by page; long sections are split with
          a 600-char / 80-overlap sliding window.  Page is always preserved.

Chunks in both modes within one page are bounded to that page so the reported
PDF page for any quoted evidence is exact.
"""
from __future__ import annotations

from typing import Any, Iterable


def _spans(text: str, size: int, overlap: int) -> Iterable[tuple[int, int]]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be in [0, size)")
    n = len(text)
    start = 0
    while start < n:
        end = min(start + size, n)
        yield start, end
        if end >= n:
            break
        start = end - overlap


def _make_chunk(
    doc_id: str, mode: str, order: int, page: int, section: str,
    text: str, char_start: int, char_end: int,
) -> dict[str, Any]:
    cleaned = text.strip()
    return {
        "chunk_id": f"{doc_id}|{mode}|{order:04d}",
        "doc_id": doc_id,
        "page": page,
        "section": section,
        "text": cleaned,
        "char_start": char_start,
        "char_end": char_end,
        "chunk_mode": mode,
        "order": order,
    }


def fixed_chunks(doc_id: str, parsed: dict[str, Any], size: int = 400, overlap: int = 80) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    order = 0
    by_page: dict[int, list[dict[str, Any]]] = {}
    for seg in parsed.get("sections", []):
        by_page.setdefault(seg["page"], []).append(seg)
    for page_no, page_text in enumerate(parsed.get("pages", []), start=1):
        if not page_text:
            continue
        segs = by_page.get(page_no, [])
        for start, end in _spans(page_text, size, overlap):
            # Assign the section with the largest character overlap.
            best_name, best_overlap = "未标注", 0
            for seg in segs:
                ov = max(0, min(end, seg["char_end"]) - max(start, seg["char_start"]))
                if ov > best_overlap:
                    best_name, best_overlap = seg["section"], ov
            raw = page_text[start:end]
            text = raw.strip()
            if not text:
                continue
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw) - len(raw.rstrip())
            chunks.append(
                _make_chunk(
                    doc_id, "fixed", order, page_no, best_name, text,
                    start + lead, end - trail,
                )
            )
            order += 1
    return chunks


def section_chunks(doc_id: str, parsed: dict[str, Any], max_chars: int = 600, overlap: int = 80) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    order = 0
    for seg in parsed.get("sections", []):
        text = seg.get("text", "")
        if not text:
            continue
        for start, end in _spans(text, max_chars, overlap):
            raw = text[start:end]
            piece = raw.strip()
            if not piece:
                continue
            lead = len(raw) - len(raw.lstrip())
            trail = len(raw) - len(raw.rstrip())
            abs_start = seg.get("char_start", 0) + start + lead
            abs_end = seg.get("char_start", 0) + end - trail
            chunks.append(
                _make_chunk(
                    doc_id, "section", order, seg["page"], seg["section"], piece,
                    abs_start, abs_end,
                )
            )
            order += 1
    return chunks


def make_chunks(doc_id: str, parsed: dict[str, Any], mode: str = "section") -> list[dict[str, Any]]:
    if mode == "fixed":
        return fixed_chunks(doc_id, parsed)
    if mode == "section":
        return section_chunks(doc_id, parsed)
    raise ValueError(f"unknown chunk mode: {mode}")
