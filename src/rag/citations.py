"""Programmatic checks for quoted evidence and citation markers."""
from __future__ import annotations

import re
from typing import Any

_PUNCT = re.compile(r"[\s，。；：、！？,.!?;:（）()【】\[\]“”\"'‘’《》<>—\-…·]")
_MARKER = re.compile(r"\[(\d{1,2})\]")


def normalize_for_match(text: object) -> str:
    return _PUNCT.sub("", str(text or "")).lower()


def quote_matches_chunk(quote: str, chunk_text: str) -> bool:
    q = normalize_for_match(quote)
    if len(q) < 4:
        return False
    return q in normalize_for_match(chunk_text)


def validate_evidence(evidence: Any, context_chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (valid_evidence, errors).

    Each valid item keeps the original fields plus the chunk metadata so the
    caller can attach page/section/doc_id to the citation.  Invalid quotes are
    reported; the caller decides whether to repair or fall back.
    """
    valid: list[dict[str, Any]] = []
    errors: list[str] = []
    if not isinstance(evidence, list) or not evidence:
        return valid, ["missing evidence"]
    seen: set[tuple[int, str]] = set()
    for idx, item in enumerate(evidence):
        if not isinstance(item, dict):
            errors.append(f"evidence[{idx}] is not an object")
            continue
        try:
            cite = int(item.get("cite"))
        except Exception:
            errors.append(f"evidence[{idx}] has invalid cite")
            continue
        if cite < 1 or cite > len(context_chunks):
            errors.append(f"evidence[{idx}] cite {cite} out of range")
            continue
        quote = str(item.get("quote", "")).strip()
        chunk = context_chunks[cite - 1]
        if not quote_matches_chunk(quote, chunk.get("text", "")):
            errors.append(f"evidence[{idx}] quote not found in context[{cite}]")
            continue
        key = (cite, normalize_for_match(quote))
        if key in seen:
            continue
        seen.add(key)
        enriched = dict(item)
        enriched["cite"] = cite
        enriched["quote"] = quote
        enriched["chunk_id"] = chunk.get("chunk_id")
        enriched["doc_id"] = chunk.get("doc_id")
        enriched["page"] = chunk.get("page")
        enriched["section"] = chunk.get("section")
        valid.append(enriched)
    if not valid and not errors:
        errors.append("no valid evidence")
    return valid, errors


def citation_markers(answer: str) -> list[int]:
    return [int(x) for x in _MARKER.findall(str(answer or ""))]


def validate_markers(answer: str, n_context: int) -> list[str]:
    errors = []
    for n in citation_markers(answer):
        if n < 1 or n > n_context:
            errors.append(f"marker [{n}] out of range")
    return errors


def strip_code_fence(text: str) -> str:
    s = str(text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()
