"""Turn Chinese drug-label PDFs into page-aware section segments.

The parser deliberately keeps page boundaries: every chunk must be traceable to
the PDF page it came from.  Each page is cleaned (page headers/footers removed),
and text is split at the label's 【section】 headings.  A section that continues
on the next page is represented by consecutive per-page segments, so its page is
never ambiguous.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any


SECTION_ALIASES = {
    "成份": "成份",
    "成分": "成份",
    "性状": "性状",
    "作用类别": "作用类别",
    "适应症": "适应症",
    "功能主治": "适应症",
    "规格": "规格",
    "用法用量": "用法用量",
    "不良反应": "不良反应",
    "禁忌": "禁忌",
    "注意事项": "注意事项",
    "孕妇及哺乳期妇女用药": "孕妇及哺乳期妇女用药",
    "儿童用药": "儿童用药",
    "老年用药": "老年用药",
    "药物相互作用": "药物相互作用",
    "药物过量": "药物过量",
    "药理毒理": "药理毒理",
    "药理作用": "药理作用",
    "药代动力学": "药代动力学",
    "临床药理": "临床药理",
    "临床试验": "临床试验",
    "贮藏": "贮藏",
    "包装": "包装",
    "有效期": "有效期",
    "执行标准": "执行标准",
    "批准文号": "批准文号",
    "说明书修订日期": "说明书修订日期",
    "上市许可持有人": "上市许可持有人",
    "药品上市许可持有人": "上市许可持有人",
    "生产企业": "生产企业",
    "包装厂": "包装厂",
    "境内责任人": "境内责任人",
    "药品名称": "药品名称",
    "对驾驶和操作机械的能力的影响": "对驾驶和操作机械的能力的影响",
}

_PAGE_MARKER = re.compile(
    r"(第\s*\d+\s*页\s*[/／]\s*共\s*\d+\s*页|\b\d+\s*[/／]\s*\d+\b|\[\[PAGE\s*\d+\]\])"
)
_HEADING = re.compile(r"【\s*([^】\n]{1,24}?)\s*】")
_WS = re.compile(r"\s+")


def normalize_space(text: str) -> str:
    return _WS.sub(" ", text.replace("\u3000", " ")).strip()


def canonical_section(name: str) -> str:
    compact = re.sub(r"\s+", "", name)
    return SECTION_ALIASES.get(compact, compact)


def clean_page_text(text: str) -> str:
    """Remove standalone page-number lines, then normalise whitespace."""
    kept: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _PAGE_MARKER.fullmatch(line):
            continue
        # "第 1 页 / 共 10 页" style lines can have trailing spaces; handled above.
        kept.append(line)
    return normalize_space(" ".join(kept))


def _get_page_texts(pdf_path: str | Path) -> list[str]:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover - dependency error message
        raise RuntimeError("缺少 pypdf，请先安装 requirements.txt") from exc

    reader = PdfReader(str(pdf_path))
    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception as exc:
            raise RuntimeError(f"PDF 已加密，无法解析：{pdf_path}") from exc
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return pages


def parse_sections(pages: list[str]) -> list[dict[str, Any]]:
    """Split cleaned page texts into per-page section segments.

    Returns segments with page (1-based), section, text and character offsets
    relative to the cleaned page text.
    """
    segments: list[dict[str, Any]] = []
    current_section = "前言"
    for page_no, raw in enumerate(pages, start=1):
        text = clean_page_text(raw)
        if not text:
            continue
        # A label often cross-references its own sections inline, e.g.
        # "……（见【注意事项】）。"  Those are not section boundaries.  Only
        # accept headings that are outside parentheses and not introduced by
        # "见/如/参考".
        matches = []
        for m in _HEADING.finditer(text):
            before = text[: m.start()]
            if before.count("（") + before.count("(") > before.count("）") + before.count(")"):
                continue
            prev = before.rstrip()[-1:] if before.rstrip() else ""
            if prev in {"见", "如", "参", "详"}:
                continue
            matches.append(m)
        if not matches:
            segments.append(
                {
                    "section": current_section,
                    "page": page_no,
                    "text": text,
                    "char_start": 0,
                    "char_end": len(text),
                }
            )
            continue
        if not matches:
            segments.append(
                {
                    "section": current_section,
                    "page": page_no,
                    "text": text,
                    "char_start": 0,
                    "char_end": len(text),
                }
            )
            continue
        # Text before the first heading on this page belongs to the section
        # that was open at the end of the previous page.
        cursor = 0
        first = matches[0]
        if first.start() > 0:
            pre = text[: first.start()].strip()
            if pre:
                segments.append(
                    {
                        "section": current_section,
                        "page": page_no,
                        "text": pre,
                        "char_start": 0,
                        "char_end": len(text[: first.start()].rstrip()),
                    }
                )
        for idx, m in enumerate(matches):
            name = canonical_section(m.group(1))
            content_start = m.end()
            content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            content = text[content_start:content_end].strip()
            current_section = name
            if content:
                raw_slice = text[content_start:content_end]
                leading = len(raw_slice) - len(raw_slice.lstrip())
                trailing = len(raw_slice) - len(raw_slice.rstrip())
                segments.append(
                    {
                        "section": name,
                        "page": page_no,
                        "text": content,
                        "char_start": content_start + leading,
                        "char_end": content_end - trailing,
                    }
                )
    return segments


def parse_label(pdf_path: str | Path) -> dict[str, Any]:
    pages = _get_page_texts(pdf_path)
    cleaned = [clean_page_text(p) for p in pages]
    total_chars = sum(len(p) for p in cleaned)
    low_text = total_chars < 80 * max(1, len(cleaned)) // 2
    sections = parse_sections(pages)
    return {
        "page_count": len(pages),
        "pages": cleaned,
        "sections": sections,
        "low_text": low_text,
        "total_chars": total_chars,
    }
