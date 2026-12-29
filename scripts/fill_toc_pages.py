"""Read the rendered PDF and map TOC headings to body page numbers."""
from __future__ import annotations

import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs" / "report"
PDF = REPORT_DIR / "彭立文--基于RAG的药品说明书证据问答与风险分级系统.pdf"
TOC_ENTRIES = REPORT_DIR / "toc_entries.json"


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def main():
    entries = json.loads(TOC_ENTRIES.read_text(encoding="utf-8"))
    reader = PdfReader(str(PDF))
    pages = [p.extract_text() or "" for p in reader.pages]
    # Body starts right after the cover, abstract and TOC pages.  Locate the
    # first page carrying the "第 1 页" footer.
    body_start = None
    for i, text in enumerate(pages):
        if re.search(r"第\s*1\s*页", text):
            body_start = i
            break
    if body_start is None:
        raise SystemExit("cannot find body start")
    mapping = {}
    last_page = body_start
    missing = []
    for ent in entries:
        key = (f"{ent['number']} {ent['title']}".strip())
        needle = norm(key)
        found = None
        for j in range(last_page, len(pages)):
            if needle in norm(pages[j]):
                found = j
                break
        if found is None:
            missing.append(key)
            continue
        mapping[key] = str(found - body_start + 1)
        last_page = found
    out = REPORT_DIR / "toc_pages.json"
    out.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    body_pages = len(pages) - body_start
    print(f"pages={len(pages)} body_start={body_start+1} body_pages={body_pages} mapped={len(mapping)}/{len(entries)}")
    if missing:
        print("missing:")
        for m in missing:
            print(" -", m)
    (REPORT_DIR / "report_meta.json").write_text(
        json.dumps({"pdf_pages": len(pages), "body_start_pdf_page": body_start + 1, "body_pages": body_pages, "missing": missing}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
