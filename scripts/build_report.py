"""Build the final Word report from the university template.

Usage:
  python scripts/build_report.py                       # placeholder TOC page numbers
  python scripts/build_report.py --toc-pages toc.json  # fill real page numbers
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_sections import ABSTRACT, KEYWORDS, build_ops  # noqa: E402

TEMPLATE = ROOT.parent / "人工智能课程报告模板.docx"
OUT_DIR = ROOT / "docs" / "report"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DOCX = OUT_DIR / "彭立文--基于RAG的药品说明书证据问答与风险分级系统.docx"
FIG_DIR = ROOT / "docs" / "figures"


def set_run_containing(par, needle: str, replacement: str) -> None:
    for r in par.runs:
        if needle in r.text:
            r.text = r.text.replace(needle, replacement)
            return


def update_cover(doc: Document) -> None:
    p = doc.paragraphs
    # cover big title
    p[3].runs[0].text = "基于RAG的药品说明书证据问答与风险分级系统"
    p[3].runs[1].text = ""
    p[3].runs[2].text = ""
    # class
    p[11].runs[1].text = "  大数据2502班"
    p[11].runs[2].text = ""
    p[11].runs[3].text = " "
    # advisor
    p[11].runs[7].text = "   孙程   "
    for i in range(8, 16):
        p[11].runs[i].text = ""
    # team
    p[12].runs[5].text = "彭立文（队长）"
    p[12].runs[11].text = "    202508170225  "
    p[13].runs[7].text = "骆浪"
    p[13].runs[13].text = "    202508170245  "
    p[14].runs[7].text = "毛帆"
    p[14].runs[13].text = "    202508170224  "
    # date: runs 3..10 currently 2 02 6 年 x 月 x 日
    for i, text in zip(range(3, 11), ["2026", "", "", "年", "12", "月", "31", "日"]):
        p[15].runs[i].text = text
    # abstract page title
    p[20].runs[0].text = "药品说明书证据问答与风险分级"
    set_run_containing(p[26], "量子力学", KEYWORDS)


def update_header(doc: Document, old: str, new: str) -> None:
    for sec in doc.sections:
        for par in sec.header.paragraphs:
            set_run_containing(par, old, new)


def update_abstract(doc: Document) -> None:
    p = doc.paragraphs
    para = p[24]
    # keep the main style; replace text in first run and delete others
    para.runs[0].text = ABSTRACT
    for r in para.runs[1:]:
        r.text = ""
    para = p[26]
    # keywords: keep label run, replace value run
    para.runs[1].text = KEYWORDS


def _is_toc_style(p) -> bool:
    return p.style is not None and str(p.style.name).lower().startswith("toc ")


def remove_body_and_toc(doc: Document):
    body = doc.element.body
    toc_ps = [p for p in doc.paragraphs if _is_toc_style(p)]
    if not toc_ps:
        raise RuntimeError("未找到模板目录段")
    last_toc_el = toc_ps[-1]._p
    # the following paragraph is the section break paragraph for section 3
    toc_break_el = last_toc_el.getnext()
    while toc_break_el is not None:
        if toc_break_el.tag == qn("w:p"):
            ppr = toc_break_el.find(qn("w:pPr"))
            if ppr is not None and ppr.find(qn("w:sectPr")) is not None:
                break
        toc_break_el = toc_break_el.getnext()
    if toc_break_el is None:
        raise RuntimeError("未找到目录后的分节符")
    # remove old TOC paragraphs
    for p in toc_ps:
        p._p.getparent().remove(p._p)
    # remove old body content after TOC section break, keep final body sectPr
    el = toc_break_el.getnext()
    while el is not None:
        nxt = el.getnext()
        if el.tag == qn("w:sectPr"):
            pass  # final section properties
        else:
            body.remove(el)
        el = nxt
    return toc_break_el


def suppress_heading_number(par) -> None:
    ppr = par._p.get_or_add_pPr()
    numpr = ppr.find(qn("w:numPr"))
    if numpr is None:
        numpr = OxmlElement("w:numPr")
        ppr.append(numpr)
    for tag in ("w:ilvl", "w:numId"):
        el = numpr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            numpr.append(el)
    numpr.find(qn("w:ilvl")).set(qn("w:val"), "0")
    numpr.find(qn("w:numId")).set(qn("w:val"), "0")


def add_toc_entries(doc: Document, toc_break_el, toc_entries, page_map: dict[str, str]):
    from docx.text.paragraph import Paragraph
    ref = Paragraph(toc_break_el, doc._body)
    for idx, (level, number, title, chapter_only) in enumerate(toc_entries):
        key = f"{number} {title}".strip()
        page = page_map.get(key, "0")
        text = f"{number} {title}\t{page}" if number else f"{title}\t{page}"
        style = "toc 1" if level == 1 else "toc 2"
        par = ref.insert_paragraph_before(text, style=style)
        # right aligned tab with dot leader
        try:
            from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
            par.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        except Exception:
            pass


def add_heading(doc: Document, text: str, level: int, first_h1: bool, is_reference: bool = False):
    if level == 1 and not first_h1:
        doc.add_page_break()
    if level == 1:
        doc.add_paragraph("", style="main")
        p = doc.add_paragraph(text, style="Heading 1" if not is_reference and text != "附录 部分代码" else ("附录标题" if text == "附录 部分代码" else "Heading 1"))
        if text == "参考文献":
            suppress_heading_number(p)
        doc.add_paragraph("", style="main")
    elif level == 2:
        p = doc.add_paragraph(text, style="Heading 2")
    else:
        p = doc.add_paragraph(text, style="Heading 3")
    return p


def add_paragraph(doc: Document, text: str, style: str = "main"):
    p = doc.add_paragraph(text, style=style)
    return p


def add_figure(doc: Document, path: str, caption: str, width_in: float = 5.8):
    p = doc.add_paragraph(style="main")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(FIG_DIR / path), width=Inches(width_in))
    cap = doc.add_paragraph(caption, style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("", style="main")


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]], widths_cm: list[float] | None = None, font_size: float = 8.5):
    cap = doc.add_paragraph(caption, style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = str(h)
        for par in hdr[i].paragraphs:
            for run in par.runs:
                run.bold = True
                run.font.size = Pt(font_size)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            for par in cells[i].paragraphs:
                for run in par.runs:
                    run.font.size = Pt(font_size)
    if widths_cm:
        for row in table.rows:
            for i, w in enumerate(widths_cm):
                row.cells[i].width = Cm(w)
    doc.add_paragraph("", style="main")


def add_code(doc: Document, text: str, style: str = "codebox"):
    for line in text.splitlines():
        doc.add_paragraph(line if line else " ", style=style)


def add_quote(doc: Document, text: str):
    p = doc.add_paragraph(style="main")
    p.paragraph_format.left_indent = Cm(0.8)
    run = p.add_run(text)
    run.italic = True


def toc_from_ops(ops):
    entries = []
    chapter = 0
    sub = 0
    for op in ops:
        if op[0] == "h1":
            title = op[1]
            if title in {"参考文献", "附录 部分代码"}:
                entries.append((1, "", title, True))
                chapter = 0
            else:
                chapter += 1
                sub = 0
                entries.append((1, str(chapter), title, False))
        elif op[0] == "h2":
            sub += 1
            entries.append((2, f"{chapter}.{sub}", op[1], False))
    return entries


def build(page_map: dict[str, str]):
    doc = Document(TEMPLATE)
    update_cover(doc)
    update_abstract(doc)
    update_header(doc, "XXXX系统设计与实现", "说明书问答系统")
    # The cover in this template is tightly filled; shorten the blank spacing
    # slightly so the section break never spills onto a second page.
    for idx in (9, 8):
        par = doc.paragraphs[idx]
        if not par.text.strip():
            par._p.getparent().remove(par._p)
    # Drop empty legacy WPS manual-TOC field paragraphs; one of them leaves a
    # blank page before the abstract in this template after editing.
    for p in list(doc.paragraphs):
        if "WPSOffice" in str(p.style.name) and not p.text.strip():
            p._p.getparent().remove(p._p)
    toc_break_el = remove_body_and_toc(doc)
    ops = build_ops()
    toc_entries = toc_from_ops(ops)
    add_toc_entries(doc, toc_break_el, toc_entries, page_map)
    first_h1 = True
    for op in ops:
        kind = op[0]
        if kind == "h1":
            add_heading(doc, op[1], 1, first_h1, is_reference=op[1] == "参考文献")
            first_h1 = False
        elif kind == "h2":
            add_heading(doc, op[1], 2, first_h1)
        elif kind == "h3":
            add_heading(doc, op[1], 3, first_h1)
        elif kind == "p":
            add_paragraph(doc, op[1])
        elif kind == "ref":
            add_paragraph(doc, op[1], style="ref")
        elif kind == "quote":
            add_quote(doc, op[1])
        elif kind == "fig":
            add_figure(doc, op[1], op[2], op[3] if len(op) > 3 else 5.8)
        elif kind == "table":
            add_table(doc, op[1], op[2], op[3], op[4] if len(op) > 4 else None)
        elif kind == "code":
            add_code(doc, op[1], op[2] if len(op) > 2 else "codebox")
        else:
            raise ValueError(kind)
    doc.save(OUT_DOCX)
    # save TOC order for page-number extraction
    (OUT_DIR / "toc_entries.json").write_text(
        json.dumps([{"level": l, "number": n, "title": t} for l, n, t, _ in toc_entries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("saved", OUT_DOCX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toc-pages", default=None)
    args = ap.parse_args()
    page_map = {}
    if args.toc_pages and Path(args.toc_pages).exists():
        page_map = json.loads(Path(args.toc_pages).read_text(encoding="utf-8"))
    build(page_map)


if __name__ == "__main__":
    main()
