from src.corpus.chunking import fixed_chunks, section_chunks
from src.corpus.pdf_parser import canonical_section, clean_page_text, parse_sections


def test_clean_page_text_removes_page_markers():
    text = "第一行\n第 2 页 / 共 4 页\n第二行\n3 / 8\n第三行"
    cleaned = clean_page_text(text)
    assert "第 2 页" not in cleaned
    assert "3 / 8" not in cleaned
    assert "第一行" in cleaned and "第三行" in cleaned


def test_canonical_section():
    assert canonical_section("成 份") == "成份"
    assert canonical_section("适 应 症") == "适应症"
    assert canonical_section("药品上市许可持有人") == "上市许可持有人"


def test_parse_sections_ignores_inline_cross_reference():
    pages = [
        "前言文字\n【适应症】用于发热。\n【注意事项】见（见【禁忌】）内容。\n【禁忌】对本品过敏者禁用。"
    ]
    segs = parse_sections(pages)
    names = [s["section"] for s in segs]
    assert "适应症" in names and "注意事项" in names and "禁忌" in names
    # the cross-reference to 禁忌 inside 注意事项 must not create an extra segment
    assert names.count("禁忌") == 1
    assert all(s["page"] == 1 for s in segs)


def test_section_chunks_preserve_page_and_split_long_sections():
    parsed = {
        "pages": ["a" * 1300],
        "sections": [{"section": "注意事项", "page": 1, "text": "甲" * 1300, "char_start": 0, "char_end": 1300}],
    }
    chunks = section_chunks("d1", parsed, max_chars=600, overlap=80)
    assert len(chunks) >= 2
    assert all(c["page"] == 1 and c["section"] == "注意事项" and c["chunk_mode"] == "section" for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_fixed_chunks_are_page_bounded():
    parsed = {"pages": ["甲" * 900, "乙" * 200], "sections": []}
    chunks = fixed_chunks("d1", parsed, size=400, overlap=80)
    assert {c["page"] for c in chunks} == {1, 2}
    assert all(c["page"] == 1 for c in chunks if "甲" in c["text"])
    assert all(c["page"] == 2 for c in chunks if "乙" in c["text"])
    assert all(c["section"] == "未标注" for c in chunks)
