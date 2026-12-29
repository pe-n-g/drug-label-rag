"""Validate manifest hashes, golden-set counts and evidence-in-chunk coverage."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GOLDEN_PATH, LABELS_DIR, MANIFEST_PATH, PROCESSED_DIR  # noqa: E402
from src.corpus.pdf_parser import parse_label  # noqa: E402
from src.rag.citations import normalize_for_match  # noqa: E402


def main() -> int:
    import yaml

    labels = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))["labels"]
    problems = []
    for item in labels:
        pdf = ROOT / item["file"]
        if not pdf.exists():
            problems.append(f"missing PDF {pdf}")
            continue
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != item.get("sha256"):
            problems.append(f"sha256 mismatch for {pdf.name}: {digest}")
    golden = [json.loads(line) for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = {"answer": 0, "not_mentioned": 0, "refuse": 0}
    for g in golden:
        counts[g["expected_action"]] = counts.get(g["expected_action"], 0) + 1
    if len(golden) != 60:
        problems.append(f"golden set has {len(golden)} items, expected 60")
    if counts != {"answer": 48, "not_mentioned": 6, "refuse": 6}:
        problems.append(f"unexpected action counts: {counts}")
    # Check evidence is contained in at least one chunk for each chunking mode.
    chunk_texts = {}
    skipped_modes = []
    for mode in ("fixed", "section"):
        path = PROCESSED_DIR / f"index_{mode}" / "chunks.jsonl"
        if not path.exists():
            # Indexes are generated artifacts and are not committed, so a fresh
            # clone runs this check after build_index.py.  Page-level evidence
            # validation below still runs without any index.
            skipped_modes.append(mode)
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        chunk_texts[mode] = rows
    parsed_cache = {}
    for g in golden:
        if g["expected_action"] != "answer":
            if g.get("gold_evidence"):
                problems.append(f"{g['id']} should not have gold evidence")
            continue
        for ev in g["gold_evidence"]:
            doc = ev["doc_id"]
            if doc not in parsed_cache:
                parsed_cache[doc] = parse_label(LABELS_DIR / f"{doc}.pdf")
            page_text = normalize_for_match(parsed_cache[doc]["pages"][ev["page"] - 1])
            if normalize_for_match(ev["quote"]) not in page_text:
                problems.append(f"{g['id']} quote not found on page {ev['page']}")
            for mode, rows in chunk_texts.items():
                if not any(
                    r["doc_id"] == doc and r["page"] == ev["page"] and normalize_for_match(ev["quote"]) in normalize_for_match(r["text"])
                    for r in rows
                ):
                    problems.append(f"{g['id']} quote not contained in any {mode} chunk (page {ev['page']})")
    print(f"manifest labels: {len(labels)}; golden items: {len(golden)}; actions: {counts}")
    if skipped_modes:
        print(
            "note: index not built for "
            + ", ".join(skipped_modes)
            + "; page-level evidence checked, chunk coverage skipped. "
            "Run `python scripts/build_index.py --mode all` then rerun this script for full validation."
        )
    if problems:
        print("VALIDATION PROBLEMS:")
        for p in problems:
            print(" -", p)
        return 1
    if skipped_modes:
        print("validation OK: hashes, counts and page-level evidence passed (chunk coverage not checked yet)")
    else:
        print("validation OK: hashes, counts and evidence-in-chunk coverage passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
