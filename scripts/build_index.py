"""Build fixed-length and section-aware indexes from data/manifest.yaml."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MANIFEST_PATH, PROCESSED_DIR, get_settings  # noqa: E402
from src.corpus.chunking import make_chunks  # noqa: E402
from src.corpus.pdf_parser import parse_label  # noqa: E402
from src.retrieval.embedder import get_embedder  # noqa: E402
from src.retrieval.store import save_index  # noqa: E402


def load_manifest() -> list[dict]:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["labels"]


def build(mode: str, limit: int | None = None, force_hash: bool = False) -> int:
    settings = get_settings()
    embedder = get_embedder(force_hash=force_hash)
    labels = load_manifest()
    if limit:
        labels = labels[:limit]
    all_chunks: list[dict] = []
    stats = []
    for item in labels:
        pdf_path = ROOT / item["file"]
        parsed = parse_label(pdf_path)
        if parsed["low_text"]:
            print(f"[warn] {item['doc_id']} 文本量偏少，可能为扫描件，仍继续但已标记")
        chunks = make_chunks(item["doc_id"], parsed, mode)
        all_chunks.extend(chunks)
        stats.append({
            "doc_id": item["doc_id"],
            "generic_name": item["generic_name"],
            "pages": parsed["page_count"],
            "sections": len(parsed["sections"]),
            "chunks": len(chunks),
            "chars": parsed["total_chars"],
            "low_text": parsed["low_text"],
        })
        print(f"{item['doc_id']}: pages={parsed['page_count']} sections={len(parsed['sections'])} chunks={len(chunks)}")
    texts = [c["text"] for c in all_chunks]
    print(f"embedding {len(texts)} chunks with {embedder.name} ...")
    embeddings = embedder.encode(texts)
    out_dir = PROCESSED_DIR / f"index_{mode}"
    save_index(out_dir, all_chunks, embeddings, embedder.name)
    with open(PROCESSED_DIR / f"stats_{mode}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"saved {out_dir} chunks={len(all_chunks)} dim={embeddings.shape[1] if len(all_chunks) else 0}")
    return len(all_chunks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fixed", "section", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--hash", action="store_true", help="use hashed fallback embedder (debug only)")
    args = ap.parse_args()
    if args.mode in ("fixed", "all"):
        build("fixed", args.limit, args.hash)
    if args.mode in ("section", "all"):
        build("section", args.limit, args.hash)


if __name__ == "__main__":
    main()
