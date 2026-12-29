"""Persist and reload a LocalIndex on disk."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.retrieval.hybrid import LocalIndex


def save_index(index_dir: str | Path, chunks: list[dict[str, Any]], embeddings, embed_name: str) -> None:
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(index_dir / "embeddings.npy", np.asarray(embeddings, dtype=np.float32))
    meta = {
        "chunk_count": len(chunks),
        "embedding_dim": int(np.asarray(embeddings).shape[1]) if len(chunks) else 0,
        "embed_name": embed_name,
    }
    with open(index_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_index(index_dir: str | Path, embedder) -> LocalIndex:
    index_dir = Path(index_dir)
    chunks = []
    with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    embeddings = np.load(index_dir / "embeddings.npy")
    return LocalIndex(chunks, embeddings, embedder)
