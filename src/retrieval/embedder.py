"""Local text embedders.

Default: BAAI/bge-small-zh-v1.5 through sentence-transformers (CPU).
Offline/tests: a deterministic hashed character n-gram embedder.  The hashed
embedder is a genuine dense vector baseline, not a mock, but it is not the
model reported in the main experiment.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np

from src.config import get_settings


class HashEmbedder:
    name = "hash-char-ngram-512"
    dimension = 512

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            clean = re.sub(r"\s+", "", str(text))
            grams: list[str] = []
            for n in (2, 3, 4):
                grams.extend(clean[j:j + n] for j in range(max(0, len(clean) - n + 1)))
            if not grams:
                grams = [clean or "空"]
            for g in grams:
                digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                out[i, h % self.dimension] += 1.0 if (h >> 63) & 1 else -1.0
            norm = float(np.linalg.norm(out[i]))
            if norm > 0:
                out[i] /= norm
        return out


class BgeEmbedder:
    name = "bge-small-zh-v1.5"

    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        try:
            self.dimension = int(self.model.get_sentence_embedding_dimension())
        except Exception:
            self.dimension = 512
        self.query_prefix = "为这个句子生成表示以用于检索相关文章："

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query:
            texts = [self.query_prefix + str(t) for t in texts]
        emb = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(emb, dtype=np.float32)


@lru_cache(maxsize=4)
def get_embedder(force_hash: bool = False):
    """Return a cached embedder; falls back only when explicitly allowed."""
    settings = get_settings()
    if force_hash or settings.embed_model.lower() in {"hash", "hash-512", "hash-char-ngram-512"}:
        return HashEmbedder()
    try:
        return BgeEmbedder(settings.embed_model, settings.embed_device)
    except Exception as exc:
        if settings.allow_hash_fallback:
            print(f"[warn] BGE 嵌入模型不可用，已回退哈希嵌入：{exc}")
            return HashEmbedder()
        raise RuntimeError(
            "无法加载嵌入模型。请检查网络/模型缓存，或在 .env 中设置 "
            "EMBED_MODEL=BAAI/bge-small-zh-v1.5；开发调试可临时设置 "
            "ALLOW_HASH_FALLBACK=1 使用哈希嵌入。原始错误：" + repr(exc)
        ) from exc
