"""Hybrid BM25 + dense retrieval fused with Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

from typing import Any

import jieba
import logging
jieba.setLogLevel(logging.ERROR)


def tokenize_zh(text: str) -> list[str]:
    """Chinese word tokenisation.  Keep CJK/alphanumeric tokens; lower-case Latin."""
    tokens = []
    for tok in jieba.lcut(str(text)):
        tok = tok.strip().lower()
        if not tok:
            continue
        if any(ch.isalnum() for ch in tok):
            tokens.append(tok)
    return tokens


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class LocalIndex:
    """An in-memory chunk + embedding index with optional doc filtering."""

    def __init__(self, chunks: list[dict[str, Any]], embeddings, embedder):
        import numpy as np

        self.chunks = list(chunks)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.embedder = embedder
        if len(self.chunks) != len(self.embeddings):
            raise ValueError("chunks 与 embeddings 数量不一致")

    def retrieve(
        self,
        query: str,
        doc_ids: list[str] | None = None,
        top_k: int = 5,
        use_dense: bool = True,
        use_bm25: bool = True,
        rrf_k: int = 60,
        candidate_pool: int = 40,
    ) -> list[dict[str, Any]]:
        import numpy as np
        from rank_bm25 import BM25Okapi

        if not self.chunks:
            return []
        if doc_ids is not None:
            doc_set = set(doc_ids)
            indices = [i for i, c in enumerate(self.chunks) if c.get("doc_id") in doc_set]
        else:
            indices = list(range(len(self.chunks)))
        if not indices:
            return []

        rankings: list[list[int]] = []
        dense_scores: dict[int, float] = {}
        bm25_scores: dict[int, float] = {}
        rank_lookup: dict[str, list[int]] = {}

        if use_dense:
            q = self.embedder.encode([query], is_query=True)[0]
            sims = self.embeddings[indices] @ q
            order = sorted(range(len(indices)), key=lambda j: float(sims[j]), reverse=True)
            ranking = [indices[j] for j in order[: min(len(order), max(candidate_pool, top_k))]]
            rankings.append(ranking)
            rank_lookup["dense"] = ranking
            for j, idx in enumerate(indices):
                dense_scores[idx] = float(sims[j])

        if use_bm25:
            corpus = [tokenize_zh(self.chunks[i].get("text", "")) for i in indices]
            # BM25Okapi divides by average document length; guard empty corpus.
            if any(corpus):
                bm25 = BM25Okapi(corpus)
                q_tokens = tokenize_zh(query)
                scores = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(indices))
            else:
                scores = np.zeros(len(indices))
            order = sorted(
                [j for j in range(len(indices)) if float(scores[j]) > 0],
                key=lambda j: float(scores[j]),
                reverse=True,
            )
            ranking = [indices[j] for j in order[: min(len(order), max(candidate_pool, top_k))]]
            rankings.append(ranking)
            rank_lookup["bm25"] = ranking
            for j, idx in enumerate(indices):
                bm25_scores[idx] = float(scores[j])

        if not rankings:
            return []
        fused = rrf_fuse(rankings, k=rrf_k)
        # Result ranking by fused score; tie-break by dense similarity then BM25.
        sorted_idx = sorted(
            fused.keys(),
            key=lambda i: (fused[i], dense_scores.get(i, -1e9), bm25_scores.get(i, 0.0)),
            reverse=True,
        )
        out = []
        for idx in sorted_idx[:top_k]:
            item = dict(self.chunks[idx])
            item["dense_score"] = dense_scores.get(idx)
            item["bm25_score"] = bm25_scores.get(idx)
            item["rrf_score"] = fused.get(idx, 0.0)
            out.append(item)
        return out
