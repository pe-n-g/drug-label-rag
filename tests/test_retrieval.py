from pathlib import Path
import shutil

from src.retrieval.embedder import HashEmbedder
from src.retrieval.hybrid import LocalIndex, rrf_fuse
from src.retrieval.store import load_index, save_index


def _chunks():
    return [
        {"chunk_id": "a", "doc_id": "d1", "page": 1, "section": "禁忌", "text": "对本品过敏者禁用。", "chunk_mode": "section"},
        {"chunk_id": "b", "doc_id": "d1", "page": 2, "section": "用法用量", "text": "成人一次1片，一日3次。", "chunk_mode": "section"},
        {"chunk_id": "c", "doc_id": "d2", "page": 1, "section": "禁忌", "text": "严重肾功能不全者禁用。", "chunk_mode": "section"},
    ]


def test_rrf_fuse():
    fused = rrf_fuse([[1, 2, 3], [2, 1, 3]], k=60)
    assert set(fused) == {1, 2, 3}
    assert abs(fused[1] - (1 / 61 + 1 / 62)) < 1e-9


def test_hybrid_retrieval_filters_docs():
    embedder = HashEmbedder()
    chunks = _chunks()
    idx = LocalIndex(chunks, embedder.encode([c["text"] for c in chunks]), embedder)
    out = idx.retrieve("哪些人禁用？", doc_ids=["d2"], top_k=5)
    assert out
    assert all(c["doc_id"] == "d2" for c in out)
    assert out[0]["chunk_id"] == "c"
    out_all = idx.retrieve("过敏者禁用", top_k=3)
    assert len(out_all) == 3
    assert all("rrf_score" in c for c in out_all)


def test_index_roundtrip():
    embedder = HashEmbedder()
    chunks = _chunks()
    emb = embedder.encode([c["text"] for c in chunks])
    base = Path(__file__).resolve().parents[1] / "data" / "_test_index_roundtrip"
    if base.exists():
        shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    save_index(base, chunks, emb, embedder.name)
    idx = load_index(base, embedder)
    assert len(idx.chunks) == len(chunks)
    assert idx.embeddings.shape == emb.shape
    assert idx.retrieve("过敏者禁用", top_k=2)
    shutil.rmtree(base, ignore_errors=True)
