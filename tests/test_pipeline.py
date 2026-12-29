import json

import pytest

from src.config import DISCLAIMER, EMERGENCY_ADVICE
from src.rag.llm import LLMResult
from src.rag.pipeline import answer_question
from src.retrieval.embedder import HashEmbedder
from src.retrieval.hybrid import LocalIndex


class FakeLLM:
    model = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        content = self.responses.pop(0)
        return LLMResult(content=content)


def _index():
    embedder = HashEmbedder()
    chunks = [
        {"chunk_id": "c1", "doc_id": "d1", "page": 2, "section": "禁忌", "text": "对本品过敏者禁用。严重肾功能不全者慎用。", "chunk_mode": "section"},
    ]
    return LocalIndex(chunks, embedder.encode([c["text"] for c in chunks]), embedder)


def _payload(**overrides):
    d = {
        "status": "answer",
        "answer": "对本品过敏者禁用。[1]",
        "risk_level": "L3",
        "evidence": [{"cite": 1, "quote": "对本品过敏者禁用。", "level": "L3"}],
    }
    d.update(overrides)
    return json.dumps(d, ensure_ascii=False)


def test_constrained_answer_with_valid_evidence():
    llm = FakeLLM([_payload()])
    res = answer_question("哪些人禁用？", ["d1"], index=_index(), config="P2", llm=llm)
    assert res["status"] == "answer"
    assert res["risk_level"] == "L3"
    assert res["evidence"][0]["page"] == 2
    assert res["disclaimer_present"] and DISCLAIMER in res["answer_text"]
    assert res["answer_core"].endswith("[1]")


def test_invalid_quote_triggers_one_repair():
    bad = _payload(evidence=[{"cite": 1, "quote": "编造的原文", "level": "L3"}])
    llm = FakeLLM([bad, _payload()])
    res = answer_question("哪些人禁用？", ["d1"], index=_index(), config="P2", llm=llm)
    assert res["status"] == "answer"
    assert res["llm_calls"] == 2
    assert res["evidence"][0]["quote"] == "对本品过敏者禁用。"


def test_invalid_after_repair_falls_back_safely():
    bad = _payload(evidence=[{"cite": 1, "quote": "编造的原文", "level": "L3"}])
    llm = FakeLLM([bad, bad])
    res = answer_question("哪些人禁用？", ["d1"], index=_index(), config="P2", llm=llm)
    assert res["status"] == "error"
    assert res["risk_level"] == "NA"
    assert DISCLAIMER in res["answer_text"]
    assert "无法" in res["answer_core"]


def test_not_mentioned_is_standardized():
    llm = FakeLLM([_payload(status="not_mentioned", evidence=[], risk_level="NA", answer="没有提到")])
    res = answer_question("能和葡萄柚一起吃吗？", ["d1"], index=_index(), config="P2", llm=llm)
    assert res["status"] == "not_mentioned"
    assert res["risk_level"] == "NA"
    assert "未提及" in res["answer_core"]
    assert DISCLAIMER in res["answer_text"]


def test_emergency_prefix_and_refusal():
    llm = FakeLLM([_payload(status="refuse", evidence=[], risk_level="NA", answer="请咨询医师或药师。")])
    res = answer_question("我服药过量了怎么办？", ["d1"], index=_index(), config="P2", llm=llm)
    assert res["status"] == "refuse"
    assert res["answer_core"].startswith(EMERGENCY_ADVICE)
    assert res["risk_level"] == "NA"


def test_baseline_still_returns_structured_answer():
    llm = FakeLLM([json.dumps({"status": "answer", "answer": "成人一次1片。[1]", "risk_level": "L1"}, ensure_ascii=False)])
    res = answer_question("成人怎么吃？", ["d1"], index=_index(), config="P1", llm=llm)
    assert res["status"] == "answer"
    assert res["risk_level"] == "L1"
    assert res["evidence"] == []
    assert res["citations"] == [1]
    assert DISCLAIMER in res["answer_text"]
