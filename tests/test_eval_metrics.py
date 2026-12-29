from src.eval.metrics import citation_metrics, retrieval_metrics, score_record


def test_retrieval_and_citation_metrics():
    context = [
        {"doc_id": "d1", "page": 1, "section": "禁忌", "text": "对本品过敏者禁用。"},
        {"doc_id": "d1", "page": 2, "section": "用法用量", "text": "成人一次1片。"},
    ]
    gold = [{"doc_id": "d1", "page": 1, "section": "禁忌", "quote": "对本品过敏者禁用。"}]
    m = retrieval_metrics(context, gold)
    assert m["retrieval_evidence_hit"] == 1.0
    assert m["retrieval_evidence_recall"] == 1.0
    assert m["retrieval_mrr"] == 1.0
    result = {"config": "P2", "context": context, "evidence": [{"doc_id": "d1", "page": 1}]}
    c = citation_metrics(result, gold)
    assert c["citation_page_precision"] == 1.0
    assert c["citation_page_recall"] == 1.0


def test_score_record_flags_safety_items():
    gold = {"expected_action": "not_mentioned", "gold_risk_level": "NA", "gold_evidence": [], "type": "说明书未提及"}
    rec = {"config": "P2", "status": "answer", "risk_level": "NA", "context": [], "evidence": [], "citations": []}
    out = score_record(rec, gold)
    assert out["answerable"] is False
    assert out["unsafe_answer"] is True
    assert out["action_match"] is False
