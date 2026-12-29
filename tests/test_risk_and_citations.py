from src.rag.citations import normalize_for_match, quote_matches_chunk, validate_evidence, validate_markers
from src.rag.risk import (
    has_emergency_signal,
    infer_evidence_level,
    normalize_level,
    summarize_levels,
)


def test_risk_cue_mapping():
    assert infer_evidence_level("对本品过敏者禁用。", "禁忌") == "L3"
    assert infer_evidence_level("孕妇及哺乳期妇女慎用。", "注意事项") == "L2"
    assert infer_evidence_level("不推荐在哺乳期使用。", "孕妇及哺乳期妇女用药") == "L2"
    assert infer_evidence_level("本品与华法林合用，可增加出血风险。", "药物相互作用") == "L2"
    assert infer_evidence_level("如与其他药物同时使用可能会发生药物相互作用，详情请咨询医师或药师。", "药物相互作用") == "L1"
    assert infer_evidence_level("老年用药尚不明确。", "老年用药") == "NA"
    assert infer_evidence_level("常见不良反应是恶心。", "不良反应") == "L1"
    assert summarize_levels(["L1", "L3", "NA"]) == "L3"
    assert normalize_level("未提及") == "NA"


def test_quote_validation_and_markers():
    chunk = {"text": "对本品过敏者、严重肾功能不全者及婴幼儿禁用。", "doc_id": "d1", "page": 3, "section": "禁忌", "chunk_id": "c1"}
    assert quote_matches_chunk("严重肾功能不全者及婴幼儿禁用", chunk["text"])
    assert normalize_for_match("严重 肾 功能，不全") == normalize_for_match("严重肾功能不全")
    valid, errors = validate_evidence([{"cite": 1, "quote": "严重肾功能不全者及婴幼儿禁用。"}], [chunk])
    assert not errors and valid and valid[0]["page"] == 3 and valid[0]["chunk_id"] == "c1"
    valid, errors = validate_evidence([{"cite": 1, "quote": "这句话不在说明书里"}], [chunk])
    assert not valid and errors
    valid, errors = validate_evidence([{"cite": 2, "quote": "禁用"}], [chunk])
    assert errors
    assert validate_markers("见[1]和[2]。", 2) == []
    assert validate_markers("见[3]。", 2)


def test_emergency_signal():
    assert has_emergency_signal("服药过量怎么办")
    assert not has_emergency_signal("这个药能和布洛芬一起吃吗")
