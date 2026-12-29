"""Evidence-constrained risk grading.

The taxonomy is a communication convention for this course project, not a
clinical severity standard.  Levels are derived from the *wording* of the
quoted label text so that absence of evidence can never become "safe".
"""
from __future__ import annotations

import re
from typing import Iterable

LEVEL_ORDER = {"L1": 1, "L2": 2, "L3": 3}
LEVEL_NAMES = {
    "L3": "L3 明确禁忌 / 禁止联用",
    "L2": "L2 慎用 / 需专业评估",
    "L1": "L1 一般注意事项",
    "NA": "NA 未提及 / 无法判断",
}
VALID_LEVELS = ("L3", "L2", "L1", "NA")

_L3 = re.compile(r"禁用|禁止|严禁")
_L2 = re.compile(r"慎用|不宜|避免|在医师.{0,8}指导下|在医生.{0,8}指导下|需调整剂量|调整剂量|应减量|应减少剂量|须减量|谨慎|不推荐")
_UNKNOWN = re.compile(r"尚不明确|尚不清楚|不详|未提及|无法判断")
_CUE_FOR_UNKNOWN = re.compile(r"禁用|禁止|严禁|慎用|不宜|避免|调整剂量|减量")
_INTERACTION_CAUTION = re.compile(r"(增加|升高|延长|增强|降低|减弱).{0,15}(风险|出血|浓度|作用|毒性|不良反应)|(合用|同用|联用).{0,15}(应慎重|需慎重|须慎重|注意)")
_GENERIC_INTERACTION = re.compile(r"如与其他药物同时使用可能会发生药物相互作用|详情请咨询医师或药师")


def normalize_level(value: object, default: str = "NA") -> str:
    if value is None:
        return default
    s = str(value).strip().upper().replace(" ", "")
    for level in VALID_LEVELS:
        if s == level or s.startswith(level):
            return level
    if "未提及" in s or "无法判断" in s or s in {"UNKNOWN", "N/A"}:
        return "NA"
    if "禁忌" in s or "禁止" in s or "禁用" in s:
        return "L3"
    if "慎用" in s:
        return "L2"
    if "注意" in s:
        return "L1"
    return default


def infer_evidence_level(quote: str, section: str = "") -> str:
    """Map one evidence quote to a risk level by its wording."""
    text = re.sub(r"\s+", "", str(quote))
    if not text:
        return "NA"
    if _L3.search(text):
        return "L3"
    if _L2.search(text):
        return "L2"
    # "尚不明确/尚不清楚" alone (or with only unknown cues) is not evidence of
    # safety and must be NA; do not override a clear prohibition/caution above.
    if _UNKNOWN.search(text) and not _CUE_FOR_UNKNOWN.search(text):
        return "NA"
    sec = re.sub(r"\s+", "", str(section))
    if "药物相互作用" in sec:
        # Generic "consult a professional" boilerplate is a notice, not a
        # specific interaction finding.  Any specific co-administration
        # statement is treated as requiring professional evaluation (L2).
        if _GENERIC_INTERACTION.search(text) and not re.search(r"同用|合用|联用|联合使用", text):
            return "L1"
        return "L2"
    if "禁忌" in sec and not _UNKNOWN.search(text):
        # A contraindication section without any explicit cue still signals a
        # warning; but most real quotes include 禁用. Keep L1 conservative.
        return "L1"
    return "L1"


def summarize_levels(levels: Iterable[str]) -> str:
    best = "NA"
    for raw in levels:
        level = normalize_level(raw, default="NA")
        if level not in LEVEL_ORDER:
            continue
        if best == "NA" or LEVEL_ORDER[level] > LEVEL_ORDER[best]:
            best = level
    return best


def is_na(level: str) -> bool:
    return normalize_level(level) == "NA"


EMERGENCY_RE = re.compile(
    r"过量|中毒|严重过敏|过敏性休克|呼吸困难|喉头水肿|意识不清|昏迷|抽搐|大出血|消化道出血|晕厥|休克|胸痛"
)


def has_emergency_signal(text: str) -> bool:
    return bool(EMERGENCY_RE.search(text or ""))
