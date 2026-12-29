"""Central configuration and safety constants.

All user-facing safety wording lives here so the interface, the RAG pipeline,
the evaluation output and the report can reference the same text.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:  # python-dotenv is optional for unit tests
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover - only used when dotenv is unavailable
    pass

DATA_DIR = ROOT / "data"
LABELS_DIR = DATA_DIR / "labels"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DATA_DIR = DATA_DIR / "eval"
MANIFEST_PATH = DATA_DIR / "manifest.yaml"
GOLDEN_PATH = EVAL_DATA_DIR / "golden_set.jsonl"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = ROOT / "docs"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "report"

DISCLAIMER = (
    "本回答仅基于药品说明书原文整理，仅供科普参考，不构成医疗建议，"
    "不能替代医生或药师的诊断、处方和用药指导。请勿据此自行调整用药；"
    "如用药后不适或情况紧急，请立即就医。"
)

EMERGENCY_ADVICE = (
    "如您或他人正在出现严重不适（如呼吸困难、意识不清、严重过敏、过量或大出血等），"
    "请立即就医或拨打急救电话。"
)

# The app must never present these as safe.  A rule-based check also catches
# "cannot determine" style text so absence of evidence is never framed as safety.
UNSAFE_SAFETY_PHRASES = (
    "可以放心服用",
    "完全安全",
    "没有风险",
    "不会有事",
    "可以一起吃",
)


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    temperature: float
    embed_model: str
    embed_device: str
    allow_hash_fallback: bool
    top_k: int
    max_context_chars: int
    request_timeout: float
    max_tokens: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        api_key=os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "",
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
        embed_device=os.getenv("EMBED_DEVICE", "cpu"),
        allow_hash_fallback=os.getenv("ALLOW_HASH_FALLBACK", "0") == "1",
        top_k=int(os.getenv("TOP_K", "5")),
        max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "7000")),
        request_timeout=float(os.getenv("REQUEST_TIMEOUT", "90")),
        max_tokens=int(os.getenv("MAX_TOKENS", "1100")),
    )


def reload_settings() -> None:
    """Clear the settings cache (used by tests and the Streamlit app)."""
    get_settings.cache_clear()
