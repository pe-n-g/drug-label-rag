"""Load versioned prompt templates."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[2] / "configs" / "prompts"


@lru_cache(maxsize=8)
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / name
    return path.read_text(encoding="utf-8").strip()


def system_prompt(kind: str) -> str:
    mapping = {
        "final": "answer_system.txt",
        "baseline": "baseline_system.txt",
        "direct": "direct_system.txt",
    }
    return load_prompt(mapping[kind])
