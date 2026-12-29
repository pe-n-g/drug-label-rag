"""Manifest helpers."""
from __future__ import annotations

from functools import lru_cache

import yaml

from src.config import MANIFEST_PATH


@lru_cache(maxsize=1)
def load_manifest() -> tuple[dict, ...]:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return tuple(data["labels"])


@lru_cache(maxsize=1)
def label_map() -> dict[str, dict]:
    return {item["doc_id"]: item for item in load_manifest()}


_UPLOADED_NAMES: dict[str, str] = {}


def register_uploaded_label(doc_id: str, name: str) -> None:
    """Make an uploaded PDF's display name visible to the pipeline."""
    _UPLOADED_NAMES[doc_id] = name


def display_name(doc_id: str) -> str:
    if doc_id in _UPLOADED_NAMES:
        return _UPLOADED_NAMES[doc_id]
    item = label_map().get(doc_id)
    return item["generic_name"] if item else doc_id
