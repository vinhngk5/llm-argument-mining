"""Loaders for ASAP 2.0 rubric and source texts used by LLM prompting workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_aes.core.config import DEFAULT_DATA_DIR


def load_rubric(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Load `rubric.json` from the processed data directory."""
    path = data_dir / "rubric.json"
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_source_texts(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Load `source_texts.json` from the processed data directory."""
    path = data_dir / "source_texts.json"
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
