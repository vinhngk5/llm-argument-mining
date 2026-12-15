"""Runtime configuration for LLM scoring engines and web server."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

EngineKind = Literal["auto", "mock", "openai", "local_lora"]
PromptModeSetting = Literal["full", "score_first", "score_only"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "adapter"


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    engine: EngineKind = "auto"
    prompt_mode: PromptModeSetting = "score_first"
    # OpenAI-compatible API settings (vLLM, Ollama, OpenAI, Gemini OpenAI endpoint, etc.)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_timeout_seconds: float = 60.0
    llm_temperature: float = 0.0
    # Local HuggingFace + LoRA settings (ArguScore T1b)
    argue_base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    argue_adapter_dir: str = ""
    force_mock: bool = False
    # Static resources (ASAP 2.0 rubric & source texts)
    data_dir: Path = DEFAULT_DATA_DIR

    def has_local_adapter(self) -> bool:
        """Return True if a local LoRA adapter directory with safetensors exists."""
        if self.force_mock or not self.argue_adapter_dir:
            return False
        return (Path(self.argue_adapter_dir) / "adapter_model.safetensors").exists()

    def has_openai_config(self) -> bool:
        """Return True if an OpenAI-compatible endpoint is configured."""
        return bool(self.llm_base_url or self.llm_api_key)


def _parse_engine(raw: str) -> EngineKind:
    val = raw.strip().lower()
    if val in ("auto", "mock", "openai", "local_lora"):
        return val  # type: ignore[return-value]
    return "auto"


def _parse_mode(raw: str) -> PromptModeSetting:
    val = raw.strip().lower()
    if val in ("full", "score_first", "score_only"):
        return val  # type: ignore[return-value]
    return "score_first"


def get_settings() -> Settings:
    """Build Settings from current environment variables."""
    force_mock = os.environ.get("ARGUE_MOCK", "").strip() == "1"
    adapter_raw = os.environ.get("ARGUE_ADAPTER", "").strip()
    if not adapter_raw and (DEFAULT_ADAPTER_DIR / "adapter_model.safetensors").exists():
        adapter_raw = str(DEFAULT_ADAPTER_DIR)

    timeout_raw = os.environ.get("LLM_TIMEOUT_SECONDS", "60.0")
    try:
        timeout = float(timeout_raw)
    except ValueError:
        timeout = 60.0

    temp_raw = os.environ.get("LLM_TEMPERATURE", "0.0")
    try:
        temperature = float(temp_raw)
    except ValueError:
        temperature = 0.0

    data_dir_raw = os.environ.get("LLM_AES_DATA_DIR", "").strip()
    data_dir = Path(data_dir_raw) if data_dir_raw else DEFAULT_DATA_DIR

    return Settings(
        engine=_parse_engine(os.environ.get("LLM_ENGINE", "auto")),
        prompt_mode=_parse_mode(os.environ.get("LLM_MODE", "score_first")),
        llm_base_url=os.environ.get("LLM_BASE_URL", "").strip(),
        llm_api_key=os.environ.get("LLM_API_KEY", "").strip(),
        llm_model=os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip(),
        llm_timeout_seconds=timeout,
        llm_temperature=temperature,
        argue_base_model=os.environ.get("ARGUE_BASE", "Qwen/Qwen2.5-3B-Instruct").strip(),
        argue_adapter_dir=adapter_raw,
        force_mock=force_mock,
        data_dir=data_dir,
    )
