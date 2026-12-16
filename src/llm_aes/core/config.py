"""Runtime configuration for Hybrid (HF Encoder + LLM) and Pure-LLM engines."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

EngineKind = Literal["auto", "openai", "local_lora"]
PromptModeSetting = Literal["full", "score_first", "score_only"]
PipelineMode = Literal["hybrid", "pure_llm_2step", "pure_llm_1step"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "adapter"
DEFAULT_RUNTIME_SETTINGS_PATH = PROJECT_ROOT / ".llm_aes_settings.json"


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings loaded from environment variables and optional runtime overrides."""

    engine: EngineKind = "auto"
    pipeline_mode: PipelineMode = "pure_llm_2step"
    prompt_mode: PromptModeSetting = "score_first"
    # Step 1 HuggingFace Pretrained BIO-15 Argument Miner (used in `hybrid` mode)
    hf_miner_model_id: str = ""
    enable_postprocess: bool = True
    # Step 2 / Pure-LLM OpenAI-compatible API settings (vLLM, Ollama, OpenAI, Gemini, etc.)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_timeout_seconds: float = 90.0
    llm_temperature: float = 0.0
    # Local HuggingFace + LoRA settings (ArguScore T1b)
    argue_base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    argue_adapter_dir: str = ""
    # Static resources (ASAP 2.0 rubric & source texts)
    data_dir: Path = DEFAULT_DATA_DIR

    def has_local_adapter(self) -> bool:
        """Return True if a local LoRA adapter directory with safetensors exists."""
        if not self.argue_adapter_dir:
            return False
        return (Path(self.argue_adapter_dir) / "adapter_model.safetensors").exists()

    def has_openai_config(self) -> bool:
        """Return True if an OpenAI-compatible endpoint is configured."""
        return bool(self.llm_base_url or self.llm_api_key)

    def is_ready(self) -> bool:
        """Return True if a real scoring engine is properly configured."""
        if self.engine == "openai":
            return self.has_openai_config()
        if self.engine == "local_lora":
            return self.has_local_adapter()
        return self.has_openai_config() or self.has_local_adapter()

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize settings for the Web UI with API key masked."""
        return {
            "engine": self.engine,
            "pipeline_mode": self.pipeline_mode,
            "prompt_mode": self.prompt_mode,
            "hf_miner_model_id": self.hf_miner_model_id,
            "enable_postprocess": self.enable_postprocess,
            "llm_base_url": self.llm_base_url,
            "llm_model": self.llm_model,
            "has_api_key": bool(self.llm_api_key),
            "llm_api_key_masked": mask_api_key(self.llm_api_key),
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "configured": self.is_ready(),
        }


def mask_api_key(api_key: str) -> str:
    """Mask an API key for safe display in API responses."""
    if not api_key:
        return ""
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:4]}...{api_key[-4:]}"


def _parse_engine(raw: str) -> EngineKind:
    val = raw.strip().lower()
    if val in ("auto", "openai", "local_lora"):
        return val  # type: ignore[return-value]
    return "auto"


def _parse_pipeline_mode(raw: str) -> PipelineMode:
    val = raw.strip().lower()
    if val in ("hybrid", "pure_llm_2step", "pure_llm_1step"):
        return val  # type: ignore[return-value]
    # Backward compatibility with previous naming
    if val == "structured_2step":
        return "pure_llm_2step"
    if val == "single_step":
        return "pure_llm_1step"
    return "pure_llm_2step"


def _parse_bool(raw: Any, default: bool = True) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _parse_mode(raw: str) -> PromptModeSetting:
    val = raw.strip().lower()
    if val in ("full", "score_first", "score_only"):
        return val  # type: ignore[return-value]
    return "score_first"


_runtime_overrides: dict[str, Any] | None = None


def _load_persisted_overrides(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def update_runtime_settings(
    updates: dict[str, Any],
    persist_path: Path | None = None,
) -> Settings:
    """Apply runtime settings overrides (e.g. from the Web UI) and persist them."""
    global _runtime_overrides
    target_path = persist_path if persist_path is not None else DEFAULT_RUNTIME_SETTINGS_PATH
    current = (
        dict(_runtime_overrides)
        if _runtime_overrides is not None
        else _load_persisted_overrides(target_path)
    )
    allowed_keys = {
        "engine",
        "pipeline_mode",
        "prompt_mode",
        "hf_miner_model_id",
        "enable_postprocess",
        "llm_base_url",
        "llm_model",
        "llm_api_key",
        "llm_timeout_seconds",
    }
    for key, value in updates.items():
        if key in allowed_keys and value is not None:
            current[key] = value
    _runtime_overrides = current
    target_path.write_text(
        json.dumps(current, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return get_settings(persist_path=target_path)


def clear_runtime_settings() -> None:
    """Clear in-memory runtime overrides (used primarily in tests)."""
    global _runtime_overrides
    _runtime_overrides = None


def get_settings(persist_path: Path | None = None) -> Settings:
    """Build Settings from environment variables layered with optional runtime overrides."""
    target_path = persist_path if persist_path is not None else DEFAULT_RUNTIME_SETTINGS_PATH
    adapter_raw = os.environ.get("ARGUE_ADAPTER", "").strip()
    if not adapter_raw and (DEFAULT_ADAPTER_DIR / "adapter_model.safetensors").exists():
        adapter_raw = str(DEFAULT_ADAPTER_DIR)

    timeout_raw = os.environ.get("LLM_TIMEOUT_SECONDS", "90.0")
    try:
        timeout = float(timeout_raw)
    except ValueError:
        timeout = 90.0

    temp_raw = os.environ.get("LLM_TEMPERATURE", "0.0")
    try:
        temperature = float(temp_raw)
    except ValueError:
        temperature = 0.0

    hf_miner = os.environ.get("HF_MINER_MODEL_ID", "").strip()
    default_pipeline = "hybrid" if hf_miner else "pure_llm_2step"
    enable_pp_raw = os.environ.get("ENABLE_POSTPROCESS", "1").strip().lower()
    enable_postprocess = enable_pp_raw not in ("0", "false", "no")

    data_dir_raw = os.environ.get("LLM_AES_DATA_DIR", "").strip()
    data_dir = Path(data_dir_raw) if data_dir_raw else DEFAULT_DATA_DIR

    base = Settings(
        engine=_parse_engine(os.environ.get("LLM_ENGINE", "auto")),
        pipeline_mode=_parse_pipeline_mode(os.environ.get("LLM_PIPELINE_MODE", default_pipeline)),
        prompt_mode=_parse_mode(os.environ.get("LLM_MODE", "score_first")),
        hf_miner_model_id=hf_miner,
        enable_postprocess=enable_postprocess,
        llm_base_url=os.environ.get("LLM_BASE_URL", "").strip(),
        llm_api_key=os.environ.get("LLM_API_KEY", "").strip(),
        llm_model=os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip(),
        llm_timeout_seconds=timeout,
        llm_temperature=temperature,
        argue_base_model=os.environ.get("ARGUE_BASE", "Qwen/Qwen2.5-3B-Instruct").strip(),
        argue_adapter_dir=adapter_raw,
        data_dir=data_dir,
    )

    overrides = (
        _runtime_overrides
        if _runtime_overrides is not None
        else _load_persisted_overrides(target_path)
    )
    if not overrides:
        return base

    return replace(
        base,
        engine=_parse_engine(str(overrides.get("engine", base.engine))),
        pipeline_mode=_parse_pipeline_mode(
            str(overrides.get("pipeline_mode", base.pipeline_mode))
        ),
        prompt_mode=_parse_mode(str(overrides.get("prompt_mode", base.prompt_mode))),
        hf_miner_model_id=str(overrides.get("hf_miner_model_id", base.hf_miner_model_id)).strip(),
        enable_postprocess=_parse_bool(
            overrides.get("enable_postprocess", base.enable_postprocess),
            default=base.enable_postprocess,
        ),
        llm_base_url=str(overrides.get("llm_base_url", base.llm_base_url)).strip(),
        llm_model=str(overrides.get("llm_model", base.llm_model)).strip() or base.llm_model,
        llm_api_key=str(overrides.get("llm_api_key", base.llm_api_key)).strip(),
        llm_timeout_seconds=float(overrides.get("llm_timeout_seconds", base.llm_timeout_seconds)),
    )
