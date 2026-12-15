"""LLM scoring engine abstractions, error types, and factory (no mock scoring)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from llm_aes.core.config import Settings, get_settings
from llm_aes.core.protocol import ParseStatus

RubricSource = Literal["llm", "rule_based"]


class EngineNotConfiguredError(RuntimeError):
    """Raised when no real LLM/vLLM server or local LoRA adapter is configured."""


class LLMInferenceError(RuntimeError):
    """Raised when the configured LLM or argument miner fails to produce a valid result."""


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Structured output returned by any real scoring engine."""

    labels: list[str] | None
    score: int | None
    status: ParseStatus
    probs: list[float]
    simulated_confidence: bool = False
    effectiveness: list[str] | None = None
    llm_rubric: dict[str, int] | None = None
    llm_because: str | None = None
    llm_feedback: list[str] | None = None
    rubric_source: RubricSource = "rule_based"
    step1_source: str = ""
    step1_latency_ms: int = 0
    step2_latency_ms: int = 0


class LLMScoringEngine(ABC):
    """Base interface for all LLM and Hybrid (Encoder + LLM) essay scoring engines."""

    name: str

    @abstractmethod
    def predict(self, sentences: Sequence[str]) -> PredictionResult:
        """Predict sentence-level argument roles, effectiveness, rubric, and 1-6 holistic score."""


_cached_engine: LLMScoringEngine | None = None


def create_engine(settings: Settings | None = None) -> LLMScoringEngine:
    """Instantiate a real scoring engine or raise EngineNotConfiguredError."""
    from llm_aes.engines.local_llm import LocalLoRAEngine
    from llm_aes.engines.openai_compat import OpenAICompatEngine

    cfg = settings or get_settings()

    if cfg.engine == "openai":
        if not cfg.has_openai_config():
            raise EngineNotConfiguredError(
                "No vLLM / OpenAI-compatible server URL or API key configured. "
                "Open '⚙ LLM Settings' to connect your vLLM server."
            )
        return OpenAICompatEngine(cfg)

    if cfg.engine == "local_lora":
        if not cfg.has_local_adapter():
            raise EngineNotConfiguredError(
                "Local LoRA adapter not found. Place adapter_model.safetensors in ./adapter "
                "or switch to vLLM / OpenAI-compatible Server in '⚙ LLM Settings'."
            )
        return LocalLoRAEngine(cfg)

    # Auto-selection priority: OpenAI-compatible API -> local LoRA adapter -> explicit 503 error
    if cfg.has_openai_config():
        return OpenAICompatEngine(cfg)
    if cfg.has_local_adapter():
        return LocalLoRAEngine(cfg)

    raise EngineNotConfiguredError(
        "LLM server is not configured. Open '⚙ LLM Settings' and enter your vLLM Base URL "
        "(e.g., from Colab GPU tunnel or GPU server)."
    )


def get_engine(settings: Settings | None = None) -> LLMScoringEngine:
    """Return the process-wide cached scoring engine (creating it lazily)."""
    global _cached_engine
    if _cached_engine is None:
        _cached_engine = create_engine(settings)
    return _cached_engine


def try_get_engine(settings: Settings | None = None) -> LLMScoringEngine | None:
    """Return the active engine if configured, or None without raising."""
    try:
        return get_engine(settings)
    except EngineNotConfiguredError:
        return None


def reset_engine() -> None:
    """Clear the cached engine (useful in tests or when switching runtime settings)."""
    global _cached_engine
    _cached_engine = None
