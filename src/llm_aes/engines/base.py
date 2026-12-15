"""LLM scoring engine abstractions and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from llm_aes.core.config import Settings, get_settings
from llm_aes.core.protocol import ParseStatus

RubricSource = Literal["llm", "rule_based"]


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Structured output returned by any LLM scoring engine."""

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


class LLMScoringEngine(ABC):
    """Base interface for all LLM-based essay scoring & argument mining engines."""

    name: str
    is_mock: bool = False

    @abstractmethod
    def predict(self, sentences: Sequence[str]) -> PredictionResult:
        """Predict sentence-level argument roles, effectiveness, rubric, and 1-6 holistic score."""


_cached_engine: LLMScoringEngine | None = None


def create_engine(settings: Settings | None = None) -> LLMScoringEngine:
    """Instantiate an LLM scoring engine according to runtime settings."""
    from llm_aes.engines.local_llm import LocalLoRAEngine
    from llm_aes.engines.mock_engine import MockEngine
    from llm_aes.engines.openai_compat import OpenAICompatEngine

    cfg = settings or get_settings()

    if cfg.force_mock or cfg.engine == "mock":
        return MockEngine()
    if cfg.engine == "openai":
        return OpenAICompatEngine(cfg)
    if cfg.engine == "local_lora":
        return LocalLoRAEngine(cfg)

    # Auto-selection priority: OpenAI-compatible API -> local LoRA adapter -> MockEngine
    if cfg.has_openai_config():
        return OpenAICompatEngine(cfg)
    if cfg.has_local_adapter():
        return LocalLoRAEngine(cfg)
    return MockEngine()


def get_engine(settings: Settings | None = None) -> LLMScoringEngine:
    """Return the process-wide cached scoring engine (creating it lazily)."""
    global _cached_engine
    if _cached_engine is None:
        _cached_engine = create_engine(settings)
    return _cached_engine


def reset_engine() -> None:
    """Clear the cached engine (useful in tests or when switching runtime settings)."""
    global _cached_engine
    _cached_engine = None
