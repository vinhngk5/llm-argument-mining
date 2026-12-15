"""LLM scoring engine implementations and factory."""

from llm_aes.engines.base import (
    LLMScoringEngine,
    PredictionResult,
    create_engine,
    get_engine,
    reset_engine,
)
from llm_aes.engines.local_llm import LocalLoRAEngine
from llm_aes.engines.mock_engine import MockEngine
from llm_aes.engines.openai_compat import OpenAICompatEngine

__all__ = [
    "LLMScoringEngine",
    "LocalLoRAEngine",
    "MockEngine",
    "OpenAICompatEngine",
    "PredictionResult",
    "create_engine",
    "get_engine",
    "reset_engine",
]
