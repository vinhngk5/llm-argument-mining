"""Application and LLM backend configuration loaded via Pydantic Settings."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "llama_cpp", "vllm", "openai_compatible"]

DEFAULT_BASE_URLS: dict[LLMProvider, str] = {
    "ollama": "http://localhost:11434/v1",
    "llama_cpp": "http://localhost:8000/v1",
    "vllm": "http://localhost:8000/v1",
    "openai_compatible": "https://api.openai.com/v1",
}


class LLMSettings(BaseSettings):
    """Provider-agnostic LLM inference configuration loaded from `.env` and env vars.

    Extra environment variables (such as Docker Compose ports or Hugging Face tokens)
    are ignored so `.env` can hold both server and client configuration safely.
    """

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider: LLMProvider = "ollama"
    base_url: str | None = None
    model: str = ""
    api_key: SecretStr = Field(default=SecretStr(""))
    quantization: str | None = None

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=2048, ge=1)
    max_model_len: int = Field(default=8192, ge=256)
    concurrency: int = Field(default=2, ge=1)
    seed: int | None = 42
    timeout_s: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)

    @field_validator("base_url", "quantization", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model", mode="before")
    @classmethod
    def _strip_model(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    def resolved_base_url(self) -> str:
        """Return normalized OpenAI-compatible base URL without trailing slash."""
        url = (
            self.base_url
            if self.base_url is not None
            else DEFAULT_BASE_URLS[self.provider]
        )
        return url.rstrip("/")

    def require_model(self) -> str:
        """Return configured model ID or raise a clear configuration error."""
        if not self.model:
            raise ValueError(
                "LLM_MODEL is not configured. Set LLM_MODEL in `.env` or environment "
                "variables before running inference; model names are never hardcoded."
            )
        return self.model

    def resolve_api_key(self) -> str:
        """Return API key for OpenAI SDK initialization.

        Local inference backends (`ollama`, `llama_cpp`, `vllm`) do not require a
        secret key and fall back to a non-empty local placeholder expected by the SDK.
        """
        raw = self.api_key.get_secret_value().strip()
        if raw:
            return raw
        if self.provider == "openai_compatible":
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER='openai_compatible'."
            )
        return "local-no-key-required"

    def to_manifest_metadata(self) -> dict[str, Any]:
        """Return sanitized runtime metadata for `outputs/runs/<run_id>/manifest.json`."""
        return {
            "llm_provider": self.provider,
            "model_id": self.model or None,
            "quantization": self.quantization,
            "context_length": self.max_model_len,
            "base_url": self.resolved_base_url(),
            "inference_config": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens": self.max_tokens,
                "seed": self.seed,
                "concurrency": self.concurrency,
                "timeout_s": self.timeout_s,
                "max_retries": self.max_retries,
            },
        }


def get_settings() -> LLMSettings:
    """Load fresh `LLMSettings` from environment variables and `.env`."""
    return LLMSettings()
