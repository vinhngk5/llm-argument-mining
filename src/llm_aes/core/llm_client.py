"""Provider-agnostic OpenAI-compatible async LLM client (ADR-001)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Literal, cast

import httpx2
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field

from llm_aes.core.config import LLMProvider, LLMSettings

ChatRole = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Single chat message sent to an OpenAI-compatible completion endpoint."""

    model_config = ConfigDict(frozen=True)

    role: ChatRole
    content: str


class TokenUsage(BaseModel):
    """Token consumption reported by the backend, if available."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMResponse(BaseModel):
    """Auditable completion payload captured prior to JSON schema parsing."""

    model_config = ConfigDict(frozen=True)

    provider: LLMProvider
    model_id: str
    raw_output: str
    finish_reason: str | None = None
    latency_ms: float = Field(ge=0.0)
    usage: TokenUsage = Field(default_factory=TokenUsage)


class HealthCheckResult(BaseModel):
    """Structured backend connectivity status returned by `LLMClient.health_check`."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    provider: LLMProvider
    base_url: str
    available_models: list[str] = Field(default_factory=list)
    configured_model_present: bool | None = None
    latency_ms: float = Field(ge=0.0)
    error: str | None = None


class ProviderCapabilities(BaseModel):
    """Known OpenAI-compatible endpoint feature flags per backend."""

    model_config = ConfigDict(frozen=True)

    supports_json_schema: bool
    supports_json_object: bool
    supports_seed: bool


PROVIDER_CAPABILITIES: dict[LLMProvider, ProviderCapabilities] = {
    "ollama": ProviderCapabilities(
        supports_json_schema=True,
        supports_json_object=True,
        supports_seed=True,
    ),
    "llama_cpp": ProviderCapabilities(
        supports_json_schema=True,
        supports_json_object=True,
        supports_seed=True,
    ),
    "vllm": ProviderCapabilities(
        supports_json_schema=True,
        supports_json_object=True,
        supports_seed=True,
    ),
    "openai_compatible": ProviderCapabilities(
        supports_json_schema=True,
        supports_json_object=True,
        supports_seed=True,
    ),
}


def _normalize_messages(
    messages: Sequence[ChatMessage | Mapping[str, str]],
) -> list[ChatCompletionMessageParam]:
    normalized: list[ChatCompletionMessageParam] = []
    for msg in messages:
        if isinstance(msg, ChatMessage):
            payload = {"role": msg.role, "content": msg.content}
        else:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            payload = {"role": role, "content": content}
        normalized.append(cast(ChatCompletionMessageParam, payload))
    return normalized


class LLMClient:
    """Async OpenAI-compatible client supporting Ollama, llama.cpp, vLLM, and remote APIs."""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self._owns_http_client = http_client is None
        self._client = AsyncOpenAI(
            base_url=settings.resolved_base_url(),
            api_key=settings.resolve_api_key(),
            timeout=settings.timeout_s,
            max_retries=settings.max_retries,
            http_client=http_client,
        )

    @classmethod
    def from_settings(cls, settings: LLMSettings | None = None) -> LLMClient:
        """Construct a client from explicit settings or load defaults from `.env`."""
        return cls(settings or LLMSettings())

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return backend capability flags for the configured provider."""
        return PROVIDER_CAPABILITIES[self.settings.provider]

    async def aclose(self) -> None:
        """Close underlying network client resources cleanly."""
        await self._client.close()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def _prepare_response_format(
        self,
        response_format: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        if response_format is None:
            return None
        fmt_type = response_format.get("type")
        if fmt_type == "json_schema" and not self.capabilities.supports_json_schema:
            if self.capabilities.supports_json_object:
                return {"type": "json_object"}
            return None
        if fmt_type == "json_object" and not self.capabilities.supports_json_object:
            return None
        return dict(response_format)

    async def health_check(self) -> HealthCheckResult:
        """Verify reachability of the configured OpenAI-compatible `/models` endpoint."""
        started = time.perf_counter()
        base_url = self.settings.resolved_base_url()
        try:
            page = await self._client.models.list()
            model_ids = [item.id for item in page.data]
            configured_present: bool | None = None
            if self.settings.model:
                configured_present = self.settings.model in model_ids
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return HealthCheckResult(
                ok=True,
                provider=self.settings.provider,
                base_url=base_url,
                available_models=model_ids,
                configured_model_present=configured_present,
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return HealthCheckResult(
                ok=False,
                provider=self.settings.provider,
                base_url=base_url,
                latency_ms=elapsed_ms,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def complete(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        response_format: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Execute one chat completion request with deterministic configuration defaults."""
        target_model = (
            model.strip() if model is not None else self.settings.require_model()
        )
        if not target_model:
            raise ValueError("Target model identifier must be a non-empty string.")

        eff_temp = self.settings.temperature if temperature is None else temperature
        eff_top_p = self.settings.top_p if top_p is None else top_p
        eff_max_tokens = self.settings.max_tokens if max_tokens is None else max_tokens
        eff_seed = self.settings.seed if seed is None else seed
        eff_format = self._prepare_response_format(response_format)

        request_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": _normalize_messages(messages),
            "temperature": eff_temp,
            "top_p": eff_top_p,
            "max_tokens": eff_max_tokens,
        }
        if eff_seed is not None and self.capabilities.supports_seed:
            request_kwargs["seed"] = eff_seed
        if eff_format is not None:
            request_kwargs["response_format"] = eff_format

        started = time.perf_counter()
        completion = await self._client.chat.completions.create(**request_kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        choice = completion.choices[0]
        raw_output = choice.message.content or ""
        usage = TokenUsage()
        if completion.usage is not None:
            usage = TokenUsage(
                prompt_tokens=completion.usage.prompt_tokens,
                completion_tokens=completion.usage.completion_tokens,
                total_tokens=completion.usage.total_tokens,
            )

        return LLMResponse(
            provider=self.settings.provider,
            model_id=completion.model or target_model,
            raw_output=raw_output,
            finish_reason=choice.finish_reason,
            latency_ms=elapsed_ms,
            usage=usage,
        )
