"""Offline mocked unit tests for `llm_aes.core.llm_client` (zero network/server required)."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from llm_aes.core.config import LLMProvider, LLMSettings
from llm_aes.core.llm_client import ChatMessage, LLMClient


@pytest.mark.parametrize(
    "provider", ["ollama", "llama_cpp", "vllm", "openai_compatible"]
)
async def test_mocked_complete_across_backends(provider: LLMProvider) -> None:
    """Provider-agnostic completion sends deterministic parameters and captures full payload."""
    captured: list[dict[str, Any]] = []
    secret = "sk-remote-secret" if provider == "openai_compatible" else ""

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": body,
            }
        )
        return httpx2.Response(
            200,
            json={
                "id": "chatcmpl-mock-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"holistic_score": 4}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 14,
                    "total_tokens": 134,
                },
            },
        )

    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider=provider,
        base_url="http://mock-llm.local/v1",
        model="slm-test-q4",
        api_key=secret,
    )
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        response = await client.complete(
            [
                ChatMessage(role="system", content="Score essay."),
                {"role": "user", "content": "Student essay text."},
            ],
            response_format={"type": "json_object"},
        )

    assert len(captured) == 1
    req = captured[0]
    assert req["url"] == "http://mock-llm.local/v1/chat/completions"
    expected_token = secret if secret else "local-no-key-required"
    assert req["auth"] == f"Bearer {expected_token}"
    assert req["body"]["model"] == "slm-test-q4"
    assert req["body"]["temperature"] == 0.0
    assert req["body"]["top_p"] == 1.0
    assert req["body"]["seed"] == 42
    assert req["body"]["response_format"] == {"type": "json_object"}

    assert response.provider == provider
    assert response.model_id == "slm-test-q4"
    assert response.raw_output == '{"holistic_score": 4}'
    assert response.finish_reason == "stop"
    assert response.usage.prompt_tokens == 120
    assert response.usage.completion_tokens == 14
    assert response.usage.total_tokens == 134
    assert response.latency_ms >= 0.0


async def test_health_check_success_and_configured_model_presence() -> None:
    """`health_check()` lists available models and verifies whether `LLM_MODEL` is present."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/models")
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "qwen2.5:3b-instruct-q4_K_M", "object": "model"},
                    {"id": "llama3.2:3b", "object": "model"},
                ],
            },
        )

    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider="ollama",
        model="qwen2.5:3b-instruct-q4_K_M",
    )
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        health = await client.health_check()

    assert health.ok is True
    assert health.provider == "ollama"
    assert health.available_models == ["qwen2.5:3b-instruct-q4_K_M", "llama3.2:3b"]
    assert health.configured_model_present is True
    assert health.error is None


async def test_health_check_handles_connection_failure_cleanly() -> None:
    """Connection errors return `ok=False` without throwing or leaking secrets."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("Connection refused", request=request)

    secret = "sk-should-never-appear-in-error"
    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai_compatible",
        base_url="http://127.0.0.1:19999/v1",
        model="test-model",
        api_key=secret,
        max_retries=0,
    )
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        health = await client.health_check()

    assert health.ok is False
    assert health.error is not None
    assert secret not in health.error
    assert health.available_models == []


async def test_complete_rejects_missing_model_configuration() -> None:
    """Calling `complete()` without `LLM_MODEL` or explicit `model` raises `ValueError`."""
    settings = LLMSettings(_env_file=None, provider="ollama")  # type: ignore[call-arg]
    async with (
        httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda req: httpx2.Response(200, json={}))
        ) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        with pytest.raises(ValueError, match="LLM_MODEL"):
            await client.complete([{"role": "user", "content": "Hello"}])
