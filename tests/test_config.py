"""Unit tests for `llm_aes.core.config`."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_aes.core.config import (
    DEFAULT_BASE_URLS,
    LLMProvider,
    LLMSettings,
    get_settings,
)


def test_defaults_local_first_without_hardcoded_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Default configuration targets Ollama deterministically with no hardcoded model."""
    for var in (
        "LLM_PROVIDER",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_API_KEY",
        "LLM_QUANTIZATION",
        "LLM_TEMPERATURE",
        "LLM_TOP_P",
        "LLM_SEED",
        "LLM_MAX_RETRIES",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)

    settings = get_settings()
    assert settings.provider == "ollama"
    assert settings.resolved_base_url() == DEFAULT_BASE_URLS["ollama"]
    assert settings.model == ""
    assert settings.temperature == 0.0
    assert settings.top_p == 1.0
    assert settings.seed == 42
    assert settings.max_retries == 2
    assert settings.resolve_api_key() == "local-no-key-required"

    with pytest.raises(ValueError, match="LLM_MODEL"):
        settings.require_model()


def test_loads_dotenv_ignoring_server_keys_and_redacts_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Loading `.env` ignores Compose variables and keeps `LLM_API_KEY` out of logs/manifests."""
    for var in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    env_file = tmp_path / ".env"
    secret = "sk-test-super-secret-value-999"
    env_file.write_text(
        "\n".join(
            [
                "LLM_PORT=8000",
                "LLAMA_THREADS=4",
                "HF_TOKEN=hf-ignored-by-llm-settings",
                "LLM_PROVIDER=openai_compatible",
                "LLM_BASE_URL=https://example.invalid/v1/",
                "LLM_MODEL=qwen-local-pilot",
                f"LLM_API_KEY={secret}",
                "LLM_QUANTIZATION=Q4_K_M",
            ]
        ),
        encoding="utf-8",
    )

    settings = LLMSettings(_env_file=env_file)  # type: ignore[call-arg]
    assert settings.provider == "openai_compatible"
    assert settings.resolved_base_url() == "https://example.invalid/v1"
    assert settings.require_model() == "qwen-local-pilot"
    assert settings.resolve_api_key() == secret

    assert secret not in repr(settings)
    assert secret not in str(settings)
    manifest = settings.to_manifest_metadata()
    assert secret not in str(manifest)
    assert manifest["llm_provider"] == "openai_compatible"
    assert manifest["model_id"] == "qwen-local-pilot"
    assert manifest["quantization"] == "Q4_K_M"
    assert manifest["context_length"] == 8192
    assert manifest["inference_config"]["temperature"] == 0.0


@pytest.mark.parametrize(
    ("provider", "expected_url"),
    [
        ("ollama", "http://localhost:11434/v1"),
        ("llama_cpp", "http://localhost:8000/v1"),
        ("vllm", "http://localhost:8000/v1"),
    ],
)
def test_provider_switching_uses_expected_default_urls(
    provider: LLMProvider, expected_url: str
) -> None:
    """Switching `LLM_PROVIDER` switches base URLs without code edits."""
    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider=provider,
        model="pilot-slm",
    )
    assert settings.resolved_base_url() == expected_url
    assert settings.resolve_api_key() == "local-no-key-required"


def test_remote_provider_requires_non_empty_api_key() -> None:
    """`openai_compatible` fails loudly if no API key is configured."""
    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai_compatible",
        model="remote-model",
    )
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        settings.resolve_api_key()
