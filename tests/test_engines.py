"""Unit tests for LLM engine selection, MockEngine, and OpenAICompatEngine."""

from __future__ import annotations

import pytest

from llm_aes.core.config import Settings
from llm_aes.engines.base import create_engine, reset_engine
from llm_aes.engines.mock_engine import MockEngine
from llm_aes.engines.openai_compat import OpenAICompatEngine


def test_create_engine_defaults_to_mock_when_unconfigured() -> None:
    reset_engine()
    eng = create_engine(Settings(engine="auto"))
    assert isinstance(eng, MockEngine)
    assert eng.is_mock is True


def test_create_engine_selects_openai_when_configured() -> None:
    cfg = Settings(
        engine="auto",
        llm_base_url="http://localhost:8000/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    eng = create_engine(cfg)
    assert isinstance(eng, OpenAICompatEngine)
    assert eng.is_mock is False
    assert "Qwen/Qwen2.5-7B-Instruct" in eng.name


def test_mock_engine_predict_returns_valid_distribution() -> None:
    sentences = [
        "Should schools require uniforms?",
        "I believe school uniforms improve focus and reduce peer pressure.",
        "For example, studies show fewer dress-code disruptions.",
        "Some people argue uniforms limit self-expression.",
        "However, students can still express themselves through clubs and arts.",
        "In conclusion, uniforms bring clear benefits to schools.",
    ]
    res = MockEngine().predict(sentences)
    assert res.status == "ok"
    assert res.score is not None and 1 <= res.score <= 6
    assert res.labels is not None and len(res.labels) == len(sentences)
    assert len(res.probs) == 6
    assert pytest.approx(sum(res.probs), abs=1e-6) == 1.0


def test_openai_compat_engine_parses_mocked_response(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        engine="openai",
        llm_base_url="http://localhost:8000/v1",
        llm_model="test-llm",
        prompt_mode="score_first",
    )
    eng = OpenAICompatEngine(cfg)

    def _fake_call(_messages: list[dict[str, str]]) -> str:
        return '{"score": 5, "labels": "1:PO 2:EV 3:CS"}'

    monkeypatch.setattr(eng, "_call_chat_completions", _fake_call)
    res = eng.predict(["Thesis here.", "For example, data shows this.", "In conclusion, yes."])
    assert res.status == "ok"
    assert res.score == 5
    assert res.labels == ["Position", "Evidence", "Concluding Statement"]
    assert pytest.approx(sum(res.probs), abs=1e-6) == 1.0
