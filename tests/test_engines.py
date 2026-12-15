"""Unit tests for LLM engine selection, MockEngine, and OpenAICompatEngine (1-step & 2-step)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_aes.analysis.service import analyze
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


def test_mock_engine_predict_returns_effectiveness_and_valid_distribution() -> None:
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
    assert res.effectiveness is not None and len(res.effectiveness) == len(sentences)
    assert res.rubric_source == "rule_based"
    assert len(res.probs) == 6
    assert pytest.approx(sum(res.probs), abs=1e-6) == 1.0


def test_openai_compat_engine_single_step(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        engine="openai",
        pipeline_mode="single_step",
        llm_base_url="http://localhost:8000/v1",
        llm_model="test-llm",
        prompt_mode="score_first",
    )
    eng = OpenAICompatEngine(cfg)

    def _fake_call(
        _messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
    ) -> str:
        assert response_format is None
        return '{"score": 5, "labels": "1:PO 2:EV 3:CS"}'

    monkeypatch.setattr(eng, "_call_chat_completions", _fake_call)
    res = eng.predict(["Thesis here.", "For example, data shows this.", "In conclusion, yes."])
    assert res.status == "ok"
    assert res.score == 5
    assert res.labels == ["Position", "Evidence", "Concluding Statement"]
    assert res.rubric_source == "rule_based"
    assert pytest.approx(sum(res.probs), abs=1e-6) == 1.0


def test_openai_compat_engine_structured_2step(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        engine="openai",
        pipeline_mode="structured_2step",
        llm_base_url="http://localhost:8000/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    eng = OpenAICompatEngine(cfg)
    calls: list[dict[str, Any] | None] = []

    def _fake_call(
        _messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
    ) -> str:
        calls.append(response_format)
        if len(calls) == 1:
            return json.dumps(
                {
                    "sentences": [
                        {"id": 1, "role": "Position", "effectiveness": "Effective"},
                        {"id": 2, "role": "Evidence", "effectiveness": "Adequate"},
                        {"id": 3, "role": "Concluding Statement", "effectiveness": "Effective"},
                    ]
                }
            )
        return json.dumps(
            {
                "score": 5,
                "rubric": {"content": 5, "organization": 5, "language": 4, "argument": 5},
                "because": "Sentence [1] states a clear position supported by [2] and closed in [3].",
                "feedback": ["Expand the example in [2] with concrete numbers."],
            }
        )

    monkeypatch.setattr(eng, "_call_chat_completions", _fake_call)
    essay = (
        "School uniforms should be adopted because they reduce distractions and promote focus in class. "
        "For example, many districts observed calmer classrooms after adopting a simple dress code. "
        "In conclusion, uniforms support a fairer and more productive learning environment for all students."
    )
    out = analyze(essay, target=200, engine=eng)
    assert len(calls) == 2
    assert calls[0] is not None and calls[0]["type"] == "json_schema"
    assert calls[1] is not None and calls[1]["type"] == "json_schema"
    assert out["score"] == 5
    assert out["rubric_source"] == "llm"
    assert out["rubric"] == {"content": 5, "organization": 5, "language": 4, "argument": 5}
    assert out["sentences"][0]["effectiveness"] == "Effective"
    assert out["effectiveness_counts"]["Effective"] == 2
    assert "Sentence [1]" in out["reasoning"]["because"]
    assert out["feedback"] == ["Expand the example in [2] with concrete numbers."]
