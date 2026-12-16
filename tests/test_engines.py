"""Unit tests for Hybrid & Pure-LLM engines (zero heuristic-mock fallback)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest

from llm_aes.analysis.service import analyze
from llm_aes.core.config import Settings
from llm_aes.engines.base import (
    EngineNotConfiguredError,
    LLMInferenceError,
    create_engine,
    reset_engine,
)
from llm_aes.engines.openai_compat import OpenAICompatEngine
from llm_aes.miners.hf_token_miner import MinerResult


class _StubHFMiner:
    """Test-only stub mimicking HFTokenArgumentMiner without downloading weights."""

    model_id = "stub/deberta-bio15"

    def mine(
        self,
        text: str,
        sentences: Sequence[str],
        sentence_offsets: Sequence[tuple[int, int]],
        enable_postprocess: bool = True,
    ) -> MinerResult:
        labels = ["Position", "Evidence", "Concluding Statement"][: len(sentences)]
        return MinerResult(
            labels=labels,
            effectiveness=["None"] * len(labels),
            confidences=[0.95] * len(labels),
            spans=[],
            model_id=self.model_id,
            postprocessed=enable_postprocess,
        )


def test_create_engine_raises_when_unconfigured() -> None:
    reset_engine()
    with pytest.raises(EngineNotConfiguredError):
        create_engine(Settings(engine="auto"))


def test_create_engine_selects_openai_when_configured() -> None:
    cfg = Settings(
        engine="auto",
        pipeline_mode="pure_llm_2step",
        llm_base_url="http://localhost:8000/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    eng = create_engine(cfg)
    assert isinstance(eng, OpenAICompatEngine)
    assert "Qwen/Qwen2.5-7B-Instruct" in eng.name


def test_openai_compat_engine_pure_llm_1step(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        engine="openai",
        pipeline_mode="pure_llm_1step",
        llm_base_url="http://localhost:8000/v1",
        llm_model="test-llm",
        prompt_mode="score_first",
    )
    eng = OpenAICompatEngine(cfg)

    def _fake_call(
        _messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        assert response_format is None
        assert max_tokens is not None and max_tokens >= 512
        return '{"score": 5, "labels": "1:PO 2:EV 3:CS"}'

    monkeypatch.setattr(eng, "_call_chat_completions", _fake_call)
    res = eng.predict(["Thesis here.", "For example, data shows this.", "In conclusion, yes."])
    assert res.status == "ok"
    assert res.score == 5
    assert res.labels == ["Position", "Evidence", "Concluding Statement"]
    assert res.probs is None
    assert res.rubric_source == "llm"
    assert res.step1_source == "LLM 1-Step"

    # Calling analyze() on a 1-step engine (no LLM rubric/feedback) must raise instead of falling back to rules
    essay = (
        "School uniforms should be adopted because they reduce distractions and promote focus in class. "
        "For example, many districts observed calmer classrooms after adopting a simple dress code. "
        "In conclusion, uniforms support a fairer and more productive learning environment for all students."
    )
    with pytest.raises(LLMInferenceError, match="rule-based fallback is disabled"):
        analyze(essay, target=200, engine=eng)


def test_openai_compat_engine_pure_llm_2step(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        engine="openai",
        pipeline_mode="pure_llm_2step",
        llm_base_url="http://localhost:8000/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    eng = OpenAICompatEngine(cfg)
    calls: list[dict[str, Any] | None] = []

    def _fake_call(
        _messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        calls.append(response_format)
        assert max_tokens is not None and max_tokens >= 1024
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
    assert out["score"] == 5
    assert out["step1_source"] == "LLM Step 1"
    assert out["rubric_source"] == "llm"
    assert out["confidence"] is None
    assert out["rubric"] == {"content": 5, "organization": 5, "language": 4, "argument": 5}
    assert out["sentences"][0]["effectiveness"] == "Effective"
    assert out["effectiveness_counts"]["Effective"] == 2
    assert "Sentence [1]" in out["reasoning"]["because"]


def test_openai_compat_engine_hybrid_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        engine="openai",
        pipeline_mode="hybrid",
        hf_miner_model_id="stub/deberta-bio15",
        enable_postprocess=True,
        llm_base_url="http://localhost:8000/v1",
        llm_model="Qwen/Qwen2.5-7B-Instruct",
    )
    eng = OpenAICompatEngine(cfg, miner=_StubHFMiner())  # type: ignore[arg-type]

    def _fake_step2(
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        assert response_format is not None and response_format["type"] == "json_schema"
        assert max_tokens == 1024
        # Hybrid mode has effectiveness="None"; prompt must render "(Position)" without "| None"
        assert "[1] (Position)" in messages[1]["content"]
        assert "| None" not in messages[1]["content"]
        return json.dumps(
            {
                "score": 4,
                "rubric": {"content": 4, "organization": 5, "language": 4, "argument": 4},
                "because": "Hybrid Step 1 identified a clear position [1] and evidence [2].",
                "feedback": ["Add a counterclaim and rebuttal to reach score 5."],
            }
        )

    monkeypatch.setattr(eng, "_call_chat_completions", _fake_step2)
    essay = (
        "School uniforms should be adopted because they reduce distractions and promote focus in class. "
        "For example, many districts observed calmer classrooms after adopting a simple dress code. "
        "In conclusion, uniforms support a fairer and more productive learning environment for all students."
    )
    out = analyze(essay, target=200, engine=eng)
    assert out["score"] == 4
    assert out["step1_source"] == "HF Encoder + Post-proc"
    assert out["rubric_source"] == "llm"
    assert out["confidence"] is None
    assert "latency" in out and out["latency"]["total_ms"] >= 0
    # Single Evidence sentence must be reported truthfully in reasoning.found (no hidden >=2 rule)
    found_labels = {item["label"] for item in out["reasoning"]["found"]}
    assert "Evidence" in found_labels


def test_analyze_rejects_empty_llm_feedback_without_rule_fallback() -> None:
    from llm_aes.engines.base import LLMScoringEngine, PredictionResult

    class _EmptyFeedbackEngine(LLMScoringEngine):
        name = "Test-Empty-Feedback"

        def predict(self, sentences: Sequence[str]) -> PredictionResult:
            return PredictionResult(
                labels=["Position"] * len(sentences),
                score=4,
                status="ok",
                probs=None,
                effectiveness=["Adequate"] * len(sentences),
                llm_rubric={"content": 4, "organization": 4, "language": 4, "argument": 4},
                llm_because="Valid explanation.",
                llm_feedback=[],
                rubric_source="llm",
                step1_source="LLM Step 1",
            )

    essay = (
        "School uniforms should be adopted because they reduce distractions and promote focus in class. "
        "For example, many districts observed calmer classrooms after adopting a simple dress code. "
        "In conclusion, uniforms support a fairer and more productive learning environment for all students."
    )
    with pytest.raises(LLMInferenceError, match="did not return LLM feedback"):
        analyze(essay, target=200, engine=_EmptyFeedbackEngine())
