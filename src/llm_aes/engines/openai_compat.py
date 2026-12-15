"""OpenAI-compatible / vLLM Chat Completions LLM scoring engine.

Supports:
- `structured_2step` (default): Guided JSON decoding for Step 1 (Role + Effectiveness) and
  Step 2 (Rubric-Anchored Holistic Score + 4 Rubric Traits + Essay-Specific Feedback).
- `single_step`: Compact single-turn JSON protocol (`score_first` / `full` / `score_only`).
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from llm_aes.core.config import Settings
from llm_aes.core.protocol import (
    SYSTEM,
    build_step1_messages,
    build_step2_messages,
    build_user_text,
    parse_by_mode,
    parse_step1_output,
    parse_step2_output,
)
from llm_aes.core.resources import load_rubric
from llm_aes.core.schemas import (
    ArgumentMapOutput,
    RubricEvaluationOutput,
    json_schema_response_format,
)
from llm_aes.engines.base import LLMScoringEngine, PredictionResult


def _peaked_probs(score: int | None) -> list[float]:
    if score is None or not (1 <= score <= 6):
        return [1.0 / 6.0] * 6
    weights = [math.exp(-((k - score) ** 2) / 0.8) for k in range(1, 7)]
    total = sum(weights)
    return [w / total for w in weights]


def check_openai_endpoint(
    base_url: str,
    api_key: str = "",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Ping `GET <base_url>/models` to verify vLLM / OpenAI-compatible connectivity."""
    clean_url = base_url.strip().rstrip("/")
    if not clean_url:
        return {"ok": False, "error": "Base URL is empty.", "models": [], "latency_ms": 0}
    url = f"{clean_url}/models"
    headers = {"Accept": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        data: dict[str, Any] = json.loads(raw)
        models = [str(item.get("id", "")) for item in data.get("data", []) if item.get("id")]
        return {"ok": True, "models": models, "latency_ms": elapsed_ms, "error": ""}
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        return {"ok": False, "models": [], "latency_ms": elapsed_ms, "error": str(exc)}


class OpenAICompatEngine(LLMScoringEngine):
    """LLM engine calling an OpenAI-compatible / vLLM `/chat/completions` endpoint."""

    is_mock = False

    def __init__(self, settings: Settings) -> None:
        self._base_url = (settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
        self._api_key = settings.llm_api_key
        self._model = settings.llm_model
        self._pipeline_mode = settings.pipeline_mode
        self._mode = settings.prompt_mode
        self._timeout = settings.llm_timeout_seconds
        self._temperature = settings.llm_temperature
        self._data_dir = settings.data_dir
        self._rubric_cache: dict[str, Any] | None = None
        mode_tag = (
            "2-step structured"
            if self._pipeline_mode == "structured_2step"
            else f"single-step:{self._mode}"
        )
        self.name = f"vllm/llm:{self._model} ({mode_tag})"

    def _get_rubric(self) -> dict[str, Any]:
        if self._rubric_cache is None:
            self._rubric_cache = load_rubric(self._data_dir)
        return self._rubric_cache

    def _call_chat_completions(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
    ) -> str:
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            # Some OpenAI-compatible servers reject `response_format: json_schema` with 400/422;
            # gracefully retry once without `response_format`.
            if response_format is not None and err.code in (400, 422):
                return self._call_chat_completions(messages, response_format=None)
            raise

        data: dict[str, Any] = json.loads(raw)
        choices = data.get("choices", [])
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        return str(content)

    def _predict_single_step(self, sentences: Sequence[str]) -> PredictionResult:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_user_text(sentences, mode=self._mode)},
        ]
        try:
            content = self._call_chat_completions(messages)
        except Exception:
            return PredictionResult(
                labels=None,
                score=None,
                status="no_json",
                probs=[1.0 / 6.0] * 6,
                simulated_confidence=True,
                rubric_source="rule_based",
            )

        labels, score, status = parse_by_mode(content, len(sentences), mode=self._mode)
        return PredictionResult(
            labels=labels,
            score=score,
            status=status,
            probs=_peaked_probs(score),
            simulated_confidence=True,
            rubric_source="rule_based",
        )

    def _predict_structured_2step(self, sentences: Sequence[str]) -> PredictionResult:
        step1_messages = build_step1_messages(sentences)
        step1_fmt = json_schema_response_format("argument_map", ArgumentMapOutput)
        try:
            step1_raw = self._call_chat_completions(step1_messages, response_format=step1_fmt)
        except Exception:
            return PredictionResult(
                labels=None,
                score=None,
                status="no_json",
                probs=[1.0 / 6.0] * 6,
                simulated_confidence=True,
                rubric_source="rule_based",
            )

        labels, effectiveness, step1_status = parse_step1_output(step1_raw, len(sentences))
        if labels is None or effectiveness is None:
            # Step 1 failed to produce usable labels -> gracefully fall back to compact single-step
            return self._predict_single_step(sentences)

        step2_messages = build_step2_messages(
            sentences,
            labels,
            effectiveness,
            rubric_data=self._get_rubric(),
        )
        step2_fmt = json_schema_response_format("rubric_evaluation", RubricEvaluationOutput)
        try:
            step2_raw = self._call_chat_completions(step2_messages, response_format=step2_fmt)
        except Exception:
            return PredictionResult(
                labels=None,
                score=None,
                status="no_json",
                probs=[1.0 / 6.0] * 6,
                simulated_confidence=True,
                rubric_source="rule_based",
            )

        step2 = parse_step2_output(step2_raw)
        if step2 is None:
            return self._predict_single_step(sentences)

        return PredictionResult(
            labels=labels,
            score=step2.score,
            status=step1_status,
            probs=_peaked_probs(step2.score),
            simulated_confidence=True,
            effectiveness=list(effectiveness),
            llm_rubric=step2.rubric.model_dump(),
            llm_because=step2.because,
            llm_feedback=list(step2.feedback),
            rubric_source="llm",
        )

    def predict(self, sentences: Sequence[str]) -> PredictionResult:
        if self._pipeline_mode == "structured_2step":
            return self._predict_structured_2step(sentences)
        return self._predict_single_step(sentences)
