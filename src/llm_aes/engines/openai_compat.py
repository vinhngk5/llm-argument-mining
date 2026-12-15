"""OpenAI-compatible Chat Completions LLM scoring engine.

Works with vLLM, Ollama, OpenAI, Gemini OpenAI-compatible endpoints, or any
server implementing `POST /v1/chat/completions`.
"""

from __future__ import annotations

import json
import math
import urllib.request
from collections.abc import Sequence
from typing import Any

from llm_aes.core.config import Settings
from llm_aes.core.protocol import SYSTEM, build_user_text, parse_by_mode
from llm_aes.engines.base import LLMScoringEngine, PredictionResult


def _peaked_probs(score: int | None) -> list[float]:
    if score is None or not (1 <= score <= 6):
        return [1.0 / 6.0] * 6
    weights = [math.exp(-((k - score) ** 2) / 0.8) for k in range(1, 7)]
    total = sum(weights)
    return [w / total for w in weights]


class OpenAICompatEngine(LLMScoringEngine):
    """LLM engine calling an OpenAI-compatible `/chat/completions` endpoint."""

    is_mock = False

    def __init__(self, settings: Settings) -> None:
        self._base_url = (settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
        self._api_key = settings.llm_api_key
        self._model = settings.llm_model
        self._mode = settings.prompt_mode
        self._timeout = settings.llm_timeout_seconds
        self._temperature = settings.llm_temperature
        self.name = f"llm-api:{self._model} ({self._mode})"

    def _call_chat_completions(self, messages: list[dict[str, str]]) -> str:
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            raw = resp.read().decode("utf-8")
        data: dict[str, Any] = json.loads(raw)
        choices = data.get("choices", [])
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        return str(content)

    def predict(self, sentences: Sequence[str]) -> PredictionResult:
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
            )

        labels, score, status = parse_by_mode(content, len(sentences), mode=self._mode)
        return PredictionResult(
            labels=labels,
            score=score,
            status=status,
            probs=_peaked_probs(score),
            simulated_confidence=True,
        )
