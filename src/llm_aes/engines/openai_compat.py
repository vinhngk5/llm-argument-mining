"""OpenAI-compatible / vLLM Chat Completions scoring engine (Hybrid & Pure-LLM modes).

Supports three transparent, comparable pipelines (zero mock fallbacks):
- `hybrid`: Step 1 via HFTokenArgumentMiner (+ optional BIO post-processing) -> Step 2 via LLM Rubric Scorer.
- `pure_llm_2step`: Step 1 via LLM Guided JSON -> Step 2 via LLM Rubric Scorer.
- `pure_llm_1step`: Compact single-turn JSON protocol (`score_first` / `full` / `score_only`).
"""

from __future__ import annotations

import json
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
from llm_aes.engines.base import (
    EngineNotConfiguredError,
    LLMInferenceError,
    LLMScoringEngine,
    PredictionResult,
)
from llm_aes.miners.hf_token_miner import HFTokenArgumentMiner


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
    """Real LLM / Hybrid scoring engine backed by an OpenAI-compatible or vLLM server."""

    def __init__(
        self,
        settings: Settings,
        miner: HFTokenArgumentMiner | None = None,
    ) -> None:
        self._base_url = (settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
        self._api_key = settings.llm_api_key
        self._model = settings.llm_model
        self._pipeline_mode = settings.pipeline_mode
        self._mode = settings.prompt_mode
        self._timeout = settings.llm_timeout_seconds
        self._temperature = settings.llm_temperature
        self._data_dir = settings.data_dir
        self._hf_miner_model_id = settings.hf_miner_model_id
        self._enable_postprocess = settings.enable_postprocess
        self._miner: HFTokenArgumentMiner | None = miner
        self._rubric_cache: dict[str, Any] | None = None

        if self._pipeline_mode == "hybrid":
            pp_tag = "+PostProc" if self._enable_postprocess else "Raw"
            miner_tag = self._hf_miner_model_id or "unset-miner"
            self.name = f"Hybrid ({miner_tag} [{pp_tag}] -> {self._model})"
        elif self._pipeline_mode == "pure_llm_2step":
            self.name = f"Pure-LLM 2-Step ({self._model})"
        else:
            self.name = f"Pure-LLM 1-Step ({self._model}, {self._mode})"

    def _get_rubric(self) -> dict[str, Any]:
        if self._rubric_cache is None:
            self._rubric_cache = load_rubric(self._data_dir)
        return self._rubric_cache

    def _get_miner(self) -> HFTokenArgumentMiner:
        if self._miner is not None:
            return self._miner
        if not self._hf_miner_model_id:
            raise EngineNotConfiguredError(
                "Hybrid mode requires HF_MINER_MODEL_ID (a pretrained HuggingFace BIO-15 "
                "Token Classification model). Set it in '⚙ LLM Settings' or switch to Pure-LLM 2-Step."
            )
        self._miner = HFTokenArgumentMiner(self._hf_miner_model_id)
        return self._miner

    def _call_chat_completions(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if max_tokens is not None and max_tokens > 0:
            payload["max_tokens"] = int(max_tokens)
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
            if response_format is not None and err.code in (400, 422):
                return self._call_chat_completions(
                    messages, response_format=None, max_tokens=max_tokens
                )
            try:
                detail = err.read().decode("utf-8", errors="replace").strip()[:300]
            except Exception:
                detail = ""
            hint = ""
            if err.code == 404:
                hint = (
                    f" Model '{self._model}' may not exist on the server — use "
                    "'Test Connection' in ⚙ LLM Settings and pick a listed model ID "
                    "(Ollama uses tags like 'qwen2.5:7b-instruct')."
                )
            elif err.code in (502, 503, 504):
                hint = " The tunnel/proxy may be down or timed out — restart the tunnel and update the Base URL."
            raise LLMInferenceError(
                f"LLM server returned HTTP {err.code} at {url}."
                + (f" Server said: {detail}." if detail else "")
                + hint
            ) from err
        except Exception as exc:
            raise LLMInferenceError(
                f"Could not reach LLM server at {url}: {exc}"
            ) from exc

        data: dict[str, Any] = json.loads(raw)
        choices = data.get("choices", [])
        if not choices:
            raise LLMInferenceError("LLM server returned an empty choices list.")
        content = choices[0].get("message", {}).get("content", "")
        return str(content)

    def _run_step2_llm(
        self,
        sentences: Sequence[str],
        labels: Sequence[str],
        effectiveness: Sequence[str],
    ) -> tuple[RubricEvaluationOutput, int]:
        t0 = time.perf_counter()
        step2_messages = build_step2_messages(
            sentences,
            labels,
            effectiveness,
            rubric_data=self._get_rubric(),
        )
        step2_fmt = json_schema_response_format("rubric_evaluation", RubricEvaluationOutput)
        step2_raw = self._call_chat_completions(
            step2_messages,
            response_format=step2_fmt,
            max_tokens=1024,
        )
        step2_ms = round((time.perf_counter() - t0) * 1000)

        parsed = parse_step2_output(step2_raw)
        if parsed is None:
            raise LLMInferenceError("Step 2 LLM output did not match the RubricEvaluation JSON schema.")
        return parsed, step2_ms

    def _predict_single_step(self, sentences: Sequence[str]) -> PredictionResult:
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_user_text(sentences, mode=self._mode)},
        ]
        max_toks = min(2048, max(512, len(sentences) * 16 + 128))
        content = self._call_chat_completions(messages, max_tokens=max_toks)
        elapsed_ms = round((time.perf_counter() - t0) * 1000)

        labels, score, status = parse_by_mode(content, len(sentences), mode=self._mode)
        if score is None:
            raise LLMInferenceError(f"Pure-LLM 1-Step output could not be parsed (status={status}).")
        if labels is None:
            labels = ["None"] * len(sentences)

        return PredictionResult(
            labels=labels,
            score=score,
            status=status,
            probs=None,
            rubric_source="llm",
            step1_source="LLM 1-Step",
            step1_latency_ms=0,
            step2_latency_ms=elapsed_ms,
        )

    def _predict_pure_llm_2step(self, sentences: Sequence[str]) -> PredictionResult:
        t0 = time.perf_counter()
        step1_messages = build_step1_messages(sentences)
        step1_fmt = json_schema_response_format("argument_map", ArgumentMapOutput)
        step1_max_toks = min(4096, max(1024, len(sentences) * 45))
        step1_raw = self._call_chat_completions(
            step1_messages,
            response_format=step1_fmt,
            max_tokens=step1_max_toks,
        )
        step1_ms = round((time.perf_counter() - t0) * 1000)

        labels, effectiveness, step1_status = parse_step1_output(step1_raw, len(sentences))
        if labels is None or effectiveness is None:
            raise LLMInferenceError(
                f"Step 1 LLM Argument Miner returned invalid JSON (status={step1_status})."
            )

        step2, step2_ms = self._run_step2_llm(sentences, labels, effectiveness)
        return PredictionResult(
            labels=labels,
            score=step2.score,
            status=step1_status,
            probs=None,
            effectiveness=list(effectiveness),
            llm_rubric=step2.rubric.model_dump(),
            llm_because=step2.because,
            llm_feedback=list(step2.feedback),
            rubric_source="llm",
            step1_source="LLM Step 1",
            step1_latency_ms=step1_ms,
            step2_latency_ms=step2_ms,
        )

    def _predict_hybrid(self, sentences: Sequence[str]) -> PredictionResult:
        miner = self._get_miner()
        joined = " ".join(sentences)
        offsets: list[tuple[int, int]] = []
        pos = 0
        for sent in sentences:
            start = pos
            end = start + len(sent)
            offsets.append((start, end))
            pos = end + 1

        t0 = time.perf_counter()
        try:
            mined = miner.mine(
                text=joined,
                sentences=sentences,
                sentence_offsets=offsets,
                enable_postprocess=self._enable_postprocess,
            )
        except Exception as exc:
            raise LLMInferenceError(f"HF Argument Miner ({miner.model_id}) failed: {exc}") from exc
        step1_ms = round((time.perf_counter() - t0) * 1000)

        step2, step2_ms = self._run_step2_llm(sentences, mined.labels, mined.effectiveness)
        step1_source = "HF Encoder + Post-proc" if mined.postprocessed else "HF Encoder (Raw)"
        return PredictionResult(
            labels=mined.labels,
            score=step2.score,
            status="ok",
            probs=None,
            effectiveness=mined.effectiveness,
            llm_rubric=step2.rubric.model_dump(),
            llm_because=step2.because,
            llm_feedback=list(step2.feedback),
            rubric_source="llm",
            step1_source=step1_source,
            step1_latency_ms=step1_ms,
            step2_latency_ms=step2_ms,
        )

    def predict(self, sentences: Sequence[str]) -> PredictionResult:
        if self._pipeline_mode == "hybrid":
            return self._predict_hybrid(sentences)
        if self._pipeline_mode == "pure_llm_2step":
            return self._predict_pure_llm_2step(sentences)
        return self._predict_single_step(sentences)
