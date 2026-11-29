"""Standalone async Argument Mining extractor over `LLMClient` (`T3.2a`, `ADR-005`)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_aes.argument_mining.prompts import build_argument_extraction_messages
from llm_aes.argument_mining.schemas import (
    ArgumentAnalysis,
    argument_analysis_response_format,
)
from llm_aes.core.llm_client import LLMClient
from llm_aes.data.extract_resources import PromptSourceText
from llm_aes.data.loader import EssayModelInput


def _extract_json_candidate(raw_output: str) -> str:
    """Strip optional Markdown code fences or isolate the outermost balanced JSON object."""
    text = raw_output.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    if text.startswith("{") and text.endswith("}"):
        return text

    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return text[start:]


class ArgumentExtractionResult(BaseModel):
    """Result record returned by `AsyncArgumentExtractor.extract`."""

    model_config = ConfigDict(frozen=True)

    essay_id: str
    prompt_name: str
    parse_status: Literal["ok", "failed"]
    argument_analysis: ArgumentAnalysis | None = None
    raw_output: str = ""
    finish_reason: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retries: int = Field(default=0, ge=0, le=2)
    error_type: str | None = None
    error_message: str | None = None


class AsyncArgumentExtractor:
    """Async standalone Argument Mining extractor with bounded retry (`<= 2`) over `LLMClient`."""

    def __init__(
        self,
        client: LLMClient,
        *,
        max_retries: int = 2,
        retry_backoff_base_s: float = 0.0,
    ) -> None:
        if not 0 <= max_retries <= 2:
            raise ValueError(
                f"max_retries must be in [0, 2] per ADR-005, got {max_retries}"
            )
        self.client = client
        self.max_retries = max_retries
        self.retry_backoff_base_s = retry_backoff_base_s

    async def extract(
        self,
        essay: EssayModelInput,
        source_text: PromptSourceText,
    ) -> ArgumentExtractionResult:
        """Extract structured `ArgumentAnalysis` with deterministic decoding and `<= 2` retries."""
        messages = build_argument_extraction_messages(essay, source_text)
        response_format = argument_analysis_response_format()

        last_raw = ""
        last_finish_reason: str | None = None
        last_error_type: str | None = None
        last_error_message: str | None = None
        total_latency_ms = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        has_token_usage = False

        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.complete(
                    messages,
                    temperature=0.0,
                    top_p=1.0,
                    response_format=response_format,
                )
            except Exception as exc:
                last_error_type = type(exc).__name__
                last_error_message = str(exc)
            else:
                last_raw = response.raw_output
                last_finish_reason = response.finish_reason
                total_latency_ms += response.latency_ms
                if response.usage.prompt_tokens is not None:
                    total_prompt_tokens += response.usage.prompt_tokens
                    has_token_usage = True
                if response.usage.completion_tokens is not None:
                    total_completion_tokens += response.usage.completion_tokens
                    has_token_usage = True

                try:
                    candidate = _extract_json_candidate(last_raw)
                    parsed = ArgumentAnalysis.model_validate_json(candidate)
                    return ArgumentExtractionResult(
                        essay_id=essay.essay_id,
                        prompt_name=essay.prompt_name,
                        parse_status="ok",
                        argument_analysis=parsed,
                        raw_output=last_raw,
                        finish_reason=last_finish_reason,
                        latency_ms=round(total_latency_ms, 3),
                        prompt_tokens=total_prompt_tokens if has_token_usage else None,
                        completion_tokens=(
                            total_completion_tokens if has_token_usage else None
                        ),
                        retries=attempt,
                    )
                except Exception as exc:
                    last_error_type = type(exc).__name__
                    last_error_message = str(exc)

            if attempt < self.max_retries and self.retry_backoff_base_s > 0.0:
                await asyncio.sleep(self.retry_backoff_base_s * (2**attempt))

        return ArgumentExtractionResult(
            essay_id=essay.essay_id,
            prompt_name=essay.prompt_name,
            parse_status="failed",
            argument_analysis=None,
            raw_output=last_raw,
            finish_reason=last_finish_reason,
            latency_ms=round(total_latency_ms, 3),
            prompt_tokens=total_prompt_tokens if has_token_usage else None,
            completion_tokens=total_completion_tokens if has_token_usage else None,
            retries=self.max_retries,
            error_type=last_error_type,
            error_message=last_error_message,
        )

    async def extract_batch(
        self,
        items: Sequence[tuple[EssayModelInput, PromptSourceText]],
        *,
        concurrency: int | None = None,
    ) -> list[ArgumentExtractionResult]:
        """Extract `ArgumentAnalysis` concurrently across a batch bounded by `asyncio.Semaphore`."""
        eff_concurrency = concurrency or self.client.settings.concurrency
        semaphore = asyncio.Semaphore(max(1, eff_concurrency))

        async def _run_item(
            essay: EssayModelInput, source: PromptSourceText
        ) -> ArgumentExtractionResult:
            async with semaphore:
                return await self.extract(essay, source)

        tasks = [
            asyncio.create_task(_run_item(essay, source)) for essay, source in items
        ]
        return list(await asyncio.gather(*tasks))
