"""Strict Pydantic v2 structured output parser enforcing `ADR-005`.

Important:
    - Never uses free-form regex to guess or recover a numeric score from invalid JSON.
    - Never imputes Official Train median scores on parse failure; returns
      `parse_status="failed"` with `holistic_score=None`.
"""

from __future__ import annotations

from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from llm_aes.scoring.schemas import (
    CONDITION_OUTPUT_MODELS,
    ConditionName,
)

ParseStatus = Literal["ok", "failed"]


class ParseResult(BaseModel):
    """Structured parse outcome for a single LLM completion under `E1`-`E5`."""

    model_config = ConfigDict(frozen=True)

    ok: bool
    parse_status: ParseStatus
    holistic_score: int | None = None
    parsed_payload: dict[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None


def extract_json_candidate(raw_output: str) -> str:
    """Strip optional Markdown code fences or isolate the outermost balanced JSON object."""
    text = raw_output.strip()
    if not text:
        return ""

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


def parse_structured_output(
    raw_output: str,
    condition: ConditionName,
) -> ParseResult:
    """Validate raw LLM output strictly against the Pydantic v2 schema for `condition`."""
    candidate = extract_json_candidate(raw_output)
    if not candidate:
        return ParseResult(
            ok=False,
            parse_status="failed",
            holistic_score=None,
            parsed_payload=None,
            error_type="EmptyOutputError",
            error_message="Model returned empty output.",
        )

    model_cls = CONDITION_OUTPUT_MODELS[condition]
    try:
        validated = model_cls.model_validate_json(candidate)
    except ValidationError as exc:
        return ParseResult(
            ok=False,
            parse_status="failed",
            holistic_score=None,
            parsed_payload=None,
            error_type="ValidationError",
            error_message=str(exc),
        )
    except Exception as exc:
        return ParseResult(
            ok=False,
            parse_status="failed",
            holistic_score=None,
            parsed_payload=None,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    payload = validated.model_dump()
    score = cast(int, payload["holistic_score"])
    return ParseResult(
        ok=True,
        parse_status="ok",
        holistic_score=score,
        parsed_payload=payload,
    )
