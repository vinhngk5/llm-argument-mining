"""Pydantic v2 structured output schemas for AES conditions `E1`-`E5` (`ADR-004`, `ADR-005`).

Epistemic boundary:
    - Official ASAP 2.0 provides ONLY `holistic_score` (`1`-`6` integers) and the
      verbatim `Holistic Rating Form` (`rubric.json`).
    - `StructuredAnalyticEvaluation` (`E4`/`E5`) and `ArgumentAnalysis` (`E5`) are
      **PROPOSED** qualitative analytical structures; numeric subscores (`1`-`6`)
      are strictly prohibited because no official ground-truth subscores exist.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

from llm_aes.argument_mining.schemas import ArgumentAnalysis

ConditionName = Literal["E1", "E2", "E3", "E4", "E5"]
ALL_CONDITIONS: tuple[ConditionName, ...] = ("E1", "E2", "E3", "E4", "E5")

OFFICIAL_FACET_IDS: tuple[str, ...] = (
    "point_of_view_and_critical_thinking",
    "source_evidence_and_reasoning",
    "organization_and_coherence",
    "language_facility_and_style",
    "grammar_usage_and_mechanics",
)

_NUMERIC_SUBSCORE_ONLY_RE = re.compile(r"^\s*\d+(?:\.\d+)?(?:\s*/\s*6)?\s*$")


class ScoreOnlyOutput(BaseModel):
    """Structured JSON output for `E1`, `E2`, and `E3` (`holistic_score` + rationale)."""

    model_config = ConfigDict(extra="forbid")

    holistic_score: StrictInt = Field(
        ge=1,
        le=6,
        description="Integer holistic score strictly on the official ASAP 2.0 scale (1..6).",
    )
    brief_rationale: StrictStr = Field(
        default="",
        description="Brief holistic justification grounded in the official rubric.",
    )


class StructuredAnalyticEvaluation(BaseModel):
    """PROPOSED qualitative rubric evaluation across the 5 official facets (NO numeric subscores)."""

    model_config = ConfigDict(extra="forbid")

    point_of_view_and_critical_thinking: StrictStr = Field(
        min_length=1,
        description="Qualitative assessment of point of view development and critical thinking.",
    )
    source_evidence_and_reasoning: StrictStr = Field(
        min_length=1,
        description="Qualitative assessment of examples, reasons, and source-text evidence.",
    )
    organization_and_coherence: StrictStr = Field(
        min_length=1,
        description="Qualitative assessment of organization, focus, coherence, and idea progression.",
    )
    language_facility_and_style: StrictStr = Field(
        min_length=1,
        description="Qualitative assessment of vocabulary variety/accuracy and sentence variety.",
    )
    grammar_usage_and_mechanics: StrictStr = Field(
        min_length=1,
        description="Qualitative assessment of errors in grammar, usage, and mechanics.",
    )

    @field_validator("*", mode="after")
    @classmethod
    def _reject_blank_or_numeric_subscore(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError(
                "Qualitative facet evaluation must not be whitespace-only."
            )
        if _NUMERIC_SUBSCORE_ONLY_RE.fullmatch(stripped):
            raise ValueError(
                "Numeric subscores are forbidden per ADR-004; provide qualitative evaluation text only."
            )
        return value


class StructuredAnalyticOutput(BaseModel):
    """Structured JSON output for `E4`: qualitative 5-facet evaluation + `holistic_score`."""

    model_config = ConfigDict(extra="forbid")

    analytic_evaluation: StructuredAnalyticEvaluation
    holistic_score: StrictInt = Field(
        ge=1,
        le=6,
        description="Integer holistic score strictly on the official ASAP 2.0 scale (1..6).",
    )


class ArgumentMiningGradingOutput(BaseModel):
    """Structured JSON output for `E5`: Argument Mining + qualitative 5-facet evaluation + `holistic_score`."""

    model_config = ConfigDict(extra="forbid")

    argument_analysis: ArgumentAnalysis
    analytic_evaluation: StructuredAnalyticEvaluation
    holistic_score: StrictInt = Field(
        ge=1,
        le=6,
        description="Integer holistic score strictly on the official ASAP 2.0 scale (1..6).",
    )


ScoringOutputModel = (
    ScoreOnlyOutput | StructuredAnalyticOutput | ArgumentMiningGradingOutput
)

CONDITION_OUTPUT_MODELS: dict[
    ConditionName,
    type[ScoreOnlyOutput]
    | type[StructuredAnalyticOutput]
    | type[ArgumentMiningGradingOutput],
] = {
    "E1": ScoreOnlyOutput,
    "E2": ScoreOnlyOutput,
    "E3": ScoreOnlyOutput,
    "E4": StructuredAnalyticOutput,
    "E5": ArgumentMiningGradingOutput,
}


def condition_response_format(condition: ConditionName) -> dict[str, Any]:
    """Return OpenAI-compatible JSON Schema `response_format` for condition `E1`-`E5`."""
    model_cls = CONDITION_OUTPUT_MODELS[condition]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": model_cls.__name__,
            "strict": False,
            "schema": model_cls.model_json_schema(),
        },
    }
