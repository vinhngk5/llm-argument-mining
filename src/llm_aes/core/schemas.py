"""Pydantic schemas and JSON Schema builders for Multi-step Structured LLM Scoring."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RoleLabel = Literal[
    "Lead",
    "Position",
    "Claim",
    "Counterclaim",
    "Rebuttal",
    "Evidence",
    "Concluding Statement",
    "None",
]

EffectivenessLabel = Literal["Ineffective", "Adequate", "Effective", "None"]

EFFECTIVENESS_LEVELS: tuple[EffectivenessLabel, ...] = (
    "Effective",
    "Adequate",
    "Ineffective",
    "None",
)


class SentenceAnnotation(BaseModel):
    """Argument role and effectiveness rating for a single numbered sentence."""

    id: int = Field(..., ge=1, description="1-based sentence index.")
    role: RoleLabel = Field(..., description="PERSUADE argument role label.")
    effectiveness: EffectivenessLabel = Field(
        ...,
        description="Argument effectiveness level ('Effective', 'Adequate', 'Ineffective', or 'None').",
    )


class ArgumentMapOutput(BaseModel):
    """Step 1 structured output: sentence-level argument roles and effectiveness."""

    sentences: list[SentenceAnnotation] = Field(
        ...,
        description="Ordered list of sentence annotations covering every numbered sentence.",
    )


class RubricScores(BaseModel):
    """Four 1-6 analytical rubric ratings scored directly by the LLM."""

    content: int = Field(..., ge=1, le=6)
    organization: int = Field(..., ge=1, le=6)
    language: int = Field(..., ge=1, le=6)
    argument: int = Field(..., ge=1, le=6)


class RubricEvaluationOutput(BaseModel):
    """Step 2 structured output: rationale first (CoT), then holistic score, 4 rubric bars, and tips."""

    because: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description="Concise 1-2 sentence explanation tying the score to specific sentence numbers.",
    )
    score: int = Field(..., ge=1, le=6, description="Holistic ASAP 2.0 score from 1 to 6.")
    rubric: RubricScores
    feedback: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Concrete, actionable improvement tips citing specific sentences or ideas.",
    )


def json_schema_response_format(name: str, model: type[BaseModel]) -> dict[str, Any]:
    """Build OpenAI / vLLM `response_format` payload for Guided JSON decoding."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": model.model_json_schema(),
        },
    }
