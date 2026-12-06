"""Pydantic v2 request and response schemas for the Demo Web API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ScoreRequest(BaseModel):
    """Input payload for single-essay Neuro-Symbolic AES scoring & explanation."""

    essay_text: str = Field(..., min_length=1, max_length=25000, description="Student essay text.")
    mode: Literal["auto", "in_domain", "zero_shot_new_prompt", "independent_no_source"] = Field(
        default="auto",
        description="Scoring mode: auto, in_domain (7 ASAP prompts), zero_shot_new_prompt, or independent_no_source.",
    )
    miner_mode: Literal["fast_1fold", "ensemble_5fold"] = Field(
        default="fast_1fold",
        description="Span Miner inference mode: fast_1fold (fold1_best.pt) or ensemble_5fold.",
    )
    prompt_name: str | None = Field(default=None, max_length=300)
    assignment: str | None = Field(default=None, max_length=5000)
    source_text: str | None = Field(default=None, max_length=40000)
    calibration_mode: Literal["MeanPreserving", "QWK"] = Field(default="MeanPreserving")
    top_k_explanations: int = Field(default=8, ge=1, le=20)

    @field_validator("essay_text")
    @classmethod
    def _non_blank_essay(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Bài luận không được để trống.")
        return value


class HealthResponse(BaseModel):
    """Server readiness, hardware, and audited benchmark summary."""

    status: str
    device: str
    available_folds: list[str]
    bundle_version: str
    default_miner_mode: str
    benchmarks: dict[str, Any]


class PromptItem(BaseModel):
    """Metadata and verified source passage for one ASAP 2.0 prompt."""

    prompt_name: str
    grade_level: int
    assignment: str
    source_text: str
    paragraphs: list[str]
    word_count: int


class PromptsResponse(BaseModel):
    """All 7 ASAP 2.0 prompts."""

    prompts: list[PromptItem]


class ScoreResponse(BaseModel):
    """Full scoring, argument span, source fidelity, rubric, and TreeSHAP response."""

    mode: str
    active_scorer: str
    miner_mode: str
    prompt_name: str
    calibration_mode: str
    holistic_score: int
    raw_score: float
    thresholds: list[float]
    confidence: dict[str, Any]
    component_scores: dict[str, float]
    word_count: int
    argument_spans: list[dict[str, Any]]
    role_summary: dict[str, Any]
    rubric_summary: dict[str, Any]
    sentence_analysis: list[dict[str, Any]]
    source_analysis: dict[str, Any]
    top_explanations: list[dict[str, Any]]
    timing_ms: dict[str, float]
    bundle_version: str
