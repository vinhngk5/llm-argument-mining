"""PROPOSED Pydantic v2 schemas for structured Argument Mining (`ADR-004`, `AC-07`).

Notice (`AGENTS.md` §4 / `docs/05_RUBRIC_SPECIFICATION.md`):
    ASAP 2.0 does NOT contain human gold-standard annotations for claims,
    evidence, reasoning links, or counterarguments. All schemas in this module
    are **PROPOSED** analytical structures (`T3.1a`) and must never be treated
    as official ASAP 2.0 ground truth. Numeric subscores are strictly forbidden.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

EvidenceGroundingLabel = Literal[
    "accurate_and_attributed",
    "accurate_unattributed",
    "paraphrased_distorted",
    "unsupported_or_fabricated",
    "pure_copy_without_synthesis",
]

ReasoningQualityLabel = Literal[
    "strong_warrant",
    "partial_warrant",
    "missing_or_disconnected",
]

CounterclaimStatus = Literal[
    "present_addressed",
    "mentioned_only",
    "absent",
]


class CentralClaim(BaseModel):
    """PROPOSED representation of the essay's main thesis/position."""

    model_config = ConfigDict(extra="forbid")

    summary: StrictStr = Field(
        min_length=1,
        description="Concise summary of the writer's central position responding to the assignment.",
    )
    essay_quote: StrictStr | None = Field(
        default=None,
        description="Optional verbatim quote from the student essay stating the central claim.",
    )


class SupportingClaim(BaseModel):
    """PROPOSED supporting reason or sub-claim advanced by the student writer."""

    model_config = ConfigDict(extra="forbid")

    claim: StrictStr = Field(
        min_length=1,
        description="Supporting reason stated in the student essay.",
    )
    essay_quote: StrictStr | None = Field(
        default=None,
        description="Optional verbatim quote from the student essay expressing this supporting claim.",
    )


class SourceEvidenceItem(BaseModel):
    """PROPOSED source-based detail, fact, or quote extracted from the student essay."""

    model_config = ConfigDict(extra="forbid")

    essay_quote: StrictStr = Field(
        min_length=1,
        description="Verbatim excerpt from the student essay referencing source material.",
    )
    source_reference: StrictStr | None = Field(
        default=None,
        description="Optional passage ID (e.g. IN2_P1, FL1_S2) or paragraph marker (e.g. [3]) in the source text.",
    )
    source_quote: StrictStr | None = Field(
        default=None,
        description="Optional verbatim excerpt from the verified source text corresponding to this evidence.",
    )
    grounding_label: EvidenceGroundingLabel = Field(
        description="PROPOSED source-grounding classification for this evidence item.",
    )
    notes: StrictStr = Field(
        default="",
        description="Brief qualitative note explaining attribution, distortion, or copying.",
    )


class ReasoningLink(BaseModel):
    """PROPOSED explanation/warrant connecting source evidence back to a claim."""

    model_config = ConfigDict(extra="forbid")

    claim_ref: StrictStr = Field(
        min_length=1,
        description="Reference to the central or supporting claim being justified.",
    )
    evidence_ref: StrictStr = Field(
        min_length=1,
        description="Reference to the essay evidence excerpt used in support.",
    )
    explanation_quality: ReasoningQualityLabel = Field(
        description="PROPOSED assessment of how clearly the writer explains how the evidence supports the claim.",
    )
    analysis: StrictStr = Field(
        min_length=1,
        description="Qualitative description of the reasoning or warrant present (or missing).",
    )


class CounterclaimAssessment(BaseModel):
    """PROPOSED assessment of how opposing viewpoints are acknowledged or rebutted."""

    model_config = ConfigDict(extra="forbid")

    status: CounterclaimStatus = Field(
        description="Whether opposing viewpoints are addressed, mentioned only, or absent.",
    )
    essay_quote: StrictStr | None = Field(
        default=None,
        description="Optional verbatim quote from the student essay referencing a counterclaim or rebuttal.",
    )
    rebuttal_analysis: StrictStr = Field(
        default="",
        description="Qualitative note describing how counterarguments are handled (noting prompt expectations).",
    )


class ArgumentAnalysis(BaseModel):
    """PROPOSED structured argument representation (`Claim`, `Evidence`, `Reasoning`, `Counterargument`)."""

    model_config = ConfigDict(extra="forbid")

    central_claim: CentralClaim
    supporting_claims: list[SupportingClaim] = Field(default_factory=list)
    source_evidence: list[SourceEvidenceItem] = Field(default_factory=list)
    reasoning_links: list[ReasoningLink] = Field(default_factory=list)
    counterclaims_and_rebuttal: CounterclaimAssessment


def argument_analysis_response_format() -> dict[str, Any]:
    """Build OpenAI-compatible JSON Schema `response_format` for standalone extraction."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ArgumentAnalysis",
            "strict": False,
            "schema": ArgumentAnalysis.model_json_schema(),
        },
    }
