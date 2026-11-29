"""Unit tests for `argument_mining.schemas` and `scoring.schemas` (`AC-07`, `ADR-004`)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_aes.argument_mining.schemas import (
    ArgumentAnalysis,
    CentralClaim,
    CounterclaimAssessment,
    ReasoningLink,
    SourceEvidenceItem,
    SupportingClaim,
    argument_analysis_response_format,
)
from llm_aes.data.extract_resources import DEFAULT_RUBRIC_OUT, load_rubric
from llm_aes.scoring.schemas import (
    ALL_CONDITIONS,
    CONDITION_OUTPUT_MODELS,
    OFFICIAL_FACET_IDS,
    ArgumentMiningGradingOutput,
    ScoreOnlyOutput,
    StructuredAnalyticEvaluation,
    StructuredAnalyticOutput,
    condition_response_format,
)


def _sample_analytic_evaluation() -> dict[str, str]:
    return {
        "point_of_view_and_critical_thinking": "Takes a clear position on driverless cars with reasoned evaluation.",
        "source_evidence_and_reasoning": "Uses multiple details from the article and connects them to claims.",
        "organization_and_coherence": "Clear introduction, body paragraphs, and conclusion with transitions.",
        "language_facility_and_style": "Varied vocabulary and mostly effective sentence structures.",
        "grammar_usage_and_mechanics": "Few minor mechanical slips that do not obscure meaning.",
    }


def _sample_argument_analysis() -> dict[str, object]:
    return {
        "central_claim": {
            "summary": "Driverless cars offer safety benefits when human-monitored.",
            "essay_quote": "Driverless cars can make roads safer.",
        },
        "supporting_claims": [
            {
                "claim": "Automated sensors react faster than distracted drivers.",
                "essay_quote": "Sensors react faster than people.",
            }
        ],
        "source_evidence": [
            {
                "essay_quote": "Google tested driverless cars on California roads.",
                "source_reference": "IN2_P1 [3]",
                "source_quote": "car read the positive and negative polarity",
                "grounding_label": "accurate_and_attributed",
                "notes": "Grounded in paragraph [3].",
            }
        ],
        "reasoning_links": [
            {
                "claim_ref": "Automated sensors react faster",
                "evidence_ref": "Google tested driverless cars",
                "explanation_quality": "strong_warrant",
                "analysis": "Explains why sensor testing reduces human-error crashes.",
            }
        ],
        "counterclaims_and_rebuttal": {
            "status": "present_addressed",
            "essay_quote": "Some worry about system malfunctions.",
            "rebuttal_analysis": "Notes backup driver controls.",
        },
    }


def test_argument_analysis_schema_accepts_valid_and_rejects_extra_fields() -> None:
    """`ArgumentAnalysis` validates `Claim/Evidence/Reasoning/Counterargument` and blocks extras."""
    analysis = ArgumentAnalysis.model_validate(_sample_argument_analysis())
    assert analysis.central_claim.summary.startswith("Driverless")
    assert len(analysis.supporting_claims) == 1
    assert analysis.source_evidence[0].grounding_label == "accurate_and_attributed"
    assert analysis.reasoning_links[0].explanation_quality == "strong_warrant"
    assert analysis.counterclaims_and_rebuttal.status == "present_addressed"

    fmt = argument_analysis_response_format()
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "ArgumentAnalysis"

    bad = _sample_argument_analysis()
    bad["unexpected_subscore"] = 5
    with pytest.raises(ValidationError):
        ArgumentAnalysis.model_validate(bad)


def test_score_only_output_validates_strict_integer_scale() -> None:
    """`ScoreOnlyOutput` permits strict ints `1..6` and rejects floats, strings, bools, and out-of-range."""
    for score in range(1, 7):
        parsed = ScoreOnlyOutput.model_validate(
            {"holistic_score": score, "brief_rationale": "Matches rubric descriptors."}
        )
        assert parsed.holistic_score == score

    for invalid_score in (0, 7, -1, 4.5, "4", True, False):
        with pytest.raises(ValidationError):
            ScoreOnlyOutput.model_validate({"holistic_score": invalid_score})

    with pytest.raises(ValidationError):
        ScoreOnlyOutput.model_validate({"holistic_score": 4, "subscore_grammar": 4})


def test_structured_analytic_facets_match_official_rubric_and_block_numeric_subscores() -> (
    None
):
    """`StructuredAnalyticEvaluation` aligns 1-1 with `rubric.json` facets and rejects numeric subscores."""
    rubric = load_rubric(DEFAULT_RUBRIC_OUT)
    assert tuple(f.id for f in rubric.official_five_facets) == OFFICIAL_FACET_IDS
    assert tuple(StructuredAnalyticEvaluation.model_fields.keys()) == OFFICIAL_FACET_IDS

    ok = StructuredAnalyticOutput.model_validate(
        {"analytic_evaluation": _sample_analytic_evaluation(), "holistic_score": 5}
    )
    assert ok.holistic_score == 5

    # Reject bare numeric subscores masquerading as qualitative prose (`ADR-004`).
    for bad_num in ("4", "5/6", "3.5", "  6 "):
        payload = _sample_analytic_evaluation()
        payload["grammar_usage_and_mechanics"] = bad_num
        with pytest.raises(ValidationError, match="Numeric subscores are forbidden"):
            StructuredAnalyticEvaluation.model_validate(payload)

    # Reject blank/whitespace facet values or extra numeric fields.
    blank_payload = _sample_analytic_evaluation()
    blank_payload["organization_and_coherence"] = "   "
    with pytest.raises(ValidationError):
        StructuredAnalyticEvaluation.model_validate(blank_payload)

    extra_payload = dict(_sample_analytic_evaluation())
    extra_payload["holistic_subscore"] = "4"
    with pytest.raises(ValidationError):
        StructuredAnalyticEvaluation.model_validate(extra_payload)


def test_e5_schema_nests_argument_analysis_and_analytic_evaluation() -> None:
    """`ArgumentMiningGradingOutput` combines `ArgumentAnalysis`, 5-facet eval, and `holistic_score`."""
    assert set(CONDITION_OUTPUT_MODELS.keys()) == set(ALL_CONDITIONS)
    for cond in ALL_CONDITIONS:
        fmt = condition_response_format(cond)
        assert fmt["type"] == "json_schema"
        assert "schema" in fmt["json_schema"]

    out = ArgumentMiningGradingOutput.model_validate(
        {
            "argument_analysis": _sample_argument_analysis(),
            "analytic_evaluation": _sample_analytic_evaluation(),
            "holistic_score": 5,
        }
    )
    assert out.holistic_score == 5
    assert isinstance(out.argument_analysis.central_claim, CentralClaim)
    assert isinstance(out.argument_analysis.supporting_claims[0], SupportingClaim)
    assert isinstance(out.argument_analysis.source_evidence[0], SourceEvidenceItem)
    assert isinstance(out.argument_analysis.reasoning_links[0], ReasoningLink)
    assert isinstance(
        out.argument_analysis.counterclaims_and_rebuttal, CounterclaimAssessment
    )
