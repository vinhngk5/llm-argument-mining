"""Unit tests for `llm_aes.scoring.parser` (`ADR-005`: zero regex score guessing / median imputation)."""

from __future__ import annotations

import json

from llm_aes.scoring.parser import extract_json_candidate, parse_structured_output


def test_parse_clean_and_fenced_json_across_conditions() -> None:
    """Valid JSON (raw, Markdown-fenced, or prose-prefixed) parses cleanly."""
    res_e1 = parse_structured_output(
        '{"holistic_score": 4, "brief_rationale": "Competent essay."}', "E1"
    )
    assert res_e1.ok is True
    assert res_e1.parse_status == "ok"
    assert res_e1.holistic_score == 4

    fenced = 'Here is the evaluation:\n```json\n{"holistic_score": 6, "brief_rationale": "Outstanding."}\n```'
    res_e3 = parse_structured_output(fenced, "E3")
    assert res_e3.ok is True
    assert res_e3.holistic_score == 6

    e4_payload = {
        "analytic_evaluation": {
            "point_of_view_and_critical_thinking": "Strong stance.",
            "source_evidence_and_reasoning": "Accurate examples from source.",
            "organization_and_coherence": "Clear paragraph progression.",
            "language_facility_and_style": "Varied sentence structure.",
            "grammar_usage_and_mechanics": "Minimal mechanical errors.",
        },
        "holistic_score": 5,
    }
    res_e4 = parse_structured_output(json.dumps(e4_payload), "E4")
    assert res_e4.ok is True
    assert res_e4.holistic_score == 5
    assert res_e4.parsed_payload is not None


def test_parse_never_guesses_score_from_prose_or_broken_json() -> None:
    """Broken JSON, out-of-range scores, and numeric subscores fail cleanly with `holistic_score=None`."""
    # Even when prose contains "Score: 5", ADR-005 forbids regex fallback guessing.
    prose_only = (
        "Overall I would give this essay holistic_score: 5 because of clear examples."
    )
    res_prose = parse_structured_output(prose_only, "E1")
    assert res_prose.ok is False
    assert res_prose.parse_status == "failed"
    assert res_prose.holistic_score is None
    assert res_prose.parsed_payload is None

    # Truncated JSON from max_tokens cutoff must fail cleanly.
    truncated = '{"holistic_score": 4, "brief_rationale": "Cut off mid-sent'
    res_trunc = parse_structured_output(truncated, "E2")
    assert res_trunc.ok is False
    assert res_trunc.parse_status == "failed"
    assert res_trunc.holistic_score is None

    # Empty output fails cleanly.
    res_empty = parse_structured_output("   \n ", "E1")
    assert res_empty.ok is False
    assert res_empty.parse_status == "failed"
    assert res_empty.error_type == "EmptyOutputError"
    assert res_empty.holistic_score is None

    # Out-of-range score (7) or missing E4 facet or numeric subscore in facet fails cleanly.
    res_oor = parse_structured_output('{"holistic_score": 7}', "E1")
    assert res_oor.ok is False
    assert res_oor.holistic_score is None

    bad_e4 = json.dumps(
        {
            "analytic_evaluation": {
                "point_of_view_and_critical_thinking": "4",
                "source_evidence_and_reasoning": "Detailed reasoning.",
                "organization_and_coherence": "Coherent.",
                "language_facility_and_style": "Good vocabulary.",
                "grammar_usage_and_mechanics": "Few errors.",
            },
            "holistic_score": 4,
        }
    )
    res_subscore = parse_structured_output(bad_e4, "E4")
    assert res_subscore.ok is False
    assert res_subscore.parse_status == "failed"
    assert res_subscore.holistic_score is None
    assert res_subscore.error_type == "ValidationError"

    # Helper respects braces inside quoted strings.
    noisy = 'Prefix text {"holistic_score": 3, "brief_rationale": "contains {braces} inside"} trailing note.'
    assert (
        extract_json_candidate(noisy)
        == '{"holistic_score": 3, "brief_rationale": "contains {braces} inside"}'
    )
