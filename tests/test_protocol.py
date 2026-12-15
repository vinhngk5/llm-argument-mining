"""Unit tests for the Argue-then-Score prompt formatting and JSON parser."""

from __future__ import annotations

from llm_aes.core.protocol import (
    LABELS,
    build_target,
    build_user_text,
    parse_by_mode,
    parse_output,
    parse_score_only,
)


def test_build_user_text_numbers_sentences() -> None:
    text = build_user_text(["First sentence.", "Second sentence."], mode="score_first")
    assert "[1] First sentence." in text
    assert "[2] Second sentence." in text
    assert '{"score": <1-6>, "labels":' in text


def test_build_target_roundtrip_all_modes() -> None:
    sample_labels = ["Lead", "Position", "Claim", "Evidence"]
    for mode in ("full", "score_first"):
        target = build_target(sample_labels, 5, mode=mode)  # type: ignore[arg-type]
        labels, score, status = parse_by_mode(target, len(sample_labels), mode=mode)  # type: ignore[arg-type]
        assert status == "ok"
        assert score == 5
        assert labels == sample_labels

    score_only_target = build_target(None, 4, mode="score_only")
    labels, score, status = parse_by_mode(score_only_target, 4, mode="score_only")
    assert status == "ok"
    assert score == 4
    assert labels is None


def test_parse_output_partial_and_invalid_cases() -> None:
    # Missing sentence 3 -> filled with "None" and status "partial"
    labels, score, status = parse_output('{"score": 4, "labels": "1:PO 2:CL"}', 3)
    assert status == "partial"
    assert score == 4
    assert labels == ["Position", "Claim", "None"]

    # Out-of-range score -> bad_score
    assert parse_output('{"score": 9, "labels": "1:PO"}', 1) == (None, None, "bad_score")
    # No JSON -> no_json
    assert parse_output("plain text without json", 2) == (None, None, "no_json")
    assert parse_score_only("no json") == (None, "no_json")
    assert "Concluding Statement" in LABELS
