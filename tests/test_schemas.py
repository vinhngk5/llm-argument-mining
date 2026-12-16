"""Unit tests for Structured 2-Step schemas, prompt builders, and parsers."""

from __future__ import annotations

import json

from llm_aes.core.protocol import (
    build_step1_messages,
    build_step2_messages,
    parse_step1_output,
    parse_step2_output,
)
from llm_aes.core.resources import load_rubric
from llm_aes.core.schemas import (
    ArgumentMapOutput,
    RubricEvaluationOutput,
    json_schema_response_format,
)


def test_json_schema_response_format_structure() -> None:
    fmt1 = json_schema_response_format("argument_map", ArgumentMapOutput)
    assert fmt1["type"] == "json_schema"
    assert fmt1["json_schema"]["name"] == "argument_map"
    assert "properties" in fmt1["json_schema"]["schema"]

    fmt2 = json_schema_response_format("rubric_evaluation", RubricEvaluationOutput)
    assert fmt2["json_schema"]["name"] == "rubric_evaluation"


def test_step1_prompt_and_parser_full_and_partial() -> None:
    sentences = ["Hook question?", "I support uniforms.", "Studies prove this."]
    msgs = build_step1_messages(sentences)
    assert len(msgs) == 2
    assert "[1] Hook question?" in msgs[1]["content"]
    assert "Ineffective" in msgs[1]["content"]

    valid_json = json.dumps(
        {
            "sentences": [
                {"id": 1, "role": "Lead", "effectiveness": "Adequate"},
                {"id": 2, "role": "Position", "effectiveness": "Effective"},
                {"id": 3, "role": "Evidence", "effectiveness": "Effective"},
            ]
        }
    )
    labels, effs, status = parse_step1_output(valid_json, 3)
    assert status == "ok"
    assert labels == ["Lead", "Position", "Evidence"]
    assert effs == ["Adequate", "Effective", "Effective"]

    # Missing sentence 3 -> partial + filled with None
    partial_json = json.dumps(
        {
            "sentences": [
                {"id": 1, "role": "Lead", "effectiveness": "Adequate"},
                {"id": 2, "role": "None", "effectiveness": "Effective"},
            ]
        }
    )
    labels2, effs2, status2 = parse_step1_output(partial_json, 3)
    assert status2 == "partial"
    assert labels2 == ["Lead", "None", "None"]
    assert effs2 == ["Adequate", "None", "None"]


def test_step2_prompt_and_parser() -> None:
    rubric_data = load_rubric()
    msgs = build_step2_messages(
        ["I support uniforms.", "For example, data shows better focus."],
        ["Position", "Evidence"],
        ["Effective", "Adequate"],
        rubric_data=rubric_data,
    )
    assert "[1] (Position | Effective)" in msgs[1]["content"]
    assert "SCORE OF 6" in msgs[1]["content"]

    valid_step2 = json.dumps(
        {
            "score": 5,
            "rubric": {"content": 5, "organization": 5, "language": 4, "argument": 5},
            "because": "Sentence [1] states a clear position backed by evidence in [2].",
            "feedback": ["Add a counterclaim and rebuttal after [2] to strengthen the argument."],
        }
    )
    parsed = parse_step2_output(valid_step2)
    assert parsed is not None
    assert parsed.score == 5
    assert parsed.rubric.argument == 5
    assert len(parsed.feedback) == 1

    # Guard against numeric score anchoring and ensure CoT (`because`) precedes `score` in JSON schema
    import re

    assert not re.search(r'"score"\s*:\s*[1-6]', msgs[1]["content"])
    assert "<int 1-6>" in msgs[1]["content"]
    # Full ASAP 2.0 rubric must not be truncated at 280 chars (language & grammar criteria are preserved)
    assert "grammar, usage, and mechanics" in msgs[1]["content"]
    schema_props = list(RubricEvaluationOutput.model_json_schema()["properties"].keys())
    assert schema_props[0] == "because"
    assert schema_props[1] == "score"


def test_json_extraction_and_sentence_splitter_edge_cases() -> None:
    from llm_aes.analysis.text_checks import split_sentences_with_offsets

    # JSON surrounded by extra prose containing curly braces must still parse cleanly
    noisy = (
        "Here is my evaluation {note: draft}:\n"
        '{"because": "Sentence [1] states a clear claim backed by [2].", "score": 4, '
        '"rubric": {"content": 4, "organization": 4, "language": 4, "argument": 4}, '
        '"feedback": ["Add a counterclaim after [2]."]}\n'
        "Trailing comment {ignored}."
    )
    parsed = parse_step2_output(noisy)
    assert parsed is not None
    assert parsed.score == 4

    # Student essay with abbreviation, lowercase sentence start, and paragraph break without period
    essay = "In the U.S. schools help kids. because they learn daily\n\nSecond paragraph starts here!"
    items = split_sentences_with_offsets(essay)
    assert len(items) == 3
    assert items[0][0] == "In the U.S. schools help kids."
    assert items[1][0] == "because they learn daily"
    assert items[2][0] == "Second paragraph starts here!"
    for text_seg, start, end in items:
        assert essay[start:end] == text_seg
