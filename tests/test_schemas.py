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
