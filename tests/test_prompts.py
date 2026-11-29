"""Unit tests for incremental `E1`->`E5` prompts, leakage guards, and token budget (`AC-07`, `ADR-004`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_aes.argument_mining.prompts import build_argument_extraction_messages
from llm_aes.data.extract_resources import (
    DEFAULT_RUBRIC_OUT,
    DEFAULT_SOURCES_OUT,
    UnverifiedSourceTextError,
    load_rubric,
    load_source_texts,
)
from llm_aes.data.loader import (
    FORBIDDEN_MODEL_COLUMNS,
    EssayModelInput,
    dataframe_to_records,
    load_partition,
    sanitize_prompt_essay_text,
)
from llm_aes.data.splits import DEFAULT_SPLITS_DIR, AnchorsManifest
from llm_aes.scoring.prompts import (
    AnchorPromptExample,
    ContextBudgetExceededError,
    build_scoring_prompt,
    estimate_tokens,
    get_template_sha256,
    resolve_anchor_examples,
)
from llm_aes.scoring.schemas import OFFICIAL_FACET_IDS


def _make_sample_essay(prompt_name: str = "Driverless cars") -> EssayModelInput:
    return EssayModelInput(
        essay_id="MOCK_PUB_001",
        prompt_name=prompt_name,
        assignment_for_prompt="Write an essay arguing for or against driverless cars using details from the article.",
        prompt_essay_text=sanitize_prompt_essay_text(
            "Driverless cars can reduce accidents caused by distracted driving. "
            "However, engineers must still address software reliability.  "
        ),
        computed_word_count=17,
        paragraph_count=1,
    )


def _make_sample_anchors(
    prompt_name: str = "Driverless cars",
) -> list[AnchorPromptExample]:
    return [
        AnchorPromptExample(
            essay_id=f"ANC_{score}",
            prompt_name=prompt_name,
            score=score,
            prompt_essay_text=f"Sample anchor essay representing holistic score {score}.",
        )
        for score in (2, 4, 6)
    ]


def test_e1_to_e5_incremental_ladder_and_deterministic_hashes() -> None:
    """`E1`->`E5` isolates each variable cleanly with deterministic SHA-256 and zero CoT/subscores."""
    rubric = load_rubric(DEFAULT_RUBRIC_OUT)
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    source = sources.prompts["Driverless cars"]
    essay = _make_sample_essay("Driverless cars")
    anchors = _make_sample_anchors("Driverless cars")

    e1 = build_scoring_prompt("E1", essay=essay, rubric=rubric, max_model_len=16384)
    e2 = build_scoring_prompt(
        "E2", essay=essay, rubric=rubric, source_text=source, max_model_len=16384
    )
    e3 = build_scoring_prompt(
        "E3",
        essay=essay,
        rubric=rubric,
        source_text=source,
        anchors=anchors,
        max_model_len=16384,
    )
    e4 = build_scoring_prompt(
        "E4",
        essay=essay,
        rubric=rubric,
        source_text=source,
        anchors=anchors,
        max_model_len=16384,
    )
    e5 = build_scoring_prompt(
        "E5",
        essay=essay,
        rubric=rubric,
        source_text=source,
        anchors=anchors,
        max_model_len=16384,
    )

    # E1 must NOT leak source text or calibration anchors; E2 adds source; E3 adds anchors.
    assert rubric.levels["6"] in e1.messages[1].content
    assert source.combined_text not in e1.messages[1].content
    assert "Reference Calibration Example" not in e1.messages[1].content

    assert source.combined_text in e2.messages[1].content
    assert "Reference Calibration Example" not in e2.messages[1].content

    assert source.combined_text in e3.messages[1].content
    assert "Reference Calibration Example 1" in e3.messages[1].content
    assert "analytic_evaluation" not in e3.messages[1].content

    # E4 adds 5-facet qualitative evaluation (strictly forbidding hidden CoT / numeric subscores).
    for facet_id in OFFICIAL_FACET_IDS:
        assert facet_id in e4.messages[1].content
    assert "do NOT output numeric subscores" in e4.messages[0].content
    assert "Do NOT reveal hidden Chain-of-Thought" in e4.messages[0].content
    assert "argument_analysis" not in e4.messages[0].content

    # E5 adds Claim / Evidence / Reasoning / Counterargument extraction from argument_mining/prompts.py.
    for kw in (
        "Claim",
        "Evidence",
        "Reasoning",
        "Counterargument",
        "argument_analysis",
        "ArgumentMiningGradingOutput",
    ):
        assert kw in e5.messages[1].content or kw in e5.messages[0].content

    # Token count strictly grows or preserves ordering across ladder and hashes are repeatable.
    assert (
        e1.estimated_input_tokens
        < e2.estimated_input_tokens
        < e3.estimated_input_tokens
    )
    assert (
        e3.estimated_input_tokens
        < e4.estimated_input_tokens
        < e5.estimated_input_tokens
    )
    e5_repeat = build_scoring_prompt(
        "E5",
        essay=essay,
        rubric=rubric,
        source_text=source,
        anchors=anchors,
        max_model_len=16384,
    )
    assert e5.prompt_sha256 == e5_repeat.prompt_sha256
    assert e5.template_sha256 == get_template_sha256("E5")
    assert len({get_template_sha256(c) for c in ("E1", "E2", "E3", "E4", "E5")}) == 5


def test_prompts_block_unverified_source_demographics_and_anchor_contamination() -> (
    None
):
    """Prompt builders enforce fail-closed verification, non-leakage, and rstrip sanitization."""
    rubric = load_rubric(DEFAULT_RUBRIC_OUT)
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    verified_source = sources.prompts["Driverless cars"]
    unverified_source = verified_source.model_copy(update={"verified_by_human": False})
    essay = _make_sample_essay("Driverless cars")
    anchors = _make_sample_anchors("Driverless cars")

    for cond in ("E2", "E3", "E4", "E5"):
        with pytest.raises(UnverifiedSourceTextError):
            build_scoring_prompt(
                cond,  # type: ignore[arg-type]
                essay=essay,
                rubric=rubric,
                source_text=unverified_source,
                anchors=anchors,
            )

    with pytest.raises(UnverifiedSourceTextError):
        build_argument_extraction_messages(essay, unverified_source)

    # Raw EssayRecord (containing demographics/set/pubpriv) must be rejected directly.
    pub_df = load_partition("official_public_val").head(2)
    raw_record = dataframe_to_records(pub_df)[0]
    with pytest.raises(TypeError, match="EssayModelInput"):
        build_scoring_prompt("E1", essay=raw_record, rubric=rubric)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EssayModelInput"):
        build_argument_extraction_messages(raw_record, verified_source)  # type: ignore[arg-type]

    # Confirm none of FORBIDDEN_MODEL_COLUMNS appear in prompt payload from real EssayModelInput.
    safe_essay = raw_record.to_model_input()
    prompt_src = sources.prompts[safe_essay.prompt_name]
    e2_real = build_scoring_prompt(
        "E2",
        essay=safe_essay,
        rubric=rubric,
        source_text=prompt_src,
        max_model_len=16384,
    )
    rendered_text = e2_real.messages[0].content + "\n" + e2_real.messages[1].content
    for forbidden_col in FORBIDDEN_MODEL_COLUMNS:
        assert forbidden_col not in rendered_text

    # Target essay ID inside anchors must raise ValueError.
    contaminated_anchors = [
        AnchorPromptExample(
            essay_id=essay.essay_id,
            prompt_name="Driverless cars",
            score=4,
            prompt_essay_text="Same ID anchor.",
        )
    ]
    with pytest.raises(ValueError, match="must not appear inside"):
        build_scoring_prompt(
            "E3",
            essay=essay,
            rubric=rubric,
            source_text=verified_source,
            anchors=contaminated_anchors,
        )

    # Unsanitized trailing spaces in EssayModelInput must be rejected.
    unsanitized = EssayModelInput(
        essay_id="RAW_SPACE",
        prompt_name="Driverless cars",
        assignment_for_prompt="Write an essay.",
        prompt_essay_text="Has trailing spaces   ",
        computed_word_count=3,
        paragraph_count=1,
    )
    with pytest.raises(ValueError, match="trailing whitespace"):
        build_scoring_prompt("E1", essay=unsanitized, rubric=rubric)


def test_context_budget_gate_and_real_anchor_resolution() -> None:
    """Context budget rejects overflowing prompts and `resolve_anchor_examples` maps all 7 train prompts."""
    rubric = load_rubric(DEFAULT_RUBRIC_OUT)
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    source = sources.prompts["Driverless cars"]
    essay = _make_sample_essay("Driverless cars")

    tok_count, tok_label = estimate_tokens("Hello world, testing offline safety.")
    assert tok_count > 0
    assert tok_label.startswith(("tiktoken:", "heuristic_"))

    with pytest.raises(ContextBudgetExceededError):
        build_scoring_prompt(
            "E2",
            essay=essay,
            rubric=rubric,
            source_text=source,
            max_model_len=512,
            max_output_tokens=256,
            enforce_context_budget=True,
        )

    # Non-enforcing inspection still computes `within_context_budget=False` cleanly.
    inspected = build_scoring_prompt(
        "E2",
        essay=essay,
        rubric=rubric,
        source_text=source,
        max_model_len=512,
        max_output_tokens=256,
        enforce_context_budget=False,
    )
    assert inspected.within_context_budget is False

    # Resolve real anchors manifest from Official Train (`21` essays across `7` prompts).
    anchors_manifest = AnchorsManifest.model_validate_json(
        (DEFAULT_SPLITS_DIR / "anchors.json").read_text(encoding="utf-8")
    )
    train_df = load_partition("official_train")
    resolved = resolve_anchor_examples(anchors_manifest, train_df)
    assert len(resolved) == 7
    assert sum(len(items) for items in resolved.values()) == 21
    assert all(
        item.prompt_essay_text == sanitize_prompt_essay_text(item.prompt_essay_text)
        for items in resolved.values()
        for item in items
    )

    # Verify real E5 prompt builds end-to-end on a Public Validation essay.
    pub_df = load_partition("official_public_val").head(1)
    pub_essay = dataframe_to_records(pub_df)[0].to_model_input()
    built_pub = build_scoring_prompt(
        "E5",
        essay=pub_essay,
        rubric=rubric,
        source_text=sources.prompts[pub_essay.prompt_name],
        anchors=resolved[pub_essay.prompt_name],
        max_model_len=16384,
        max_output_tokens=2048,
    )
    assert built_pub.within_context_budget is True
    assert Path(DEFAULT_SOURCES_OUT).exists()
