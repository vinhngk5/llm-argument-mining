"""Tests for ASAP 2.0 preserving loader and leakage prevention (`AC-05`, `ADR-003`)."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from llm_aes.data.loader import (
    DEMOGRAPHIC_COLUMNS,
    FORBIDDEN_MODEL_COLUMNS,
    MODEL_INPUT_COLUMNS,
    OFFICIAL_PARTITION_COUNTS,
    OFFICIAL_TOTAL_ESSAYS,
    EssayModelInput,
    compute_word_count,
    dataframe_to_model_inputs,
    dataframe_to_records,
    load_partition,
    load_raw_dataset,
    sanitize_prompt_essay_text,
    to_model_input_dataframe,
)


def test_load_raw_dataset_preserves_exact_official_partition_counts() -> None:
    """Reads `17,307 / 2,257 / 5,164` (`24,728` total) without deleting/altering rows."""
    df = load_raw_dataset()
    assert len(df) == OFFICIAL_TOTAL_ESSAYS
    counts = df["partition"].value_counts().to_dict()
    for part, expected in OFFICIAL_PARTITION_COUNTS.items():
        assert int(counts[part]) == expected

    public_df = load_partition("official_public_val")
    assert len(public_df) == 2257
    assert set(public_df["set"]) == {"test"}
    assert set(public_df["pubpriv"]) == {"public"}


def test_preserves_student_prose_and_computes_word_count_accurately() -> None:
    """Only trailing whitespace/NBSP padding is stripped; word counts ignore space inflation."""
    sample = "Hello   world\u00a0line\n\nSecond paragraph with typo teh.   \u00a0\t "
    sanitized = sanitize_prompt_essay_text(sample)
    assert sanitized == "Hello   world\u00a0line\n\nSecond paragraph with typo teh."
    assert compute_word_count(sample) == 8

    df = load_raw_dataset()
    na_wc = df["essay_word_count"] == "NA"
    assert int(na_wc.sum()) == 28
    assert bool((df["computed_word_count"] > 0).all())

    raw_num = pd.to_numeric(df["essay_word_count"], errors="coerce")
    diff_gt_50 = (raw_num - df["computed_word_count"]).abs() > 50
    assert int(diff_gt_50.sum()) == 289

    # Raw `assignment == "NA"` is preserved while in-memory lookup resolves all 28 rows
    assert int((df["assignment"] == "NA").sum()) == 28
    assert int((df["assignment_for_prompt"] == "NA").sum()) == 0


def test_model_input_strictly_excludes_demographics_and_split_keys() -> None:
    """Projected DataFrame and Pydantic inputs expose zero forbidden columns."""
    df = load_partition("official_public_val").head(20)
    projected = to_model_input_dataframe(df)
    assert tuple(projected.columns) == MODEL_INPUT_COLUMNS
    assert not FORBIDDEN_MODEL_COLUMNS.intersection(projected.columns)
    for demo_col in DEMOGRAPHIC_COLUMNS:
        assert demo_col not in projected.columns

    records = dataframe_to_records(df)
    model_inputs = dataframe_to_model_inputs(df)
    assert len(records) == 20
    assert len(model_inputs) == 20
    assert records[0].to_model_input() == model_inputs[0]

    with pytest.raises(ValidationError):
        EssayModelInput(
            essay_id="x",
            prompt_name="Driverless cars",
            assignment_for_prompt="Write essay.",
            prompt_essay_text="Body.",
            computed_word_count=1,
            paragraph_count=1,
            ell_status="Yes",  # type: ignore[call-arg]
        )
