"""Unit tests for data guards, Private Test isolation, and leak-free splits."""

from pathlib import Path

import pandas as pd

from aes_am.data.asap import DEMOGRAPHIC_COLS, load_asap_train_and_public_val, load_source_texts
from aes_am.data.splits import make_stratified_group_folds
from aes_am.models.scorers import assert_no_demographic_leakage

ROOT = Path(__file__).resolve().parents[1]


def test_source_texts_filters_ui_chrome() -> None:
    st = load_source_texts(ROOT / "data/processed/source_texts.json")
    assert len(st) == 7
    for pname in ("Driverless cars", "Exploring Venus", "Facial action coding system"):
        assert len(st[pname].passages) == 1
        assert "Prewriting/Planning" not in st[pname].combined_source_text
        assert "Editing Checklist" not in st[pname].combined_source_text


def test_asap_loader_blocks_private_test() -> None:
    st = load_source_texts(ROOT / "data/processed/source_texts.json")
    train_df, val_df = load_asap_train_and_public_val(
        ROOT / "data/ASAP_2.0-main/ASAP_2_Final_github_train.csv",
        ROOT / "data/ASAP_2.0-main/ASAP_2_Final_github_test.csv",
        st,
    )
    assert len(train_df) == 17307
    assert len(val_df) == 2257
    assert (val_df["pubpriv"] == "public").all()
    assert not (val_df["assignment"] == "NA").any()
    assert not (train_df["assignment"] == "NA").any()


def test_stratified_group_folds_isolates_cleaned_duplicates() -> None:
    rows = []
    for i in range(20):
        rows.append(
            {
                "essay_id": f"E{i}",
                "base_essay_id": f"E{i}",
                "prompt_name": "P1" if i % 2 == 0 else "P2",
                "score": (i % 5) + 1,
            }
        )
    # Add _cleaned duplicate sharing base_essay_id with E0
    rows.append(
        {
            "essay_id": "E0_cleaned",
            "base_essay_id": "E0",
            "prompt_name": "P1",
            "score": 1,
        }
    )
    df = pd.DataFrame(rows)
    folds = make_stratified_group_folds(df, matched_essay_ids={"E0", "E2"}, n_splits=5, seed=42)
    assert int(folds.iloc[0]) == int(folds.iloc[-1])


def test_demographic_leakage_guard_raises() -> None:
    for col in DEMOGRAPHIC_COLS:
        try:
            assert_no_demographic_leakage(["computed_word_count", col])
        except AssertionError:
            pass
        else:
            raise AssertionError(f"Expected AssertionError for demographic column {col}")
