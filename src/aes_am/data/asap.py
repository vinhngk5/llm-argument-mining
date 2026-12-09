"""Data loading and leak-prevention guards for ASAP 2.0 and verified source texts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEMOGRAPHIC_COLS: tuple[str, ...] = (
    "gender",
    "race_ethnicity",
    "ell_status",
    "economically_disadvantaged",
    "student_disability_status",
    "grade_level",
)

NON_FEATURE_COLS: tuple[str, ...] = DEMOGRAPHIC_COLS + (
    "set",
    "pubpriv",
    "essay_id",
    "base_essay_id",
    "score",
    "full_text",
    "assignment",
    "task",
    "essay_word_count",
)


@dataclass(frozen=True)
class SourcePromptData:
    """Verified source passages and assignment for a single prompt."""

    prompt_name: str
    grade_level: int
    assignment: str
    combined_source_text: str
    passages: tuple[str, ...]
    paragraphs: tuple[str, ...]


def normalize_essay_text(text: str) -> str:
    """Normalize whitespace for exact cross-corpus essay matching."""
    return " ".join(text.split()).strip()


def load_source_texts(path: str | Path) -> dict[str, SourcePromptData]:
    """Load verified source_texts.json, keeping ONLY passages with is_source_content=True."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts_raw: dict[str, dict[str, Any]] = raw["prompts"]
    result: dict[str, SourcePromptData] = {}
    for pname, obj in prompts_raw.items():
        passages_list: list[str] = []
        paragraphs_list: list[str] = []
        for p in obj.get("passages", []):
            if not bool(p.get("is_source_content", False)):
                continue
            ptext = str(p.get("text", "")).strip()
            if not ptext:
                continue
            passages_list.append(ptext)
            for para in ptext.split("\n\n"):
                cleaned = " ".join(para.split()).strip()
                if len(cleaned.split()) >= 8:
                    paragraphs_list.append(cleaned)
        if not passages_list:
            raise ValueError(f"No valid is_source_content=True passages found for prompt {pname!r}")
        combined = "\n\n".join(passages_list)
        result[pname] = SourcePromptData(
            prompt_name=pname,
            grade_level=int(obj["grade_level"]),
            assignment=str(obj.get("assignment", "")).strip(),
            combined_source_text=combined,
            passages=tuple(passages_list),
            paragraphs=tuple(paragraphs_list),
        )
    return result


def _prepare_asap_df(
    df: pd.DataFrame,
    source_texts: dict[str, SourcePromptData],
) -> pd.DataFrame:
    """Standardize ASAP dataframe columns without altering raw essay spelling/grammar."""
    out = df.copy()
    out["essay_id"] = out["essay_id"].astype(str)
    out["base_essay_id"] = out["essay_id"].str.removesuffix("_cleaned")
    out["score"] = out["score"].astype(int)
    out["prompt_name"] = out["prompt_name"].astype(str)
    out["full_text"] = out["full_text"].fillna("").astype(str)
    out["computed_word_count"] = (
        out["full_text"].map(lambda s: len(str(s).rstrip().split())).astype(int)
    )

    # Fill 28 rows with "NA"/missing assignment from verified source_texts.json
    assignments = out["assignment"].fillna("").astype(str)
    na_mask = assignments.isin(["", "NA", "nan", "None"])
    if na_mask.any():
        assignments = assignments.where(
            ~na_mask,
            out["prompt_name"].map(lambda p: source_texts[str(p)].assignment),
        )
    out["assignment"] = assignments

    for col in DEMOGRAPHIC_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("NA").astype(str).replace({"": "NA", "nan": "NA"})
    return out


def load_asap_train_and_public_val(
    train_csv: str | Path,
    test_csv: str | Path,
    source_texts: dict[str, SourcePromptData],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Official Train (17,307) and Official Public Validation (2,257) ONLY.

    Strictly drops Official Private Test rows (pubpriv == "private") immediately upon read.
    """
    train_raw = pd.read_csv(train_csv, encoding="utf-8-sig", low_memory=False)
    if not ((train_raw["set"] == "train") & (train_raw["pubpriv"].astype(str) == "0")).all():
        raise AssertionError("Unexpected set/pubpriv values in ASAP Official Train CSV.")

    test_raw = pd.read_csv(test_csv, encoding="utf-8-sig", low_memory=False)
    val_raw = test_raw.loc[test_raw["pubpriv"].astype(str) == "public"].copy()
    # Hard isolation guard against Official Private Test
    assert len(val_raw) == 2257, f"Expected 2257 Public Validation rows, got {len(val_raw)}"
    assert (val_raw["pubpriv"].astype(str) == "public").all(), "Private test leaked into Public Val!"
    assert (val_raw["set"].astype(str) == "test").all(), "Unexpected set value in Public Val!"

    train_df = _prepare_asap_df(train_raw, source_texts)
    val_df = _prepare_asap_df(val_raw, source_texts)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
