"""Dataset-preserving loader for ASAP 2.0 official partitions (`ADR-003`)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

PartitionName = Literal[
    "official_train",
    "official_public_val",
    "official_private_test",
]

DEFAULT_RAW_DIR = Path("data/ASAP_2.0-main")
TRAIN_CSV_NAME = "ASAP_2_Final_github_train.csv"
TEST_CSV_NAME = "ASAP_2_Final_github_test.csv"

OFFICIAL_PARTITION_COUNTS: dict[PartitionName, int] = {
    "official_train": 17307,
    "official_public_val": 2257,
    "official_private_test": 5164,
}
OFFICIAL_TOTAL_ESSAYS = 24728

DEMOGRAPHIC_COLUMNS: tuple[str, ...] = (
    "economically_disadvantaged",
    "student_disability_status",
    "ell_status",
    "race_ethnicity",
    "gender",
    "grade_level",
)
PARTITION_KEY_COLUMNS: tuple[str, ...] = ("set", "pubpriv")
FORBIDDEN_MODEL_COLUMNS: frozenset[str] = frozenset(
    DEMOGRAPHIC_COLUMNS + PARTITION_KEY_COLUMNS + ("essay_word_count",)
)
MODEL_INPUT_COLUMNS: tuple[str, ...] = (
    "essay_id",
    "prompt_name",
    "assignment_for_prompt",
    "prompt_essay_text",
    "computed_word_count",
    "paragraph_count",
)


class EssayModelInput(BaseModel):
    """Sanitized essay payload permitted inside LLM prompts and ML features.

    Strictly excludes demographic columns, `set`, `pubpriv`, and raw `essay_word_count`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    essay_id: str
    prompt_name: str
    assignment_for_prompt: str
    prompt_essay_text: str
    computed_word_count: int = Field(ge=1)
    paragraph_count: int = Field(ge=1)


class EssayRecord(BaseModel):
    """Complete evaluation/audit record preserving original ASAP 2.0 fields."""

    model_config = ConfigDict(frozen=True)

    essay_id: str
    base_essay_id: str
    partition: PartitionName
    score: int = Field(ge=1, le=6)
    prompt_name: str
    assignment: str
    assignment_for_prompt: str
    full_text: str
    prompt_essay_text: str
    computed_word_count: int = Field(ge=1)
    paragraph_count: int = Field(ge=1)
    essay_word_count: str
    set: Literal["train", "test"]
    pubpriv: str
    economically_disadvantaged: str
    student_disability_status: str
    ell_status: str
    race_ethnicity: str
    gender: str
    grade_level: int
    task: str

    def to_model_input(self) -> EssayModelInput:
        """Project record to model-safe input without demographics or split keys."""
        return EssayModelInput(
            essay_id=self.essay_id,
            prompt_name=self.prompt_name,
            assignment_for_prompt=self.assignment_for_prompt,
            prompt_essay_text=self.prompt_essay_text,
            computed_word_count=self.computed_word_count,
            paragraph_count=self.paragraph_count,
        )


def resolve_partition(set_value: str, pubpriv_value: str) -> PartitionName:
    """Map ASAP 2.0 `(set, pubpriv)` columns to canonical official partition names."""
    if set_value == "train" and pubpriv_value == "0":
        return "official_train"
    if set_value == "test" and pubpriv_value == "public":
        return "official_public_val"
    if set_value == "test" and pubpriv_value == "private":
        return "official_private_test"
    raise ValueError(
        f"Unexpected ASAP 2.0 partition keys: set={set_value!r}, pubpriv={pubpriv_value!r}"
    )


def sanitize_prompt_essay_text(full_text: str) -> str:
    """Strip only trailing whitespace/NBSP padding without altering student prose."""
    return full_text.rstrip(" \t\u00a0")


def compute_word_count(full_text: str) -> int:
    """Compute whitespace-delimited word count directly from `full_text`."""
    return len(full_text.split())


def compute_paragraph_count(full_text: str) -> int:
    """Count non-empty paragraphs separated by double newlines (`\\n\\n`)."""
    count = sum(1 for chunk in full_text.split("\n\n") if chunk.strip())
    return max(count, 1 if full_text.strip() else 0)


def _build_assignment_lookup(df: pd.DataFrame) -> dict[str, str]:
    """Map each `prompt_name` to its unique canonical non-`NA` `assignment` text."""
    lookup: dict[str, str] = {}
    for prompt_name, group in df.groupby("prompt_name", sort=True):
        valid_values = [val for val in group["assignment"].unique() if val != "NA"]
        if len(valid_values) != 1:
            raise ValueError(
                f"Expected exactly 1 non-NA assignment for {prompt_name!r}, found {len(valid_values)}"
            )
        lookup[str(prompt_name)] = str(valid_values[0])
    return lookup


def load_raw_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    verify_counts: bool = True,
) -> pd.DataFrame:
    """Load ASAP 2.0 train and test CSVs read-only with derived in-memory columns.

    Preserves 100% of rows, raw `score`, raw `assignment` (`"NA"` kept intact),
    `full_text`, and metadata without mutation.
    """
    train_path = raw_dir / TRAIN_CSV_NAME
    test_path = raw_dir / TEST_CSV_NAME
    if not train_path.exists():
        raise FileNotFoundError(f"Missing ASAP 2.0 train CSV: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Missing ASAP 2.0 test CSV: {test_path}")

    train_df = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    test_df = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("Train and test CSV schemas do not match.")

    df = pd.concat([train_df, test_df], ignore_index=True)
    assignment_map = _build_assignment_lookup(df)

    df["partition"] = [
        resolve_partition(str(s), str(p))
        for s, p in zip(df["set"], df["pubpriv"], strict=True)
    ]
    df["base_essay_id"] = df["essay_id"].astype(str).str.removesuffix("_cleaned")
    df["score_int"] = df["score"].astype(int)
    df["grade_level_int"] = df["grade_level"].astype(int)
    df["prompt_essay_text"] = [
        sanitize_prompt_essay_text(str(text)) for text in df["full_text"]
    ]
    df["computed_word_count"] = [
        compute_word_count(str(text)) for text in df["full_text"]
    ]
    df["paragraph_count"] = [
        compute_paragraph_count(str(text)) for text in df["full_text"]
    ]
    df["assignment_for_prompt"] = [
        assignment_map[str(prompt)] if str(assign) == "NA" else str(assign)
        for prompt, assign in zip(df["prompt_name"], df["assignment"], strict=True)
    ]

    if verify_counts:
        counts = df["partition"].value_counts().to_dict()
        for part_name, expected_n in OFFICIAL_PARTITION_COUNTS.items():
            actual_n = int(counts.get(part_name, 0))
            if actual_n != expected_n:
                raise ValueError(
                    f"Partition {part_name} count mismatch: expected {expected_n}, got {actual_n}"
                )
        if len(df) != OFFICIAL_TOTAL_ESSAYS:
            raise ValueError(
                f"Total essay count mismatch: expected {OFFICIAL_TOTAL_ESSAYS}, got {len(df)}"
            )
        if bool((df["assignment_for_prompt"] == "NA").any()):
            raise ValueError("Unresolved 'NA' found in `assignment_for_prompt`.")

    return df


def load_partition(
    partition: PartitionName,
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    verify_counts: bool = True,
) -> pd.DataFrame:
    """Load one official ASAP 2.0 partition (`official_train` | `official_public_val` | `official_private_test`)."""
    df = load_raw_dataset(raw_dir=raw_dir, verify_counts=verify_counts)
    return df.loc[df["partition"] == partition].reset_index(drop=True)


def build_prompt_assignment_map(raw_dir: Path = DEFAULT_RAW_DIR) -> dict[str, str]:
    """Build canonical `{prompt_name: assignment}` mapping from raw ASAP 2.0 CSVs."""
    df = load_raw_dataset(raw_dir=raw_dir, verify_counts=True)
    return _build_assignment_lookup(df)


def to_model_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Project DataFrame strictly to model-safe columns, blocking demographic/split leakage."""
    missing = [col for col in MODEL_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing model input columns: {missing}")
    projected = df.loc[:, list(MODEL_INPUT_COLUMNS)].copy()
    overlap = FORBIDDEN_MODEL_COLUMNS.intersection(projected.columns)
    if overlap:
        raise AssertionError(f"Forbidden columns leaked into model input: {overlap}")
    return projected


def _row_to_record(row: dict[str, Any]) -> EssayRecord:
    return EssayRecord(
        essay_id=str(row["essay_id"]),
        base_essay_id=str(row["base_essay_id"]),
        partition=row["partition"],
        score=int(row["score_int"]),
        prompt_name=str(row["prompt_name"]),
        assignment=str(row["assignment"]),
        assignment_for_prompt=str(row["assignment_for_prompt"]),
        full_text=str(row["full_text"]),
        prompt_essay_text=str(row["prompt_essay_text"]),
        computed_word_count=int(row["computed_word_count"]),
        paragraph_count=int(row["paragraph_count"]),
        essay_word_count=str(row["essay_word_count"]),
        set=row["set"],
        pubpriv=str(row["pubpriv"]),
        economically_disadvantaged=str(row["economically_disadvantaged"]),
        student_disability_status=str(row["student_disability_status"]),
        ell_status=str(row["ell_status"]),
        race_ethnicity=str(row["race_ethnicity"]),
        gender=str(row["gender"]),
        grade_level=int(row["grade_level_int"]),
        task=str(row["task"]),
    )


def dataframe_to_records(df: pd.DataFrame) -> list[EssayRecord]:
    """Convert loaded dataset rows into validated `EssayRecord` objects."""
    rows: Iterable[dict[str, Any]] = df.to_dict(orient="records")  # type: ignore[assignment]
    return [_row_to_record(row) for row in rows]


def dataframe_to_model_inputs(df: pd.DataFrame) -> list[EssayModelInput]:
    """Convert dataset rows directly into leakage-free `EssayModelInput` objects."""
    projected = to_model_input_dataframe(df)
    rows: Iterable[dict[str, Any]] = projected.to_dict(orient="records")  # type: ignore[assignment]
    return [EssayModelInput.model_validate(row) for row in rows]
