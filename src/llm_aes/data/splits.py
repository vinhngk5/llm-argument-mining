"""Reproducible Anchor Essay selection (`Official Train`) and partition manifests (`ADR-003`)."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from llm_aes.data.loader import (
    DEFAULT_RAW_DIR,
    OFFICIAL_PARTITION_COUNTS,
    TEST_CSV_NAME,
    TRAIN_CSV_NAME,
    load_raw_dataset,
)

RANDOM_SEED = 42
STANDARD_ANCHOR_SCORES: tuple[int, ...] = (2, 4, 6)
COWBOY_PROMPT_NAME = '"A Cowboy Who Rode the Waves"'
COWBOY_ANCHOR_SCORES: tuple[int, ...] = (2, 4, 5)
DEFAULT_PILOT_SAMPLE_SIZE = 250
DEFAULT_SPLITS_DIR = Path("data/processed/splits")


class AnchorEssayEntry(BaseModel):
    """Single deterministically selected Few-shot anchor example from Official Train."""

    model_config = ConfigDict(frozen=True)

    essay_id: str
    base_essay_id: str
    prompt_name: str
    score: int = Field(ge=1, le=6)
    computed_word_count: int = Field(ge=1)
    cell_median_word_count: float = Field(gt=0.0)
    cell_p25_word_count: float = Field(gt=0.0)
    cell_p75_word_count: float = Field(gt=0.0)
    fallback_used: bool = False
    raw_text_sha256: str


class AnchorsManifest(BaseModel):
    """Reproducible anchor collection generated exclusively from `official_train`."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    seed: int = RANDOM_SEED
    source_partition: str = "official_train"
    anchors_by_prompt: dict[str, list[AnchorEssayEntry]]
    excluded_candidate_base_ids: list[str]
    excluded_na_assignment_ids: list[str]

    def all_entries(self) -> list[AnchorEssayEntry]:
        """Flatten all anchor entries across prompts in deterministic prompt order."""
        entries: list[AnchorEssayEntry] = []
        for prompt_name in sorted(self.anchors_by_prompt):
            entries.extend(self.anchors_by_prompt[prompt_name])
        return entries


class PartitionManifest(BaseModel):
    """Audit manifest capturing raw CSV hashes, invariant counts, and zero anchor leakage."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    train_csv_sha256: str
    test_csv_sha256: str
    partition_counts: dict[str, int]
    total_essays: int
    colliding_base_essay_ids: list[str]
    cross_split_duplicate_base_ids: list[str]
    within_train_duplicate_base_ids: list[str]
    train_na_assignment_essay_ids: list[str]
    anchor_excluded_train_essay_ids: list[str]
    anchor_overlap_with_public_or_private: int = 0


class PublicPilotIds(BaseModel):
    """Stratified reproducible subset drawn strictly from `official_public_val`."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    seed: int = RANDOM_SEED
    source_partition: str = "official_public_val"
    target_size: int = Field(ge=1)
    actual_size: int = Field(ge=1)
    essay_ids: list[str]
    counts_by_prompt: dict[str, int]
    counts_by_score: dict[str, int]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def find_colliding_base_ids(
    df: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """Return sorted `(all_colliding, cross_split, within_train)` `base_essay_id` lists."""
    counts = df["base_essay_id"].value_counts()
    colliding = sorted(str(bid) for bid, cnt in counts.items() if int(cnt) > 1)

    cross_split: list[str] = []
    within_train: list[str] = []
    for bid in colliding:
        sub = df.loc[df["base_essay_id"] == bid]
        parts = set(sub["partition"].astype(str).tolist())
        if len(parts) > 1:
            cross_split.append(bid)
        elif parts == {"official_train"}:
            within_train.append(bid)
    return colliding, sorted(cross_split), sorted(within_train)


def select_anchor_essays(
    df: pd.DataFrame,
    *,
    seed: int = RANDOM_SEED,
) -> AnchorsManifest:
    """Select `{2, 4, 6}` (Cowboy `{2, 4, 5}`) anchors exclusively from `official_train`.

    Excludes colliding `_cleaned` `base_essay_id`s and `assignment == "NA"` rows from
    the candidate pool without deleting any row from the dataset.
    """
    colliding_base_ids, _, _ = find_colliding_base_ids(df)
    colliding_set = set(colliding_base_ids)

    train_df = (
        df.loc[df["partition"] == "official_train"].sort_values("essay_id").copy()
    )
    na_train_ids = sorted(
        train_df.loc[train_df["assignment"] == "NA", "essay_id"].astype(str).tolist()
    )

    clean_pool = train_df.loc[
        (~train_df["base_essay_id"].isin(colliding_set))
        & (train_df["assignment"] != "NA")
    ].copy()

    anchors_by_prompt: dict[str, list[AnchorEssayEntry]] = {}
    for prompt_name in sorted(clean_pool["prompt_name"].astype(str).unique().tolist()):
        prompt_df = clean_pool.loc[clean_pool["prompt_name"] == prompt_name]
        is_cowboy = prompt_name == COWBOY_PROMPT_NAME
        target_scores = COWBOY_ANCHOR_SCORES if is_cowboy else STANDARD_ANCHOR_SCORES

        selected_entries: list[AnchorEssayEntry] = []
        for target_score in target_scores:
            cell = prompt_df.loc[prompt_df["score_int"] == target_score].copy()
            if cell.empty:
                raise ValueError(
                    f"No clean candidate essays in Official Train for {prompt_name!r}, score={target_score}"
                )

            p25 = float(cell["computed_word_count"].quantile(0.25))
            median_wc = float(cell["computed_word_count"].quantile(0.50))
            p75 = float(cell["computed_word_count"].quantile(0.75))

            iqr_cell = cell.loc[
                (cell["computed_word_count"] >= p25)
                & (cell["computed_word_count"] <= p75)
            ].copy()
            if iqr_cell.empty:
                iqr_cell = cell.copy()

            iqr_cell["_dist"] = (iqr_cell["computed_word_count"] - median_wc).abs()
            chosen = iqr_cell.sort_values(
                ["_dist", "essay_id"], ascending=[True, True]
            ).iloc[0]

            selected_entries.append(
                AnchorEssayEntry(
                    essay_id=str(chosen["essay_id"]),
                    base_essay_id=str(chosen["base_essay_id"]),
                    prompt_name=prompt_name,
                    score=target_score,
                    computed_word_count=int(chosen["computed_word_count"]),
                    cell_median_word_count=round(median_wc, 2),
                    cell_p25_word_count=round(p25, 2),
                    cell_p75_word_count=round(p75, 2),
                    fallback_used=bool(is_cowboy and target_score == 5),
                    raw_text_sha256=_sha256_bytes(
                        str(chosen["full_text"]).encode("utf-8")
                    ),
                )
            )
        anchors_by_prompt[prompt_name] = selected_entries

    return AnchorsManifest(
        seed=seed,
        anchors_by_prompt=anchors_by_prompt,
        excluded_candidate_base_ids=colliding_base_ids,
        excluded_na_assignment_ids=na_train_ids,
    )


def build_partition_manifest(
    df: pd.DataFrame,
    anchors: AnchorsManifest,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> PartitionManifest:
    """Build auditable partition & anchor-isolation manifest."""
    colliding, cross_split, within_train = find_colliding_base_ids(df)
    train_df = df.loc[df["partition"] == "official_train"]
    eval_df = df.loc[df["partition"] != "official_train"]

    na_train_ids = sorted(
        train_df.loc[train_df["assignment"] == "NA", "essay_id"].astype(str).tolist()
    )
    excluded_train_ids = sorted(
        train_df.loc[
            train_df["base_essay_id"].isin(colliding)
            | (train_df["assignment"] == "NA"),
            "essay_id",
        ]
        .astype(str)
        .tolist()
    )

    anchor_base_ids = {entry.base_essay_id for entry in anchors.all_entries()}
    eval_base_ids = set(eval_df["base_essay_id"].astype(str).tolist())
    overlap_count = len(anchor_base_ids.intersection(eval_base_ids))

    raw_counts = df["partition"].value_counts().to_dict()
    partition_counts: dict[str, int] = {
        str(part): int(raw_counts.get(part, 0)) for part in OFFICIAL_PARTITION_COUNTS
    }

    return PartitionManifest(
        train_csv_sha256=_sha256_file(raw_dir / TRAIN_CSV_NAME),
        test_csv_sha256=_sha256_file(raw_dir / TEST_CSV_NAME),
        partition_counts=partition_counts,
        total_essays=len(df),
        colliding_base_essay_ids=colliding,
        cross_split_duplicate_base_ids=cross_split,
        within_train_duplicate_base_ids=within_train,
        train_na_assignment_essay_ids=na_train_ids,
        anchor_excluded_train_essay_ids=excluded_train_ids,
        anchor_overlap_with_public_or_private=overlap_count,
    )


def sample_public_pilot_ids(
    df: pd.DataFrame,
    *,
    sample_size: int = DEFAULT_PILOT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> PublicPilotIds:
    """Deterministically draw stratified pilot IDs exclusively from `official_public_val`."""
    pub_df = (
        df.loc[df["partition"] == "official_public_val"]
        .sort_values("essay_id")
        .reset_index(drop=True)
    )
    total_pub = len(pub_df)
    if sample_size <= 0 or sample_size > total_pub:
        raise ValueError(f"sample_size must be in [1, {total_pub}], got {sample_size}")

    rng = np.random.default_rng(seed)
    strata: list[tuple[tuple[str, int], list[str]]] = []
    for (prompt_name, score_val), group in pub_df.groupby(
        ["prompt_name", "score_int"], sort=True
    ):
        ids = sorted(group["essay_id"].astype(str).tolist())
        strata.append(((str(prompt_name), int(str(score_val))), ids))

    quotas: dict[tuple[str, int], int] = {}
    remainders: list[tuple[float, tuple[str, int]]] = []
    for key, ids in strata:
        exact = (len(ids) / total_pub) * sample_size
        base_q = max(1, int(exact))
        base_q = min(base_q, len(ids))
        quotas[key] = base_q
        remainders.append((exact - int(exact), key))

    # Adjust quotas cleanly to match exact `sample_size`
    while sum(quotas.values()) > sample_size:
        reducible = sorted(
            ((quotas[k], k) for k, _ in strata if quotas[k] > 1),
            reverse=True,
        )
        if not reducible:
            break
        _, drop_key = reducible[0]
        quotas[drop_key] -= 1

    if sum(quotas.values()) < sample_size:
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _, add_key in remainders:
            if sum(quotas.values()) >= sample_size:
                break
            stratum_len = dict(strata)[add_key]
            if quotas[add_key] < len(stratum_len):
                quotas[add_key] += 1

    chosen_ids: list[str] = []
    for key, ids in strata:
        q = quotas[key]
        picked_idx = rng.choice(len(ids), size=q, replace=False)
        for idx in sorted(int(i) for i in picked_idx):
            chosen_ids.append(ids[idx])

    chosen_ids.sort()
    chosen_df = pub_df.loc[pub_df["essay_id"].isin(set(chosen_ids))]
    counts_by_prompt = {
        str(k): int(v)
        for k, v in chosen_df["prompt_name"].value_counts().sort_index().items()
    }
    counts_by_score = {
        str(k): int(v)
        for k, v in chosen_df["score_int"].value_counts().sort_index().items()
    }

    return PublicPilotIds(
        seed=seed,
        target_size=sample_size,
        actual_size=len(chosen_ids),
        essay_ids=chosen_ids,
        counts_by_prompt=counts_by_prompt,
        counts_by_score=counts_by_score,
    )


def generate_splits_artifacts(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_SPLITS_DIR,
    pilot_size: int = DEFAULT_PILOT_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[AnchorsManifest, PartitionManifest, PublicPilotIds]:
    """Generate and write `anchors.json`, `partition_manifest.json`, and `public_pilot_ids.json`."""
    df = load_raw_dataset(raw_dir=raw_dir, verify_counts=True)
    anchors = select_anchor_essays(df, seed=seed)
    manifest = build_partition_manifest(df, anchors, raw_dir=raw_dir)
    pilot = sample_public_pilot_ids(df, sample_size=pilot_size, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "anchors.json").write_text(
        anchors.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "partition_manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "public_pilot_ids.json").write_text(
        pilot.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return anchors, manifest, pilot


def main() -> None:
    """CLI entrypoint generating Phase 2 anchor and partition split manifests."""
    parser = argparse.ArgumentParser(
        description="Generate ASAP 2.0 Anchor Essays and official partition manifests."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--pilot-size", type=int, default=DEFAULT_PILOT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    anchors, manifest, pilot = generate_splits_artifacts(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        pilot_size=args.pilot_size,
        seed=args.seed,
    )
    print(
        f"Generated {len(anchors.all_entries())} anchors -> {args.output_dir / 'anchors.json'}"
    )
    print(
        f"Partition manifest ({manifest.total_essays} essays, overlap={manifest.anchor_overlap_with_public_or_private}) -> "
        f"{args.output_dir / 'partition_manifest.json'}"
    )
    print(
        f"Public pilot subset ({pilot.actual_size} essays) -> {args.output_dir / 'public_pilot_ids.json'}"
    )


if __name__ == "__main__":
    main()
