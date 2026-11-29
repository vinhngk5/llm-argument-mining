"""Tests verifying all 6 split & anchor invariants (`docs/04_DATA_SPLIT_PROTOCOL.md §5`)."""

from __future__ import annotations

import json
from pathlib import Path

from llm_aes.data.loader import OFFICIAL_PARTITION_COUNTS, load_raw_dataset
from llm_aes.data.splits import (
    COWBOY_PROMPT_NAME,
    AnchorsManifest,
    PartitionManifest,
    PublicPilotIds,
    find_colliding_base_ids,
    sample_public_pilot_ids,
    select_anchor_essays,
)

SPLITS_DIR = Path("data/processed/splits")


def test_all_six_split_and_anchor_invariants() -> None:
    """Enforce the 6 mandatory invariants in `docs/04_DATA_SPLIT_PROTOCOL.md §5`."""
    df = load_raw_dataset()
    anchors_path = SPLITS_DIR / "anchors.json"
    manifest_path = SPLITS_DIR / "partition_manifest.json"
    pilot_path = SPLITS_DIR / "public_pilot_ids.json"

    assert anchors_path.exists()
    assert manifest_path.exists()
    assert pilot_path.exists()

    anchors = AnchorsManifest.model_validate_json(
        anchors_path.read_text(encoding="utf-8")
    )
    manifest = PartitionManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    pilot = PublicPilotIds.model_validate_json(pilot_path.read_text(encoding="utf-8"))

    # Invariant 1: Exact preserved official partition counts
    assert manifest.partition_counts == OFFICIAL_PARTITION_COUNTS
    assert manifest.total_essays == 24728

    # Invariant 2: 100% of anchor essay_ids belong to Official Train (`set == "train"`)
    entries = anchors.all_entries()
    assert len(entries) == 21  # 7 prompts * 3 scores
    anchor_ids = {entry.essay_id for entry in entries}
    train_df = df.loc[df["partition"] == "official_train"]
    assert anchor_ids.issubset(set(train_df["essay_id"]))

    # Invariant 3: Zero base_essay_id overlap with Official Public Validation or Private Test
    anchor_base_ids = {entry.base_essay_id for entry in entries}
    pub_df = df.loc[df["partition"] == "official_public_val"]
    priv_df = df.loc[df["partition"] == "official_private_test"]
    assert anchor_base_ids.isdisjoint(set(pub_df["base_essay_id"]))
    assert anchor_base_ids.isdisjoint(set(priv_df["base_essay_id"]))
    assert manifest.anchor_overlap_with_public_or_private == 0

    # Invariant 4: Zero anomalous IDs (`_cleaned` collisions, `20506`, Train `NA`) in anchors.json
    colliding, cross_split, within_train = find_colliding_base_ids(df)
    assert len(colliding) == 6
    assert len(cross_split) == 2
    assert len(within_train) == 4
    assert "AAAOPP13416000020506" in within_train
    assert anchor_base_ids.isdisjoint(set(colliding))
    na_train_ids = set(train_df.loc[train_df["assignment"] == "NA", "essay_id"])
    assert len(na_train_ids) == 18
    assert anchor_ids.isdisjoint(na_train_ids)

    # Invariant 5: Scores match {2, 4, 6} except Cowboy {2, 4, 5} with fallback_used=True
    for prompt_name, prompt_entries in anchors.anchors_by_prompt.items():
        scores = [e.score for e in prompt_entries]
        if prompt_name == COWBOY_PROMPT_NAME:
            assert scores == [2, 4, 5]
            assert [e.fallback_used for e in prompt_entries] == [False, False, True]
        else:
            assert scores == [2, 4, 6]
            assert [e.fallback_used for e in prompt_entries] == [False, False, False]

    # Invariant 6: 100% of `public_pilot_ids.json` belong to `official_public_val`
    assert pilot.source_partition == "official_public_val"
    assert pilot.actual_size == len(pilot.essay_ids)
    assert set(pilot.essay_ids).issubset(set(pub_df["essay_id"]))


def test_anchor_selection_and_pilot_sampling_are_deterministic() -> None:
    """Re-running selection with `seed=42` yields byte-identical JSON manifests."""
    df = load_raw_dataset()
    anchors_disk = json.loads((SPLITS_DIR / "anchors.json").read_text(encoding="utf-8"))
    anchors_fresh = json.loads(select_anchor_essays(df, seed=42).model_dump_json())
    assert anchors_fresh == anchors_disk

    pilot_disk = json.loads(
        (SPLITS_DIR / "public_pilot_ids.json").read_text(encoding="utf-8")
    )
    pilot_fresh = json.loads(sample_public_pilot_ids(df, seed=42).model_dump_json())
    assert pilot_fresh == pilot_disk
