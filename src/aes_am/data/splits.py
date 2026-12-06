"""Leak-free StratifiedGroupKFold split construction by base_essay_id."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_stratified_group_folds(
    train_df: pd.DataFrame,
    matched_essay_ids: set[str],
    n_splits: int = 5,
    seed: int = 42,
) -> pd.Series:
    """Assign 5-fold CV IDs grouped by base_essay_id and stratified by prompt x score x has_persuade."""
    has_persuade = train_df["essay_id"].isin(matched_essay_ids).astype(int)
    raw_key = (
        train_df["prompt_name"].astype(str)
        + "__"
        + train_df["score"].astype(str)
        + "__"
        + has_persuade.astype(str)
    )
    # Collapse rare strata (< n_splits unique groups) gracefully
    groups = train_df["base_essay_id"].astype(str)
    group_df = pd.DataFrame({"group": groups, "raw": raw_key, "prompt": train_df["prompt_name"], "score": train_df["score"]})
    raw_group_counts = group_df.groupby("raw")["group"].nunique()
    rare_raw = set(raw_group_counts[raw_group_counts < n_splits].index)

    fallback_1 = train_df["prompt_name"].astype(str) + "__" + train_df["score"].astype(str)
    key_1 = raw_key.where(~raw_key.isin(rare_raw), fallback_1)

    group_df["k1"] = key_1
    k1_group_counts = group_df.groupby("k1")["group"].nunique()
    rare_k1 = set(k1_group_counts[k1_group_counts < n_splits].index)
    strat_key = key_1.where(~key_1.isin(rare_k1), train_df["prompt_name"].astype(str))

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = pd.Series(-1, index=train_df.index, dtype="int64", name="fold")
    for fold_idx, (_, val_idx) in enumerate(splitter.split(train_df, strat_key, groups=groups)):
        folds.iloc[val_idx] = fold_idx

    if (folds < 0).any():
        raise RuntimeError("Some training rows were not assigned a fold.")

    # Verify strict group isolation across folds
    for k in range(n_splits):
        val_groups = set(groups.loc[folds == k])
        tr_groups = set(groups.loc[folds != k])
        overlap = val_groups & tr_groups
        assert not overlap, f"Group overlap detected in fold {k}: {len(overlap)} groups"

    return folds
