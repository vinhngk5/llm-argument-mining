"""Step 0a (100% CPU Local): Clean data, enforce leak guards, build 5-fold CV, export parquets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aes_am.config import load_config
from aes_am.data import (
    extract_persuade_spans,
    load_asap_train_and_public_val,
    load_source_texts,
    make_stratified_group_folds,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free parquet packs for Step 0/1/2.")
    parser.add_argument("--config", default="configs/step0_local.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    out_dir = Path(paths["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading verified source texts (is_source_content=True only)...")
    source_texts = load_source_texts(paths["source_texts_json"])

    print("Loading ASAP Official Train and Public Validation (Private Test hard-blocked)...")
    train_df, val_df = load_asap_train_and_public_val(
        paths["asap_train_csv"],
        paths["asap_test_csv"],
        source_texts,
    )

    blacklist = set(cfg.get("persuade_blacklist_ids", []))
    print(f"Extracting PERSUADE 2.0 spans (blacklist={sorted(blacklist)})...")
    matched_df, indep_df, persuade_audit = extract_persuade_spans(
        paths["persuade_train_csv"],
        paths["persuade_test_csv"],
        train_df,
        val_df,
        blacklist_ids=blacklist,
    )

    matched_ids = set(matched_df["essay_id"].astype(str))
    folds = make_stratified_group_folds(
        train_df,
        matched_essay_ids=matched_ids,
        n_splits=int(cfg["n_splits"]),
        seed=int(cfg["seed"]),
    )
    train_df["fold"] = folds.astype(int)
    fold_map = dict(zip(train_df["essay_id"].astype(str), train_df["fold"].astype(int), strict=True))
    matched_df["fold"] = matched_df["essay_id"].astype(str).map(fold_map).astype(int)

    # Save compact parquet packs (~35 MB total for Colab upload)
    train_df.to_parquet(out_dir / "asap_train_folds.parquet", index=False)
    val_df.to_parquet(out_dir / "asap_public_val.parquet", index=False)
    matched_df.to_parquet(out_dir / "persuade_train_spans.parquet", index=False)
    indep_df.to_parquet(out_dir / "persuade_independent_spans.parquet", index=False)

    fold_counts = {str(k): int((train_df["fold"] == k).sum()) for k in sorted(train_df["fold"].unique())}
    fold_matched = {
        str(k): int((matched_df["fold"] == k).sum()) for k in sorted(matched_df["fold"].unique())
    }
    audit = {
        "asap_train_rows": int(len(train_df)),
        "asap_public_val_rows": int(len(val_df)),
        "fold_train_counts": fold_counts,
        "fold_matched_persuade_counts": fold_matched,
        "persuade_blacklist_ids": sorted(blacklist),
        **persuade_audit,
    }
    (out_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"Saved Step 0 parquet packs to {out_dir}")


if __name__ == "__main__":
    main()
