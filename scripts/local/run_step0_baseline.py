"""Step 0b (100% CPU Local): Reproduce B0b-LGBM and test Prompt-Aware Cal + Source-Fidelity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aes_am.config import load_config
from aes_am.data import load_source_texts
from aes_am.eval import (
    build_full_evaluation_report,
    load_b0b_baseline_predictions,
    save_run_artifacts,
)
from aes_am.features import extract_essay_surface_features, extract_source_fidelity_features
from aes_am.models import (
    apply_thresholds,
    compute_qwk,
    fit_global_thresholds,
    round_clip,
    run_cv_lgbm_regressor,
    run_cv_ordinal_lgbm,
    select_prompt_calibration_alpha_oof,
)


def _summarize_row(name: str, oof_qwk: float, report: dict[str, Any]) -> dict[str, Any]:
    ov = report["metrics"]["overall"]
    pp = report["metrics"]["per_prompt"]
    boot = report["bootstrap_vs_b0b"] or {}
    iso = report["iso_length"]
    ell_yes = next(
        (g for g in report["fairness"]["by_attribute"].get("ell_status", []) if g["group_value"] == "Yes"),
        {},
    )
    cowboy = pp.get('"A Cowboy Who Rode the Waves"', {})
    mars = pp.get("The Face on Mars", {})
    return {
        "system": name,
        "oof_qwk": round(oof_qwk, 4),
        "val_qwk": round(float(ov["qwk"]), 4),
        "val_macro_qwk": round(float(ov["prompt_macro_qwk"]), 4),
        "val_mae": round(float(ov["mae"]), 4),
        "cowboy_qwk": round(float(cowboy.get("qwk", 0.0)), 4),
        "mars_qwk": round(float(mars.get("qwk", 0.0)), 4),
        "iso_len_acc": round(float(iso["iso_length_acc"]), 4),
        "resid_wc_r": round(float(ov["length_bias"]["residual_word_count_r"]), 4),
        "ell_yes_mse": round(float(ell_yes.get("mean_signed_error_int", 0.0)), 4),
        "delta_vs_b0b": round(float(boot.get("delta_qwk", 0.0)), 4),
        "p_vs_b0b": round(float(boot.get("p_value_two_sided", 1.0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 0 CPU baseline and Source-Fidelity checks.")
    parser.add_argument("--config", default="configs/step0_local.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    paths = cfg["paths"]
    proc_dir = Path(paths["processed_dir"])
    out_dir = Path(paths["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(proc_dir / "asap_train_folds.parquet")
    val_df = pd.read_parquet(proc_dir / "asap_public_val.parquet")
    assert (val_df["pubpriv"].astype(str) == "public").all(), "Public Val guard failed!"

    source_texts = load_source_texts(paths["source_texts_json"])
    baseline_df = load_b0b_baseline_predictions(paths["baseline_b0b_predictions"])

    y_train = train_df["score"].to_numpy(dtype=int)
    folds = train_df["fold"].to_numpy(dtype=int)
    prompts_train = train_df["prompt_name"].astype(str)
    prompts_val = val_df["prompt_name"].astype(str)

    # 1. Surface + Source-Fidelity features (reuse cached parquets if present)
    tr_cache = proc_dir / "train_source_surface_feats.parquet"
    va_cache = proc_dir / "val_source_surface_feats.parquet"
    if tr_cache.exists() and va_cache.exists():
        print("Loading cached Source-Fidelity & Essay Surface features...")
        tr_cached = pd.read_parquet(tr_cache)
        va_cached = pd.read_parquet(va_cache)
        surf_cols = [
            "computed_word_count", "log_wc", "char_count", "avg_word_len",
            "unique_word_count", "non_copied_unique_word_count", "root_ttr",
            "sent_count", "mean_sent_len", "std_sent_len", "max_sent_len",
            "para_count", "mean_para_words", "punct_ratio",
        ]
        src_cols = [c for c in tr_cached.columns if c not in ["essay_id", *surf_cols]]
        src_tr = tr_cached[src_cols].copy()
        src_va = va_cached[src_cols].copy()
        surf_tr = tr_cached[surf_cols].copy()
        surf_va = va_cached[surf_cols].copy()
    else:
        print("Extracting Source-Fidelity & Essay Surface features...")
        src_tr = extract_source_fidelity_features(train_df, source_texts)
        src_va = extract_source_fidelity_features(val_df, source_texts)
        surf_tr = extract_essay_surface_features(train_df, copy6_ratios=src_tr["copy6_ratio"])
        surf_va = extract_essay_surface_features(val_df, copy6_ratios=src_va["copy6_ratio"])

        pd.concat([train_df[["essay_id"]], src_tr, surf_tr], axis=1).to_parquet(
            tr_cache, index=False
        )
        pd.concat([val_df[["essay_id"]], src_va, surf_va], axis=1).to_parquet(
            va_cache, index=False
        )

    repro_tr = surf_tr[["computed_word_count"]].copy()
    repro_va = surf_va[["computed_word_count"]].copy()
    surf_only_cols = [c for c in surf_tr.columns if c != "non_copied_unique_word_count"]
    surface_tr = surf_tr[surf_only_cols].copy()
    surface_va = surf_va[surf_only_cols].copy()
    source_plus_tr = pd.concat([surf_tr, src_tr], axis=1)
    source_plus_va = pd.concat([surf_va, src_va], axis=1)

    tfidf_cfg = cfg["features"]
    lgbm_cfg = cfg["lgbm"]
    alpha_grid = [float(a) for a in cfg["calibration"]["alpha_grid"]]
    eval_cfg = cfg["evaluation"]

    # 2. Train Step 0 models on identical 5-fold CV
    print("Training S0-Repro (TF-IDF+SVD + computed_word_count + prompt)...")
    res_repro = run_cv_lgbm_regressor(
        "S0-Repro",
        repro_tr,
        y_train,
        prompts_train,
        folds,
        features_test=repro_va,
        prompts_test=prompts_val,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        texts_test=val_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )

    print("Training S0-Surface (TF-IDF+SVD + Essay Surface, no Source-Fidelity)...")
    res_surface = run_cv_lgbm_regressor(
        "S0-Surface",
        surface_tr,
        y_train,
        prompts_train,
        folds,
        features_test=surface_va,
        prompts_test=prompts_val,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        texts_test=val_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )

    print("Training S0-Source-LGBM (+ Source-Fidelity + Essay Surface)...")
    res_src_lgbm = run_cv_lgbm_regressor(
        "S0-Source-LGBM",
        source_plus_tr,
        y_train,
        prompts_train,
        folds,
        features_test=source_plus_va,
        prompts_test=prompts_val,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        texts_test=val_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )

    print("Training S0-Source-Ordinal (+ Source-Fidelity + Essay Surface)...")
    res_src_ord = run_cv_ordinal_lgbm(
        "S0-Source-Ordinal",
        source_plus_tr,
        y_train,
        prompts_train,
        folds,
        features_test=source_plus_va,
        prompts_test=prompts_val,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        texts_test=val_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )

    # Save OOF predictions for zero-leakage Step 1 residual check
    oof_save = pd.DataFrame(
        {
            "essay_id": train_df["essay_id"].astype(str),
            "fold": folds,
            "s0_repro_raw": res_repro.oof_raw,
            "s0_surface_raw": res_surface.oof_raw,
            "s0_source_lgbm_raw": res_src_lgbm.oof_raw,
            "s0_source_ord_raw": res_src_ord.oof_raw,
        }
    )
    oof_save.to_parquet(out_dir / "s0_oof_preds.parquet", index=False)

    val_save = pd.DataFrame(
        {
            "essay_id": val_df["essay_id"].astype(str),
            "s0_repro_raw": res_repro.test_raw,
            "s0_surface_raw": res_surface.test_raw,
            "s0_source_lgbm_raw": res_src_lgbm.test_raw,
            "s0_source_ord_raw": res_src_ord.test_raw,
        }
    )
    val_save.to_parquet(out_dir / "s0_val_preds.parquet", index=False)

    # 3. Evaluate all systems cleanly (thresholds fitted 100% on OOF Train)
    summary_rows: list[dict[str, Any]] = []

    # Reference B0b-LGBM (using our exact evaluator for apples-to-apples Iso-Length & Fairness)
    b0b_aligned = val_df[["essay_id"]].merge(baseline_df, on="essay_id", how="inner")
    b0b_report = build_full_evaluation_report(
        "B0b-LGBM-ref",
        val_df,
        pred_int=b0b_aligned["b0b_pred_int"].to_numpy(dtype=int),
        pred_raw=b0b_aligned["b0b_pred_raw"].to_numpy(dtype=float),
        baseline_df=baseline_df,
        n_boot=int(eval_cfg["bootstrap_samples"]),
        max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
        min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
        seed=seed,
    )
    summary_rows.append(_summarize_row("B0b-LGBM (ref)", 0.8111, b0b_report))

    def eval_and_record(
        run_id: str,
        oof_raw: np.ndarray,
        val_raw: np.ndarray,
        mode: str,
    ) -> None:
        if mode == "round_clip":
            oof_int = round_clip(oof_raw)
            val_int = round_clip(val_raw)
            cal_meta: dict[str, Any] = {"mode": "round_clip"}
        elif mode == "global":
            th = fit_global_thresholds(y_train, oof_raw)
            oof_int = apply_thresholds(oof_raw, th)
            val_int = apply_thresholds(val_raw, th)
            cal_meta = {"mode": "global", "thresholds": [float(x) for x in th]}
        else:
            alpha, cal, alpha_scores = select_prompt_calibration_alpha_oof(
                y_train, oof_raw, prompts_train, folds, alpha_grid
            )
            oof_int = cal.transform(oof_raw, prompts_train)
            val_int = cal.transform(val_raw, prompts_val)
            cal_meta = {
                "mode": "prompt_aware",
                "selected_alpha": alpha,
                "nested_alpha_qwk": alpha_scores,
            }

        oof_qwk = compute_qwk(y_train, oof_int)
        report = build_full_evaluation_report(
            run_id,
            val_df,
            pred_int=val_int,
            pred_raw=val_raw,
            baseline_df=baseline_df,
            n_boot=int(eval_cfg["bootstrap_samples"]),
            max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
            min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
            seed=seed,
        )
        report["calibration"] = cal_meta
        report["oof_qwk"] = oof_qwk
        save_run_artifacts(out_dir, run_id, val_df, val_int, val_raw, report)
        summary_rows.append(_summarize_row(run_id, oof_qwk, report))

    assert res_repro.test_raw is not None
    assert res_surface.test_raw is not None
    assert res_src_lgbm.test_raw is not None
    assert res_src_ord.test_raw is not None

    eval_and_record("S0-Repro", res_repro.oof_raw, res_repro.test_raw, mode="global")
    eval_and_record("S0-PromptCal", res_repro.oof_raw, res_repro.test_raw, mode="prompt_aware")
    eval_and_record("S0-Surface-Global", res_surface.oof_raw, res_surface.test_raw, mode="global")
    eval_and_record("S0-Surface-PromptCal", res_surface.oof_raw, res_surface.test_raw, mode="prompt_aware")
    eval_and_record("S0-Source-LGBM-Global", res_src_lgbm.oof_raw, res_src_lgbm.test_raw, mode="global")
    eval_and_record("S0-Source-LGBM", res_src_lgbm.oof_raw, res_src_lgbm.test_raw, mode="prompt_aware")
    eval_and_record("S0-Source-Ordinal", res_src_ord.oof_raw, res_src_ord.test_raw, mode="prompt_aware")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "step0_summary.csv", index=False)
    (out_dir / "top_importances.json").write_text(
        json.dumps(
            {
                "S0-Source-LGBM": res_src_lgbm.top_importances,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n=== Step 0 Summary (Official Public Validation, n=2,257) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
