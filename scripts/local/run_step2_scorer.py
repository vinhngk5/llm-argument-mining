"""Step 2b (CPU Local): Full 5-fold Neuro-Symbolic Scorer, [0,1] Grid Blend & Mean-Preserving Cal."""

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
from aes_am.features import assemble_discourse_features
from aes_am.models import (
    compute_qwk,
    fit_oof_convex_blend,
    run_cv_lgbm_regressor,
    run_cv_ordinal_lgbm,
    run_cv_ridge,
    select_prompt_calibration_alpha_oof,
)

IN5_PROMPTS: frozenset[str] = frozenset(
    {
        '"A Cowboy Who Rode the Waves"',
        "Driverless cars",
        "Exploring Venus",
        "Facial action coding system",
        "The Face on Mars",
    }
)


def _extract_group_mse(report: dict[str, Any], attr: str, group_val: str) -> tuple[float, float]:
    for g in report["fairness"]["by_attribute"].get(attr, []):
        if g["group_value"] == group_val:
            return float(g["mean_signed_error_int"]), float(g["mean_signed_error_raw"])
    return 0.0, 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 2 full 5-fold Neuro-Symbolic scorer.")
    parser.add_argument("--config", default="configs/step2_full_hybrid.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    n_splits = int(cfg["n_splits"])
    paths = cfg["paths"]
    proc_dir = Path(paths["processed_dir"])
    miner_dir = Path(paths["miner_dir"])
    step0_dir = Path(paths["step0_dir"])
    out_dir = Path(paths["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(proc_dir / "asap_train_folds.parquet")
    val_df = pd.read_parquet(proc_dir / "asap_public_val.parquet")
    assert (val_df["pubpriv"].astype(str) == "public").all(), "Public Val isolation check failed!"

    train_ss = pd.read_parquet(proc_dir / "train_source_surface_feats.parquet")
    val_ss = pd.read_parquet(proc_dir / "val_source_surface_feats.parquet")
    s0_oof = pd.read_parquet(step0_dir / "s0_oof_preds.parquet")
    s0_val = pd.read_parquet(step0_dir / "s0_val_preds.parquet")
    source_texts = load_source_texts(paths["source_texts_json"])
    baseline_df = load_b0b_baseline_predictions(paths["baseline_b0b_predictions"])

    oof_agg_parts, oof_sent_parts = [], []
    val_agg_parts, val_sent_parts = [], []
    for k in range(n_splits):
        fdir = miner_dir / f"fold{k}"
        oof_agg_parts.append(pd.read_parquet(fdir / f"fold{k}_oof_token_agg.parquet"))
        oof_sent_parts.append(pd.read_parquet(fdir / f"fold{k}_oof_sent_probs.parquet"))
        val_agg_parts.append(pd.read_parquet(fdir / f"fold{k}_val_token_agg.parquet"))
        val_sent_parts.append(pd.read_parquet(fdir / f"fold{k}_val_sent_probs.parquet"))

    oof_agg_all = pd.concat(oof_agg_parts, ignore_index=True).drop_duplicates(subset=["essay_id"])
    oof_sent_all = pd.concat(oof_sent_parts, ignore_index=True)
    assert len(oof_agg_all) == len(train_df), (
        f"Expected {len(train_df)} OOF miner rows, got {len(oof_agg_all)}"
    )

    val_agg_mean = (
        pd.concat(val_agg_parts, ignore_index=True).groupby("essay_id", as_index=False).mean()
    )
    val_sent_mean = (
        pd.concat(val_sent_parts, ignore_index=True)
        .groupby(["essay_id", "sent_idx"], as_index=False)
        .mean()
    )
    assert len(val_agg_mean) == len(val_df), (
        f"Expected {len(val_df)} Val miner rows, got {len(val_agg_mean)}"
    )

    tr_disc, role_cols, eff_cols = assemble_discourse_features(
        train_df, oof_agg_all, oof_sent_all, source_texts
    )
    va_disc, _, _ = assemble_discourse_features(
        val_df, val_agg_mean, val_sent_mean, source_texts
    )

    tr_ss_aligned = train_df[["essay_id"]].merge(train_ss, on="essay_id", how="left").drop(
        columns=["essay_id"]
    )
    va_ss_aligned = val_df[["essay_id"]].merge(val_ss, on="essay_id", how="left").drop(
        columns=["essay_id"]
    )
    assert not tr_ss_aligned.isna().any().any() and not va_ss_aligned.isna().any().any()

    x_full_tr = pd.concat([tr_ss_aligned, tr_disc[role_cols + eff_cols]], axis=1)
    x_full_va = pd.concat([va_ss_aligned, va_disc[role_cols + eff_cols]], axis=1)

    y_train = train_df["score"].to_numpy(dtype=int)
    folds = train_df["fold"].to_numpy(dtype=int)
    prompts_tr = train_df["prompt_name"].astype(str)
    prompts_va = val_df["prompt_name"].astype(str)
    in5_mask = prompts_tr.isin(IN5_PROMPTS).to_numpy()

    s0_oof_aligned = train_df[["essay_id"]].merge(s0_oof, on="essay_id", how="left")
    s0_val_aligned = val_df[["essay_id"]].merge(s0_val, on="essay_id", how="left")
    s0_src_oof = s0_oof_aligned["s0_source_lgbm_raw"].to_numpy(dtype=float)
    s0_src_va = s0_val_aligned["s0_source_lgbm_raw"].to_numpy(dtype=float)

    tfidf_cfg = cfg["features"]
    lgbm_cfg = cfg["lgbm"]
    alpha_grid = [float(a) for a in cfg["calibration"]["alpha_grid"]]
    eval_cfg = cfg["evaluation"]

    print("Training 5-fold NS-Pure (no TF-IDF), NS-Hybrid-LGBM, NS-Hybrid-Ordinal, and NS-Ridge...")
    res_pure = run_cv_lgbm_regressor(
        "NS-Pure",
        x_full_tr,
        y_train,
        prompts_tr,
        folds,
        features_test=x_full_va,
        prompts_test=prompts_va,
        use_tfidf_svd=False,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )
    res_hyb = run_cv_lgbm_regressor(
        "NS-Hybrid-LGBM",
        x_full_tr,
        y_train,
        prompts_tr,
        folds,
        features_test=x_full_va,
        prompts_test=prompts_va,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        texts_test=val_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )
    res_ord = run_cv_ordinal_lgbm(
        "NS-Hybrid-Ordinal",
        x_full_tr,
        y_train,
        prompts_tr,
        folds,
        features_test=x_full_va,
        prompts_test=prompts_va,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        texts_test=val_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )
    res_ridge = run_cv_ridge(
        "NS-Ridge",
        x_full_tr,
        y_train,
        prompts_tr,
        folds,
        features_test=x_full_va,
        prompts_test=prompts_va,
    )

    assert res_pure.test_raw is not None
    assert res_hyb.test_raw is not None
    assert res_ord.test_raw is not None
    assert res_ridge.test_raw is not None

    # Full [0.0, 1.0] step 0.05 OOF grid search between S0-Source-LGBM and NS-Pure
    grid_rows: list[dict[str, float]] = []
    best_w_grid = 0.5
    best_grid_mse = 1e9
    for w_val in np.round(np.linspace(0.0, 1.0, 21), 2):
        w = float(w_val)
        oof_cand = w * s0_src_oof + (1.0 - w) * res_pure.oof_raw
        mse_all = float(np.mean((oof_cand - y_train) ** 2))
        mse_in5 = float(np.mean((oof_cand[in5_mask] - y_train[in5_mask]) ** 2))
        grid_rows.append({"w_s0_source": w, "oof_mse_all": mse_all, "oof_mse_in5": mse_in5})
        if mse_all < best_grid_mse:
            best_grid_mse = mse_all
            best_w_grid = w

    pd.DataFrame(grid_rows).to_csv(out_dir / "blend_grid_curve.csv", index=False)
    grid_blend_oof = best_w_grid * s0_src_oof + (1.0 - best_w_grid) * res_pure.oof_raw
    grid_blend_va = best_w_grid * s0_src_va + (1.0 - best_w_grid) * res_pure.test_raw

    # Multi-model convex blend strictly learned on OOF Train
    oof_pool = {
        "S0-Source-LGBM": s0_src_oof,
        "NS-Pure": res_pure.oof_raw,
        "NS-Hybrid-LGBM": res_hyb.oof_raw,
        "NS-Hybrid-Ordinal": res_ord.oof_raw,
        "NS-Ridge": res_ridge.oof_raw,
    }
    va_pool = {
        "S0-Source-LGBM": s0_src_va,
        "NS-Pure": res_pure.test_raw,
        "NS-Hybrid-LGBM": res_hyb.test_raw,
        "NS-Hybrid-Ordinal": res_ord.test_raw,
        "NS-Ridge": res_ridge.test_raw,
    }
    weights = fit_oof_convex_blend(oof_pool, y_train)
    blend_oof = sum(weights[k] * oof_pool[k] for k in weights)
    blend_va = sum(weights[k] * va_pool[k] for k in weights)

    candidates: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("S0-Source-LGBM", s0_src_oof, s0_src_va),
        ("NS-Pure", res_pure.oof_raw, res_pure.test_raw),
        ("NS-Hybrid-LGBM", res_hyb.oof_raw, res_hyb.test_raw),
        ("NS-Hybrid-Ordinal", res_ord.oof_raw, res_ord.test_raw),
        ("NS-Ridge", res_ridge.oof_raw, res_ridge.test_raw),
        (f"NS-S0-GridBlend (w={best_w_grid:.2f})", grid_blend_oof, grid_blend_va),
        ("NS-Blend", blend_oof, blend_va),
    ]

    summary_rows: list[dict[str, Any]] = []
    # Evaluate both QWK-only (beta_mean=0.0) and Mean-Preserving (beta_mean=1.0) calibration
    cal_regimes: list[tuple[str, float, list[str]]] = [
        ("QWK", 0.0, [c[0] for c in candidates]),
        (
            "MeanPreserving",
            1.0,
            [
                "NS-Pure",
                "NS-Hybrid-LGBM",
                f"NS-S0-GridBlend (w={best_w_grid:.2f})",
                "NS-Blend",
            ],
        ),
    ]

    for cal_name, beta_mean, active_names in cal_regimes:
        for base_name, oof_raw, va_raw in candidates:
            if base_name not in active_names:
                continue
            run_id = base_name if cal_name == "QWK" else f"{base_name} [{cal_name}]"
            alpha, cal, _ = select_prompt_calibration_alpha_oof(
                y_train, oof_raw, prompts_tr, folds, alpha_grid, beta_mean=beta_mean
            )
            oof_int = cal.transform(oof_raw, prompts_tr)
            va_int = cal.transform(va_raw, prompts_va)
            oof_qwk_all = compute_qwk(y_train, oof_int)
            oof_qwk_in5 = compute_qwk(y_train[in5_mask], oof_int[in5_mask])

            rep = build_full_evaluation_report(
                run_id,
                val_df,
                pred_int=va_int,
                pred_raw=va_raw,
                baseline_df=baseline_df,
                n_boot=int(eval_cfg["bootstrap_samples"]),
                max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
                min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
                seed=seed,
            )
            rep["oof_qwk_all"] = oof_qwk_all
            rep["oof_qwk_in5"] = oof_qwk_in5
            rep["calibration_mode"] = cal_name
            rep["beta_mean"] = beta_mean
            rep["selected_alpha"] = alpha
            if base_name.startswith("NS-S0-GridBlend"):
                rep["grid_w_s0_source"] = best_w_grid
            if base_name == "NS-Blend":
                rep["blend_weights"] = weights
            save_run_artifacts(out_dir, run_id.replace(" ", "_").replace("/", "-"), val_df, va_int, va_raw, rep)

            ov = rep["metrics"]["overall"]
            pp = rep["metrics"]["per_prompt"]
            boot = rep["bootstrap_vs_b0b"] or {}
            ell_int, ell_raw = _extract_group_mse(rep, "ell_status", "Yes")
            dis_int, _ = _extract_group_mse(rep, "student_disability_status", "Identified as having disability")

            summary_rows.append(
                {
                    "system": run_id,
                    "oof_qwk_all": round(oof_qwk_all, 4),
                    "oof_qwk_in5": round(oof_qwk_in5, 4),
                    "val_qwk": round(float(ov["qwk"]), 4),
                    "val_macro_qwk": round(float(ov["prompt_macro_qwk"]), 4),
                    "val_mae": round(float(ov["mae"]), 4),
                    "cowboy_qwk": round(float(pp.get('"A Cowboy Who Rode the Waves"', {}).get("qwk", 0.0)), 4),
                    "mars_qwk": round(float(pp.get("The Face on Mars", {}).get("qwk", 0.0)), 4),
                    "iso_len_acc": round(float(rep["iso_length"]["iso_length_acc"]), 4),
                    "resid_wc_r": round(float(ov["length_bias"]["residual_word_count_r"]), 4),
                    "ell_mse_raw": round(ell_raw, 4),
                    "ell_mse_int": round(ell_int, 4),
                    "disab_mse": round(dis_int, 4),
                    "delta_vs_b0b": round(float(boot.get("delta_qwk", 0.0)), 4),
                    "p_vs_b0b": round(float(boot.get("p_value_two_sided", 1.0)), 4),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "step2_summary.csv", index=False)
    (out_dir / "blend_weights.json").write_text(
        json.dumps({"grid_w_s0_source": best_w_grid, "convex_blend": weights}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "ns_pure_top_importances.json").write_text(
        json.dumps(res_pure.top_importances, indent=2), encoding="utf-8"
    )
    print("\n=== Step 2 Full 5-Fold Summary (Official Public Validation, n=2,257) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
