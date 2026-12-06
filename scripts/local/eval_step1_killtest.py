"""Step 1c (CPU Local): Leak-free Fold 0 Kill-Test evaluation & Go/No-Go gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aes_am.config import load_config
from aes_am.data import load_source_texts
from aes_am.data.splits import make_stratified_group_folds
from aes_am.eval import (
    build_full_evaluation_report,
    load_b0b_baseline_predictions,
    save_run_artifacts,
)
from aes_am.features import assemble_discourse_features
from aes_am.models import (
    compute_qwk,
    run_cv_lgbm_regressor,
    run_cv_ridge,
    select_prompt_calibration_alpha_oof,
)


def _row_summary(name: str, oof_qwk: float, report: dict[str, Any] | None = None) -> dict[str, Any]:
    if report is None:
        return {"system": name, "nested_cv_qwk": round(oof_qwk, 4)}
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
        "nested_cv_qwk": round(oof_qwk, 4),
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
    parser = argparse.ArgumentParser(description="Evaluate Fold 0 Span Miner Kill-Test.")
    parser.add_argument("--step0-config", default="configs/step0_local.yaml")
    parser.add_argument("--step1-config", default="configs/step1_span_miner.yaml")
    parser.add_argument("--miner-fold-dir", default=None, help="Override miner/fold{k} dir")
    parser.add_argument("--out-dir", default=None, help="Override output directory")
    args = parser.parse_args()

    cfg0 = load_config(args.step0_config)
    cfg1 = load_config(args.step1_config)
    seed = int(cfg1["seed"])
    fold = int(cfg1["fold"])

    proc_dir = Path(cfg1["paths"]["processed_dir"])
    miner_dir = (
        Path(args.miner_fold_dir)
        if args.miner_fold_dir
        else Path(cfg1["paths"]["miner_dir"]) / f"fold{fold}"
    )
    step0_dir = Path(cfg0["paths"]["output_dir"])
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg1["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Intrinsic Miner Audit
    miner_metrics = json.loads((miner_dir / f"fold{fold}_metrics.json").read_text(encoding="utf-8"))
    best_m = miner_metrics["best_metrics"]
    print("=== 1. Intrinsic Fold 0 Span-Miner Gold-Span Metrics ===")
    print(json.dumps(best_m, indent=2))

    # 2. Load Fold 0 Unseen Essays (~3,461) + Cached Source/Surface + Miner Features
    asap_train = pd.read_parquet(proc_dir / "asap_train_folds.parquet")
    val_df = pd.read_parquet(proc_dir / "asap_public_val.parquet")
    assert (val_df["pubpriv"].astype(str) == "public").all()

    train_ss = pd.read_parquet(proc_dir / "train_source_surface_feats.parquet")
    val_ss = pd.read_parquet(proc_dir / "val_source_surface_feats.parquet")
    s0_oof = pd.read_parquet(step0_dir / "s0_oof_preds.parquet")
    s0_val = pd.read_parquet(step0_dir / "s0_val_preds.parquet")

    f0_df = asap_train[asap_train["fold"] == fold].reset_index(drop=True)
    f0_ss = f0_df[["essay_id"]].merge(train_ss, on="essay_id", how="left").drop(columns=["essay_id"])
    va_ss = val_df[["essay_id"]].merge(val_ss, on="essay_id", how="left").drop(columns=["essay_id"])

    f0_s0 = f0_df[["essay_id"]].merge(s0_oof, on="essay_id", how="left")
    va_s0 = val_df[["essay_id"]].merge(s0_val, on="essay_id", how="left")

    source_texts = load_source_texts(cfg0["paths"]["source_texts_json"])
    baseline_df = load_b0b_baseline_predictions(cfg0["paths"]["baseline_b0b_predictions"])

    oof_agg = pd.read_parquet(miner_dir / f"fold{fold}_oof_token_agg.parquet")
    oof_sent = pd.read_parquet(miner_dir / f"fold{fold}_oof_sent_probs.parquet")
    val_agg = pd.read_parquet(miner_dir / f"fold{fold}_val_token_agg.parquet")
    val_sent = pd.read_parquet(miner_dir / f"fold{fold}_val_sent_probs.parquet")

    f0_disc, role_cols, eff_cols = assemble_discourse_features(f0_df, oof_agg, oof_sent, source_texts)
    va_disc, _, _ = assemble_discourse_features(val_df, val_agg, val_sent, source_texts)

    # Inner 5-fold StratifiedGroupKFold on Fold 0 unseen essays (~3,461 rows)
    inner_folds = make_stratified_group_folds(
        f0_df, matched_essay_ids=set(), n_splits=5, seed=seed + 100
    ).to_numpy(dtype=int)
    y_f0 = f0_df["score"].to_numpy(dtype=int)
    p_f0 = f0_df["prompt_name"].astype(str)
    p_va = val_df["prompt_name"].astype(str)

    tfidf_cfg = cfg0["features"]
    lgbm_cfg = {**cfg0["lgbm"], "n_estimators": 400, "min_child_samples": 15}
    alpha_grid = [float(a) for a in cfg0["calibration"]["alpha_grid"]]
    eval_cfg = cfg0["evaluation"]

    # Feature sets for clean ablation
    x_step0_f0 = f0_ss
    x_step0_va = va_ss

    x_role_pure_f0 = pd.concat([f0_ss, f0_disc[role_cols]], axis=1)
    x_role_pure_va = pd.concat([va_ss, va_disc[role_cols]], axis=1)

    x_roleeff_pure_f0 = pd.concat([f0_ss, f0_disc[role_cols + eff_cols]], axis=1)
    x_roleeff_pure_va = pd.concat([va_ss, va_disc[role_cols + eff_cols]], axis=1)

    # Direct Fold-0 models (trained ONLY on ~3,461 unseen Fold-0 essays -> tested on Public Val)
    specs = [
        ("K1-Step0", x_step0_f0, x_step0_va, True),
        ("K1-RoleOnly-Pure", x_role_pure_f0, x_role_pure_va, False),
        ("K1-RoleEff-Pure", x_roleeff_pure_f0, x_roleeff_pure_va, False),
        ("K1-RoleOnly-Hybrid", x_role_pure_f0, x_role_pure_va, True),
        ("K1-RoleEff-Hybrid", x_roleeff_pure_f0, x_roleeff_pure_va, True),
    ]

    summary_rows: list[dict[str, Any]] = []
    nested_qwks: dict[str, float] = {}
    val_qwks: dict[str, float] = {}

    for name, x_tr, x_va, use_tfidf in specs:
        res = run_cv_lgbm_regressor(
            name,
            x_tr,
            y_f0,
            p_f0,
            inner_folds,
            features_test=x_va,
            prompts_test=p_va,
            use_tfidf_svd=use_tfidf,
            texts_train=f0_df["full_text"],
            texts_test=val_df["full_text"],
            tfidf_cfg=tfidf_cfg,
            lgbm_cfg=lgbm_cfg,
            seed=seed,
        )
        assert res.test_raw is not None
        _, cal, _ = select_prompt_calibration_alpha_oof(y_f0, res.oof_raw, p_f0, inner_folds, alpha_grid)
        oof_int = cal.transform(res.oof_raw, p_f0)
        val_int = cal.transform(res.test_raw, p_va)
        nested_q = compute_qwk(y_f0, oof_int)
        nested_qwks[name] = nested_q

        report = build_full_evaluation_report(
            name,
            val_df,
            pred_int=val_int,
            pred_raw=res.test_raw,
            baseline_df=baseline_df,
            n_boot=int(eval_cfg["bootstrap_samples"]),
            max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
            min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
            seed=seed,
        )
        save_run_artifacts(out_dir, name, val_df, val_int, res.test_raw, report)
        val_qwks[name] = float(report["metrics"]["overall"]["qwk"])
        summary_rows.append(_row_summary(name, nested_q, report))

    # Leak-Free Meta Check: S0-Source-LGBM OOF pred (from folds != 0) + Discourse Role+Eff -> Ridge/LGBM meta on Fold 0
    meta_tr = pd.concat(
        [
            f0_s0[["s0_source_lgbm_raw", "s0_repro_raw"]],
            f0_ss[["computed_word_count", "copy6_ratio", "non_copied_word_count", "src_para_coverage_15"]],
            f0_disc[role_cols + eff_cols],
        ],
        axis=1,
    )
    meta_va = pd.concat(
        [
            va_s0[["s0_source_lgbm_raw", "s0_repro_raw"]],
            va_ss[["computed_word_count", "copy6_ratio", "non_copied_word_count", "src_para_coverage_15"]],
            va_disc[role_cols + eff_cols],
        ],
        axis=1,
    )
    meta_res = run_cv_ridge(
        "K1-Meta-Ridge",
        meta_tr,
        y_f0,
        p_f0,
        inner_folds,
        features_test=meta_va,
        prompts_test=p_va,
    )
    assert meta_res.test_raw is not None
    # Blend 50% S0-Source-LGBM + 50% Meta-Ridge (or direct Meta-Ridge)
    _, cal_m, _ = select_prompt_calibration_alpha_oof(
        y_f0, meta_res.oof_raw, p_f0, inner_folds, alpha_grid
    )
    meta_oof_int = cal_m.transform(meta_res.oof_raw, p_f0)
    meta_val_int = cal_m.transform(meta_res.test_raw, p_va)
    meta_nested_q = compute_qwk(y_f0, meta_oof_int)
    meta_report = build_full_evaluation_report(
        "K1-Meta-Ridge",
        val_df,
        pred_int=meta_val_int,
        pred_raw=meta_res.test_raw,
        baseline_df=baseline_df,
        n_boot=int(eval_cfg["bootstrap_samples"]),
        max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
        min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
        seed=seed,
    )
    save_run_artifacts(out_dir, "K1-Meta-Ridge", val_df, meta_val_int, meta_res.test_raw, meta_report)
    summary_rows.append(_row_summary("K1-Meta-Ridge", meta_nested_q, meta_report))

    # Also test simple residual blend with S0-Source-LGBM + Pure RoleEff (weight learned via nested CV on Fold 0)
    pure_res = run_cv_lgbm_regressor(
        "K1-RoleEff-Pure-tmp",
        x_roleeff_pure_f0,
        y_f0,
        p_f0,
        inner_folds,
        features_test=x_roleeff_pure_va,
        prompts_test=p_va,
        use_tfidf_svd=False,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
    )
    assert pure_res.test_raw is not None
    s0_f0_raw = f0_s0["s0_source_lgbm_raw"].to_numpy(dtype=float)
    s0_va_raw = va_s0["s0_source_lgbm_raw"].to_numpy(dtype=float)
    best_w = 0.7
    best_mse = 1e9
    for w in np.linspace(0.4, 0.95, 12):
        mse = float(np.mean((w * s0_f0_raw + (1.0 - w) * pure_res.oof_raw - y_f0) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_w = float(w)
    blend_f0 = best_w * s0_f0_raw + (1.0 - best_w) * pure_res.oof_raw
    blend_va = best_w * s0_va_raw + (1.0 - best_w) * pure_res.test_raw
    _, cal_b, _ = select_prompt_calibration_alpha_oof(y_f0, blend_f0, p_f0, inner_folds, alpha_grid)
    blend_f0_int = cal_b.transform(blend_f0, p_f0)
    blend_va_int = cal_b.transform(blend_va, p_va)
    blend_nested_q = compute_qwk(y_f0, blend_f0_int)
    blend_report = build_full_evaluation_report(
        "K1-S0+Pure-Blend",
        val_df,
        pred_int=blend_va_int,
        pred_raw=blend_va,
        baseline_df=baseline_df,
        n_boot=int(eval_cfg["bootstrap_samples"]),
        max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
        min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
        seed=seed,
    )
    blend_report["s0_weight"] = best_w
    save_run_artifacts(out_dir, "K1-S0+Pure-Blend", val_df, blend_va_int, blend_va, blend_report)
    summary_rows.append(_row_summary(f"K1-S0+Pure-Blend (w={best_w:.2f})", blend_nested_q, blend_report))

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "step1_killtest_summary.csv", index=False)

    # 3. Evaluate 3 Go/No-Go Gates
    gates = cfg1["kill_test_gates"]
    g1 = (
        best_m["eff_macro_f1"] >= float(gates["min_eff_macro_f1"])
        and best_m["eff_ineffective_f1"] > float(gates["min_ineffective_f1"])
        and best_m["eff_effective_f1"] > float(gates["min_effective_f1"])
    )
    delta_eff_vs_role_cv = nested_qwks["K1-RoleEff-Pure"] - nested_qwks["K1-RoleOnly-Pure"]
    delta_eff_vs_role_val = val_qwks["K1-RoleEff-Pure"] - val_qwks["K1-RoleOnly-Pure"]
    g2 = (
        delta_eff_vs_role_cv >= float(gates["min_delta_qwk_eff_vs_role"])
        and nested_qwks["K1-RoleEff-Pure"] >= float(gates["min_pure_qwk"])
    )
    delta_hybrid_vs_step0 = nested_qwks["K1-RoleEff-Hybrid"] - nested_qwks["K1-Step0"]
    best_meta_val_q = max(
        float(meta_report["metrics"]["overall"]["qwk"]),
        float(blend_report["metrics"]["overall"]["qwk"]),
    )
    g3 = (
        delta_hybrid_vs_step0 >= float(gates["min_delta_qwk_hybrid_vs_step0"])
        or best_meta_val_q >= float(gates["min_public_val_meta_qwk"])
    )

    verdict = {
        "gate1_intrinsic_miner": {"pass": g1, **best_m},
        "gate2_eff_beats_role": {
            "pass": g2,
            "delta_nested_cv_qwk": round(delta_eff_vs_role_cv, 4),
            "delta_public_val_qwk": round(delta_eff_vs_role_val, 4),
            "roleeff_pure_nested_cv_qwk": round(nested_qwks["K1-RoleEff-Pure"], 4),
        },
        "gate3_hybrid_gain": {
            "pass": g3,
            "delta_hybrid_vs_step0_cv": round(delta_hybrid_vs_step0, 4),
            "best_meta_public_val_qwk": round(best_meta_val_q, 4),
        },
        "OVERALL_GO_TO_STEP2": bool(g1 and g2 and g3),
    }
    (out_dir / "killtest_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    print("\n=== 2. Step 1 Kill-Test Summary Table ===")
    print(summary_df.to_string(index=False))
    print("\n=== 3. Go/No-Go Gate Verdict ===")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
