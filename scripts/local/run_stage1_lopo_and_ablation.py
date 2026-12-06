"""Stage 1 CPU Local: LOPO Cross-Prompt Generalization, Prompt-Agnostic Demo, & 1-Fold vs 5-Fold."""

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
    evaluate_iso_length,
    evaluate_predictions,
    load_b0b_baseline_predictions,
    paired_bootstrap_vs_baseline,
    save_run_artifacts,
)
from aes_am.features import assemble_discourse_features
from aes_am.models import (
    fit_global_thresholds,
    fit_oof_convex_blend,
    predict_from_bundle_artifact,
    run_cv_lgbm_regressor,
    run_cv_ordinal_lgbm,
    run_cv_ridge,
    select_prompt_calibration_alpha_oof,
)
from aes_am.models.calibration import apply_thresholds

IN5_PROMPTS: tuple[str, ...] = (
    '"A Cowboy Who Rode the Waves"',
    "Driverless cars",
    "Exploring Venus",
    "Facial action coding system",
    "The Face on Mars",
)


def _load_5fold_and_1fold_miner(
    miner_dir: Path,
    n_splits: int,
    fast_fold: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    val_agg_5f = pd.concat(val_agg_parts, ignore_index=True).groupby("essay_id", as_index=False).mean()
    val_sent_5f = (
        pd.concat(val_sent_parts, ignore_index=True)
        .groupby(["essay_id", "sent_idx"], as_index=False)
        .mean()
    )
    val_agg_1f = val_agg_parts[fast_fold].copy()
    val_sent_1f = val_sent_parts[fast_fold].copy()
    return oof_agg_all, oof_sent_all, val_agg_5f, val_sent_5f, val_agg_1f, val_sent_1f


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LOPO cross-prompt, Prompt-Agnostic, and 1-Fold vs 5-Fold ablation."
    )
    parser.add_argument("--config", default="configs/step2_full_hybrid.yaml")
    parser.add_argument("--out-dir", default="outputs/v2/stage1_validation")
    parser.add_argument("--fast-fold", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    n_splits = int(cfg["n_splits"])
    paths = cfg["paths"]
    proc_dir = Path(paths["processed_dir"])
    miner_dir = Path(paths["miner_dir"])
    step0_dir = Path(paths["step0_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(proc_dir / "asap_train_folds.parquet")
    val_df = pd.read_parquet(proc_dir / "asap_public_val.parquet")
    assert (val_df["pubpriv"].astype(str) == "public").all(), "Public Val guard failed!"

    train_ss = pd.read_parquet(proc_dir / "train_source_surface_feats.parquet")
    val_ss = pd.read_parquet(proc_dir / "val_source_surface_feats.parquet")
    source_texts = load_source_texts(paths["source_texts_json"])
    baseline_df = load_b0b_baseline_predictions(paths["baseline_b0b_predictions"])
    s0_oof = pd.read_parquet(step0_dir / "s0_oof_preds.parquet")
    s0_val = pd.read_parquet(step0_dir / "s0_val_preds.parquet")

    oof_agg, oof_sent, val_agg_5f, val_sent_5f, val_agg_1f, val_sent_1f = _load_5fold_and_1fold_miner(
        miner_dir, n_splits=n_splits, fast_fold=args.fast_fold
    )
    tr_disc, role_cols, eff_cols = assemble_discourse_features(train_df, oof_agg, oof_sent, source_texts)
    va_disc_5f, _, _ = assemble_discourse_features(val_df, val_agg_5f, val_sent_5f, source_texts)
    va_disc_1f, _, _ = assemble_discourse_features(val_df, val_agg_1f, val_sent_1f, source_texts)

    tr_ss_al = train_df[["essay_id"]].merge(train_ss, on="essay_id", how="left").drop(columns=["essay_id"])
    va_ss_al = val_df[["essay_id"]].merge(val_ss, on="essay_id", how="left").drop(columns=["essay_id"])

    surf_cols = [
        "computed_word_count", "log_wc", "char_count", "avg_word_len",
        "unique_word_count", "non_copied_unique_word_count", "root_ttr",
        "sent_count", "mean_sent_len", "std_sent_len", "max_sent_len",
        "para_count", "mean_para_words", "punct_ratio",
    ]
    surf_no_src_cols = [c for c in surf_cols if c != "non_copied_unique_word_count"]
    disc_no_src_cols = [
        c
        for c in (role_cols + eff_cols)
        if c not in {
            "non_copied_effective_evidence_frac",
            "copied_evidence_frac",
            "non_copied_eff_evidence_score",
        }
    ]

    x_surf_tr = tr_ss_al[surf_no_src_cols].copy()
    x_surf_va = va_ss_al[surf_no_src_cols].copy()
    x_ss_tr = tr_ss_al.copy()
    x_ss_va = va_ss_al.copy()
    x_ns_tr = pd.concat([tr_ss_al, tr_disc[role_cols + eff_cols]], axis=1)
    x_ns_va_5f = pd.concat([va_ss_al, va_disc_5f[role_cols + eff_cols]], axis=1)
    x_ns_va_1f = pd.concat([va_ss_al, va_disc_1f[role_cols + eff_cols]], axis=1)
    x_nosrc_tr = pd.concat([tr_ss_al[surf_no_src_cols], tr_disc[disc_no_src_cols]], axis=1)
    x_nosrc_va_5f = pd.concat([va_ss_al[surf_no_src_cols], va_disc_5f[disc_no_src_cols]], axis=1)
    x_nosrc_va_1f = pd.concat([va_ss_al[surf_no_src_cols], va_disc_1f[disc_no_src_cols]], axis=1)

    tfidf_cfg = cfg["features"]
    lgbm_cfg = cfg["lgbm"]
    alpha_grid = [float(a) for a in cfg["calibration"]["alpha_grid"]]
    eval_cfg = cfg["evaluation"]

    # =========================================================================
    # Part A: Leave-One-Prompt-Out (LOPO) Cross-Prompt Generalization on 5 IN*
    # =========================================================================
    print("\n=== Part A: Running Leave-One-Prompt-Out (LOPO) across 5 IN* prompts ===")
    lopo_specs: list[tuple[str, pd.DataFrame, pd.DataFrame, bool]] = [
        ("LOPO-S0-Surface", x_surf_tr, x_surf_va, True),
        ("LOPO-S0-Source", x_ss_tr, x_ss_va, True),
        ("LOPO-NS-PromptAgnostic", x_ns_tr, x_ns_va_5f, False),
        ("LOPO-NS-NoSource", x_nosrc_tr, x_nosrc_va_5f, False),
    ]
    lopo_per_prompt_rows: list[dict[str, Any]] = []
    lopo_pooled: dict[str, dict[str, list[Any]]] = {
        name: {"idx": [], "raw": [], "int": []} for name, _, _, _ in lopo_specs
    }

    for held_prompt in IN5_PROMPTS:
        tr_mask = (train_df["prompt_name"].astype(str) != held_prompt).to_numpy()
        va_mask = (val_df["prompt_name"].astype(str) == held_prompt).to_numpy()
        tr_sub_df = train_df.loc[tr_mask].reset_index(drop=True)
        va_sub_df = val_df.loc[va_mask].reset_index(drop=True)
        y_sub_tr = tr_sub_df["score"].to_numpy(dtype=int)
        folds_sub = tr_sub_df["fold"].to_numpy(dtype=int)
        p_sub_tr = tr_sub_df["prompt_name"].astype(str)
        p_sub_va = va_sub_df["prompt_name"].astype(str)

        for sys_name, x_all_tr, x_all_va, use_tfidf in lopo_specs:
            x_tr_p = x_all_tr.loc[tr_mask].reset_index(drop=True)
            x_va_p = x_all_va.loc[va_mask].reset_index(drop=True)
            res = run_cv_lgbm_regressor(
                f"{sys_name}__{held_prompt}",
                x_tr_p,
                y_sub_tr,
                p_sub_tr,
                folds_sub,
                features_test=x_va_p,
                prompts_test=p_sub_va,
                use_tfidf_svd=use_tfidf,
                texts_train=tr_sub_df["full_text"],
                texts_test=va_sub_df["full_text"],
                tfidf_cfg=tfidf_cfg,
                lgbm_cfg=lgbm_cfg,
                seed=seed,
                use_prompt_feature=False,
                return_artifacts=False,
            )
            assert res.test_raw is not None
            th = fit_global_thresholds(y_sub_tr, res.oof_raw, beta_mean=1.0)
            pred_int = apply_thresholds(res.test_raw, th)
            ev = evaluate_predictions(va_sub_df, pred_int=pred_int, pred_raw=res.test_raw)
            iso = evaluate_iso_length(
                va_sub_df,
                pred_raw=res.test_raw,
                max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
                min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
            )
            ov = ev["overall"]
            lopo_per_prompt_rows.append(
                {
                    "held_out_prompt": held_prompt,
                    "system": sys_name,
                    "n_val": int(len(va_sub_df)),
                    "qwk": round(float(ov["qwk"]), 4),
                    "pearson_r": round(float(ov["pearson_r"]), 4),
                    "mae": round(float(ov["mae"]), 4),
                    "mean_signed_error": round(float(ov["mean_signed_error"]), 4),
                    "iso_len_acc": round(float(iso["iso_length_acc"]), 4),
                    "resid_wc_r": round(float(ov["length_bias"]["residual_word_count_r"]), 4),
                }
            )
            lopo_pooled[sys_name]["idx"].extend(np.where(va_mask)[0].tolist())
            lopo_pooled[sys_name]["raw"].extend(res.test_raw.tolist())
            lopo_pooled[sys_name]["int"].extend(pred_int.tolist())

    lopo_pp_df = pd.DataFrame(lopo_per_prompt_rows)
    lopo_pp_df.to_csv(out_dir / "lopo_per_prompt.csv", index=False)

    lopo_summary_rows: list[dict[str, Any]] = []
    for sys_name, _, _, _ in lopo_specs:
        sub_pp = lopo_pp_df[lopo_pp_df["system"] == sys_name]
        order = np.argsort(lopo_pooled[sys_name]["idx"])
        raw_pooled = np.array(lopo_pooled[sys_name]["raw"])[order]
        int_pooled = np.array(lopo_pooled[sys_name]["int"], dtype=int)[order]
        ev_pool = evaluate_predictions(val_df, pred_int=int_pooled, pred_raw=raw_pooled)
        iso_pool = evaluate_iso_length(
            val_df,
            pred_raw=raw_pooled,
            max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
            min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
        )
        ov_p = ev_pool["overall"]
        lopo_summary_rows.append(
            {
                "system": sys_name,
                "lopo_macro_qwk": round(float(sub_pp["qwk"].mean()), 4),
                "lopo_pooled_qwk": round(float(ov_p["qwk"]), 4),
                "lopo_mean_pearson": round(float(sub_pp["pearson_r"].mean()), 4),
                "lopo_mae": round(float(ov_p["mae"]), 4),
                "lopo_abs_prompt_bias_mean": round(float(sub_pp["mean_signed_error"].abs().mean()), 4),
                "lopo_iso_len_acc": round(float(iso_pool["iso_length_acc"]), 4),
                "lopo_resid_wc_r": round(float(ov_p["length_bias"]["residual_word_count_r"]), 4),
            }
        )
    lopo_sum_df = pd.DataFrame(lopo_summary_rows)
    lopo_sum_df.to_csv(out_dir / "lopo_summary.csv", index=False)
    print(lopo_pp_df.to_string(index=False))
    print("\n--- LOPO Summary ---")
    print(lopo_sum_df.to_string(index=False))

    # =========================================================================
    # Part B & C: Prompt-Agnostic Demo Models + 1-Fold (Fold 1) vs 5-Fold Miner
    # =========================================================================
    print("\n=== Part B & C: Prompt-Agnostic Demo Models & 1-Fold (Fold 1) vs 5-Fold Miner ===")
    y_train = train_df["score"].to_numpy(dtype=int)
    folds = train_df["fold"].to_numpy(dtype=int)
    prompts_tr = train_df["prompt_name"].astype(str)
    prompts_va = val_df["prompt_name"].astype(str)

    # Fit 5-fold CV models WITH return_artifacts=True so we can infer BOTH 5-fold and 1-fold Val cleanly
    res_ns_pure = run_cv_lgbm_regressor(
        "NS-Pure",
        x_ns_tr,
        y_train,
        prompts_tr,
        folds,
        use_tfidf_svd=False,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
        use_prompt_feature=True,
        return_artifacts=True,
    )
    res_ns_hyb = run_cv_lgbm_regressor(
        "NS-Hybrid-LGBM",
        x_ns_tr,
        y_train,
        prompts_tr,
        folds,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
        use_prompt_feature=True,
        return_artifacts=True,
    )
    res_ns_ord = run_cv_ordinal_lgbm(
        "NS-Hybrid-Ordinal",
        x_ns_tr,
        y_train,
        prompts_tr,
        folds,
        use_tfidf_svd=True,
        texts_train=train_df["full_text"],
        tfidf_cfg=tfidf_cfg,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
        use_prompt_feature=True,
        return_artifacts=True,
    )
    res_ns_ridge = run_cv_ridge(
        "NS-Ridge",
        x_ns_tr,
        y_train,
        prompts_tr,
        folds,
        use_prompt_feature=True,
        return_artifacts=True,
    )
    res_agnostic = run_cv_lgbm_regressor(
        "NS-PromptAgnostic",
        x_ns_tr,
        y_train,
        prompts_tr,
        folds,
        use_tfidf_svd=False,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
        use_prompt_feature=False,
        return_artifacts=True,
    )
    res_nosrc = run_cv_lgbm_regressor(
        "NS-NoSource-Agnostic",
        x_nosrc_tr,
        y_train,
        prompts_tr,
        folds,
        use_tfidf_svd=False,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
        use_prompt_feature=False,
        return_artifacts=True,
    )

    s0_src_oof = train_df[["essay_id"]].merge(s0_oof, on="essay_id", how="left")["s0_source_lgbm_raw"].to_numpy(dtype=float)
    s0_src_va = val_df[["essay_id"]].merge(s0_val, on="essay_id", how="left")["s0_source_lgbm_raw"].to_numpy(dtype=float)

    weights = fit_oof_convex_blend(
        {
            "S0-Source-LGBM": s0_src_oof,
            "NS-Pure": res_ns_pure.oof_raw,
            "NS-Hybrid-LGBM": res_ns_hyb.oof_raw,
            "NS-Hybrid-Ordinal": res_ns_ord.oof_raw,
            "NS-Ridge": res_ns_ridge.oof_raw,
        },
        y_train,
    )

    def _bundle_dict(res_obj: Any, kind: str, use_prompt: bool) -> dict[str, Any]:
        return {
            "model_kind": kind,
            "use_prompt_feature": use_prompt,
            "prompt_categories": res_obj.prompt_categories,
            "artifacts": res_obj.artifacts,
        }

    b_pure = _bundle_dict(res_ns_pure, "lgbm_regressor", True)
    b_hyb = _bundle_dict(res_ns_hyb, "lgbm_regressor", True)
    b_ord = _bundle_dict(res_ns_ord, "ordinal_lgbm", True)
    b_ridge = _bundle_dict(res_ns_ridge, "ridge", True)
    b_agn = _bundle_dict(res_agnostic, "lgbm_regressor", False)
    b_nosrc = _bundle_dict(res_nosrc, "lgbm_regressor", False)

    def _predict_all(x_ns_in: pd.DataFrame, x_nosrc_in: pd.DataFrame) -> dict[str, np.ndarray]:
        p_pure = predict_from_bundle_artifact(b_pure, x_ns_in, prompts=prompts_va)
        p_hyb = predict_from_bundle_artifact(b_hyb, x_ns_in, texts=val_df["full_text"], prompts=prompts_va)
        p_ord = predict_from_bundle_artifact(b_ord, x_ns_in, texts=val_df["full_text"], prompts=prompts_va)
        p_ridge = predict_from_bundle_artifact(b_ridge, x_ns_in, prompts=prompts_va)
        p_blend = (
            weights["S0-Source-LGBM"] * s0_src_va
            + weights["NS-Pure"] * p_pure
            + weights["NS-Hybrid-LGBM"] * p_hyb
            + weights["NS-Hybrid-Ordinal"] * p_ord
            + weights["NS-Ridge"] * p_ridge
        )
        p_agn = predict_from_bundle_artifact(b_agn, x_ns_in)
        p_nosrc = predict_from_bundle_artifact(b_nosrc, x_nosrc_in)
        return {
            "NS-Pure": p_pure,
            "NS-Hybrid-LGBM": p_hyb,
            "NS-Blend [MeanPreserving]": p_blend,
            "NS-PromptAgnostic": p_agn,
            "NS-NoSource-Agnostic": p_nosrc,
        }

    preds_5f = _predict_all(x_ns_va_5f, x_nosrc_va_5f)
    preds_1f = _predict_all(x_ns_va_1f, x_nosrc_va_1f)

    # Fit OOF thresholds
    _, cal_pure, _ = select_prompt_calibration_alpha_oof(
        y_train, res_ns_pure.oof_raw, prompts_tr, folds, alpha_grid, beta_mean=1.0
    )
    _, cal_hyb, _ = select_prompt_calibration_alpha_oof(
        y_train, res_ns_hyb.oof_raw, prompts_tr, folds, alpha_grid, beta_mean=0.0
    )
    blend_oof = (
        weights["S0-Source-LGBM"] * s0_src_oof
        + weights["NS-Pure"] * res_ns_pure.oof_raw
        + weights["NS-Hybrid-LGBM"] * res_ns_hyb.oof_raw
        + weights["NS-Hybrid-Ordinal"] * res_ns_ord.oof_raw
        + weights["NS-Ridge"] * res_ns_ridge.oof_raw
    )
    _, cal_blend, _ = select_prompt_calibration_alpha_oof(
        y_train, blend_oof, prompts_tr, folds, alpha_grid, beta_mean=1.0
    )
    th_agn = fit_global_thresholds(y_train, res_agnostic.oof_raw, beta_mean=1.0)
    th_nosrc = fit_global_thresholds(y_train, res_nosrc.oof_raw, beta_mean=1.0)

    comp_rows: list[dict[str, Any]] = []
    for sys_name in [
        "NS-Blend [MeanPreserving]",
        "NS-Pure",
        "NS-Hybrid-LGBM",
        "NS-PromptAgnostic",
        "NS-NoSource-Agnostic",
    ]:
        for tag, pred_map in [("5-Fold Ensemble", preds_5f), (f"1-Fold Fast (F{args.fast_fold})", preds_1f)]:
            raw = pred_map[sys_name]
            if sys_name == "NS-Pure":
                p_int = cal_pure.transform(raw, prompts_va)
            elif sys_name == "NS-Hybrid-LGBM":
                p_int = cal_hyb.transform(raw, prompts_va)
            elif sys_name == "NS-Blend [MeanPreserving]":
                p_int = cal_blend.transform(raw, prompts_va)
            elif sys_name == "NS-PromptAgnostic":
                p_int = apply_thresholds(raw, th_agn)
            else:
                p_int = apply_thresholds(raw, th_nosrc)

            rep = build_full_evaluation_report(
                f"{sys_name}__{tag}",
                val_df,
                pred_int=p_int,
                pred_raw=raw,
                baseline_df=baseline_df,
                n_boot=int(eval_cfg["bootstrap_samples"]),
                max_wc_diff=int(eval_cfg["iso_length_max_wc_diff"]),
                min_score_diff=int(eval_cfg["iso_length_min_score_diff"]),
                seed=seed,
            )
            ov = rep["metrics"]["overall"]
            boot = rep["bootstrap_vs_b0b"] or {}
            comp_rows.append(
                {
                    "system": sys_name,
                    "miner": tag,
                    "val_qwk": round(float(ov["qwk"]), 4),
                    "val_macro_qwk": round(float(ov["prompt_macro_qwk"]), 4),
                    "val_mae": round(float(ov["mae"]), 4),
                    "iso_len_acc": round(float(rep["iso_length"]["iso_length_acc"]), 4),
                    "resid_wc_r": round(float(ov["length_bias"]["residual_word_count_r"]), 4),
                    "delta_vs_b0b": round(float(boot.get("delta_qwk", 0.0)), 4),
                    "p_vs_b0b": round(float(boot.get("p_value_two_sided", 1.0)), 4),
                    "_int_preds": p_int,
                }
            )
            if tag == "5-Fold Ensemble" and sys_name in {"NS-PromptAgnostic", "NS-NoSource-Agnostic"}:
                save_run_artifacts(out_dir, sys_name, val_df, p_int, raw, rep)

    # Compute paired 1-fold vs 5-fold bootstrap delta
    for idx_r in range(0, len(comp_rows), 2):
        r5 = comp_rows[idx_r]
        r1 = comp_rows[idx_r + 1]
        base_mock = pd.DataFrame(
            {
                "essay_id": val_df["essay_id"].astype(str),
                "b0b_pred_int": r5["_int_preds"],
                "b0b_pred_raw": r5["_int_preds"].astype(float),
            }
        )
        pb = paired_bootstrap_vs_baseline(
            val_df, pred_new_int=r1["_int_preds"], baseline_df=base_mock, n_boot=2000, seed=seed
        )
        r5["delta_1f_vs_5f"] = 0.0
        r5["p_1f_vs_5f"] = 1.0
        r1["delta_1f_vs_5f"] = round(float(pb["delta_qwk"]), 4)
        r1["p_1f_vs_5f"] = round(float(pb["p_value_two_sided"]), 4)

    for r in comp_rows:
        r.pop("_int_preds", None)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "fast_demo_1fold_vs_5fold.csv", index=False)
    print(comp_df.to_string(index=False))

    notes = {
        "lopo_methodology_note": (
            "Tabular scorers in LOPO are 100% zero-shot on the held-out prompt (prompt_cat excluded, "
            "Global MeanPreserving thresholds fit on the other 6 Train prompts only). Upstream 5-fold "
            "Span Effectiveness Miner OOF predictions used during training/eval were produced by fold k "
            "trained on folds != k (containing other essays from all 7 Train prompts)."
        ),
        "fast_demo_fold": args.fast_fold,
    }
    (out_dir / "stage1_validation_notes.json").write_text(
        json.dumps(notes, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
