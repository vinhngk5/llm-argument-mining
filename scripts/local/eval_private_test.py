"""Frozen One-Shot Official Private Test Evaluator (requires explicit --confirm-freeze).

NEVER refits or retunes any parameter on Private Test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from aes_am.data.asap import DEMOGRAPHIC_COLS, load_source_texts
from aes_am.eval import (
    build_full_evaluation_report,
    load_b0b_baseline_predictions,
    save_run_artifacts,
)
from aes_am.features import (
    assemble_discourse_features,
    extract_essay_surface_features,
    extract_source_fidelity_features,
)
from aes_am.models import apply_thresholds, predict_from_bundle_artifact


def _extract_group_mse(report: dict[str, Any], attr: str, group_val: str) -> tuple[float, float]:
    for g in report["fairness"]["by_attribute"].get(attr, []):
        if g["group_value"] == group_val:
            return float(g["mean_signed_error_int"]), float(g["mean_signed_error_raw"])
    return 0.0, 0.0


def _apply_saved_thresholds(
    th_cfg: dict[str, Any],
    raw: np.ndarray,
    prompts: pd.Series,
) -> np.ndarray:
    if th_cfg["type"] == "global":
        return apply_thresholds(raw, th_cfg["global_thresholds"])
    out = np.empty(len(raw), dtype=int)
    p_arr = prompts.astype(str).to_numpy()
    for p in np.unique(p_arr):
        mask = p_arr == p
        th = th_cfg["per_prompt"].get(str(p), th_cfg["global_thresholds"])
        out[mask] = apply_thresholds(raw[mask], th)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen one-shot evaluation on Official Private Test.")
    parser.add_argument("--confirm-freeze", action="store_true", help="Required lock flag to touch Private Test.")
    parser.add_argument("--bundle-dir", default="outputs/v2/bundle")
    parser.add_argument("--private-miner-dir", default="outputs/v2/private_test_miner")
    parser.add_argument("--out-dir", default="outputs/v2/private_test_final")
    parser.add_argument("--test-csv", default="data/ASAP_2.0-main/ASAP_2_Final_github_test.csv")
    parser.add_argument("--source-texts", default="data/processed/source_texts.json")
    parser.add_argument(
        "--b0b-private-preds",
        default="outputs/runs/baseline_b0b_lgbm_private_test/predictions.jsonl",
    )
    args = parser.parse_args()

    if not args.confirm_freeze:
        print(
            "REFUSED: eval_private_test.py is locked! Pass --confirm-freeze ONLY after freezing configuration.",
            file=sys.stderr,
        )
        sys.exit(2)

    bundle_dir = Path(args.bundle_dir)
    miner_dir = Path(args.private_miner_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_texts = load_source_texts(args.source_texts)
    raw_test = pd.read_csv(args.test_csv, encoding="utf-8-sig", low_memory=False)
    priv_df = raw_test.loc[raw_test["pubpriv"].astype(str) == "private"].copy().reset_index(drop=True)
    assert len(priv_df) == 5164, f"Expected 5164 Private Test rows, got {len(priv_df)}"
    assert (priv_df["pubpriv"].astype(str) == "private").all()

    priv_df["essay_id"] = priv_df["essay_id"].astype(str)
    priv_df["base_essay_id"] = priv_df["essay_id"].str.removesuffix("_cleaned")
    priv_df["score"] = priv_df["score"].astype(int)
    priv_df["prompt_name"] = priv_df["prompt_name"].astype(str)
    priv_df["full_text"] = priv_df["full_text"].fillna("").astype(str)
    priv_df["computed_word_count"] = priv_df["full_text"].map(lambda s: len(str(s).rstrip().split())).astype(int)
    for col in DEMOGRAPHIC_COLS:
        if col in priv_df.columns:
            priv_df[col] = priv_df[col].fillna("NA").astype(str).replace({"": "NA", "nan": "NA"})

    baseline_df = load_b0b_baseline_predictions(args.b0b_private_preds)

    agg_parts, sent_parts = [], []
    for k in range(5):
        agg_parts.append(pd.read_parquet(miner_dir / f"private_fold{k}_token_agg.parquet"))
        sent_parts.append(pd.read_parquet(miner_dir / f"private_fold{k}_sent_probs.parquet"))

    agg_5f = pd.concat(agg_parts, ignore_index=True).groupby("essay_id", as_index=False).mean()
    sent_5f = (
        pd.concat(sent_parts, ignore_index=True)
        .groupby(["essay_id", "sent_idx"], as_index=False)
        .mean()
    )
    agg_1f = agg_parts[1].copy()
    sent_1f = sent_parts[1].copy()

    assert len(agg_5f) == 5164, f"Expected 5164 miner rows, got {len(agg_5f)}"

    src_df = extract_source_fidelity_features(priv_df, source_texts)
    surf_df = extract_essay_surface_features(priv_df, copy6_ratios=src_df["copy6_ratio"])
    ss_df = pd.concat([src_df, surf_df], axis=1)

    disc_5f, role_cols, eff_cols = assemble_discourse_features(priv_df, agg_5f, sent_5f, source_texts)
    disc_1f, _, _ = assemble_discourse_features(priv_df, agg_1f, sent_1f, source_texts)
    x_full_5f = pd.concat([ss_df, disc_5f[role_cols + eff_cols]], axis=1)
    x_full_1f = pd.concat([ss_df, disc_1f[role_cols + eff_cols]], axis=1)

    thresholds = json.loads((bundle_dir / "thresholds.json").read_text(encoding="utf-8"))
    blend_cfg = json.loads((bundle_dir / "blend_weights.json").read_text(encoding="utf-8"))
    weights = blend_cfg["convex_blend"]
    grid_w = float(blend_cfg["grid_w_s0_source"])

    models = {
        "S0-Source-LGBM": joblib.load(bundle_dir / "in_domain/s0_source_lgbm.joblib"),
        "NS-Pure": joblib.load(bundle_dir / "in_domain/ns_pure.joblib"),
        "NS-Hybrid-LGBM": joblib.load(bundle_dir / "in_domain/ns_hybrid_lgbm.joblib"),
        "NS-Hybrid-Ordinal": joblib.load(bundle_dir / "in_domain/ns_hybrid_ordinal.joblib"),
        "NS-Ridge": joblib.load(bundle_dir / "in_domain/ns_ridge.joblib"),
        "NS-PromptAgnostic": joblib.load(bundle_dir / "zero_shot/ns_prompt_agnostic.joblib"),
        "NS-NoSource-Agnostic": joblib.load(bundle_dir / "independent/ns_no_source_agnostic.joblib"),
    }

    prompts = priv_df["prompt_name"]
    texts = priv_df["full_text"]

    def _run_preds(x_ns: pd.DataFrame) -> dict[str, np.ndarray]:
        p_s0 = predict_from_bundle_artifact(models["S0-Source-LGBM"], ss_df, texts=texts, prompts=prompts)
        p_pure = predict_from_bundle_artifact(models["NS-Pure"], x_ns, prompts=prompts)
        p_hyb = predict_from_bundle_artifact(models["NS-Hybrid-LGBM"], x_ns, texts=texts, prompts=prompts)
        p_ord = predict_from_bundle_artifact(models["NS-Hybrid-Ordinal"], x_ns, texts=texts, prompts=prompts)
        p_ridge = predict_from_bundle_artifact(models["NS-Ridge"], x_ns, prompts=prompts)
        p_agn = predict_from_bundle_artifact(models["NS-PromptAgnostic"], x_ns)
        p_nosrc = predict_from_bundle_artifact(models["NS-NoSource-Agnostic"], x_ns)
        p_grid = grid_w * p_s0 + (1.0 - grid_w) * p_pure
        p_blend = (
            weights["S0-Source-LGBM"] * p_s0
            + weights["NS-Pure"] * p_pure
            + weights["NS-Hybrid-LGBM"] * p_hyb
            + weights["NS-Hybrid-Ordinal"] * p_ord
            + weights["NS-Ridge"] * p_ridge
        )
        return {
            "S0-Source-LGBM": p_s0,
            "NS-Pure": p_pure,
            "NS-Hybrid-LGBM": p_hyb,
            "NS-S0-GridBlend": p_grid,
            "NS-Blend": p_blend,
            "NS-PromptAgnostic": p_agn,
            "NS-NoSource-Agnostic": p_nosrc,
        }

    preds_5f = _run_preds(x_full_5f)
    preds_1f = _run_preds(x_full_1f)

    eval_specs: list[tuple[str, str, str, np.ndarray]] = [
        ("S0-Source-LGBM", "S0-Source-LGBM", "MeanPreserving", preds_5f["S0-Source-LGBM"]),
        ("NS-Pure [QWK]", "NS-Pure", "QWK", preds_5f["NS-Pure"]),
        ("NS-Pure [MeanPreserving]", "NS-Pure", "MeanPreserving", preds_5f["NS-Pure"]),
        ("NS-Hybrid-LGBM", "NS-Hybrid-LGBM", "QWK", preds_5f["NS-Hybrid-LGBM"]),
        ("NS-S0-GridBlend (w=0.20)", "NS-S0-GridBlend", "QWK", preds_5f["NS-S0-GridBlend"]),
        ("NS-Blend [MeanPreserving]", "NS-Blend", "MeanPreserving", preds_5f["NS-Blend"]),
        ("NS-PromptAgnostic [MeanPreserving]", "NS-PromptAgnostic", "MeanPreserving", preds_5f["NS-PromptAgnostic"]),
        ("NS-NoSource-Agnostic [MeanPreserving]", "NS-NoSource-Agnostic", "MeanPreserving", preds_5f["NS-NoSource-Agnostic"]),
        ("NS-Blend [MeanPreserving] (1-Fold F1 Demo)", "NS-Blend", "MeanPreserving", preds_1f["NS-Blend"]),
    ]

    def _row_from_report(run_id: str, n_eval: int, rep: dict[str, Any]) -> dict[str, Any]:
        ov = rep["metrics"]["overall"]
        pp = rep["metrics"]["per_prompt"]
        boot = rep["bootstrap_vs_b0b"] or {}
        ell_int, ell_raw = _extract_group_mse(rep, "ell_status", "Yes")
        dis_int, _ = _extract_group_mse(rep, "student_disability_status", "Identified as having disability")
        return {
            "system": run_id,
            "n_eval": n_eval,
            "priv_qwk": round(float(ov["qwk"]), 4),
            "priv_macro_qwk": round(float(ov["prompt_macro_qwk"]), 4),
            "priv_mae": round(float(ov["mae"]), 4),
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

    summary_rows: list[dict[str, Any]] = []
    main_blend_cache: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None
    for run_id, mkey, cal_mode, raw in eval_specs:
        p_int = _apply_saved_thresholds(thresholds[mkey][cal_mode], raw, prompts)
        rep = build_full_evaluation_report(
            run_id, priv_df, pred_int=p_int, pred_raw=raw, baseline_df=baseline_df, n_boot=2000, seed=42
        )
        save_run_artifacts(out_dir, run_id.replace(" ", "_").replace("/", "-"), priv_df, p_int, raw, rep)
        summary_rows.append(_row_from_report(run_id, int(len(priv_df)), rep))
        if run_id == "NS-Blend [MeanPreserving]":
            main_blend_cache = (p_int, raw, rep)

    # Sensitivity check: remove cross-split duplicate AAAOPP13416000168299 without recalibrating
    if main_blend_cache is not None:
        blend_int, blend_raw, rep_full = main_blend_cache
        dup_id = "AAAOPP13416000168299"
        mask_keep = ~(
            priv_df["essay_id"].isin({dup_id, f"{dup_id}_cleaned"})
            | priv_df["base_essay_id"].eq(dup_id)
        )
        n_removed = int((~mask_keep).sum())
        priv_dedup = priv_df.loc[mask_keep].reset_index(drop=True)
        mask_np = mask_keep.to_numpy()
        rep_dedup = build_full_evaluation_report(
            f"NS-Blend [MeanPreserving] (Sensitivity: -1 dup {dup_id})",
            priv_dedup,
            pred_int=blend_int[mask_np],
            pred_raw=blend_raw[mask_np],
            baseline_df=baseline_df,
            n_boot=2000,
            seed=42,
        )
        ov_full = rep_full["metrics"]["overall"]
        ov_dedup = rep_dedup["metrics"]["overall"]
        boot_full = rep_full["bootstrap_vs_b0b"] or {}
        boot_dedup = rep_dedup["bootstrap_vs_b0b"] or {}
        sens_payload = {
            "target_essay_id": dup_id,
            "n_removed": n_removed,
            "n_full": int(len(priv_df)),
            "n_dedup": int(len(priv_dedup)),
            "qwk_full": round(float(ov_full["qwk"]), 6),
            "qwk_dedup": round(float(ov_dedup["qwk"]), 6),
            "delta_qwk_dedup_minus_full": round(float(ov_dedup["qwk"] - ov_full["qwk"]), 6),
            "macro_qwk_full": round(float(ov_full["prompt_macro_qwk"]), 6),
            "macro_qwk_dedup": round(float(ov_dedup["prompt_macro_qwk"]), 6),
            "mae_full": round(float(ov_full["mae"]), 6),
            "mae_dedup": round(float(ov_dedup["mae"]), 6),
            "b0b_qwk_full": round(float(boot_full.get("baseline_qwk", 0.0)), 6),
            "b0b_qwk_dedup": round(float(boot_dedup.get("baseline_qwk", 0.0)), 6),
            "delta_vs_b0b_dedup": round(float(boot_dedup.get("delta_qwk", 0.0)), 6),
            "p_vs_b0b_dedup": round(float(boot_dedup.get("p_value_two_sided", 1.0)), 6),
        }
        (out_dir / "sensitivity_check.json").write_text(
            json.dumps(sens_payload, indent=2), encoding="utf-8"
        )
        summary_rows.append(
            _row_from_report(
                f"NS-Blend [MeanPreserving] (Sensitivity: -1 dup {dup_id})",
                int(len(priv_dedup)),
                rep_dedup,
            )
        )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "private_test_summary.csv", index=False)
    print("\n=== Official Private Test Results (n=5,164, One-Shot Frozen) ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
