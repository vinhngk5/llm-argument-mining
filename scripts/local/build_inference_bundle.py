"""Serialize complete Demo & Private-Test Inference Bundle and assert exact Public Val parity."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from aes_am.config import load_config
from aes_am.data import load_source_texts
from aes_am.eval import evaluate_predictions
from aes_am.features import assemble_discourse_features
from aes_am.models import (
    compute_qwk,
    fit_global_thresholds,
    fit_oof_convex_blend,
    predict_from_bundle_artifact,
    run_cv_lgbm_regressor,
    run_cv_ordinal_lgbm,
    run_cv_ridge,
    select_prompt_calibration_alpha_oof,
)
from aes_am.models.calibration import PromptAwareThresholds, apply_thresholds

IN5_PROMPTS: frozenset[str] = frozenset(
    {
        '"A Cowboy Who Rode the Waves"',
        "Driverless cars",
        "Exploring Venus",
        "Facial action coding system",
        "The Face on Mars",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _serialize_cal(cal: PromptAwareThresholds) -> dict[str, Any]:
    return {
        "type": "prompt_aware",
        "alpha": float(cal.alpha),
        "global_thresholds": [float(x) for x in cal.global_thresholds],
        "per_prompt": {k: [float(v) for v in arr] for k, arr in cal.per_prompt.items()},
    }


def _serialize_global(th: np.ndarray) -> dict[str, Any]:
    return {
        "type": "global",
        "global_thresholds": [float(x) for x in th],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify frozen Inference Bundle.")
    parser.add_argument("--config", default="configs/step2_full_hybrid.yaml")
    parser.add_argument("--bundle-dir", default="outputs/v2/bundle")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    n_splits = int(cfg["n_splits"])
    paths = cfg["paths"]
    proc_dir = Path(paths["processed_dir"])
    miner_dir = Path(paths["miner_dir"])
    bundle_dir = Path(args.bundle_dir)
    for sub in ("in_domain", "zero_shot", "independent"):
        (bundle_dir / sub).mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(proc_dir / "asap_train_folds.parquet")
    val_df = pd.read_parquet(proc_dir / "asap_public_val.parquet")
    assert (val_df["pubpriv"].astype(str) == "public").all(), "Public Val guard failed!"

    train_ss = pd.read_parquet(proc_dir / "train_source_surface_feats.parquet")
    val_ss = pd.read_parquet(proc_dir / "val_source_surface_feats.parquet")
    source_texts = load_source_texts(paths["source_texts_json"])

    oof_agg_parts, oof_sent_parts = [], []
    val_agg_parts, val_sent_parts = [], []
    ckpt_hashes: dict[str, str] = {}
    s1_ckpt = miner_dir / "stage1/stage1_independent.pt"
    if s1_ckpt.exists():
        ckpt_hashes["stage1_independent.pt"] = _sha256_file(s1_ckpt)

    for k in range(n_splits):
        fdir = miner_dir / f"fold{k}"
        ckpt_hashes[f"fold{k}_best.pt"] = _sha256_file(fdir / f"fold{k}_best.pt")
        oof_agg_parts.append(pd.read_parquet(fdir / f"fold{k}_oof_token_agg.parquet"))
        oof_sent_parts.append(pd.read_parquet(fdir / f"fold{k}_oof_sent_probs.parquet"))
        val_agg_parts.append(pd.read_parquet(fdir / f"fold{k}_val_token_agg.parquet"))
        val_sent_parts.append(pd.read_parquet(fdir / f"fold{k}_val_sent_probs.parquet"))

    oof_agg = pd.concat(oof_agg_parts, ignore_index=True).drop_duplicates(subset=["essay_id"])
    oof_sent = pd.concat(oof_sent_parts, ignore_index=True)
    val_agg_mean = pd.concat(val_agg_parts, ignore_index=True).groupby("essay_id", as_index=False).mean()
    val_sent_mean = (
        pd.concat(val_sent_parts, ignore_index=True)
        .groupby(["essay_id", "sent_idx"], as_index=False)
        .mean()
    )

    tr_disc, role_cols, eff_cols = assemble_discourse_features(train_df, oof_agg, oof_sent, source_texts)
    va_disc, _, _ = assemble_discourse_features(val_df, val_agg_mean, val_sent_mean, source_texts)

    tr_ss_al = train_df[["essay_id"]].merge(train_ss, on="essay_id", how="left").drop(columns=["essay_id"])
    va_ss_al = val_df[["essay_id"]].merge(val_ss, on="essay_id", how="left").drop(columns=["essay_id"])

    surf_no_src_cols = [
        "computed_word_count", "log_wc", "char_count", "avg_word_len",
        "unique_word_count", "root_ttr", "sent_count", "mean_sent_len",
        "std_sent_len", "max_sent_len", "para_count", "mean_para_words", "punct_ratio",
    ]
    disc_no_src_cols = [
        c
        for c in (role_cols + eff_cols)
        if c not in {
            "non_copied_effective_evidence_frac",
            "copied_evidence_frac",
            "non_copied_eff_evidence_score",
        }
    ]

    x_full_tr = pd.concat([tr_ss_al, tr_disc[role_cols + eff_cols]], axis=1)
    x_full_va = pd.concat([va_ss_al, va_disc[role_cols + eff_cols]], axis=1)
    x_nosrc_tr = pd.concat([tr_ss_al[surf_no_src_cols], tr_disc[disc_no_src_cols]], axis=1)

    y_train = train_df["score"].to_numpy(dtype=int)
    folds = train_df["fold"].to_numpy(dtype=int)
    prompts_tr = train_df["prompt_name"].astype(str)
    prompts_va = val_df["prompt_name"].astype(str)
    in5_mask = prompts_tr.isin(IN5_PROMPTS).to_numpy()

    tfidf_cfg = cfg["features"]
    lgbm_cfg = cfg["lgbm"]
    alpha_grid = [float(a) for a in cfg["calibration"]["alpha_grid"]]

    print("Fitting & serializing all frozen In-Domain, Zero-Shot, and Independent models...")
    res_s0 = run_cv_lgbm_regressor(
        "S0-Source-LGBM",
        tr_ss_al,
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
    res_pure = run_cv_lgbm_regressor(
        "NS-Pure",
        x_full_tr,
        y_train,
        prompts_tr,
        folds,
        use_tfidf_svd=False,
        lgbm_cfg=lgbm_cfg,
        seed=seed,
        use_prompt_feature=True,
        return_artifacts=True,
    )
    res_hyb = run_cv_lgbm_regressor(
        "NS-Hybrid-LGBM",
        x_full_tr,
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
    res_ord = run_cv_ordinal_lgbm(
        "NS-Hybrid-Ordinal",
        x_full_tr,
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
    res_ridge = run_cv_ridge(
        "NS-Ridge",
        x_full_tr,
        y_train,
        prompts_tr,
        folds,
        use_prompt_feature=True,
        return_artifacts=True,
    )
    res_agn = run_cv_lgbm_regressor(
        "NS-PromptAgnostic",
        x_full_tr,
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

    artifact_specs = [
        ("in_domain/s0_source_lgbm.joblib", res_s0, "lgbm_regressor", True),
        ("in_domain/ns_pure.joblib", res_pure, "lgbm_regressor", True),
        ("in_domain/ns_hybrid_lgbm.joblib", res_hyb, "lgbm_regressor", True),
        ("in_domain/ns_hybrid_ordinal.joblib", res_ord, "ordinal_lgbm", True),
        ("in_domain/ns_ridge.joblib", res_ridge, "ridge", True),
        ("zero_shot/ns_prompt_agnostic.joblib", res_agn, "lgbm_regressor", False),
        ("independent/ns_no_source_agnostic.joblib", res_nosrc, "lgbm_regressor", False),
    ]
    for rel_path, res_obj, kind, use_p in artifact_specs:
        joblib.dump(
            {
                "name": res_obj.name,
                "model_kind": kind,
                "use_prompt_feature": use_p,
                "prompt_categories": res_obj.prompt_categories,
                "feature_names": res_obj.feature_names,
                "artifacts": res_obj.artifacts,
            },
            bundle_dir / rel_path,
            compress=3,
        )

    weights = fit_oof_convex_blend(
        {
            "S0-Source-LGBM": res_s0.oof_raw,
            "NS-Pure": res_pure.oof_raw,
            "NS-Hybrid-LGBM": res_hyb.oof_raw,
            "NS-Hybrid-Ordinal": res_ord.oof_raw,
            "NS-Ridge": res_ridge.oof_raw,
        },
        y_train,
    )
    blend_oof = (
        weights["S0-Source-LGBM"] * res_s0.oof_raw
        + weights["NS-Pure"] * res_pure.oof_raw
        + weights["NS-Hybrid-LGBM"] * res_hyb.oof_raw
        + weights["NS-Hybrid-Ordinal"] * res_ord.oof_raw
        + weights["NS-Ridge"] * res_ridge.oof_raw
    )
    grid_w = 0.20
    grid_oof = grid_w * res_s0.oof_raw + (1.0 - grid_w) * res_pure.oof_raw

    thresholds_out: dict[str, Any] = {}
    for mkey, oof_arr in [
        ("S0-Source-LGBM", res_s0.oof_raw),
        ("NS-Pure", res_pure.oof_raw),
        ("NS-Hybrid-LGBM", res_hyb.oof_raw),
        ("NS-Hybrid-Ordinal", res_ord.oof_raw),
        ("NS-Ridge", res_ridge.oof_raw),
        ("NS-S0-GridBlend", grid_oof),
        ("NS-Blend", blend_oof),
    ]:
        _, cal_qwk, _ = select_prompt_calibration_alpha_oof(
            y_train, oof_arr, prompts_tr, folds, alpha_grid, beta_mean=0.0
        )
        _, cal_mp, _ = select_prompt_calibration_alpha_oof(
            y_train, oof_arr, prompts_tr, folds, alpha_grid, beta_mean=1.0
        )
        thresholds_out[mkey] = {
            "QWK": _serialize_cal(cal_qwk),
            "MeanPreserving": _serialize_cal(cal_mp),
        }

    thresholds_out["NS-PromptAgnostic"] = {
        "QWK": _serialize_global(fit_global_thresholds(y_train, res_agn.oof_raw, beta_mean=0.0)),
        "MeanPreserving": _serialize_global(fit_global_thresholds(y_train, res_agn.oof_raw, beta_mean=1.0)),
    }
    thresholds_out["NS-NoSource-Agnostic"] = {
        "QWK": _serialize_global(fit_global_thresholds(y_train, res_nosrc.oof_raw, beta_mean=0.0)),
        "MeanPreserving": _serialize_global(fit_global_thresholds(y_train, res_nosrc.oof_raw, beta_mean=1.0)),
    }

    (bundle_dir / "thresholds.json").write_text(json.dumps(thresholds_out, indent=2), encoding="utf-8")
    (bundle_dir / "blend_weights.json").write_text(
        json.dumps({"grid_w_s0_source": grid_w, "convex_blend": weights}, indent=2),
        encoding="utf-8",
    )

    # Parity Verification: reload saved joblib files from disk and predict Public Validation
    print("Reloading serialized bundle from disk to verify Public Val parity...")
    loaded = {
        "S0-Source-LGBM": joblib.load(bundle_dir / "in_domain/s0_source_lgbm.joblib"),
        "NS-Pure": joblib.load(bundle_dir / "in_domain/ns_pure.joblib"),
        "NS-Hybrid-LGBM": joblib.load(bundle_dir / "in_domain/ns_hybrid_lgbm.joblib"),
        "NS-Hybrid-Ordinal": joblib.load(bundle_dir / "in_domain/ns_hybrid_ordinal.joblib"),
        "NS-Ridge": joblib.load(bundle_dir / "in_domain/ns_ridge.joblib"),
        "NS-PromptAgnostic": joblib.load(bundle_dir / "zero_shot/ns_prompt_agnostic.joblib"),
    }
    val_preds_raw = {
        "S0-Source-LGBM": predict_from_bundle_artifact(
            loaded["S0-Source-LGBM"], va_ss_al, texts=val_df["full_text"], prompts=prompts_va
        ),
        "NS-Pure": predict_from_bundle_artifact(
            loaded["NS-Pure"], x_full_va, prompts=prompts_va
        ),
        "NS-Hybrid-LGBM": predict_from_bundle_artifact(
            loaded["NS-Hybrid-LGBM"], x_full_va, texts=val_df["full_text"], prompts=prompts_va
        ),
        "NS-Hybrid-Ordinal": predict_from_bundle_artifact(
            loaded["NS-Hybrid-Ordinal"], x_full_va, texts=val_df["full_text"], prompts=prompts_va
        ),
        "NS-Ridge": predict_from_bundle_artifact(
            loaded["NS-Ridge"], x_full_va, prompts=prompts_va
        ),
        "NS-PromptAgnostic": predict_from_bundle_artifact(
            loaded["NS-PromptAgnostic"], x_full_va
        ),
    }
    val_preds_raw["NS-Blend"] = sum(weights[k] * val_preds_raw[k] for k in weights)
    val_preds_raw["NS-S0-GridBlend"] = grid_w * val_preds_raw["S0-Source-LGBM"] + (1.0 - grid_w) * val_preds_raw["NS-Pure"]

    def _apply_saved(mkey: str, mode: str, raw: np.ndarray) -> np.ndarray:
        c = thresholds_out[mkey][mode]
        if c["type"] == "global":
            return apply_thresholds(raw, c["global_thresholds"])
        out = np.empty(len(raw), dtype=int)
        p_arr = prompts_va.to_numpy()
        for p in np.unique(p_arr):
            mask = p_arr == p
            th = c["per_prompt"].get(str(p), c["global_thresholds"])
            out[mask] = apply_thresholds(raw[mask], th)
        return out

    pure_int = _apply_saved("NS-Pure", "QWK", val_preds_raw["NS-Pure"])
    blend_mp_int = _apply_saved("NS-Blend", "MeanPreserving", val_preds_raw["NS-Blend"])
    grid_qwk_int = _apply_saved("NS-S0-GridBlend", "QWK", val_preds_raw["NS-S0-GridBlend"])
    agn_mp_int = _apply_saved("NS-PromptAgnostic", "MeanPreserving", val_preds_raw["NS-PromptAgnostic"])

    ev_pure = evaluate_predictions(val_df, pure_int, val_preds_raw["NS-Pure"])["overall"]
    ev_blend = evaluate_predictions(val_df, blend_mp_int, val_preds_raw["NS-Blend"])["overall"]
    ev_grid = evaluate_predictions(val_df, grid_qwk_int, val_preds_raw["NS-S0-GridBlend"])["overall"]
    ev_agn = evaluate_predictions(val_df, agn_mp_int, val_preds_raw["NS-PromptAgnostic"])["overall"]

    # Hard parity assertion against Step 2 verified QWK
    step2_df = pd.read_csv("outputs/v2/step2_hybrid/step2_summary.csv")
    step2_blend_qwk = float(step2_df.loc[step2_df["system"] == "NS-Blend [MeanPreserving]", "val_qwk"].iloc[0])
    step2_pure_qwk = float(step2_df.loc[step2_df["system"] == "NS-Pure", "val_qwk"].iloc[0])
    assert abs(ev_blend["qwk"] - step2_blend_qwk) < 5e-4, (
        f"Bundle parity mismatch for NS-Blend [MeanPreserving]: {ev_blend['qwk']} vs {step2_blend_qwk}"
    )
    assert abs(ev_pure["qwk"] - step2_pure_qwk) < 5e-4, (
        f"Bundle parity mismatch for NS-Pure: {ev_pure['qwk']} vs {step2_pure_qwk}"
    )

    manifest = {
        "bundle_version": "v2.0-frozen",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "n_splits": n_splits,
        "n_train_rows": int(len(train_df)),
        "n_in5_train_rows": int(in5_mask.sum()),
        "n_public_val_rows": int(len(val_df)),
        "miner_model": "microsoft/deberta-v3-base",
        "miner_checkpoints_sha256": ckpt_hashes,
        "feature_counts": {
            "source_surface": int(tr_ss_al.shape[1]),
            "full_neuro_symbolic": int(x_full_tr.shape[1]),
            "independent_no_source": int(x_nosrc_tr.shape[1]),
        },
        "oof_qwk_in5": {
            "NS-Blend [MeanPreserving]": round(
                compute_qwk(
                    y_train[in5_mask],
                    apply_thresholds(blend_oof[in5_mask], thresholds_out["NS-Blend"]["MeanPreserving"]["global_thresholds"]),
                ),
                4,
            ),
        },
        "public_val_parity": {
            "NS-Blend [MeanPreserving]": round(float(ev_blend["qwk"]), 4),
            "NS-S0-GridBlend (w=0.20)": round(float(ev_grid["qwk"]), 4),
            "NS-Pure": round(float(ev_pure["qwk"]), 4),
            "NS-PromptAgnostic [MeanPreserving]": round(float(ev_agn["qwk"]), 4),
        },
    }
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Write Freeze Manifest Markdown
    freeze_md = f"""# Freeze Manifest — ASAP 2.0 Neuro-Symbolic AES (`v2.0-frozen`)

> **Trạng thái**: Đã đóng băng cấu hình trên `Official Train` (`17,307`) & xác minh parity trên `Official Public Validation` (`2,257`). Chưa chạy `Official Private Test` (`5,164`).

## 1. Checkpoints Span Miner Đã Đóng Băng (`microsoft/deberta-v3-base`, Stage-1 Warm-Start)

| Tệp | SHA256 |
| :--- | :--- |
{chr(10).join(f"| `{k}` | `{v}` |" for k, v in ckpt_hashes.items())}

## 2. Các Hệ thống Đóng Băng Sẽ Đánh giá 1 Lần trên `Official Private Test`

1. **`NS-Blend [MeanPreserving]` (Hệ thống chính)**: Tổ hợp lồi học trên OOF Train (`S0-Source-LGBM`, `NS-Pure`, `NS-Hybrid-LGBM`, `NS-Hybrid-Ordinal`, `NS-Ridge`) + hiệu chuẩn ngưỡng theo đề giữ trung bình (`beta_mean = 1.0`). Public Val QWK = **`{ev_blend['qwk']:.4f}`** (`prompt_macro_qwk = {ev_blend['prompt_macro_qwk']:.4f}`, `MAE = {ev_blend['mae']:.4f}`).
2. **`NS-S0-GridBlend (w=0.20)`**: `0.20 * S0-Source-LGBM + 0.80 * NS-Pure`. Public Val QWK = **`{ev_grid['qwk']:.4f}`**.
3. **`NS-Pure` & `NS-Pure [MeanPreserving]` (0 TF-IDF — thuần giải thích)**: Public Val QWK = **`{ev_pure['qwk']:.4f}`**.
4. **`NS-Hybrid-LGBM`**: Mô hình đơn kết hợp + TF-IDF+SVD.
5. **`S0-Source-LGBM`**: Mốc `Source-Fidelity + Essay Surface` không dùng Span Miner.
6. **`NS-PromptAgnostic [MeanPreserving]` (Zero-Shot Demo Scorer)**: Bỏ `prompt_cat`, dùng Global Thresholds. Public Val QWK = **`{ev_agn['qwk']:.4f}`**.
7. **`NS-Blend [MeanPreserving] (1-Fold F1 Demo)`**: Đối chứng dùng riêng `fold1_best.pt` thay vì ensemble 5 fold.

## 3. Lệnh Mở Khóa Đánh giá `Official Private Test` (Chỉ chạy sau khi duyệt)

```bash
# Bước A: Suy luận 5 fold Span Miner trên 5,164 bài Private Test qua Colab T4
bash scripts/colab/run_private_test_infer.sh --confirm-freeze

# Bước B: Chạy đánh giá đóng băng 1 lần trên CPU local & đối chiếu B0b-LGBM Private Test
.venv/bin/python scripts/local/eval_private_test.py --confirm-freeze
```
"""
    (bundle_dir / "FREEZE_MANIFEST.md").write_text(freeze_md, encoding="utf-8")
    print(f"Bundle built and parity-verified successfully in {bundle_dir}!")
    print(json.dumps(manifest["public_val_parity"], indent=2))


if __name__ == "__main__":
    main()
