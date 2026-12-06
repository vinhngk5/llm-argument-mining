"""Standardized evaluation metrics for ASAP 2.0 (QWK, macro QWK, MAE, length bias)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from aes_am.models.calibration import compute_qwk


def _safe_corr(x: np.ndarray, y: np.ndarray, fn: Any) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = float(fn(x, y).statistic)
    return 0.0 if np.isnan(val) else val


def evaluate_predictions(
    df: pd.DataFrame,
    pred_int: np.ndarray,
    pred_raw: np.ndarray | None = None,
    n_total: int | None = None,
) -> dict[str, Any]:
    """Compute overall, per-prompt, score-distribution, and length-bias metrics."""
    y_true = df["score"].to_numpy(dtype=int)
    y_pred = np.asarray(pred_int, dtype=int)
    y_raw = y_pred.astype(float) if pred_raw is None else np.asarray(pred_raw, dtype=float)
    wc = (
        df["computed_word_count"].to_numpy(dtype=float)
        if "computed_word_count" in df.columns
        else df["full_text"].astype(str).map(lambda s: len(s.rstrip().split())).to_numpy(dtype=float)
    )
    prompts = df["prompt_name"].astype(str).to_numpy()

    total_rows = int(n_total) if n_total is not None else int(len(df))
    n_valid = int(len(df))
    success_rate = float(n_valid) / float(max(total_rows, 1))

    diff = y_pred - y_true
    overall: dict[str, Any] = {
        "n_evaluated": n_valid,
        "scoring_success_rate": success_rate,
        "qwk": compute_qwk(y_true, y_pred),
        "pearson_r": _safe_corr(y_true.astype(float), y_raw, pearsonr),
        "spearman_rho": _safe_corr(y_true.astype(float), y_raw, spearmanr),
        "exact_accuracy": float(np.mean(y_pred == y_true)),
        "adjacent_accuracy": float(np.mean(np.abs(diff) <= 1)),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff.astype(float) ** 2))),
        "mean_signed_error": float(np.mean(diff)),
        "pred_score_dist": {str(s): int(np.sum(y_pred == s)) for s in range(1, 7)},
        "human_score_dist": {str(s): int(np.sum(y_true == s)) for s in range(1, 7)},
        "length_bias": {
            "pred_word_count_r": _safe_corr(y_raw, wc, pearsonr),
            "pred_int_word_count_r": _safe_corr(y_pred.astype(float), wc, pearsonr),
            "human_word_count_r": _safe_corr(y_true.astype(float), wc, pearsonr),
            "residual_word_count_r": _safe_corr(y_pred.astype(float) - y_true.astype(float), wc, pearsonr),
            "residual_raw_word_count_r": _safe_corr(y_raw - y_true.astype(float), wc, pearsonr),
        },
    }

    per_prompt: dict[str, dict[str, Any]] = {}
    prompt_qwks: list[float] = []
    for pname in sorted(np.unique(prompts).tolist()):
        mask = prompts == pname
        yp_t = y_true[mask]
        yp_p = y_pred[mask]
        yp_r = y_raw[mask]
        wcp = wc[mask]
        pq = compute_qwk(yp_t, yp_p)
        prompt_qwks.append(pq)
        pdiff = yp_p - yp_t
        per_prompt[pname] = {
            "n_evaluated": int(mask.sum()),
            "qwk": pq,
            "pearson_r": _safe_corr(yp_t.astype(float), yp_r, pearsonr),
            "mae": float(np.mean(np.abs(pdiff))),
            "mean_signed_error": float(np.mean(pdiff)),
            "pred_score_dist": {str(s): int(np.sum(yp_p == s)) for s in range(1, 7)},
            "residual_word_count_r": _safe_corr(pdiff.astype(float), wcp, pearsonr),
        }

    overall["prompt_macro_qwk"] = float(np.mean(prompt_qwks)) if prompt_qwks else 0.0
    return {
        "overall": overall,
        "per_prompt": per_prompt,
    }
