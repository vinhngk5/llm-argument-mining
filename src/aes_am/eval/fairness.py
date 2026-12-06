"""Group fairness audit including score-conditioned error (Simpson paradox check)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aes_am.data.asap import DEMOGRAPHIC_COLS
from aes_am.models.calibration import compute_qwk


def evaluate_fairness(
    df: pd.DataFrame,
    pred_int: np.ndarray,
    pred_raw: np.ndarray | None = None,
    small_sample_threshold: int = 50,
) -> dict[str, Any]:
    """Compute subgroup QWK, MAE, signed error, SMD, and error conditioned on true score."""
    y_true = df["score"].to_numpy(dtype=int)
    y_pred = np.asarray(pred_int, dtype=int)
    y_raw = y_pred.astype(float) if pred_raw is None else np.asarray(pred_raw, dtype=float)

    overall_mean_pred = float(np.mean(y_pred))
    overall_std_pred = float(np.std(y_pred, ddof=1)) if len(y_pred) > 1 else 1.0
    overall_std_pred = max(overall_std_pred, 1e-6)

    by_attr: dict[str, list[dict[str, Any]]] = {}
    for attr in DEMOGRAPHIC_COLS:
        if attr not in df.columns:
            continue
        vals = df[attr].fillna("NA").astype(str).to_numpy()
        groups_out: list[dict[str, Any]] = []
        for gval in sorted(np.unique(vals).tolist()):
            mask = vals == gval
            n_g = int(mask.sum())
            yt_g = y_true[mask]
            yp_g = y_pred[mask]
            yr_g = y_raw[mask]
            diff_int = yp_g - yt_g
            diff_raw = yr_g - yt_g

            by_true_score: dict[str, dict[str, Any]] = {}
            for s in (1, 2, 3, 4, 5):
                smask = yt_g == s
                if int(smask.sum()) >= 5:
                    by_true_score[str(s)] = {
                        "n": int(smask.sum()),
                        "mean_signed_error_int": float(np.mean(diff_int[smask])),
                        "mean_signed_error_raw": float(np.mean(diff_raw[smask])),
                    }

            groups_out.append(
                {
                    "attribute": attr,
                    "group_value": gval,
                    "n": n_g,
                    "small_sample_warning": n_g < small_sample_threshold,
                    "is_na_group": gval in ("NA", "Unknown", ""),
                    "qwk": compute_qwk(yt_g, yp_g),
                    "mae": float(np.mean(np.abs(diff_int))),
                    "mean_human_score": float(np.mean(yt_g)),
                    "mean_pred_score": float(np.mean(yp_g)),
                    "mean_signed_error_int": float(np.mean(diff_int)),
                    "mean_signed_error_raw": float(np.mean(diff_raw)),
                    "smd_vs_overall": (float(np.mean(yp_g)) - overall_mean_pred) / overall_std_pred,
                    "by_true_score": by_true_score,
                }
            )
        by_attr[attr] = groups_out

    return {
        "small_sample_threshold": small_sample_threshold,
        "by_attribute": by_attr,
    }
