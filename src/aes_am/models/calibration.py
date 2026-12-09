"""Global and regularized prompt-aware QWK threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.optimize import minimize

_QWK_WEIGHTS = ((np.arange(6)[:, None] - np.arange(6)[None, :]) ** 2) / 25.0


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute exact Quadratic Weighted Kappa on integer scores 1..6 via np.bincount."""
    y_t = np.asarray(y_true, dtype=int) - 1
    y_p = np.asarray(y_pred, dtype=int) - 1
    if len(y_t) < 2:
        return 1.0 if np.array_equal(y_t, y_p) else 0.0
    o_mat = np.bincount(y_t * 6 + y_p, minlength=36).reshape(6, 6).astype(float)
    hist_t = o_mat.sum(axis=1)
    hist_p = o_mat.sum(axis=0)
    e_mat = np.outer(hist_t, hist_p) / float(len(y_t))
    denom = float(np.sum(_QWK_WEIGHTS * e_mat))
    if denom < 1e-12:
        return 1.0 if np.array_equal(y_t, y_p) else 0.0
    return 1.0 - float(np.sum(_QWK_WEIGHTS * o_mat)) / denom


def apply_thresholds(raw: np.ndarray, thresholds: np.ndarray | list[float]) -> np.ndarray:
    """Digitize continuous predictions into integer scores {1..6}."""
    th = np.sort(np.asarray(thresholds, dtype=float))
    return cast(np.ndarray, (np.digitize(np.asarray(raw, dtype=float), th) + 1).astype(int))


def round_clip(raw: np.ndarray) -> np.ndarray:
    """Standard round-and-clip to {1..6}."""
    return np.asarray(np.clip(np.rint(np.asarray(raw, dtype=float)), 1, 6), dtype=int)


def _quantile_init(y_true: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Compute quantile-matched initial cutpoints from ground-truth class frequencies."""
    counts = np.bincount(np.asarray(y_true, dtype=int), minlength=7)[1:7]
    cum_probs = np.cumsum(counts[:-1]) / max(float(counts.sum()), 1.0)
    qs = np.asarray(np.quantile(raw, np.clip(cum_probs, 0.005, 0.995)), dtype=float)
    # Ensure strictly increasing with tiny jitter
    for i in range(1, len(qs)):
        if qs[i] <= qs[i - 1]:
            qs[i] = qs[i - 1] + 0.05
    return qs


def fit_global_thresholds(
    y_true: np.ndarray,
    y_raw: np.ndarray,
    beta_mean: float = 0.0,
) -> np.ndarray:
    """Optimize 5 monotonic thresholds maximizing global QWK (with optional mean-bias penalty)."""
    y_t = np.asarray(y_true, dtype=int)
    raw = np.asarray(y_raw, dtype=float)
    mean_t = float(np.mean(y_t))

    def loss(th: np.ndarray) -> float:
        if np.any(np.diff(th) <= 0.02):
            return 10.0 + float(np.sum(np.maximum(0.02 - np.diff(th), 0.0)))
        preds = np.digitize(raw, th) + 1
        mean_pen = beta_mean * (float(np.mean(preds)) - mean_t) ** 2 if beta_mean > 0.0 else 0.0
        return -compute_qwk(y_t, preds) + mean_pen

    starts = [
        np.array([1.5, 2.5, 3.5, 4.5, 5.5], dtype=float),
        _quantile_init(y_t, raw),
        np.array([1.7, 2.55, 3.45, 4.35, 5.15], dtype=float),
    ]
    best_th = starts[0]
    best_val = loss(best_th)
    for x0 in starts:
        res = minimize(loss, x0, method="Powell", options={"maxiter": 400, "xtol": 1e-4, "ftol": 1e-5})
        if float(res.fun) < best_val:
            cand = np.sort(np.asarray(res.x, dtype=float))
            if np.all(np.diff(cand) > 0.02):
                best_val = float(res.fun)
                best_th = cand
    return best_th


@dataclass(frozen=True)
class PromptAwareThresholds:
    """Global fallback plus per-prompt regularized cutpoints."""

    global_thresholds: np.ndarray
    per_prompt: dict[str, np.ndarray]
    alpha: float

    def transform(self, raw: np.ndarray, prompts: pd.Series | np.ndarray | list[str]) -> np.ndarray:
        """Apply prompt-specific thresholds with fallback to global_thresholds."""
        raw_arr = np.asarray(raw, dtype=float)
        prompt_arr = np.asarray(prompts, dtype=str)
        out = np.empty(len(raw_arr), dtype=int)
        for p in np.unique(prompt_arr):
            mask = prompt_arr == p
            th = self.per_prompt.get(str(p), self.global_thresholds)
            out[mask] = apply_thresholds(raw_arr[mask], th)
        return out


import pandas as pd  # noqa: E402


def fit_prompt_aware_thresholds(
    y_true: np.ndarray,
    y_raw: np.ndarray,
    prompts: pd.Series | np.ndarray | list[str],
    alpha: float = 0.05,
    beta_mean: float = 0.0,
) -> PromptAwareThresholds:
    """Optimize per-prompt thresholds regularized toward global_thresholds."""
    y_t = np.asarray(y_true, dtype=int)
    raw = np.asarray(y_raw, dtype=float)
    prompt_arr = np.asarray(prompts, dtype=str)
    g_th = fit_global_thresholds(y_t, raw, beta_mean=beta_mean)

    per_prompt: dict[str, np.ndarray] = {}
    for p in np.unique(prompt_arr):
        mask = prompt_arr == p
        if int(mask.sum()) < 80:
            per_prompt[str(p)] = g_th.copy()
            continue
        yp = y_t[mask]
        rp = raw[mask]
        mean_yp = float(np.mean(yp))

        def loss_p(
            th: np.ndarray,
            yp: np.ndarray = yp,
            rp: np.ndarray = rp,
            mean_yp: float = mean_yp,
        ) -> float:
            if np.any(np.diff(th) <= 0.02):
                return 10.0 + float(np.sum(np.maximum(0.02 - np.diff(th), 0.0)))
            preds = np.digitize(rp, th) + 1
            reg = alpha * float(np.sum((th - g_th) ** 2))
            mean_pen = beta_mean * (float(np.mean(preds)) - mean_yp) ** 2 if beta_mean > 0.0 else 0.0
            return -compute_qwk(yp, preds) + reg + mean_pen

        best_th = g_th.copy()
        best_val = loss_p(best_th)
        for x0 in (g_th, _quantile_init(yp, rp)):
            res = minimize(loss_p, x0, method="Powell", options={"maxiter": 350, "xtol": 1e-4, "ftol": 1e-5})
            if float(res.fun) < best_val:
                cand = np.sort(np.asarray(res.x, dtype=float))
                if np.all(np.diff(cand) > 0.02):
                    best_val = float(res.fun)
                    best_th = cand
        per_prompt[str(p)] = best_th

    return PromptAwareThresholds(global_thresholds=g_th, per_prompt=per_prompt, alpha=alpha)


def select_prompt_calibration_alpha_oof(
    y_true: np.ndarray,
    y_raw: np.ndarray,
    prompts: pd.Series | np.ndarray,
    folds: pd.Series | np.ndarray,
    alpha_grid: list[float],
    beta_mean: float = 0.0,
) -> tuple[float, PromptAwareThresholds, dict[str, float]]:
    """Select L2 shrinkage alpha strictly via nested OOF CV across folds."""
    y_t = np.asarray(y_true, dtype=int)
    raw = np.asarray(y_raw, dtype=float)
    p_arr = np.asarray(prompts, dtype=str)
    f_arr = np.asarray(folds, dtype=int)

    scores_by_alpha: dict[str, float] = {}
    best_alpha = alpha_grid[0]
    best_qwk = -1.0

    for alpha in alpha_grid:
        oof_int = np.empty_like(y_t)
        for k in np.unique(f_arr):
            tr_mask = f_arr != k
            va_mask = f_arr == k
            cal = fit_prompt_aware_thresholds(
                y_t[tr_mask], raw[tr_mask], p_arr[tr_mask], alpha=alpha, beta_mean=beta_mean
            )
            oof_int[va_mask] = cal.transform(raw[va_mask], p_arr[va_mask])
        q = compute_qwk(y_t, oof_int)
        scores_by_alpha[str(alpha)] = q
        if q > best_qwk:
            best_qwk = q
            best_alpha = alpha

    final_cal = fit_prompt_aware_thresholds(y_t, raw, p_arr, alpha=best_alpha, beta_mean=beta_mean)
    return best_alpha, final_cal, scores_by_alpha
