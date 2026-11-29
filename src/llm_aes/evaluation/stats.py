"""Statistical confidence intervals, paired hypothesis tests, and Holm-Bonferroni (`AC-12`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats as scipy_stats

from llm_aes.evaluation.metrics import (
    SCORE_LABELS,
    ArrayLikeInt,
    _to_int_score_array,
    align_common_valid_intersection,
)

_N_CLASSES = len(SCORE_LABELS)
_WEIGHT_MATRIX: npt.NDArray[np.float64] = (
    (np.arange(_N_CLASSES)[:, None] - np.arange(_N_CLASSES)[None, :]) ** 2
) / float((_N_CLASSES - 1) ** 2)
_ABS_DIFF_MATRIX: npt.NDArray[np.float64] = np.abs(
    np.arange(_N_CLASSES)[:, None] - np.arange(_N_CLASSES)[None, :]
).astype(np.float64)
_BATCH_CHUNK_SIZE = 256


class BootstrapMetricCI(BaseModel):
    """Point estimate and percentile confidence interval for one metric."""

    model_config = ConfigDict(frozen=True)

    metric: str
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    confidence_level: float = 0.95
    n_bootstrap: int


class StratifiedBootstrapSummary(BaseModel):
    """Stratified bootstrap summary for QWK, Macro-F1, and MAE (`AC-12`)."""

    model_config = ConfigDict(frozen=True)

    n_evaluated: int
    n_bootstrap: int
    seed: int
    stratified_by: str
    qwk: BootstrapMetricCI
    macro_f1: BootstrapMetricCI
    mae: BootstrapMetricCI


class PairedComparisonResult(BaseModel):
    """Paired statistical comparison between two models on common valid essays."""

    model_config = ConfigDict(frozen=True)

    comparison_name: str
    model_a: str
    model_b: str
    n_common_valid: int
    qwk_a: float | None
    qwk_b: float | None
    delta_qwk: float | None
    delta_qwk_ci_low: float | None
    delta_qwk_ci_high: float | None
    delta_qwk_p_value: float | None
    delta_qwk_p_adjusted: float | None = None
    delta_qwk_significant: bool | None = None
    mae_a: float | None
    mae_b: float | None
    delta_mae: float | None
    wilcoxon_statistic: float | None
    wilcoxon_p_value: float | None
    wilcoxon_p_adjusted: float | None = None
    wilcoxon_significant: bool | None = None


def _encode_pairs(
    yt: npt.NDArray[np.int64], yp: npt.NDArray[np.int64]
) -> npt.NDArray[np.int32]:
    return ((yt - 1) * _N_CLASSES + (yp - 1)).astype(np.int32)


def _qwk_from_cms(
    cms: npt.NDArray[np.float64], n_samples: int
) -> npt.NDArray[np.float64]:
    hist_true = cms.sum(axis=-1)
    hist_pred = cms.sum(axis=-2)
    obs_weighted = np.sum(cms * _WEIGHT_MATRIX, axis=(-2, -1))
    exp_weighted = np.sum((hist_true @ _WEIGHT_MATRIX) * hist_pred, axis=-1) / float(
        n_samples
    )
    out = np.ones(cms.shape[0], dtype=np.float64)
    nonzero = exp_weighted > 0.0
    out[nonzero] = 1.0 - (obs_weighted[nonzero] / exp_weighted[nonzero])
    return out


def _macro_f1_from_cms(cms: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    tp = np.diagonal(cms, axis1=-2, axis2=-1)
    denom = cms.sum(axis=-2) + cms.sum(axis=-1)
    f1_per_class = np.divide(
        2.0 * tp,
        denom,
        out=np.zeros_like(tp, dtype=np.float64),
        where=denom > 0.0,
    )
    return np.mean(f1_per_class, axis=-1)


def _fast_qwk(y_true: ArrayLikeInt, y_pred: ArrayLikeInt) -> float | None:
    """Vectorized `np.bincount` Quadratic Weighted Kappa on `{1..6}` matching sklearn."""
    yt = _to_int_score_array(y_true, name="y_true")
    yp = _to_int_score_array(y_pred, name="y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({yt.shape[0]}) and y_pred ({yp.shape[0]})."
        )
    n = int(yt.shape[0])
    if n < 2:
        return None
    codes = _encode_pairs(yt, yp)
    cm = (
        np.bincount(codes, minlength=_N_CLASSES * _N_CLASSES)
        .reshape(1, _N_CLASSES, _N_CLASSES)
        .astype(np.float64)
    )
    return float(_qwk_from_cms(cm, n)[0])


def _fast_macro_f1(y_true: ArrayLikeInt, y_pred: ArrayLikeInt) -> float:
    """Vectorized `np.bincount` Macro-F1 across `SCORE_LABELS = (1..6)` matching sklearn."""
    yt = _to_int_score_array(y_true, name="y_true")
    yp = _to_int_score_array(y_pred, name="y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({yt.shape[0]}) and y_pred ({yp.shape[0]})."
        )
    if yt.shape[0] == 0:
        return 0.0
    codes = _encode_pairs(yt, yp)
    cm = (
        np.bincount(codes, minlength=_N_CLASSES * _N_CLASSES)
        .reshape(1, _N_CLASSES, _N_CLASSES)
        .astype(np.float64)
    )
    return float(_macro_f1_from_cms(cm)[0])


def _build_stratum_groups(
    strata: Sequence[Any] | npt.NDArray[Any] | pd.Series,
    n_expected: int,
) -> list[npt.NDArray[np.int32]]:
    strata_arr = [str(x) for x in strata]
    if len(strata_arr) != n_expected:
        raise ValueError(
            f"Length mismatch between data ({n_expected}) and strata ({len(strata_arr)})."
        )
    buckets: dict[str, list[int]] = {}
    for idx, key in enumerate(strata_arr):
        buckets.setdefault(key, []).append(idx)
    return [np.asarray(buckets[key], dtype=np.int32) for key in sorted(buckets.keys())]


def _batched_cms_from_codes(
    sampled_codes: npt.NDArray[np.int32],
) -> npt.NDArray[np.float64]:
    k = sampled_codes.shape[0]
    grid_size = _N_CLASSES * _N_CLASSES
    offsets = (np.arange(k, dtype=np.int32) * grid_size)[:, None]
    flat = (offsets + sampled_codes).ravel()
    return (
        np.bincount(flat, minlength=k * grid_size)
        .reshape(k, _N_CLASSES, _N_CLASSES)
        .astype(np.float64)
    )


def stratified_bootstrap_ci(
    y_true: ArrayLikeInt,
    y_pred: ArrayLikeInt,
    strata: Sequence[Any] | npt.NDArray[Any] | pd.Series,
    *,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    stratified_by: str = "prompt_name",
) -> StratifiedBootstrapSummary:
    """Compute stratified percentile bootstrap confidence intervals for QWK, Macro-F1, and MAE."""
    if n_bootstrap < 1000:
        raise ValueError(f"n_bootstrap must be >= 1000 per AC-12, got {n_bootstrap}.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level}."
        )

    yt = _to_int_score_array(y_true, name="y_true")
    yp = _to_int_score_array(y_pred, name="y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({yt.shape[0]}) and y_pred ({yp.shape[0]})."
        )
    n = int(yt.shape[0])
    stratum_groups = _build_stratum_groups(strata, n)

    if n == 0:
        return StratifiedBootstrapSummary(
            n_evaluated=0,
            n_bootstrap=n_bootstrap,
            seed=seed,
            stratified_by=stratified_by,
            qwk=BootstrapMetricCI(
                metric="qwk",
                estimate=None,
                ci_low=None,
                ci_high=None,
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
            ),
            macro_f1=BootstrapMetricCI(
                metric="macro_f1",
                estimate=None,
                ci_low=None,
                ci_high=None,
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
            ),
            mae=BootstrapMetricCI(
                metric="mae",
                estimate=None,
                ci_low=None,
                ci_high=None,
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
            ),
        )

    abs_err = np.abs(yp.astype(np.float64) - yt.astype(np.float64))
    est_qwk = _fast_qwk(yt, yp)
    est_f1 = _fast_macro_f1(yt, yp)
    est_mae = float(np.mean(abs_err))

    if n == 1:
        return StratifiedBootstrapSummary(
            n_evaluated=1,
            n_bootstrap=n_bootstrap,
            seed=seed,
            stratified_by=stratified_by,
            qwk=BootstrapMetricCI(
                metric="qwk",
                estimate=None,
                ci_low=None,
                ci_high=None,
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
            ),
            macro_f1=BootstrapMetricCI(
                metric="macro_f1",
                estimate=est_f1,
                ci_low=est_f1,
                ci_high=est_f1,
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
            ),
            mae=BootstrapMetricCI(
                metric="mae",
                estimate=est_mae,
                ci_low=est_mae,
                ci_high=est_mae,
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
            ),
        )

    codes = _encode_pairs(yt, yp)
    stratum_codes = [codes[g_idx] for g_idx in stratum_groups]
    rng = np.random.default_rng(seed)

    boot_qwk = np.empty(n_bootstrap, dtype=np.float64)
    boot_f1 = np.empty(n_bootstrap, dtype=np.float64)
    boot_mae = np.empty(n_bootstrap, dtype=np.float64)

    for start in range(0, n_bootstrap, _BATCH_CHUNK_SIZE):
        end = min(start + _BATCH_CHUNK_SIZE, n_bootstrap)
        k = end - start
        parts = [
            g_codes[
                rng.integers(0, len(g_codes), size=(k, len(g_codes)), dtype=np.int32)
            ]
            for g_codes in stratum_codes
        ]
        codes_chunk = np.concatenate(parts, axis=1)
        cms = _batched_cms_from_codes(codes_chunk)
        boot_qwk[start:end] = _qwk_from_cms(cms, n)
        boot_f1[start:end] = _macro_f1_from_cms(cms)
        boot_mae[start:end] = np.sum(cms * _ABS_DIFF_MATRIX, axis=(-2, -1)) / float(n)

    alpha = 1.0 - confidence_level
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)

    qwk_low, qwk_high = np.percentile(boot_qwk, [q_low, q_high])
    f1_low, f1_high = np.percentile(boot_f1, [q_low, q_high])
    mae_low, mae_high = np.percentile(boot_mae, [q_low, q_high])

    return StratifiedBootstrapSummary(
        n_evaluated=n,
        n_bootstrap=n_bootstrap,
        seed=seed,
        stratified_by=stratified_by,
        qwk=BootstrapMetricCI(
            metric="qwk",
            estimate=est_qwk,
            ci_low=float(qwk_low),
            ci_high=float(qwk_high),
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
        ),
        macro_f1=BootstrapMetricCI(
            metric="macro_f1",
            estimate=est_f1,
            ci_low=float(f1_low),
            ci_high=float(f1_high),
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
        ),
        mae=BootstrapMetricCI(
            metric="mae",
            estimate=est_mae,
            ci_low=float(mae_low),
            ci_high=float(mae_high),
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
        ),
    )


def holm_bonferroni_adjust(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> tuple[list[float], list[bool]]:
    """Apply step-down Holm-Bonferroni multiple-comparison adjustment."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}.")

    m = len(p_values)
    if m == 0:
        return [], []

    for i, p in enumerate(p_values):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Invalid p-value at index {i}: {p!r}")

    order = sorted(range(m), key=lambda idx: float(p_values[idx]))
    adjusted_sorted: list[float] = []
    for rank, orig_idx in enumerate(order):
        raw = float(p_values[orig_idx]) * float(m - rank)
        if rank == 0:
            adjusted_sorted.append(min(1.0, raw))
        else:
            adjusted_sorted.append(min(1.0, max(adjusted_sorted[rank - 1], raw)))

    adjusted = [0.0] * m
    for rank, orig_idx in enumerate(order):
        adjusted[orig_idx] = adjusted_sorted[rank]

    significant = [adj < alpha for adj in adjusted]
    return adjusted, significant


def paired_model_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    model_a: str,
    model_b: str,
    comparison_name: str | None = None,
    id_col: str = "essay_id",
    true_col: str = "score_int",
    pred_col: str = "predicted_score",
    strata_col: str = "prompt_name",
    parse_status_col: str | None = "parse_status",
    n_bootstrap: int = 2000,
    n_permutations: int = 2000,
    seed: int = 42,
) -> PairedComparisonResult:
    """Compare two models strictly on their common valid essay intersection (`ADR-005`, `AC-12`)."""
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}.")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}.")

    comp_name = comparison_name or f"{model_b}_vs_{model_a}"
    common_ids, aligned = align_common_valid_intersection(
        {"a": df_a, "b": df_b},
        id_col=id_col,
        pred_col=pred_col,
        parse_status_col=parse_status_col,
    )
    aligned_a = aligned["a"]
    aligned_b = aligned["b"]

    if true_col not in aligned_a.columns:
        raise ValueError(f"Missing true score column {true_col!r} in df_a.")
    if strata_col not in aligned_a.columns:
        raise ValueError(f"Missing strata column {strata_col!r} in df_a.")

    n_common = len(common_ids)
    if n_common == 0:
        return PairedComparisonResult(
            comparison_name=comp_name,
            model_a=model_a,
            model_b=model_b,
            n_common_valid=0,
            qwk_a=None,
            qwk_b=None,
            delta_qwk=None,
            delta_qwk_ci_low=None,
            delta_qwk_ci_high=None,
            delta_qwk_p_value=None,
            mae_a=None,
            mae_b=None,
            delta_mae=None,
            wilcoxon_statistic=None,
            wilcoxon_p_value=None,
        )

    yt = _to_int_score_array(
        aligned_a[true_col].to_numpy(dtype=np.int64), name="y_true"
    )
    if true_col in aligned_b.columns:
        yt_b = _to_int_score_array(
            aligned_b[true_col].to_numpy(dtype=np.int64), name="y_true_b"
        )
        if not np.array_equal(yt, yt_b):
            raise ValueError(
                "Aligned DataFrames have mismatched true scores on common essay_ids."
            )

    yp_a = _to_int_score_array(
        aligned_a[pred_col].to_numpy(dtype=np.int64), name="pred_a"
    )
    yp_b = _to_int_score_array(
        aligned_b[pred_col].to_numpy(dtype=np.int64), name="pred_b"
    )

    abs_err_a = np.abs(yp_a.astype(np.float64) - yt.astype(np.float64))
    abs_err_b = np.abs(yp_b.astype(np.float64) - yt.astype(np.float64))
    mae_a = float(np.mean(abs_err_a))
    mae_b = float(np.mean(abs_err_b))
    delta_mae = float(mae_b - mae_a)

    if n_common < 2:
        return PairedComparisonResult(
            comparison_name=comp_name,
            model_a=model_a,
            model_b=model_b,
            n_common_valid=n_common,
            qwk_a=None,
            qwk_b=None,
            delta_qwk=None,
            delta_qwk_ci_low=None,
            delta_qwk_ci_high=None,
            delta_qwk_p_value=None,
            mae_a=mae_a,
            mae_b=mae_b,
            delta_mae=delta_mae,
            wilcoxon_statistic=None,
            wilcoxon_p_value=None,
        )

    qwk_a = _fast_qwk(yt, yp_a)
    qwk_b = _fast_qwk(yt, yp_b)
    assert qwk_a is not None and qwk_b is not None
    delta_qwk = float(qwk_b - qwk_a)

    stratum_groups = _build_stratum_groups(aligned_a[strata_col], n_common)
    codes_a = _encode_pairs(yt, yp_a)
    codes_b = _encode_pairs(yt, yp_b)
    rng = np.random.default_rng(seed)

    delta_boot = np.empty(n_bootstrap, dtype=np.float64)
    for start in range(0, n_bootstrap, _BATCH_CHUNK_SIZE):
        end = min(start + _BATCH_CHUNK_SIZE, n_bootstrap)
        k = end - start
        parts = [
            g_idx[rng.integers(0, len(g_idx), size=(k, len(g_idx)), dtype=np.int32)]
            for g_idx in stratum_groups
        ]
        idx_chunk = np.concatenate(parts, axis=1)
        cms_a = _batched_cms_from_codes(codes_a[idx_chunk])
        cms_b = _batched_cms_from_codes(codes_b[idx_chunk])
        delta_boot[start:end] = _qwk_from_cms(cms_b, n_common) - _qwk_from_cms(
            cms_a, n_common
        )

    ci_low, ci_high = np.percentile(delta_boot, [2.5, 97.5])

    # Two-sided paired permutation test (row-wise swapping preserves stratum structure).
    n_extreme = 0
    abs_obs = abs(delta_qwk)
    for start in range(0, n_permutations, _BATCH_CHUNK_SIZE):
        end = min(start + _BATCH_CHUNK_SIZE, n_permutations)
        k = end - start
        swap = rng.random((k, n_common)) < 0.5
        perm_codes_a = np.where(swap, codes_b[None, :], codes_a[None, :]).astype(
            np.int32
        )
        perm_codes_b = np.where(swap, codes_a[None, :], codes_b[None, :]).astype(
            np.int32
        )
        perm_qwk_a = _qwk_from_cms(_batched_cms_from_codes(perm_codes_a), n_common)
        perm_qwk_b = _qwk_from_cms(_batched_cms_from_codes(perm_codes_b), n_common)
        perm_delta = perm_qwk_b - perm_qwk_a
        n_extreme += int(np.sum(np.abs(perm_delta) >= abs_obs - 1e-12))

    delta_qwk_p = float((n_extreme + 1) / (n_permutations + 1))

    err_diff = abs_err_a - abs_err_b
    if bool(np.all(err_diff == 0.0)):
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
    else:
        w_res = scipy_stats.wilcoxon(
            err_diff, alternative="two-sided", zero_method="wilcox"
        )
        wilcoxon_stat = float(w_res.statistic)
        wilcoxon_p = float(w_res.pvalue)

    return PairedComparisonResult(
        comparison_name=comp_name,
        model_a=model_a,
        model_b=model_b,
        n_common_valid=n_common,
        qwk_a=qwk_a,
        qwk_b=qwk_b,
        delta_qwk=delta_qwk,
        delta_qwk_ci_low=float(ci_low),
        delta_qwk_ci_high=float(ci_high),
        delta_qwk_p_value=delta_qwk_p,
        mae_a=mae_a,
        mae_b=mae_b,
        delta_mae=delta_mae,
        wilcoxon_statistic=wilcoxon_stat,
        wilcoxon_p_value=wilcoxon_p,
    )


def compare_model_sequence(
    comparisons: Sequence[PairedComparisonResult],
    *,
    alpha: float = 0.05,
) -> list[PairedComparisonResult]:
    """Apply Holm-Bonferroni correction across a sequence of paired comparisons."""
    if not comparisons:
        return []

    qwk_indices = [
        idx
        for idx, comp in enumerate(comparisons)
        if comp.delta_qwk_p_value is not None
    ]
    qwk_pvals = [
        float(comparisons[idx].delta_qwk_p_value)  # type: ignore[arg-type]
        for idx in qwk_indices
    ]
    qwk_adj, qwk_sig = holm_bonferroni_adjust(qwk_pvals, alpha=alpha)
    qwk_map = {
        idx: (adj, sig)
        for idx, adj, sig in zip(qwk_indices, qwk_adj, qwk_sig, strict=True)
    }

    wil_indices = [
        idx for idx, comp in enumerate(comparisons) if comp.wilcoxon_p_value is not None
    ]
    wil_pvals = [
        float(comparisons[idx].wilcoxon_p_value)  # type: ignore[arg-type]
        for idx in wil_indices
    ]
    wil_adj, wil_sig = holm_bonferroni_adjust(wil_pvals, alpha=alpha)
    wil_map = {
        idx: (adj, sig)
        for idx, adj, sig in zip(wil_indices, wil_adj, wil_sig, strict=True)
    }

    adjusted_results: list[PairedComparisonResult] = []
    for idx, comp in enumerate(comparisons):
        updates: dict[str, Any] = {}
        if idx in qwk_map:
            adj, sig = qwk_map[idx]
            updates["delta_qwk_p_adjusted"] = adj
            updates["delta_qwk_significant"] = sig
        if idx in wil_map:
            adj, sig = wil_map[idx]
            updates["wilcoxon_p_adjusted"] = adj
            updates["wilcoxon_significant"] = sig
        adjusted_results.append(comp.model_copy(update=updates))
    return adjusted_results
