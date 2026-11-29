"""Evaluation metrics, reliability diagnostics, and demographic fairness (`AC-11`, `AC-15`, `ADR-005`)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict
from scipy import stats as scipy_stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

SCORE_LABELS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
SMALL_SUBGROUP_THRESHOLD: int = 50
FAIRNESS_ATTRIBUTES: tuple[str, ...] = (
    "ell_status",
    "economically_disadvantaged",
    "student_disability_status",
    "gender",
    "race_ethnicity",
    "grade_level",
)

ArrayLikeInt = Sequence[int] | npt.NDArray[np.integer[Any]] | pd.Series
ArrayLikeFloat = Sequence[int | float] | npt.NDArray[np.number[Any]] | pd.Series


class ReliabilityMetrics(BaseModel):
    """Structured output parsing and scoring reliability summary (`ADR-005`)."""

    model_config = ConfigDict(frozen=True)

    n_total: int
    n_valid: int
    n_failed: int
    scoring_success_rate: float
    failure_rate: float
    json_validity_rate: float | None = None


class CalibrationBin(BaseModel):
    """Mean human score and signed error conditioned on predicted score bin."""

    model_config = ConfigDict(frozen=True)

    predicted_score: int
    count: int
    mean_human_score: float | None
    mean_signed_error: float | None


class LengthBiasDiagnostics(BaseModel):
    """Correlations with `computed_word_count` to monitor length confounding."""

    model_config = ConfigDict(frozen=True)

    pred_word_count_r: float | None
    human_word_count_r: float | None
    residual_word_count_r: float | None


class CoreScoringMetrics(BaseModel):
    """Full scoring agreement, error, confusion matrix, calibration, and length diagnostics."""

    model_config = ConfigDict(frozen=True)

    n_evaluated: int
    qwk: float | None
    pearson_r: float | None
    spearman_rho: float | None
    exact_accuracy: float | None
    adjacent_accuracy: float | None
    mae: float | None
    rmse: float | None
    mean_signed_error: float | None
    macro_f1: float | None
    per_class_f1: dict[str, float]
    confusion_matrix: list[list[int]]
    calibration_by_pred: list[CalibrationBin]
    length_bias: LengthBiasDiagnostics | None = None


class PromptMetrics(BaseModel):
    """Per-prompt scoring reliability and core quality metrics."""

    model_config = ConfigDict(frozen=True)

    prompt_name: str
    n_total: int
    n_valid: int
    n_failed: int
    scoring_success_rate: float
    metrics: CoreScoringMetrics


class SubgroupFairnessRow(BaseModel):
    """Fairness and reliability summary for one demographic stratum (`AC-15`)."""

    model_config = ConfigDict(frozen=True)

    attribute: str
    group_value: str
    n_total: int
    n_valid: int
    n_failed: int
    scoring_success_rate: float
    small_sample_warning: bool
    is_na_group: bool
    qwk: float | None
    adjacent_accuracy: float | None
    mean_signed_error: float | None
    mae: float | None
    mean_human_score: float | None
    mean_predicted_score: float | None
    smd_vs_overall: float | None


class FairnessReport(BaseModel):
    """Subgroup fairness breakdown across protected/demographic attributes (`AC-15`)."""

    model_config = ConfigDict(frozen=True)

    small_sample_threshold: int = SMALL_SUBGROUP_THRESHOLD
    by_attribute: dict[str, list[SubgroupFairnessRow]]


class EvaluationMetricsReport(BaseModel):
    """Top-level evaluation report adhering to `ADR-005` transparency rules."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    evaluation_scope: Literal["valid_only", "common_valid_intersection"]
    partition: str
    run_id: str | None = None
    condition: str | None = None
    reliability: ReliabilityMetrics
    overall: CoreScoringMetrics
    prompt_macro_qwk: float | None
    per_prompt: dict[str, PromptMetrics]
    fairness: FairnessReport | None = None


def _to_int_score_array(values: ArrayLikeInt, *, name: str) -> npt.NDArray[np.int64]:
    arr = np.asarray(values, dtype=np.int64).reshape(-1)
    if arr.size > 0:
        valid_range = np.isin(arr, SCORE_LABELS)
        if not bool(np.all(valid_range)):
            bad = np.unique(arr[~valid_range]).tolist()
            raise ValueError(f"{name} contains scores outside {SCORE_LABELS}: {bad}")
    return arr


def _to_float_array(values: ArrayLikeFloat) -> npt.NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def _safe_pearsonr(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    xf = x[mask]
    yf = y[mask]
    if xf.size < 2:
        return None
    if float(np.std(xf)) == 0.0 or float(np.std(yf)) == 0.0:
        return None
    stat = float(scipy_stats.pearsonr(xf, yf).statistic)
    return stat if math.isfinite(stat) else None


def _safe_spearmanr(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    xf = x[mask]
    yf = y[mask]
    if xf.size < 2:
        return None
    if float(np.std(xf)) == 0.0 or float(np.std(yf)) == 0.0:
        return None
    stat = float(scipy_stats.spearmanr(xf, yf).statistic)
    return stat if math.isfinite(stat) else None


def _stringify_group_value(value: Any) -> str:
    """Normalize demographic/grade_level values to clean strings keeping `'NA'` intact."""
    if value is None:
        return "NA"
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return "NA"
        if float(value).is_integer():
            return str(int(value))
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if pd.isna(value):
        return "NA"
    text = str(value).strip()
    return text if text else "NA"


def _group_sort_key(group_value: str) -> tuple[bool, int, int, str]:
    is_na = group_value == "NA"
    if group_value.isdigit():
        return (is_na, 0, int(group_value), group_value)
    return (is_na, 1, 0, group_value)


def _valid_row_mask(
    df: pd.DataFrame,
    *,
    pred_col: str,
    true_col: str,
    parse_status_col: str | None,
) -> pd.Series:
    if pred_col not in df.columns:
        raise ValueError(f"Missing prediction column: {pred_col!r}")
    if true_col not in df.columns:
        raise ValueError(f"Missing true score column: {true_col!r}")
    mask = df[pred_col].notna() & df[true_col].notna()
    if parse_status_col is not None and parse_status_col in df.columns:
        mask = mask & (df[parse_status_col].astype(str) == "ok")
    return mask


def compute_qwk(
    y_true: ArrayLikeInt,
    y_pred: ArrayLikeInt,
) -> float | None:
    """Compute Quadratic Weighted Kappa over `SCORE_LABELS = (1, 2, 3, 4, 5, 6)`.

    Matches `sklearn.metrics.cohen_kappa_score(..., labels=[1..6], weights="quadratic")`
    while safely handling `n < 2 -> None`, identical constants -> `1.0`,
    and differing constants -> `0.0` without UndefinedMetricWarning.
    """
    yt = _to_int_score_array(y_true, name="y_true")
    yp = _to_int_score_array(y_pred, name="y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({yt.shape[0]}) and y_pred ({yp.shape[0]})."
        )
    n = yt.shape[0]
    if n < 2:
        return None
    yt_const = bool(np.all(yt == yt[0]))
    yp_const = bool(np.all(yp == yp[0]))
    if yt_const and yp_const:
        return 1.0 if int(yt[0]) == int(yp[0]) else 0.0
    if yt_const or yp_const:
        return 0.0
    qwk = float(
        cohen_kappa_score(yt, yp, labels=list(SCORE_LABELS), weights="quadratic")
    )
    return qwk if math.isfinite(qwk) else None


def compute_core_metrics(
    y_true: ArrayLikeInt,
    y_pred: ArrayLikeInt,
    *,
    computed_word_count: ArrayLikeFloat | None = None,
) -> CoreScoringMetrics:
    """Compute primary & auxiliary scoring metrics on valid `(y_true, y_pred)` pairs."""
    yt = _to_int_score_array(y_true, name="y_true")
    yp = _to_int_score_array(y_pred, name="y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch between y_true ({yt.shape[0]}) and y_pred ({yp.shape[0]})."
        )

    wc_arr: npt.NDArray[np.float64] | None = None
    if computed_word_count is not None:
        wc_arr = _to_float_array(computed_word_count)
        if wc_arr.shape[0] != yt.shape[0]:
            raise ValueError(
                f"Length mismatch between y_true ({yt.shape[0]}) and computed_word_count ({wc_arr.shape[0]})."
            )

    n = int(yt.shape[0])
    if n == 0:
        empty_cm = [[0 for _ in SCORE_LABELS] for _ in SCORE_LABELS]
        empty_per_class = {str(label): 0.0 for label in SCORE_LABELS}
        empty_bins = [
            CalibrationBin(
                predicted_score=label,
                count=0,
                mean_human_score=None,
                mean_signed_error=None,
            )
            for label in SCORE_LABELS
        ]
        empty_lb = (
            LengthBiasDiagnostics(
                pred_word_count_r=None,
                human_word_count_r=None,
                residual_word_count_r=None,
            )
            if wc_arr is not None
            else None
        )
        return CoreScoringMetrics(
            n_evaluated=0,
            qwk=None,
            pearson_r=None,
            spearman_rho=None,
            exact_accuracy=None,
            adjacent_accuracy=None,
            mae=None,
            rmse=None,
            mean_signed_error=None,
            macro_f1=None,
            per_class_f1=empty_per_class,
            confusion_matrix=empty_cm,
            calibration_by_pred=empty_bins,
            length_bias=empty_lb,
        )

    yt_f = yt.astype(np.float64)
    yp_f = yp.astype(np.float64)
    diff = yp_f - yt_f

    qwk = compute_qwk(yt, yp)
    pearson_r = _safe_pearsonr(yt_f, yp_f)
    spearman_rho = _safe_spearmanr(yt_f, yp_f)
    exact_accuracy = float(np.mean(yt == yp))
    adjacent_accuracy = float(np.mean(np.abs(diff) <= 1.0))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    mean_signed_error = float(np.mean(diff))

    f1_per_label = f1_score(
        yt, yp, labels=list(SCORE_LABELS), average=None, zero_division=0.0
    )
    per_class_f1 = {
        str(label): float(val)
        for label, val in zip(SCORE_LABELS, f1_per_label, strict=True)
    }
    macro_f1 = float(
        f1_score(yt, yp, labels=list(SCORE_LABELS), average="macro", zero_division=0.0)
    )
    cm_arr = confusion_matrix(yt, yp, labels=list(SCORE_LABELS))
    cm_list: list[list[int]] = [[int(x) for x in row] for row in cm_arr.tolist()]

    calibration_bins: list[CalibrationBin] = []
    for label in SCORE_LABELS:
        bin_mask = yp == label
        bin_count = int(np.sum(bin_mask))
        if bin_count == 0:
            calibration_bins.append(
                CalibrationBin(
                    predicted_score=label,
                    count=0,
                    mean_human_score=None,
                    mean_signed_error=None,
                )
            )
        else:
            calibration_bins.append(
                CalibrationBin(
                    predicted_score=label,
                    count=bin_count,
                    mean_human_score=float(np.mean(yt_f[bin_mask])),
                    mean_signed_error=float(np.mean(diff[bin_mask])),
                )
            )

    length_bias: LengthBiasDiagnostics | None = None
    if wc_arr is not None:
        length_bias = LengthBiasDiagnostics(
            pred_word_count_r=_safe_pearsonr(yp_f, wc_arr),
            human_word_count_r=_safe_pearsonr(yt_f, wc_arr),
            residual_word_count_r=_safe_pearsonr(diff, wc_arr),
        )

    return CoreScoringMetrics(
        n_evaluated=n,
        qwk=qwk,
        pearson_r=pearson_r,
        spearman_rho=spearman_rho,
        exact_accuracy=exact_accuracy,
        adjacent_accuracy=adjacent_accuracy,
        mae=mae,
        rmse=rmse,
        mean_signed_error=mean_signed_error,
        macro_f1=macro_f1,
        per_class_f1=per_class_f1,
        confusion_matrix=cm_list,
        calibration_by_pred=calibration_bins,
        length_bias=length_bias,
    )


def compute_fairness_report(
    df: pd.DataFrame,
    *,
    pred_col: str = "predicted_score",
    true_col: str = "score_int",
    parse_status_col: str | None = "parse_status",
    attributes: Sequence[str] = FAIRNESS_ATTRIBUTES,
    small_sample_threshold: int = SMALL_SUBGROUP_THRESHOLD,
) -> FairnessReport:
    """Compute subgroup fairness metrics across demographic attributes (`AC-15`).

    Preserves `'NA'` subgroups, normalizes `grade_level` strings cleanly, flags
    `n_total < threshold or n_valid < threshold`, and skips absent attribute columns.
    """
    valid_mask = _valid_row_mask(
        df,
        pred_col=pred_col,
        true_col=true_col,
        parse_status_col=parse_status_col,
    )

    valid_overall = df.loc[valid_mask]
    overall_mean_err: float | None = None
    overall_sd_err: float | None = None
    if len(valid_overall) >= 2:
        overall_err = valid_overall[pred_col].to_numpy(
            dtype=np.float64
        ) - valid_overall[true_col].to_numpy(dtype=np.float64)
        overall_mean_err = float(np.mean(overall_err))
        sd_val = float(np.std(overall_err, ddof=1))
        if sd_val > 0.0 and math.isfinite(sd_val):
            overall_sd_err = sd_val

    by_attribute: dict[str, list[SubgroupFairnessRow]] = {}
    for attr in attributes:
        if attr not in df.columns:
            continue

        normalized_groups = df[attr].map(_stringify_group_value)
        unique_groups = sorted(set(normalized_groups.tolist()), key=_group_sort_key)

        rows: list[SubgroupFairnessRow] = []
        for group_val in unique_groups:
            g_mask = normalized_groups == group_val
            g_df = df.loc[g_mask]
            g_valid_mask = valid_mask.loc[g_mask]
            g_valid_df = g_df.loc[g_valid_mask]

            n_total = int(len(g_df))
            n_valid = int(len(g_valid_df))
            n_failed = n_total - n_valid
            ssr = float(n_valid / n_total) if n_total > 0 else 0.0

            if n_valid == 0:
                rows.append(
                    SubgroupFairnessRow(
                        attribute=attr,
                        group_value=group_val,
                        n_total=n_total,
                        n_valid=0,
                        n_failed=n_failed,
                        scoring_success_rate=ssr,
                        small_sample_warning=(
                            n_total < small_sample_threshold
                            or n_valid < small_sample_threshold
                        ),
                        is_na_group=(group_val == "NA"),
                        qwk=None,
                        adjacent_accuracy=None,
                        mean_signed_error=None,
                        mae=None,
                        mean_human_score=None,
                        mean_predicted_score=None,
                        smd_vs_overall=None,
                    )
                )
                continue

            yt_g = g_valid_df[true_col].to_numpy(dtype=np.int64)
            yp_g = g_valid_df[pred_col].to_numpy(dtype=np.int64)
            diff_g = yp_g.astype(np.float64) - yt_g.astype(np.float64)
            mean_signed_err = float(np.mean(diff_g))

            smd: float | None = None
            if overall_mean_err is not None and overall_sd_err is not None:
                smd = float((mean_signed_err - overall_mean_err) / overall_sd_err)

            rows.append(
                SubgroupFairnessRow(
                    attribute=attr,
                    group_value=group_val,
                    n_total=n_total,
                    n_valid=n_valid,
                    n_failed=n_failed,
                    scoring_success_rate=ssr,
                    small_sample_warning=(
                        n_total < small_sample_threshold
                        or n_valid < small_sample_threshold
                    ),
                    is_na_group=(group_val == "NA"),
                    qwk=compute_qwk(yt_g, yp_g),
                    adjacent_accuracy=float(np.mean(np.abs(diff_g) <= 1.0)),
                    mean_signed_error=mean_signed_err,
                    mae=float(np.mean(np.abs(diff_g))),
                    mean_human_score=float(np.mean(yt_g.astype(np.float64))),
                    mean_predicted_score=float(np.mean(yp_g.astype(np.float64))),
                    smd_vs_overall=smd,
                )
            )

        by_attribute[attr] = rows

    return FairnessReport(
        small_sample_threshold=small_sample_threshold,
        by_attribute=by_attribute,
    )


def evaluate_predictions_dataframe(
    df: pd.DataFrame,
    *,
    partition: str,
    run_id: str | None = None,
    condition: str | None = None,
    evaluation_scope: Literal["valid_only", "common_valid_intersection"] = "valid_only",
    pred_col: str = "predicted_score",
    true_col: str = "score_int",
    prompt_col: str = "prompt_name",
    word_count_col: str | None = "computed_word_count",
    parse_status_col: str | None = "parse_status",
    retries_col: str | None = "retries",
    include_fairness: bool = True,
) -> EvaluationMetricsReport:
    """Evaluate a predictions DataFrame in full compliance with `ADR-005` (`AC-11`, `AC-15`).

    Never imputes median or synthetic scores for null/failed rows; explicitly reports
    reliability counts/rates alongside valid-only or common-valid-intersection metrics.
    """
    if prompt_col not in df.columns:
        raise ValueError(f"Missing prompt column: {prompt_col!r}")

    valid_mask = _valid_row_mask(
        df,
        pred_col=pred_col,
        true_col=true_col,
        parse_status_col=parse_status_col,
    )

    n_total = int(len(df))
    n_valid = int(valid_mask.sum())
    n_failed = n_total - n_valid
    scoring_success_rate = float(n_valid / n_total) if n_total > 0 else 0.0
    failure_rate = float(n_failed / n_total) if n_total > 0 else 0.0

    json_validity_rate: float | None = None
    if retries_col is not None and retries_col in df.columns:
        if n_total == 0:
            json_validity_rate = 0.0
        else:
            retries_numeric = pd.to_numeric(df[retries_col], errors="coerce").fillna(-1)
            first_pass_ok = valid_mask & (retries_numeric == 0)
            json_validity_rate = float(first_pass_ok.sum() / n_total)

    reliability = ReliabilityMetrics(
        n_total=n_total,
        n_valid=n_valid,
        n_failed=n_failed,
        scoring_success_rate=scoring_success_rate,
        failure_rate=failure_rate,
        json_validity_rate=json_validity_rate,
    )

    valid_df = df.loc[valid_mask]
    has_word_count = word_count_col is not None and word_count_col in df.columns
    overall_wc: npt.NDArray[np.float64] | None = None
    if has_word_count and word_count_col is not None:
        overall_wc = pd.to_numeric(valid_df[word_count_col], errors="coerce").to_numpy(
            dtype=np.float64
        )

    overall = compute_core_metrics(
        valid_df[true_col].to_numpy(dtype=np.int64),
        valid_df[pred_col].to_numpy(dtype=np.int64),
        computed_word_count=overall_wc,
    )

    per_prompt: dict[str, PromptMetrics] = {}
    prompt_qwks: list[float] = []
    for prompt_key, p_df in df.groupby(prompt_col, sort=True):
        prompt_name = str(prompt_key)
        p_valid_mask = valid_mask.loc[p_df.index]
        p_valid_df = p_df.loc[p_valid_mask]

        p_n_total = int(len(p_df))
        p_n_valid = int(len(p_valid_df))
        p_n_failed = p_n_total - p_n_valid
        p_ssr = float(p_n_valid / p_n_total) if p_n_total > 0 else 0.0

        p_wc: npt.NDArray[np.float64] | None = None
        if has_word_count and word_count_col is not None:
            p_wc = pd.to_numeric(p_valid_df[word_count_col], errors="coerce").to_numpy(
                dtype=np.float64
            )

        p_core = compute_core_metrics(
            p_valid_df[true_col].to_numpy(dtype=np.int64),
            p_valid_df[pred_col].to_numpy(dtype=np.int64),
            computed_word_count=p_wc,
        )
        if p_core.qwk is not None:
            prompt_qwks.append(p_core.qwk)

        per_prompt[prompt_name] = PromptMetrics(
            prompt_name=prompt_name,
            n_total=p_n_total,
            n_valid=p_n_valid,
            n_failed=p_n_failed,
            scoring_success_rate=p_ssr,
            metrics=p_core,
        )

    prompt_macro_qwk = float(np.mean(prompt_qwks)) if prompt_qwks else None

    fairness: FairnessReport | None = None
    if include_fairness:
        fairness = compute_fairness_report(
            df,
            pred_col=pred_col,
            true_col=true_col,
            parse_status_col=parse_status_col,
        )

    return EvaluationMetricsReport(
        evaluation_scope=evaluation_scope,
        partition=partition,
        run_id=run_id,
        condition=condition,
        reliability=reliability,
        overall=overall,
        prompt_macro_qwk=prompt_macro_qwk,
        per_prompt=per_prompt,
        fairness=fairness,
    )


def align_common_valid_intersection(
    pred_dfs: Mapping[str, pd.DataFrame],
    *,
    id_col: str = "essay_id",
    pred_col: str = "predicted_score",
    parse_status_col: str | None = "parse_status",
) -> tuple[list[str], dict[str, pd.DataFrame]]:
    """Align multiple prediction DataFrames onto their common valid `essay_id` intersection."""
    if not pred_dfs:
        raise ValueError("pred_dfs must not be empty.")

    valid_id_sets: list[set[str]] = []
    indexed_dfs: dict[str, pd.DataFrame] = {}
    first_order_ids: list[str] | None = None

    for name, df in pred_dfs.items():
        if id_col not in df.columns:
            raise ValueError(f"Missing id column {id_col!r} in DataFrame {name!r}.")
        if pred_col not in df.columns:
            raise ValueError(
                f"Missing prediction column {pred_col!r} in DataFrame {name!r}."
            )

        ids_series = df[id_col].astype(str)
        if bool(ids_series.duplicated().any()):
            raise ValueError(
                f"Duplicate {id_col!r} entries found in DataFrame {name!r}."
            )

        valid_mask = df[pred_col].notna()
        if parse_status_col is not None and parse_status_col in df.columns:
            valid_mask = valid_mask & (df[parse_status_col].astype(str) == "ok")

        valid_ids = set(ids_series.loc[valid_mask].tolist())
        valid_id_sets.append(valid_ids)

        copy_df = df.copy()
        copy_df["_align_id"] = ids_series
        indexed_dfs[name] = copy_df.set_index("_align_id", drop=True)
        if first_order_ids is None:
            first_order_ids = ids_series.loc[valid_mask].tolist()

    common_set = set.intersection(*valid_id_sets)
    assert first_order_ids is not None
    common_ids = [essay_id for essay_id in first_order_ids if essay_id in common_set]

    aligned: dict[str, pd.DataFrame] = {}
    for name, idf in indexed_dfs.items():
        aligned_df = idf.loc[common_ids].reset_index(drop=True)
        aligned[name] = aligned_df

    return common_ids, aligned
