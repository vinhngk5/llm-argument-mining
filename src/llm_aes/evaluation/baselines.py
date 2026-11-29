"""Traditional ML baselines (`B0a`, `B0b-Ridge`, `B0b-LGBM`, `B0b-Ordinal`) with leakage guards (`ADR-003`)."""

from __future__ import annotations

import argparse
import gc
import os
import re
import time
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import sparse
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from llm_aes.data.loader import (
    DEFAULT_RAW_DIR,
    FORBIDDEN_MODEL_COLUMNS,
    OFFICIAL_PARTITION_COUNTS,
    PartitionName,
    load_raw_dataset,
)
from llm_aes.evaluation.metrics import (
    EvaluationMetricsReport,
    compute_qwk,
    evaluate_predictions_dataframe,
)
from llm_aes.scoring.scorer import (
    DEFAULT_RUNS_DIR,
    RunSummary,
    _get_peak_rss_mb,
    _read_git_state,
)

RANDOM_SEED = 42
N_SPLITS = 5

CROSS_SPLIT_DUPLICATE_BASE_IDS: tuple[str, str] = (
    "AAAOPP13416000071020",
    "AAAOPP13416000168299",
)
TRAIN_CONFLICT_BASE_ID: str = "AAAOPP13416000020506"
IN_PROMPT_NAMES: tuple[str, ...] = (
    '"A Cowboy Who Rode the Waves"',
    "The Face on Mars",
    "Driverless cars",
    "Exploring Venus",
    "Facial action coding system",
)

BaselineModelKey = Literal["b0a", "b0b_ridge", "b0b_lgbm", "b0b_ordinal"]
BASELINE_MODEL_KEYS: tuple[BaselineModelKey, ...] = (
    "b0a",
    "b0b_ridge",
    "b0b_lgbm",
    "b0b_ordinal",
)
BASELINE_CONDITION_NAMES: dict[BaselineModelKey, str] = {
    "b0a": "B0a",
    "b0b_ridge": "B0b-Ridge",
    "b0b_lgbm": "B0b-LGBM",
    "b0b_ordinal": "B0b-Ordinal",
}
EVAL_PARTITIONS: tuple[tuple[PartitionName, str], ...] = (
    ("official_public_val", "public_val"),
    ("official_private_test", "private_test"),
)

ALLOWED_FEATURE_SOURCE_COLUMNS: tuple[str, ...] = (
    "prompt_name",
    "prompt_essay_text",
    "computed_word_count",
    "paragraph_count",
)
NON_FEATURE_TARGET_AND_META_COLUMNS: frozenset[str] = frozenset(
    {
        "score",
        "score_int",
        "partition",
        "grade_level_int",
        "assignment",
        "assignment_for_prompt",
        "full_text",
        "task",
        "essay_id",
        "base_essay_id",
    }
)
DEFAULT_THRESHOLDS: tuple[float, float, float, float, float] = (
    1.5,
    2.5,
    3.5,
    4.5,
    5.5,
)
B0A_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
B0B_RIDGE_ALPHAS: tuple[float, ...] = (1.0, 5.0, 15.0, 50.0)
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")


class BaselinePredictionRecord(BaseModel):
    """Per-essay baseline JSONL record compatible with `PredictionRecord` schema."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    condition: str
    essay_id: str
    base_essay_id: str
    prompt_name: str
    human_score: int | None = None
    predicted_score: int | None = None
    holistic_score: int | None = None
    parse_status: Literal["ok", "failed"] = "ok"
    finish_reason: str | None = None
    raw_output: str = ""
    parsed_payload: dict[str, Any] | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retries: int = Field(default=0, ge=0, le=2)
    prompt_sha256: str = "baseline"
    timestamp_utc: str


class BaselineRunManifest(BaseModel):
    """Immutable run audit manifest for traditional ML baseline runs."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    run_id: str
    created_at_utc: str
    updated_at_utc: str
    git_commit: str | None = None
    dirty_tree: bool | None = None
    condition: str
    partition: PartitionName | str
    llm_provider: str = "traditional_ml"
    model_id: str
    quantization: str | None = None
    context_length: int = 0
    base_url: str = "local"
    inference_config: dict[str, Any]
    rubric_sha256: str = "baseline"
    source_texts_sha256: str | None = None
    anchors_sha256: str | None = None
    prompt_template_sha256: str = "baseline"
    summary: RunSummary


class OOFMetricsSlice(BaseModel):
    """Out-of-fold CV summary on either all prompts or `IN*` prompts only."""

    model_config = ConfigDict(frozen=True)

    n_essays: int = Field(ge=0)
    qwk_round_clip: float | None = None
    mae_round_clip: float | None = None
    qwk_threshold_tuned: float | None = None
    mae_threshold_tuned: float | None = None


class OOFValidationSummary(BaseModel):
    """Cross-validation metrics and tuned hyperparameters/thresholds from Official Train."""

    model_config = ConfigDict(frozen=True)

    n_splits: int = Field(ge=2)
    seed: int
    best_params: dict[str, Any]
    thresholds: tuple[float, float, float, float, float]
    all_prompts: OOFMetricsSlice
    in_prompts: OOFMetricsSlice


class SensitivityScenarioResult(BaseModel):
    """Single row in the duplicate/conflict sensitivity table (`ADR-003`)."""

    model_config = ConfigDict(frozen=True)

    scenario: Literal[
        "official_full",
        "eval_excl_cross_split",
        "clean_train_refit_and_eval_excl",
    ]
    partition: PartitionName | str
    n_train: int = Field(ge=0)
    n_eval: int = Field(ge=0)
    qwk_round_clip: float | None = None
    mae_round_clip: float | None = None
    qwk_threshold_tuned: float | None = None
    mae_threshold_tuned: float | None = None
    delta_qwk_vs_official: float | None = None
    delta_mae_vs_official: float | None = None
    delta_qwk_round_clip_vs_official: float | None = None
    delta_mae_round_clip_vs_official: float | None = None


class BaselineRunMetricsArtifact(BaseModel):
    """Structured `metrics.json` artifact written per baseline model & partition."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    run_id: str
    model_key: BaselineModelKey
    condition: str
    partition: PartitionName | str
    primary_prediction_mode: Literal["oof_threshold_tuned"] = "oof_threshold_tuned"
    oof_cv: OOFValidationSummary
    oof_threshold_tuned: EvaluationMetricsReport
    round_clip: EvaluationMetricsReport
    sensitivity: list[SensitivityScenarioResult]


class BaselineModelSuiteEntry(BaseModel):
    """Per-model summary stored inside `outputs/runs/baselines_summary.json`."""

    model_config = ConfigDict(frozen=True)

    model_key: BaselineModelKey
    condition: str
    oof_cv: OOFValidationSummary
    public_val_run_dir: str
    private_test_run_dir: str
    public_val_qwk_tuned: float | None
    public_val_mae_tuned: float | None
    public_val_qwk_round_clip: float | None
    public_val_mae_round_clip: float | None
    private_test_qwk_tuned: float | None
    private_test_mae_tuned: float | None
    private_test_qwk_round_clip: float | None
    private_test_mae_round_clip: float | None
    sensitivity: list[SensitivityScenarioResult]


class BaselinesSuiteSummary(BaseModel):
    """Combined summary across all 4 ML baseline models saved to `baselines_summary.json`."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    created_at_utc: str
    git_commit: str | None = None
    dirty_tree: bool | None = None
    seed: int = RANDOM_SEED
    n_splits: int = N_SPLITS
    partition_counts: dict[str, int]
    models: dict[str, BaselineModelSuiteEntry]


class _TrainedBaselineOutput(BaseModel):
    """In-memory continuous predictions for main splits and locked clean sensitivity refit."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_key: BaselineModelKey
    condition: str
    oof_continuous: npt.NDArray[np.float64]
    oof_cv: OOFValidationSummary
    public_continuous: npt.NDArray[np.float64]
    private_continuous: npt.NDArray[np.float64]
    clean_public_continuous: npt.NDArray[np.float64]
    clean_private_continuous: npt.NDArray[np.float64]
    predict_time_ms_public: float
    predict_time_ms_private: float


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_text_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def assert_feature_columns_leakage_free(columns: Iterable[str]) -> None:
    """Assert that zero `FORBIDDEN_MODEL_COLUMNS` or target/meta keys enter ML features."""
    col_set = {str(col) for col in columns}
    forbidden_overlap = FORBIDDEN_MODEL_COLUMNS.intersection(col_set)
    if forbidden_overlap:
        raise AssertionError(
            f"Forbidden demographic/split/raw-word-count columns leaked into ML features: {sorted(forbidden_overlap)}"
        )
    meta_overlap = NON_FEATURE_TARGET_AND_META_COLUMNS.intersection(col_set)
    if meta_overlap:
        raise AssertionError(
            f"Target/metadata columns leaked into ML features: {sorted(meta_overlap)}"
        )


def extract_model_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Project DataFrame strictly to model-safe baseline feature source columns."""
    missing = [col for col in ALLOWED_FEATURE_SOURCE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required baseline feature columns: {missing}")
    assert_feature_columns_leakage_free(ALLOWED_FEATURE_SOURCE_COLUMNS)
    projected = df.loc[:, list(ALLOWED_FEATURE_SOURCE_COLUMNS)].copy()
    assert_feature_columns_leakage_free(projected.columns)
    return projected


def round_clip_scores(y_cont: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Round continuous predictions to nearest integer and clip to `[1, 6]`."""
    arr = np.asarray(y_cont, dtype=np.float64)
    return np.clip(np.rint(arr), 1, 6).astype(np.int64)


def apply_qwk_thresholds(
    y_cont: npt.ArrayLike,
    thresholds: Sequence[float],
) -> npt.NDArray[np.int64]:
    """Map continuous predictions to integer scores `1..6` via 5 strictly increasing cutoffs."""
    if len(thresholds) != 5:
        raise ValueError(f"Expected exactly 5 thresholds, got {len(thresholds)}")
    t_arr = np.asarray(thresholds, dtype=np.float64)
    if not bool(np.all(np.diff(t_arr) > 0.0)):
        raise ValueError(
            f"Thresholds must be strictly increasing, got {tuple(thresholds)}"
        )
    arr = np.asarray(y_cont, dtype=np.float64)
    return (np.digitize(arr, bins=t_arr, right=False) + 1).astype(np.int64)


def _fast_qwk_int(
    y_true: npt.NDArray[np.int64], y_pred: npt.NDArray[np.int64]
) -> float:
    n = len(y_true)
    if n < 2:
        return 0.0
    idx = (y_true - 1) * 6 + (y_pred - 1)
    observed = np.bincount(idx, minlength=36).reshape(6, 6).astype(np.float64)
    hist_true = observed.sum(axis=1)
    hist_pred = observed.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / float(n)
    grid = np.arange(6, dtype=np.float64)
    weights = ((grid[:, None] - grid[None, :]) ** 2) / 25.0
    denom = float(np.sum(weights * expected))
    if denom == 0.0:
        return 1.0 if bool(np.array_equal(y_true, y_pred)) else 0.0
    return 1.0 - float(np.sum(weights * observed)) / denom


def fit_qwk_thresholds(
    y_true: npt.ArrayLike,
    y_cont: npt.ArrayLike,
) -> tuple[float, float, float, float, float]:
    """Optimize 5 strictly increasing QWK cutoffs via Powell ONLY on Official Train OOF."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_cont_arr = np.asarray(y_cont, dtype=np.float64)

    if len(y_true_arr) < 2 or len(np.unique(y_true_arr)) < 2:
        return DEFAULT_THRESHOLDS

    init_arr = np.asarray(DEFAULT_THRESHOLDS, dtype=np.float64)
    init_preds = apply_qwk_thresholds(y_cont_arr, DEFAULT_THRESHOLDS)
    init_qwk = compute_qwk(y_true_arr, init_preds)
    if init_qwk is None:
        return DEFAULT_THRESHOLDS

    def _objective(cutoffs: np.ndarray) -> float:
        diffs = np.diff(cutoffs)
        if bool(np.any(diffs <= 1e-4)):
            return 10.0 + float(np.sum(np.maximum(0.0, 1e-4 - diffs)))
        if float(cutoffs[0]) < 0.5 or float(cutoffs[4]) > 6.5:
            return (
                10.0
                + max(0.0, 0.5 - float(cutoffs[0]))
                + max(0.0, float(cutoffs[4]) - 6.5)
            )
        preds = (np.digitize(y_cont_arr, bins=cutoffs, right=False) + 1).astype(
            np.int64
        )
        return -_fast_qwk_int(y_true_arr, preds)

    result = minimize(
        _objective,
        x0=init_arr,
        method="Powell",
        options={"maxiter": 1000, "xtol": 1e-3, "ftol": 1e-5},
    )
    opt_arr = np.asarray(result.x, dtype=np.float64)
    if not bool(np.all(np.isfinite(opt_arr))) or not bool(
        np.all(np.diff(opt_arr) > 1e-6)
    ):
        return DEFAULT_THRESHOLDS

    opt_tuple = (
        float(opt_arr[0]),
        float(opt_arr[1]),
        float(opt_arr[2]),
        float(opt_arr[3]),
        float(opt_arr[4]),
    )
    opt_preds = apply_qwk_thresholds(y_cont_arr, opt_tuple)
    opt_qwk = compute_qwk(y_true_arr, opt_preds)
    if opt_qwk is not None and opt_qwk > init_qwk + 1e-12:
        return opt_tuple
    return DEFAULT_THRESHOLDS


def build_cv_splits(
    train_df: pd.DataFrame,
    *,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_SEED,
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """Create 5-fold `StratifiedGroupKFold` grouped by `base_essay_id` and stratified by `(prompt_name, score_int)`."""
    strata = (
        train_df["prompt_name"].astype(str) + "__" + train_df["score_int"].astype(str)
    )
    groups = train_df["base_essay_id"].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    return list(splitter.split(np.zeros(len(train_df)), strata, groups))


def _compute_oof_slice(
    y_true: npt.NDArray[np.int64],
    y_pred_round_clip: npt.NDArray[np.int64],
    y_pred_tuned: npt.NDArray[np.int64],
    mask: npt.NDArray[np.bool_] | None = None,
) -> OOFMetricsSlice:
    if mask is not None:
        yt = y_true[mask]
        yp_rc = y_pred_round_clip[mask]
        yp_tu = y_pred_tuned[mask]
    else:
        yt = y_true
        yp_rc = y_pred_round_clip
        yp_tu = y_pred_tuned

    n_essays = int(len(yt))
    if n_essays == 0:
        return OOFMetricsSlice(
            n_essays=0,
            qwk_round_clip=None,
            mae_round_clip=None,
            qwk_threshold_tuned=None,
            mae_threshold_tuned=None,
        )
    return OOFMetricsSlice(
        n_essays=n_essays,
        qwk_round_clip=compute_qwk(yt, yp_rc),
        mae_round_clip=float(mean_absolute_error(yt, yp_rc)),
        qwk_threshold_tuned=compute_qwk(yt, yp_tu),
        mae_threshold_tuned=float(mean_absolute_error(yt, yp_tu)),
    )


def _summarize_oof(
    train_df: pd.DataFrame,
    oof_cont: npt.NDArray[np.float64],
    *,
    n_splits: int,
    seed: int,
    best_params: dict[str, Any],
) -> OOFValidationSummary:
    y_true = train_df["score_int"].to_numpy(dtype=np.int64)
    thresholds = fit_qwk_thresholds(y_true, oof_cont)
    y_pred_rc = round_clip_scores(oof_cont)
    y_pred_tuned = apply_qwk_thresholds(oof_cont, thresholds)
    in_mask = train_df["prompt_name"].isin(IN_PROMPT_NAMES).to_numpy(dtype=bool)

    return OOFValidationSummary(
        n_splits=n_splits,
        seed=seed,
        best_params=best_params,
        thresholds=thresholds,
        all_prompts=_compute_oof_slice(y_true, y_pred_rc, y_pred_tuned, mask=None),
        in_prompts=_compute_oof_slice(y_true, y_pred_rc, y_pred_tuned, mask=in_mask),
    )


def compute_b0a_features(feat_df: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Build `[computed_word_count, log1p(computed_word_count)]` feature matrix."""
    assert_feature_columns_leakage_free(feat_df.columns)
    wc = feat_df["computed_word_count"].to_numpy(dtype=np.float64)
    return np.column_stack([wc, np.log1p(wc)])


def compute_lexical_statistics(feat_df: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Extract 8 leakage-free surface/lexical statistics from sanitized essay text."""
    assert_feature_columns_leakage_free(feat_df.columns)
    texts = feat_df["prompt_essay_text"].astype(str).tolist()
    word_counts = feat_df["computed_word_count"].to_numpy(dtype=np.float64)
    para_counts = feat_df["paragraph_count"].to_numpy(dtype=np.float64)

    n = len(texts)
    out = np.zeros((n, 8), dtype=np.float64)
    for idx, text in enumerate(texts):
        wc = float(word_counts[idx])
        pc = float(para_counts[idx])
        sentence_count = max(
            1, sum(1 for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip())
        )
        tokens = _TOKEN_RE.findall(text.lower())
        if tokens:
            ttr = len(set(tokens)) / float(len(tokens))
            avg_word_len = sum(len(tok) for tok in tokens) / float(len(tokens))
        else:
            ttr = 0.0
            avg_word_len = 0.0
        avg_sent_len = wc / float(sentence_count)
        char_count = float(len(text))

        out[idx, 0] = wc
        out[idx, 1] = float(np.log1p(wc))
        out[idx, 2] = pc
        out[idx, 3] = float(sentence_count)
        out[idx, 4] = ttr
        out[idx, 5] = avg_word_len
        out[idx, 6] = avg_sent_len
        out[idx, 7] = char_count
    return out


def _select_best_alpha_by_oof_qwk(
    y_true: npt.NDArray[np.int64],
    oof_by_alpha: dict[float, npt.NDArray[np.float64]],
    alphas: Sequence[float],
) -> float:
    best_alpha = float(alphas[0])
    best_qwk = -float("inf")
    best_mae = float("inf")
    for alpha in alphas:
        oof_cont = oof_by_alpha[float(alpha)]
        preds = round_clip_scores(oof_cont)
        qwk_val = compute_qwk(y_true, preds)
        qwk_score = qwk_val if qwk_val is not None else -1.0
        mae_score = float(mean_absolute_error(y_true, preds))
        if (qwk_score > best_qwk + 1e-12) or (
            abs(qwk_score - best_qwk) <= 1e-12 and mae_score < best_mae - 1e-12
        ):
            best_qwk = qwk_score
            best_mae = mae_score
            best_alpha = float(alpha)
    return best_alpha


def _sparse_numeric_block(feat_df: pd.DataFrame) -> npt.NDArray[np.float64]:
    wc = feat_df["computed_word_count"].to_numpy(dtype=np.float64)
    pc = feat_df["paragraph_count"].to_numpy(dtype=np.float64)
    return np.column_stack([wc, np.log1p(wc), pc])


def _fit_transform_sparse_split(
    h_word_tr: sparse.csr_matrix,
    h_char_tr: sparse.csr_matrix,
    feat_tr: pd.DataFrame,
    eval_slices: Sequence[tuple[sparse.csr_matrix, sparse.csr_matrix, pd.DataFrame]],
) -> tuple[sparse.csr_matrix, list[sparse.csr_matrix]]:
    """Fit IDF, length scaler, and prompt OHE strictly on `tr` slice; transform eval slices."""
    assert_feature_columns_leakage_free(feat_tr.columns)
    word_idf = TfidfTransformer(sublinear_tf=True)
    char_idf = TfidfTransformer(sublinear_tf=True)
    scaler = StandardScaler()
    ohe = OneHotEncoder(handle_unknown="ignore")

    xw_tr = sparse.csr_matrix(word_idf.fit_transform(h_word_tr)).astype(np.float32)
    xc_tr = sparse.csr_matrix(char_idf.fit_transform(h_char_tr)).astype(np.float32)
    xn_tr = sparse.csr_matrix(
        scaler.fit_transform(_sparse_numeric_block(feat_tr)).astype(np.float32)
    )
    xp_tr = ohe.fit_transform(feat_tr[["prompt_name"]]).astype(np.float32)
    x_tr = sparse.csr_matrix(sparse.hstack([xw_tr, xc_tr, xn_tr, xp_tr], format="csr"))

    x_evals: list[sparse.csr_matrix] = []
    for hw_ev, hc_ev, feat_ev in eval_slices:
        assert_feature_columns_leakage_free(feat_ev.columns)
        xw_ev = sparse.csr_matrix(word_idf.transform(hw_ev)).astype(np.float32)
        xc_ev = sparse.csr_matrix(char_idf.transform(hc_ev)).astype(np.float32)
        xn_ev = sparse.csr_matrix(
            scaler.transform(_sparse_numeric_block(feat_ev)).astype(np.float32)
        )
        xp_ev = ohe.transform(feat_ev[["prompt_name"]]).astype(np.float32)
        x_evals.append(
            sparse.csr_matrix(sparse.hstack([xw_ev, xc_ev, xn_ev, xp_ev], format="csr"))
        )
    return x_tr, x_evals


def _fit_ordinal_classifiers(
    x_tr: sparse.csr_matrix,
    y_tr_int: npt.NDArray[np.int64],
    *,
    seed: int = RANDOM_SEED,
) -> list[tuple[int, LogisticRegression | float]]:
    models: list[tuple[int, LogisticRegression | float]] = []
    for k in range(2, 7):
        y_bin = (y_tr_int >= k).astype(np.int64)
        unique_classes = np.unique(y_bin)
        if len(unique_classes) < 2:
            models.append((k, float(unique_classes[0])))
        else:
            clf = LogisticRegression(
                C=2.0,
                max_iter=200,
                solver="lbfgs",
                tol=1e-3,
                random_state=seed,
            )
            clf.fit(x_tr, y_bin)
            models.append((k, clf))
    return models


def _predict_ordinal_expected_score(
    models: Sequence[tuple[int, LogisticRegression | float]],
    x_eval: sparse.csr_matrix,
) -> npt.NDArray[np.float64]:
    expected = np.ones(x_eval.shape[0], dtype=np.float64)
    for _, model in models:
        if isinstance(model, float):
            expected += model
        else:
            probs = model.predict_proba(x_eval)
            pos_idx = int(np.where(model.classes_ == 1)[0][0])
            expected += probs[:, pos_idx]
    return expected


def filter_eval_excl_cross_split(eval_df: pd.DataFrame) -> pd.DataFrame:
    """In-memory sensitivity filter removing cross-split duplicate `base_essay_id`s."""
    mask = ~eval_df["base_essay_id"].astype(str).isin(CROSS_SPLIT_DUPLICATE_BASE_IDS)
    return eval_df.loc[mask].copy().reset_index(drop=True)


def filter_clean_train_for_sensitivity(train_df: pd.DataFrame) -> pd.DataFrame:
    """In-memory sensitivity filter excluding cross-split `_cleaned` & `20506` conflict rows."""
    excluded = set(CROSS_SPLIT_DUPLICATE_BASE_IDS) | {TRAIN_CONFLICT_BASE_ID}
    mask = ~train_df["base_essay_id"].astype(str).isin(excluded)
    return train_df.loc[mask].copy().reset_index(drop=True)


def _train_b0a(
    train_df: pd.DataFrame,
    public_df: pd.DataFrame,
    private_df: pd.DataFrame,
    clean_train_df: pd.DataFrame,
    pub_excl_df: pd.DataFrame,
    priv_excl_df: pd.DataFrame,
    folds: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]],
    *,
    seed: int = RANDOM_SEED,
) -> _TrainedBaselineOutput:
    x_tr_raw = compute_b0a_features(extract_model_feature_frame(train_df))
    x_pub_raw = compute_b0a_features(extract_model_feature_frame(public_df))
    x_priv_raw = compute_b0a_features(extract_model_feature_frame(private_df))
    x_clean_raw = compute_b0a_features(extract_model_feature_frame(clean_train_df))
    x_pub_ex_raw = compute_b0a_features(extract_model_feature_frame(pub_excl_df))
    x_priv_ex_raw = compute_b0a_features(extract_model_feature_frame(priv_excl_df))

    y_train = train_df["score_int"].to_numpy(dtype=np.float64)
    y_train_int = train_df["score_int"].to_numpy(dtype=np.int64)
    y_clean = clean_train_df["score_int"].to_numpy(dtype=np.float64)

    oof_by_alpha: dict[float, npt.NDArray[np.float64]] = {
        alpha: np.zeros(len(train_df), dtype=np.float64) for alpha in B0A_ALPHAS
    }
    for tr_idx, va_idx in folds:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_tr_raw[tr_idx])
        x_va = scaler.transform(x_tr_raw[va_idx])
        for alpha in B0A_ALPHAS:
            model = Ridge(alpha=alpha, random_state=seed)
            model.fit(x_tr, y_train[tr_idx])
            oof_by_alpha[alpha][va_idx] = model.predict(x_va)

    best_alpha = _select_best_alpha_by_oof_qwk(y_train_int, oof_by_alpha, B0A_ALPHAS)
    best_oof = oof_by_alpha[best_alpha]
    oof_cv = _summarize_oof(
        train_df,
        best_oof,
        n_splits=len(folds),
        seed=seed,
        best_params={"alpha": best_alpha, "alpha_grid": list(B0A_ALPHAS)},
    )

    final_scaler = StandardScaler()
    x_full = final_scaler.fit_transform(x_tr_raw)
    final_model = Ridge(alpha=best_alpha, random_state=seed)
    final_model.fit(x_full, y_train)

    t0 = time.perf_counter()
    pub_cont = np.asarray(
        final_model.predict(final_scaler.transform(x_pub_raw)), dtype=np.float64
    )
    pub_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    priv_cont = np.asarray(
        final_model.predict(final_scaler.transform(x_priv_raw)), dtype=np.float64
    )
    priv_ms = (time.perf_counter() - t1) * 1000.0

    clean_scaler = StandardScaler()
    x_clean = clean_scaler.fit_transform(x_clean_raw)
    clean_model = Ridge(alpha=best_alpha, random_state=seed)
    clean_model.fit(x_clean, y_clean)
    clean_pub_cont = np.asarray(
        clean_model.predict(clean_scaler.transform(x_pub_ex_raw)), dtype=np.float64
    )
    clean_priv_cont = np.asarray(
        clean_model.predict(clean_scaler.transform(x_priv_ex_raw)), dtype=np.float64
    )

    return _TrainedBaselineOutput(
        model_key="b0a",
        condition=BASELINE_CONDITION_NAMES["b0a"],
        oof_continuous=best_oof,
        oof_cv=oof_cv,
        public_continuous=pub_cont,
        private_continuous=priv_cont,
        clean_public_continuous=clean_pub_cont,
        clean_private_continuous=clean_priv_cont,
        predict_time_ms_public=pub_ms,
        predict_time_ms_private=priv_ms,
    )


def _train_sparse_models(
    *,
    run_ridge: bool,
    run_ordinal: bool,
    train_df: pd.DataFrame,
    public_df: pd.DataFrame,
    private_df: pd.DataFrame,
    clean_train_df: pd.DataFrame,
    pub_excl_df: pd.DataFrame,
    priv_excl_df: pd.DataFrame,
    clean_train_mask: npt.NDArray[np.bool_],
    pub_excl_mask: npt.NDArray[np.bool_],
    priv_excl_mask: npt.NDArray[np.bool_],
    folds: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]],
    h_word_train: sparse.csr_matrix,
    h_word_public: sparse.csr_matrix,
    h_word_private: sparse.csr_matrix,
    n_char_features: int,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> dict[BaselineModelKey, _TrainedBaselineOutput]:
    """Train `b0b_ridge` and/or `b0b_ordinal` fold-by-fold in single process with immediate GC."""
    feat_train = extract_model_feature_frame(train_df)
    feat_public = extract_model_feature_frame(public_df)
    feat_private = extract_model_feature_frame(private_df)
    feat_clean = extract_model_feature_frame(clean_train_df)
    feat_pub_ex = extract_model_feature_frame(pub_excl_df)
    feat_priv_ex = extract_model_feature_frame(priv_excl_df)

    t_char = time.perf_counter()
    char_hv = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        n_features=n_char_features,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )
    h_char_train = sparse.csr_matrix(
        char_hv.transform(feat_train["prompt_essay_text"].astype(str).tolist())
    )
    h_char_public = sparse.csr_matrix(
        char_hv.transform(feat_public["prompt_essay_text"].astype(str).tolist())
    )
    h_char_private = sparse.csr_matrix(
        char_hv.transform(feat_private["prompt_essay_text"].astype(str).tolist())
    )
    if verbose:
        print(
            f"[baselines] Char-wb HashingVectorizer completed in {time.perf_counter() - t_char:.2f}s",
            flush=True,
        )

    y_train = train_df["score_int"].to_numpy(dtype=np.float64)
    y_train_int = train_df["score_int"].to_numpy(dtype=np.int64)
    y_clean = clean_train_df["score_int"].to_numpy(dtype=np.float64)
    y_clean_int = clean_train_df["score_int"].to_numpy(dtype=np.int64)

    ridge_oof_by_alpha: dict[float, npt.NDArray[np.float64]] = {
        alpha: np.zeros(len(train_df), dtype=np.float64) for alpha in B0B_RIDGE_ALPHAS
    }
    ordinal_oof = np.zeros(len(train_df), dtype=np.float64)

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        t_fold = time.perf_counter()
        x_tr, [x_va] = _fit_transform_sparse_split(
            h_word_train[tr_idx],
            h_char_train[tr_idx],
            feat_train.iloc[tr_idx],
            [(h_word_train[va_idx], h_char_train[va_idx], feat_train.iloc[va_idx])],
        )
        if run_ridge:
            for alpha in B0B_RIDGE_ALPHAS:
                model_r = Ridge(alpha=alpha, solver="lsqr", tol=1e-3, random_state=seed)
                model_r.fit(x_tr, y_train[tr_idx])
                ridge_oof_by_alpha[alpha][va_idx] = model_r.predict(x_va)
        if run_ordinal:
            ord_fold_models = _fit_ordinal_classifiers(
                x_tr, y_train_int[tr_idx], seed=seed
            )
            ordinal_oof[va_idx] = _predict_ordinal_expected_score(ord_fold_models, x_va)

        del x_tr, x_va
        gc.collect()
        if verbose:
            print(
                f"[baselines] Sparse CV fold {fold_idx}/{len(folds)} done in {time.perf_counter() - t_fold:.2f}s",
                flush=True,
            )

    results: dict[BaselineModelKey, _TrainedBaselineOutput] = {}

    # Full fit (17,307 -> Public 2,257 & Private 5,164)
    t_full = time.perf_counter()
    x_full, [x_pub, x_priv] = _fit_transform_sparse_split(
        h_word_train,
        h_char_train,
        feat_train,
        [
            (h_word_public, h_char_public, feat_public),
            (h_word_private, h_char_private, feat_private),
        ],
    )
    full_transform_ms = (time.perf_counter() - t_full) * 1000.0

    ridge_best_alpha = float(B0B_RIDGE_ALPHAS[0])
    ridge_best_oof = np.zeros(len(train_df), dtype=np.float64)
    ridge_pub_cont = np.zeros(len(public_df), dtype=np.float64)
    ridge_priv_cont = np.zeros(len(private_df), dtype=np.float64)
    ridge_pub_ms = 0.0
    ridge_priv_ms = 0.0

    if run_ridge:
        ridge_best_alpha = _select_best_alpha_by_oof_qwk(
            y_train_int, ridge_oof_by_alpha, B0B_RIDGE_ALPHAS
        )
        ridge_best_oof = ridge_oof_by_alpha[ridge_best_alpha]
        final_ridge = Ridge(
            alpha=ridge_best_alpha, solver="lsqr", tol=1e-3, random_state=seed
        )
        final_ridge.fit(x_full, y_train)
        t0 = time.perf_counter()
        ridge_pub_cont = np.asarray(final_ridge.predict(x_pub), dtype=np.float64)
        ridge_pub_ms = (time.perf_counter() - t0) * 1000.0 + full_transform_ms * 0.3
        t1 = time.perf_counter()
        ridge_priv_cont = np.asarray(final_ridge.predict(x_priv), dtype=np.float64)
        ridge_priv_ms = (time.perf_counter() - t1) * 1000.0 + full_transform_ms * 0.7
        del final_ridge

    ord_pub_cont = np.zeros(len(public_df), dtype=np.float64)
    ord_priv_cont = np.zeros(len(private_df), dtype=np.float64)
    ord_pub_ms = 0.0
    ord_priv_ms = 0.0
    if run_ordinal:
        final_ord = _fit_ordinal_classifiers(x_full, y_train_int, seed=seed)
        t0 = time.perf_counter()
        ord_pub_cont = _predict_ordinal_expected_score(final_ord, x_pub)
        ord_pub_ms = (time.perf_counter() - t0) * 1000.0 + full_transform_ms * 0.3
        t1 = time.perf_counter()
        ord_priv_cont = _predict_ordinal_expected_score(final_ord, x_priv)
        ord_priv_ms = (time.perf_counter() - t1) * 1000.0 + full_transform_ms * 0.7
        del final_ord

    del x_full, x_pub, x_priv
    gc.collect()

    # Clean train sensitivity refit (17,303 -> Public 2,256 & Private 5,163)
    x_clean, [x_pub_ex, x_priv_ex] = _fit_transform_sparse_split(
        h_word_train[clean_train_mask],
        h_char_train[clean_train_mask],
        feat_clean,
        [
            (
                h_word_public[pub_excl_mask],
                h_char_public[pub_excl_mask],
                feat_pub_ex,
            ),
            (
                h_word_private[priv_excl_mask],
                h_char_private[priv_excl_mask],
                feat_priv_ex,
            ),
        ],
    )
    # Free raw char matrices immediately after building the clean sensitivity matrix.
    del h_char_train, h_char_public, h_char_private
    gc.collect()

    if run_ridge:
        clean_ridge = Ridge(
            alpha=ridge_best_alpha, solver="lsqr", tol=1e-3, random_state=seed
        )
        clean_ridge.fit(x_clean, y_clean)
        clean_ridge_pub = np.asarray(clean_ridge.predict(x_pub_ex), dtype=np.float64)
        clean_ridge_priv = np.asarray(clean_ridge.predict(x_priv_ex), dtype=np.float64)
        del clean_ridge
        results["b0b_ridge"] = _TrainedBaselineOutput(
            model_key="b0b_ridge",
            condition=BASELINE_CONDITION_NAMES["b0b_ridge"],
            oof_continuous=ridge_best_oof,
            oof_cv=_summarize_oof(
                train_df,
                ridge_best_oof,
                n_splits=len(folds),
                seed=seed,
                best_params={
                    "alpha": ridge_best_alpha,
                    "alpha_grid": list(B0B_RIDGE_ALPHAS),
                    "vectorizer": "HashingVectorizer(word=(1,2),char_wb=(3,5))+TfidfTransformer",
                },
            ),
            public_continuous=ridge_pub_cont,
            private_continuous=ridge_priv_cont,
            clean_public_continuous=clean_ridge_pub,
            clean_private_continuous=clean_ridge_priv,
            predict_time_ms_public=ridge_pub_ms,
            predict_time_ms_private=ridge_priv_ms,
        )

    if run_ordinal:
        clean_ord = _fit_ordinal_classifiers(x_clean, y_clean_int, seed=seed)
        clean_ord_pub = _predict_ordinal_expected_score(clean_ord, x_pub_ex)
        clean_ord_priv = _predict_ordinal_expected_score(clean_ord, x_priv_ex)
        del clean_ord
        results["b0b_ordinal"] = _TrainedBaselineOutput(
            model_key="b0b_ordinal",
            condition=BASELINE_CONDITION_NAMES["b0b_ordinal"],
            oof_continuous=ordinal_oof,
            oof_cv=_summarize_oof(
                train_df,
                ordinal_oof,
                n_splits=len(folds),
                seed=seed,
                best_params={
                    "C": 2.0,
                    "max_iter": 200,
                    "solver": "lbfgs",
                    "tol": 1e-3,
                    "thresholds_k": [2, 3, 4, 5, 6],
                },
            ),
            public_continuous=ord_pub_cont,
            private_continuous=ord_priv_cont,
            clean_public_continuous=clean_ord_pub,
            clean_private_continuous=clean_ord_priv,
            predict_time_ms_public=ord_pub_ms,
            predict_time_ms_private=ord_priv_ms,
        )

    del x_clean, x_pub_ex, x_priv_ex
    gc.collect()
    return results


def _fit_transform_lgbm_split(
    h_word_tr: sparse.csr_matrix,
    feat_tr: pd.DataFrame,
    lex_tr: npt.NDArray[np.float64],
    eval_slices: Sequence[
        tuple[sparse.csr_matrix, pd.DataFrame, npt.NDArray[np.float64]]
    ],
    *,
    seed: int = RANDOM_SEED,
) -> tuple[npt.NDArray[np.float64], list[npt.NDArray[np.float64]]]:
    """Fit word IDF + TruncatedSVD + prompt OHE strictly on `tr` slice; combine with lexical stats."""
    assert_feature_columns_leakage_free(feat_tr.columns)
    word_idf = TfidfTransformer(sublinear_tf=True)
    x_tfidf_tr = sparse.csr_matrix(word_idf.fit_transform(h_word_tr)).astype(np.float32)
    n_samples, n_features = x_tfidf_tr.shape
    n_components = min(48, int(n_features) - 1, int(n_samples) - 1)

    svd: TruncatedSVD | None = None
    if n_components >= 1:
        svd = TruncatedSVD(n_components=n_components, n_iter=3, random_state=seed)
        x_svd_tr = np.asarray(svd.fit_transform(x_tfidf_tr), dtype=np.float64)
    else:
        x_svd_tr = np.zeros((n_samples, 0), dtype=np.float64)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    x_prompt_tr = np.asarray(
        ohe.fit_transform(feat_tr[["prompt_name"]]), dtype=np.float64
    )
    x_tr_dense = np.hstack([x_svd_tr, lex_tr, x_prompt_tr])

    eval_arrays: list[npt.NDArray[np.float64]] = []
    for hw_ev, feat_ev, lex_ev in eval_slices:
        assert_feature_columns_leakage_free(feat_ev.columns)
        x_tfidf_ev = sparse.csr_matrix(word_idf.transform(hw_ev)).astype(np.float32)
        if svd is not None:
            x_svd_ev = np.asarray(svd.transform(x_tfidf_ev), dtype=np.float64)
        else:
            x_svd_ev = np.zeros((len(feat_ev), 0), dtype=np.float64)
        x_prompt_ev = np.asarray(
            ohe.transform(feat_ev[["prompt_name"]]), dtype=np.float64
        )
        eval_arrays.append(np.hstack([x_svd_ev, lex_ev, x_prompt_ev]))
    return x_tr_dense, eval_arrays


def _train_b0b_lgbm(
    train_df: pd.DataFrame,
    public_df: pd.DataFrame,
    private_df: pd.DataFrame,
    clean_train_df: pd.DataFrame,
    pub_excl_df: pd.DataFrame,
    priv_excl_df: pd.DataFrame,
    clean_train_mask: npt.NDArray[np.bool_],
    pub_excl_mask: npt.NDArray[np.bool_],
    priv_excl_mask: npt.NDArray[np.bool_],
    folds: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]],
    h_word_train: sparse.csr_matrix,
    h_word_public: sparse.csr_matrix,
    h_word_private: sparse.csr_matrix,
    *,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> _TrainedBaselineOutput:
    feat_train = extract_model_feature_frame(train_df)
    feat_public = extract_model_feature_frame(public_df)
    feat_private = extract_model_feature_frame(private_df)
    feat_clean = extract_model_feature_frame(clean_train_df)
    feat_pub_ex = extract_model_feature_frame(pub_excl_df)
    feat_priv_ex = extract_model_feature_frame(priv_excl_df)

    lex_train = compute_lexical_statistics(feat_train)
    lex_public = compute_lexical_statistics(feat_public)
    lex_private = compute_lexical_statistics(feat_private)
    lex_clean = lex_train[clean_train_mask]
    lex_pub_ex = lex_public[pub_excl_mask]
    lex_priv_ex = lex_private[priv_excl_mask]

    y_train = train_df["score_int"].to_numpy(dtype=np.float64)
    y_clean = clean_train_df["score_int"].to_numpy(dtype=np.float64)
    oof_cont = np.zeros(len(train_df), dtype=np.float64)
    fold_best_iters: list[int] = []
    n_threads = min(4, os.cpu_count() or 1)

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        t_fold = time.perf_counter()
        x_tr, [x_va] = _fit_transform_lgbm_split(
            h_word_train[tr_idx],
            feat_train.iloc[tr_idx],
            lex_train[tr_idx],
            [(h_word_train[va_idx], feat_train.iloc[va_idx], lex_train[va_idx])],
            seed=seed,
        )
        model = lgb.LGBMRegressor(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=seed,
            n_jobs=n_threads,
            verbose=-1,
        )
        model.fit(
            x_tr,
            y_train[tr_idx],
            eval_X=x_va,
            eval_y=y_train[va_idx],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        best_iter = max(1, int(model.best_iteration_ or 600))
        fold_best_iters.append(best_iter)
        oof_cont[va_idx] = np.asarray(model.predict(x_va), dtype=np.float64)
        del x_tr, x_va, model
        gc.collect()
        if verbose:
            print(
                f"[baselines] LGBM fold {fold_idx}/{len(folds)} (best_iter={best_iter}) in {time.perf_counter() - t_fold:.2f}s",
                flush=True,
            )

    final_n_estimators = max(1, int(round(float(np.mean(fold_best_iters)))))
    oof_cv = _summarize_oof(
        train_df,
        oof_cont,
        n_splits=len(folds),
        seed=seed,
        best_params={
            "n_estimators": final_n_estimators,
            "fold_best_iterations": fold_best_iters,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "svd_max_components": 48,
        },
    )

    t_full = time.perf_counter()
    x_full, [x_pub, x_priv] = _fit_transform_lgbm_split(
        h_word_train,
        feat_train,
        lex_train,
        [
            (h_word_public, feat_public, lex_public),
            (h_word_private, feat_private, lex_private),
        ],
        seed=seed,
    )
    full_tf_ms = (time.perf_counter() - t_full) * 1000.0
    final_model = lgb.LGBMRegressor(
        n_estimators=final_n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=n_threads,
        verbose=-1,
    )
    final_model.fit(x_full, y_train)

    t0 = time.perf_counter()
    pub_cont = np.asarray(final_model.predict(x_pub), dtype=np.float64)
    pub_ms = (time.perf_counter() - t0) * 1000.0 + full_tf_ms * 0.3
    t1 = time.perf_counter()
    priv_cont = np.asarray(final_model.predict(x_priv), dtype=np.float64)
    priv_ms = (time.perf_counter() - t1) * 1000.0 + full_tf_ms * 0.7
    del x_full, x_pub, x_priv, final_model
    gc.collect()

    x_clean, [x_pub_ex, x_priv_ex] = _fit_transform_lgbm_split(
        h_word_train[clean_train_mask],
        feat_clean,
        lex_clean,
        [
            (h_word_public[pub_excl_mask], feat_pub_ex, lex_pub_ex),
            (h_word_private[priv_excl_mask], feat_priv_ex, lex_priv_ex),
        ],
        seed=seed,
    )
    clean_model = lgb.LGBMRegressor(
        n_estimators=final_n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=n_threads,
        verbose=-1,
    )
    clean_model.fit(x_clean, y_clean)
    clean_pub_cont = np.asarray(clean_model.predict(x_pub_ex), dtype=np.float64)
    clean_priv_cont = np.asarray(clean_model.predict(x_priv_ex), dtype=np.float64)
    del x_clean, x_pub_ex, x_priv_ex, clean_model
    gc.collect()

    return _TrainedBaselineOutput(
        model_key="b0b_lgbm",
        condition=BASELINE_CONDITION_NAMES["b0b_lgbm"],
        oof_continuous=oof_cont,
        oof_cv=oof_cv,
        public_continuous=pub_cont,
        private_continuous=priv_cont,
        clean_public_continuous=clean_pub_cont,
        clean_private_continuous=clean_priv_cont,
        predict_time_ms_public=pub_ms,
        predict_time_ms_private=priv_ms,
    )


def _evaluate_continuous_predictions(
    eval_df: pd.DataFrame,
    cont_preds: npt.NDArray[np.float64],
    thresholds: tuple[float, float, float, float, float],
    *,
    partition: PartitionName | str,
    run_id: str,
    condition: str,
    include_fairness: bool = True,
) -> tuple[EvaluationMetricsReport, EvaluationMetricsReport]:
    pred_rc = round_clip_scores(cont_preds)
    pred_tuned = apply_qwk_thresholds(cont_preds, thresholds)

    df_tuned = eval_df.copy()
    df_tuned["predicted_score"] = pred_tuned
    df_tuned["parse_status"] = "ok"
    df_tuned["retries"] = 0

    report_tuned = evaluate_predictions_dataframe(
        df_tuned,
        partition=partition,
        run_id=run_id,
        condition=condition,
        evaluation_scope="valid_only",
        pred_col="predicted_score",
        true_col="score_int",
        prompt_col="prompt_name",
        word_count_col="computed_word_count",
        parse_status_col="parse_status",
        retries_col="retries",
        include_fairness=include_fairness,
    )

    df_rc = eval_df.copy()
    df_rc["predicted_score"] = pred_rc
    df_rc["parse_status"] = "ok"
    df_rc["retries"] = 0

    report_rc = evaluate_predictions_dataframe(
        df_rc,
        partition=partition,
        run_id=run_id,
        condition=condition,
        evaluation_scope="valid_only",
        pred_col="predicted_score",
        true_col="score_int",
        prompt_col="prompt_name",
        word_count_col="computed_word_count",
        parse_status_col="parse_status",
        retries_col="retries",
        include_fairness=include_fairness,
    )
    return report_tuned, report_rc


def _build_sensitivity_results(
    full_train_df: pd.DataFrame,
    public_df: pd.DataFrame,
    private_df: pd.DataFrame,
    clean_train_df: pd.DataFrame,
    pub_excl_df: pd.DataFrame,
    priv_excl_df: pd.DataFrame,
    pub_excl_mask: npt.NDArray[np.bool_],
    priv_excl_mask: npt.NDArray[np.bool_],
    trained: _TrainedBaselineOutput,
) -> list[SensitivityScenarioResult]:
    thresholds = trained.oof_cv.thresholds
    results: list[SensitivityScenarioResult] = []

    pub_y = public_df["score_int"].to_numpy(dtype=np.int64)
    priv_y = private_df["score_int"].to_numpy(dtype=np.int64)

    pub_full_rc = round_clip_scores(trained.public_continuous)
    pub_full_tu = apply_qwk_thresholds(trained.public_continuous, thresholds)
    priv_full_rc = round_clip_scores(trained.private_continuous)
    priv_full_tu = apply_qwk_thresholds(trained.private_continuous, thresholds)

    pub_base_qwk_tu = compute_qwk(pub_y, pub_full_tu)
    pub_base_mae_tu = float(mean_absolute_error(pub_y, pub_full_tu))
    pub_base_qwk_rc = compute_qwk(pub_y, pub_full_rc)
    pub_base_mae_rc = float(mean_absolute_error(pub_y, pub_full_rc))

    priv_base_qwk_tu = compute_qwk(priv_y, priv_full_tu)
    priv_base_mae_tu = float(mean_absolute_error(priv_y, priv_full_tu))
    priv_base_qwk_rc = compute_qwk(priv_y, priv_full_rc)
    priv_base_mae_rc = float(mean_absolute_error(priv_y, priv_full_rc))

    scenarios: list[
        tuple[
            Literal[
                "official_full",
                "eval_excl_cross_split",
                "clean_train_refit_and_eval_excl",
            ],
            str,
            int,
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            float | None,
            float,
            float | None,
            float,
        ]
    ] = [
        (
            "official_full",
            "official_public_val",
            len(full_train_df),
            pub_y,
            trained.public_continuous,
            pub_base_qwk_tu,
            pub_base_mae_tu,
            pub_base_qwk_rc,
            pub_base_mae_rc,
        ),
        (
            "official_full",
            "official_private_test",
            len(full_train_df),
            priv_y,
            trained.private_continuous,
            priv_base_qwk_tu,
            priv_base_mae_tu,
            priv_base_qwk_rc,
            priv_base_mae_rc,
        ),
        (
            "eval_excl_cross_split",
            "official_public_val",
            len(full_train_df),
            pub_y[pub_excl_mask],
            trained.public_continuous[pub_excl_mask],
            pub_base_qwk_tu,
            pub_base_mae_tu,
            pub_base_qwk_rc,
            pub_base_mae_rc,
        ),
        (
            "eval_excl_cross_split",
            "official_private_test",
            len(full_train_df),
            priv_y[priv_excl_mask],
            trained.private_continuous[priv_excl_mask],
            priv_base_qwk_tu,
            priv_base_mae_tu,
            priv_base_qwk_rc,
            priv_base_mae_rc,
        ),
        (
            "clean_train_refit_and_eval_excl",
            "official_public_val",
            len(clean_train_df),
            pub_excl_df["score_int"].to_numpy(dtype=np.int64),
            trained.clean_public_continuous,
            pub_base_qwk_tu,
            pub_base_mae_tu,
            pub_base_qwk_rc,
            pub_base_mae_rc,
        ),
        (
            "clean_train_refit_and_eval_excl",
            "official_private_test",
            len(clean_train_df),
            priv_excl_df["score_int"].to_numpy(dtype=np.int64),
            trained.clean_private_continuous,
            priv_base_qwk_tu,
            priv_base_mae_tu,
            priv_base_qwk_rc,
            priv_base_mae_rc,
        ),
    ]

    for (
        scen_name,
        part_name,
        n_tr,
        y_vec,
        cont_vec,
        base_qwk_tu,
        base_mae_tu,
        base_qwk_rc,
        base_mae_rc,
    ) in scenarios:
        rc = round_clip_scores(cont_vec)
        tu = apply_qwk_thresholds(cont_vec, thresholds)
        qwk_tu = compute_qwk(y_vec, tu)
        mae_tu = float(mean_absolute_error(y_vec, tu))
        qwk_rc = compute_qwk(y_vec, rc)
        mae_rc = float(mean_absolute_error(y_vec, rc))
        results.append(
            SensitivityScenarioResult(
                scenario=scen_name,
                partition=part_name,
                n_train=n_tr,
                n_eval=len(y_vec),
                qwk_round_clip=qwk_rc,
                mae_round_clip=mae_rc,
                qwk_threshold_tuned=qwk_tu,
                mae_threshold_tuned=mae_tu,
                delta_qwk_vs_official=(
                    qwk_tu - base_qwk_tu
                    if qwk_tu is not None and base_qwk_tu is not None
                    else None
                ),
                delta_mae_vs_official=mae_tu - base_mae_tu,
                delta_qwk_round_clip_vs_official=(
                    qwk_rc - base_qwk_rc
                    if qwk_rc is not None and base_qwk_rc is not None
                    else None
                ),
                delta_mae_round_clip_vs_official=mae_rc - base_mae_rc,
            )
        )
    return results


def _write_partition_run_artifacts(
    *,
    run_dir: Path,
    run_id: str,
    model_key: BaselineModelKey,
    condition: str,
    partition: PartitionName | str,
    eval_df: pd.DataFrame,
    cont_preds: npt.NDArray[np.float64],
    total_predict_ms: float,
    oof_cv: OOFValidationSummary,
    sensitivity_for_partition: list[SensitivityScenarioResult],
    git_commit: str | None,
    dirty_tree: bool | None,
    include_fairness: bool = True,
) -> tuple[EvaluationMetricsReport, EvaluationMetricsReport]:
    run_dir.mkdir(parents=True, exist_ok=True)
    ts = _utc_now_iso()
    thresholds = oof_cv.thresholds
    pred_rc = round_clip_scores(cont_preds)
    pred_tuned = apply_qwk_thresholds(cont_preds, thresholds)

    n_rows = len(eval_df)
    per_essay_ms = round(total_predict_ms / max(1, n_rows), 4)

    prediction_lines: list[str] = []
    for idx, (_, row) in enumerate(eval_df.iterrows()):
        raw_val = float(cont_preds[idx])
        rc_val = int(pred_rc[idx])
        tu_val = int(pred_tuned[idx])
        rec = BaselinePredictionRecord(
            run_id=run_id,
            condition=condition,
            essay_id=str(row["essay_id"]),
            base_essay_id=str(row["base_essay_id"]),
            prompt_name=str(row["prompt_name"]),
            human_score=int(row["score_int"]),
            predicted_score=tu_val,
            holistic_score=tu_val,
            parse_status="ok",
            finish_reason="stop",
            raw_output=f"{raw_val:.6f}",
            parsed_payload={
                "raw_continuous": round(raw_val, 6),
                "pred_round_clip": rc_val,
                "pred_threshold_tuned": tu_val,
            },
            latency_ms=per_essay_ms,
            retries=0,
            prompt_sha256="baseline",
            timestamp_utc=ts,
        )
        prediction_lines.append(rec.model_dump_json())

    predictions_payload = (
        ("\n".join(prediction_lines) + "\n") if prediction_lines else ""
    )
    _write_text_atomic(run_dir / "predictions.jsonl", predictions_payload)
    _write_text_atomic(run_dir / "failures.jsonl", "")

    summary = RunSummary(
        n_total=n_rows,
        n_valid=n_rows,
        n_failed=0,
        scoring_success_rate=1.0 if n_rows > 0 else 0.0,
        failure_rate=0.0,
        first_try_json_validity_rate=1.0 if n_rows > 0 else 0.0,
        total_retries=0,
        mean_latency_ms=per_essay_ms,
        p95_latency_ms=per_essay_ms,
        peak_rss_mb=_get_peak_rss_mb(),
    )
    manifest = BaselineRunManifest(
        run_id=run_id,
        created_at_utc=ts,
        updated_at_utc=ts,
        git_commit=git_commit,
        dirty_tree=dirty_tree,
        condition=condition,
        partition=partition,
        model_id=model_key,
        inference_config={
            "seed": oof_cv.seed,
            "n_splits": oof_cv.n_splits,
            "best_params": oof_cv.best_params,
            "thresholds": list(oof_cv.thresholds),
            "primary_prediction_mode": "oof_threshold_tuned",
        },
        summary=summary,
    )
    _write_text_atomic(
        run_dir / "manifest.json", manifest.model_dump_json(indent=2) + "\n"
    )

    report_tuned, report_rc = _evaluate_continuous_predictions(
        eval_df,
        cont_preds,
        thresholds,
        partition=partition,
        run_id=run_id,
        condition=condition,
        include_fairness=include_fairness,
    )
    metrics_artifact = BaselineRunMetricsArtifact(
        run_id=run_id,
        model_key=model_key,
        condition=condition,
        partition=partition,
        oof_cv=oof_cv,
        oof_threshold_tuned=report_tuned,
        round_clip=report_rc,
        sensitivity=sensitivity_for_partition,
    )
    _write_text_atomic(
        run_dir / "metrics.json", metrics_artifact.model_dump_json(indent=2) + "\n"
    )
    return report_tuned, report_rc


def run_baselines_from_dataframes(
    df: pd.DataFrame,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    models: Sequence[BaselineModelKey] = BASELINE_MODEL_KEYS,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_SEED,
    include_fairness: bool = True,
    verbose: bool = False,
) -> BaselinesSuiteSummary:
    """Train all selected ML baselines on `official_train`, evaluate on `public_val` & `private_test`, and write artifacts."""
    train_df = df.loc[df["partition"] == "official_train"].reset_index(drop=True)
    public_df = df.loc[df["partition"] == "official_public_val"].reset_index(drop=True)
    private_df = df.loc[df["partition"] == "official_private_test"].reset_index(
        drop=True
    )

    if train_df.empty or public_df.empty or private_df.empty:
        raise ValueError(
            "All three partitions (`official_train`, `official_public_val`, `official_private_test`) must be non-empty."
        )

    folds = build_cv_splits(train_df, n_splits=n_splits, seed=seed)
    git_commit, dirty_tree = _read_git_state()
    runs_dir.mkdir(parents=True, exist_ok=True)

    clean_excl_set = set(CROSS_SPLIT_DUPLICATE_BASE_IDS) | {TRAIN_CONFLICT_BASE_ID}
    clean_train_mask = (
        ~train_df["base_essay_id"].astype(str).isin(clean_excl_set)
    ).to_numpy(dtype=bool)
    pub_excl_mask = (
        ~public_df["base_essay_id"].astype(str).isin(CROSS_SPLIT_DUPLICATE_BASE_IDS)
    ).to_numpy(dtype=bool)
    priv_excl_mask = (
        ~private_df["base_essay_id"].astype(str).isin(CROSS_SPLIT_DUPLICATE_BASE_IDS)
    ).to_numpy(dtype=bool)

    clean_train_df = train_df.loc[clean_train_mask].copy().reset_index(drop=True)
    pub_excl_df = public_df.loc[pub_excl_mask].copy().reset_index(drop=True)
    priv_excl_df = private_df.loc[priv_excl_mask].copy().reset_index(drop=True)

    trained_map: dict[BaselineModelKey, _TrainedBaselineOutput] = {}
    selected = set(models)

    if "b0a" in selected:
        t0 = time.perf_counter()
        trained_map["b0a"] = _train_b0a(
            train_df,
            public_df,
            private_df,
            clean_train_df,
            pub_excl_df,
            priv_excl_df,
            folds,
            seed=seed,
        )
        if verbose:
            print(
                f"[baselines] [b0a] done in {time.perf_counter() - t0:.2f}s | OOF(all)={trained_map['b0a'].oof_cv.all_prompts.qwk_threshold_tuned}",
                flush=True,
            )

    needs_word_hash = any(
        k in selected for k in ("b0b_ridge", "b0b_ordinal", "b0b_lgbm")
    )
    h_word_train: sparse.csr_matrix | None = None
    h_word_public: sparse.csr_matrix | None = None
    h_word_private: sparse.csr_matrix | None = None

    if needs_word_hash:
        t_hw = time.perf_counter()
        n_word_features = 2**15 if len(train_df) >= 500 else 2**10
        word_hv = HashingVectorizer(
            ngram_range=(1, 2),
            n_features=n_word_features,
            alternate_sign=False,
            norm=None,
            dtype=np.float32,
        )
        h_word_train = sparse.csr_matrix(
            word_hv.transform(train_df["prompt_essay_text"].astype(str).tolist())
        )
        h_word_public = sparse.csr_matrix(
            word_hv.transform(public_df["prompt_essay_text"].astype(str).tolist())
        )
        h_word_private = sparse.csr_matrix(
            word_hv.transform(private_df["prompt_essay_text"].astype(str).tolist())
        )
        if verbose:
            print(
                f"[baselines] Word HashingVectorizer completed in {time.perf_counter() - t_hw:.2f}s",
                flush=True,
            )

    run_ridge = "b0b_ridge" in selected
    run_ordinal = "b0b_ordinal" in selected
    if (run_ridge or run_ordinal) and (
        h_word_train is not None
        and h_word_public is not None
        and h_word_private is not None
    ):
        n_char_features = 2**14 if len(train_df) >= 500 else 2**10
        sparse_outputs = _train_sparse_models(
            run_ridge=run_ridge,
            run_ordinal=run_ordinal,
            train_df=train_df,
            public_df=public_df,
            private_df=private_df,
            clean_train_df=clean_train_df,
            pub_excl_df=pub_excl_df,
            priv_excl_df=priv_excl_df,
            clean_train_mask=clean_train_mask,
            pub_excl_mask=pub_excl_mask,
            priv_excl_mask=priv_excl_mask,
            folds=folds,
            h_word_train=h_word_train,
            h_word_public=h_word_public,
            h_word_private=h_word_private,
            n_char_features=n_char_features,
            seed=seed,
            verbose=verbose,
        )
        trained_map.update(sparse_outputs)

    if (
        "b0b_lgbm" in selected
        and h_word_train is not None
        and h_word_public is not None
        and h_word_private is not None
    ):
        t_lgbm = time.perf_counter()
        trained_map["b0b_lgbm"] = _train_b0b_lgbm(
            train_df,
            public_df,
            private_df,
            clean_train_df,
            pub_excl_df,
            priv_excl_df,
            clean_train_mask,
            pub_excl_mask,
            priv_excl_mask,
            folds,
            h_word_train,
            h_word_public,
            h_word_private,
            seed=seed,
            verbose=verbose,
        )
        if verbose:
            print(
                f"[baselines] [b0b_lgbm] done in {time.perf_counter() - t_lgbm:.2f}s | OOF(all)={trained_map['b0b_lgbm'].oof_cv.all_prompts.qwk_threshold_tuned}",
                flush=True,
            )

    del h_word_train, h_word_public, h_word_private
    gc.collect()

    suite_entries: dict[str, BaselineModelSuiteEntry] = {}
    for model_key in models:
        trained = trained_map[model_key]
        sensitivity = _build_sensitivity_results(
            train_df,
            public_df,
            private_df,
            clean_train_df,
            pub_excl_df,
            priv_excl_df,
            pub_excl_mask,
            priv_excl_mask,
            trained,
        )

        pub_run_id = f"baseline_{model_key}_public_val"
        pub_run_dir = runs_dir / pub_run_id
        pub_tuned, pub_rc = _write_partition_run_artifacts(
            run_dir=pub_run_dir,
            run_id=pub_run_id,
            model_key=model_key,
            condition=trained.condition,
            partition="official_public_val",
            eval_df=public_df,
            cont_preds=trained.public_continuous,
            total_predict_ms=trained.predict_time_ms_public,
            oof_cv=trained.oof_cv,
            sensitivity_for_partition=[
                s for s in sensitivity if s.partition == "official_public_val"
            ],
            git_commit=git_commit,
            dirty_tree=dirty_tree,
            include_fairness=include_fairness,
        )

        priv_run_id = f"baseline_{model_key}_private_test"
        priv_run_dir = runs_dir / priv_run_id
        priv_tuned, priv_rc = _write_partition_run_artifacts(
            run_dir=priv_run_dir,
            run_id=priv_run_id,
            model_key=model_key,
            condition=trained.condition,
            partition="official_private_test",
            eval_df=private_df,
            cont_preds=trained.private_continuous,
            total_predict_ms=trained.predict_time_ms_private,
            oof_cv=trained.oof_cv,
            sensitivity_for_partition=[
                s for s in sensitivity if s.partition == "official_private_test"
            ],
            git_commit=git_commit,
            dirty_tree=dirty_tree,
            include_fairness=include_fairness,
        )

        if verbose:
            print(
                f"[{model_key}] Public QWK={pub_tuned.overall.qwk} | Private QWK={priv_tuned.overall.qwk}",
                flush=True,
            )

        suite_entries[model_key] = BaselineModelSuiteEntry(
            model_key=model_key,
            condition=trained.condition,
            oof_cv=trained.oof_cv,
            public_val_run_dir=str(pub_run_dir),
            private_test_run_dir=str(priv_run_dir),
            public_val_qwk_tuned=pub_tuned.overall.qwk,
            public_val_mae_tuned=pub_tuned.overall.mae,
            public_val_qwk_round_clip=pub_rc.overall.qwk,
            public_val_mae_round_clip=pub_rc.overall.mae,
            private_test_qwk_tuned=priv_tuned.overall.qwk,
            private_test_mae_tuned=priv_tuned.overall.mae,
            private_test_qwk_round_clip=priv_rc.overall.qwk,
            private_test_mae_round_clip=priv_rc.overall.mae,
            sensitivity=sensitivity,
        )

    partition_counts = {
        "official_train": len(train_df),
        "official_public_val": len(public_df),
        "official_private_test": len(private_df),
    }
    suite = BaselinesSuiteSummary(
        created_at_utc=_utc_now_iso(),
        git_commit=git_commit,
        dirty_tree=dirty_tree,
        seed=seed,
        n_splits=n_splits,
        partition_counts=partition_counts,
        models=suite_entries,
    )
    _write_text_atomic(
        runs_dir / "baselines_summary.json",
        suite.model_dump_json(indent=2) + "\n",
    )
    return suite


def run_baselines(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    models: Sequence[BaselineModelKey] = BASELINE_MODEL_KEYS,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> BaselinesSuiteSummary:
    """Load official ASAP 2.0 dataset (preserving 17,307 / 2,257 / 5,164) and run baselines."""
    df = load_raw_dataset(raw_dir=raw_dir, verify_counts=True)
    for part, expected in OFFICIAL_PARTITION_COUNTS.items():
        actual = int((df["partition"] == part).sum())
        if actual != expected:
            raise ValueError(
                f"Partition {part} count mismatch: expected {expected}, got {actual}"
            )
    return run_baselines_from_dataframes(
        df,
        runs_dir=runs_dir,
        models=models,
        n_splits=n_splits,
        seed=seed,
        include_fairness=True,
        verbose=verbose,
    )


def main() -> None:
    """CLI entrypoint for training & evaluating traditional ML baselines (`B0a`, `B0b`)."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate ASAP 2.0 traditional ML baselines (B0a, B0b-Ridge, B0b-LGBM, B0b-Ordinal)."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(BASELINE_MODEL_KEYS),
        default=list(BASELINE_MODEL_KEYS),
        help="Subset of baseline models to train and evaluate.",
    )
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    summary = run_baselines(
        raw_dir=args.raw_dir,
        runs_dir=args.runs_dir,
        models=args.models,
        n_splits=args.n_splits,
        seed=args.seed,
        verbose=True,
    )
    for model_key, entry in summary.models.items():
        print(
            f"[{model_key}] OOF(all) QWK={entry.oof_cv.all_prompts.qwk_threshold_tuned} | "
            f"OOF(IN*) QWK={entry.oof_cv.in_prompts.qwk_threshold_tuned} | "
            f"Public QWK={entry.public_val_qwk_tuned} | "
            f"Private QWK={entry.private_test_qwk_tuned}"
        )
    print(f"Saved combined summary -> {args.runs_dir / 'baselines_summary.json'}")


if __name__ == "__main__":
    main()
