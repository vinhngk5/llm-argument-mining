"""Unit tests for fast vectorized metrics, stratified bootstrap, paired tests, and Holm-Bonferroni (`AC-12`)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score

from llm_aes.evaluation.metrics import SCORE_LABELS
from llm_aes.evaluation.stats import (
    _fast_macro_f1,
    _fast_qwk,
    compare_model_sequence,
    holm_bonferroni_adjust,
    paired_model_comparison,
    stratified_bootstrap_ci,
)


def test_fast_qwk_and_macro_f1_match_sklearn() -> None:
    rng = np.random.default_rng(123)
    for size in (20, 500):
        y_true = rng.integers(1, 7, size=size)
        y_pred = rng.integers(1, 7, size=size)

        expected_qwk = float(
            cohen_kappa_score(
                y_true, y_pred, labels=list(SCORE_LABELS), weights="quadratic"
            )
        )
        expected_f1 = float(
            f1_score(
                y_true,
                y_pred,
                labels=list(SCORE_LABELS),
                average="macro",
                zero_division=0.0,
            )
        )

        actual_qwk = _fast_qwk(y_true, y_pred)
        actual_f1 = _fast_macro_f1(y_true, y_pred)
        assert actual_qwk is not None
        assert actual_qwk == pytest.approx(expected_qwk, abs=1e-12)
        assert actual_f1 == pytest.approx(expected_f1, abs=1e-12)

    assert _fast_qwk([2], [2]) is None
    assert _fast_qwk([4, 4], [4, 4]) == 1.0
    assert _fast_qwk([4, 4], [2, 2]) == 0.0
    assert _fast_macro_f1([], []) == 0.0


def test_stratified_bootstrap_ci_speed_and_reproducibility() -> None:
    rng = np.random.default_rng(42)
    n = 5164
    y_true = rng.integers(1, 7, size=n)
    y_pred = np.clip(y_true + rng.choice([-1, 0, 0, 1], size=n), 1, 6)
    strata = np.repeat(
        ["P1", "P2", "P3", "P4", "P5"], repeats=[1000, 1000, 1000, 1000, 1164]
    )

    t0 = time.perf_counter()
    summary = stratified_bootstrap_ci(y_true, y_pred, strata, n_bootstrap=2000, seed=42)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5  # Vectorized bincount benchmark (typically ~0.25s)

    assert summary.n_evaluated == n
    assert summary.n_bootstrap == 2000
    assert summary.qwk.estimate is not None
    assert summary.qwk.ci_low is not None and summary.qwk.ci_high is not None
    assert summary.qwk.ci_low <= summary.qwk.estimate <= summary.qwk.ci_high
    assert (
        summary.macro_f1.ci_low <= summary.macro_f1.estimate <= summary.macro_f1.ci_high
    )  # type: ignore[operator]
    assert summary.mae.ci_low <= summary.mae.estimate <= summary.mae.ci_high  # type: ignore[operator]

    summary_repeat = stratified_bootstrap_ci(
        y_true, y_pred, strata, n_bootstrap=2000, seed=42
    )
    assert summary_repeat == summary

    with pytest.raises(ValueError, match="1000"):
        stratified_bootstrap_ci(y_true[:50], y_pred[:50], strata[:50], n_bootstrap=500)


def test_holm_bonferroni_adjust_exact_values() -> None:
    p_vals = [0.01, 0.04, 0.03, 0.20]
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> monotonic 0.09), 0.20 (*1=0.20)
    adj, sig = holm_bonferroni_adjust(p_vals, alpha=0.05)
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20], abs=1e-12)
    assert sig == [True, False, False, False]

    assert holm_bonferroni_adjust([]) == ([], [])
    with pytest.raises(ValueError, match="Invalid p-value"):
        holm_bonferroni_adjust([0.05, 1.2])


def test_paired_model_comparison_identical_and_improved_models() -> None:
    rng = np.random.default_rng(7)
    n = 120
    prompts = ["P1"] * 60 + ["P2"] * 60
    y_true = rng.integers(1, 7, size=n)
    # Model A has noisy errors; Model B is much closer to y_true
    pred_a = np.clip(y_true + rng.choice([-2, -1, 1, 2], size=n), 1, 6)
    pred_b = y_true.copy()
    pred_b[::10] = np.clip(pred_b[::10] + 1, 1, 6)

    df_a = pd.DataFrame(
        {
            "essay_id": [f"e_{i}" for i in range(n)],
            "prompt_name": prompts,
            "score_int": y_true,
            "predicted_score": [None if i == 0 else int(pred_a[i]) for i in range(n)],
            "parse_status": ["failed" if i == 0 else "ok" for i in range(n)],
        }
    )
    df_b = pd.DataFrame(
        {
            "essay_id": [f"e_{i}" for i in range(n)],
            "prompt_name": prompts,
            "score_int": y_true,
            "predicted_score": [None if i == 1 else int(pred_b[i]) for i in range(n)],
            "parse_status": ["failed" if i == 1 else "ok" for i in range(n)],
        }
    )

    # Identical comparison: handles zero error differences safely without Wilcoxon error
    identical = paired_model_comparison(
        df_a,
        df_a,
        model_a="A",
        model_b="A_copy",
        n_bootstrap=200,
        n_permutations=200,
        seed=42,
    )
    assert identical.n_common_valid == 119
    assert identical.delta_qwk == pytest.approx(0.0)
    assert identical.delta_mae == pytest.approx(0.0)
    assert identical.delta_qwk_p_value == pytest.approx(1.0)
    assert identical.wilcoxon_statistic == 0.0
    assert identical.wilcoxon_p_value == 1.0

    # Improved model comparison on strict common_valid_intersection (118 rows)
    improved = paired_model_comparison(
        df_a,
        df_b,
        model_a="E1",
        model_b="E2",
        n_bootstrap=500,
        n_permutations=500,
        seed=42,
    )
    assert improved.n_common_valid == 118
    assert improved.comparison_name == "E2_vs_E1"
    assert improved.delta_qwk is not None and improved.delta_qwk > 0.3
    assert improved.delta_qwk_ci_low is not None and improved.delta_qwk_ci_low > 0.0
    assert improved.delta_mae is not None and improved.delta_mae < -0.5
    assert improved.delta_qwk_p_value is not None and improved.delta_qwk_p_value < 0.01
    assert improved.wilcoxon_p_value is not None and improved.wilcoxon_p_value < 1e-6

    adjusted_seq = compare_model_sequence([improved, identical], alpha=0.05)
    assert len(adjusted_seq) == 2
    assert adjusted_seq[0].delta_qwk_significant is True
    assert adjusted_seq[0].wilcoxon_significant is True
    assert adjusted_seq[1].delta_qwk_significant is False
    assert adjusted_seq[1].wilcoxon_significant is False
    assert adjusted_seq[1].delta_qwk_p_adjusted == pytest.approx(1.0)
