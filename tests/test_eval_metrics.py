"""Unit tests for Capstone scientific evaluation metrics."""

from __future__ import annotations

import pytest

from llm_aes.eval.metrics import (
    adjacent_accuracy,
    ell_fairness_report,
    exact_accuracy,
    macro_f1_per_class,
    mae,
    paired_bootstrap_pvalue,
    quadratic_weighted_kappa,
    stratified_bootstrap_ci,
)


def test_qwk_and_basic_error_metrics() -> None:
    y_true = [1, 2, 3, 4, 5, 6]
    assert quadratic_weighted_kappa(y_true, y_true) == pytest.approx(1.0)
    assert mae(y_true, y_true) == 0.0
    assert exact_accuracy(y_true, y_true) == 1.0
    assert adjacent_accuracy(y_true, [2, 2, 4, 4, 5, 5]) == 1.0

    y_pred = [1, 2, 4, 4, 5, 5]
    qwk = quadratic_weighted_kappa(y_true, y_pred)
    assert 0.85 < qwk < 1.0


def test_bootstrap_ci_and_paired_pvalue() -> None:
    y_true = [1, 2, 3, 4, 5, 6] * 10
    pred_a = [2, 3, 3, 4, 4, 5] * 10
    pred_b = [1, 2, 3, 4, 5, 6] * 10
    strata = ["P1", "P2"] * 30

    point, lo, hi = stratified_bootstrap_ci(y_true, pred_a, strata=strata, n_bootstrap=200, seed=42)
    assert lo <= point <= hi

    cmp = paired_bootstrap_pvalue(y_true, pred_a, pred_b, n_bootstrap=200, seed=42)
    assert cmp["delta"] > 0
    assert cmp["p_value"] < 0.05


def test_macro_f1_and_ell_fairness() -> None:
    gold = ["Position", "Claim", "Evidence", "Counterclaim"]
    pred = ["Position", "Claim", "Evidence", "Claim"]
    f1_res = macro_f1_per_class(gold, pred)
    assert f1_res["per_class"]["Position"]["f1"] == 1.0
    assert f1_res["per_class"]["Counterclaim"]["f1"] == 0.0
    assert 0.5 < f1_res["macro_f1"] < 0.9

    fair = ell_fairness_report(
        y_true=[4, 4, 3, 3, 4, 4],
        y_pred=[3, 3, 3, 4, 4, 4],
        ell_flags=[True, True, False, False, False, False],
    )
    assert fair["ELL"]["n"] == 2
    assert fair["ELL"]["mean_bias"] == -1.0
    assert fair["bias_gap_ell_minus_non_ell"] < 0
