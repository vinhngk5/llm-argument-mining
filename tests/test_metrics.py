"""Unit tests for scoring metrics, ADR-005 reliability, and demographic fairness (`AC-11`, `AC-15`)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from llm_aes.evaluation.metrics import (
    FAIRNESS_ATTRIBUTES,
    SCORE_LABELS,
    SMALL_SUBGROUP_THRESHOLD,
    align_common_valid_intersection,
    compute_core_metrics,
    compute_fairness_report,
    compute_qwk,
    evaluate_predictions_dataframe,
)


def test_compute_qwk_matches_sklearn_and_handles_edge_cases() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(1, 7, size=250)
    y_pred = np.clip(y_true + rng.integers(-1, 2, size=250), 1, 6)

    actual = compute_qwk(y_true, y_pred)
    expected = float(
        cohen_kappa_score(
            y_true, y_pred, labels=list(SCORE_LABELS), weights="quadratic"
        )
    )
    assert actual is not None
    assert actual == pytest.approx(expected, abs=1e-12)

    # Edge cases without warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert compute_qwk([], []) is None
        assert compute_qwk([4], [4]) is None
        assert compute_qwk([3, 3, 3], [3, 3, 3]) == 1.0
        assert compute_qwk([3, 3, 3], [5, 5, 5]) == 0.0
        assert compute_qwk([3, 3, 3], [2, 3, 4]) == 0.0
        assert len(caught) == 0

    with pytest.raises(ValueError, match="outside"):
        compute_qwk([1, 7], [1, 2])
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_qwk([1, 2], [1])


def test_compute_core_metrics_calibration_and_length_bias() -> None:
    y_true = [1, 2, 3, 4, 5, 6, 3, 4]
    y_pred = [1, 2, 3, 5, 5, 5, 2, 4]
    wc = [100, 150, 200, 320, 350, 380, 140, 280]

    core = compute_core_metrics(y_true, y_pred, computed_word_count=wc)
    assert core.n_evaluated == 8
    assert core.qwk == pytest.approx(
        float(
            cohen_kappa_score(
                y_true, y_pred, labels=list(SCORE_LABELS), weights="quadratic"
            )
        ),
        abs=1e-12,
    )
    assert core.exact_accuracy == pytest.approx(5 / 8)
    assert core.adjacent_accuracy == pytest.approx(1.0)
    assert core.mae == pytest.approx(3 / 8)
    assert core.rmse == pytest.approx(np.sqrt(3 / 8))
    assert core.mean_signed_error == pytest.approx((-1 + 1 - 1) / 8)

    expected_f1 = f1_score(
        y_true, y_pred, labels=list(SCORE_LABELS), average="macro", zero_division=0.0
    )
    assert core.macro_f1 == pytest.approx(float(expected_f1), abs=1e-12)
    assert len(core.per_class_f1) == 6

    expected_cm = confusion_matrix(y_true, y_pred, labels=list(SCORE_LABELS)).tolist()
    assert core.confusion_matrix == expected_cm

    assert len(core.calibration_by_pred) == 6
    bin_6 = core.calibration_by_pred[5]
    assert bin_6.predicted_score == 6
    assert bin_6.count == 0
    assert bin_6.mean_human_score is None
    assert bin_6.mean_signed_error is None

    bin_5 = core.calibration_by_pred[4]
    assert bin_5.predicted_score == 5
    assert bin_5.count == 3  # true=(4,5,6) -> mean_human=5.0, mean_signed_error=0.0
    assert bin_5.mean_human_score == pytest.approx(5.0)
    assert bin_5.mean_signed_error == pytest.approx(0.0)

    assert core.length_bias is not None
    assert core.length_bias.pred_word_count_r is not None
    assert core.length_bias.human_word_count_r is not None
    assert core.length_bias.residual_word_count_r == pytest.approx(
        float(np.corrcoef(np.array(y_pred) - np.array(y_true), np.array(wc))[0, 1]),
        abs=1e-12,
    )


def test_compute_core_metrics_empty_and_constant() -> None:
    empty = compute_core_metrics([], [], computed_word_count=[])
    assert empty.n_evaluated == 0
    assert empty.qwk is None
    assert empty.macro_f1 is None
    assert empty.confusion_matrix == [[0] * 6 for _ in range(6)]
    assert empty.length_bias is not None
    assert empty.length_bias.residual_word_count_r is None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        const = compute_core_metrics(
            [3, 3, 3], [3, 3, 3], computed_word_count=[100, 100, 100]
        )
        assert len(caught) == 0
    assert const.qwk == 1.0
    assert const.pearson_r is None
    assert const.spearman_rho is None


def test_evaluate_predictions_dataframe_adr005_no_median_imputation() -> None:
    df = pd.DataFrame(
        {
            "essay_id": ["e1", "e2", "e3", "e4", "e5", "e6"],
            "prompt_name": ["P1", "P1", "P1", "P2", "P2", "P2"],
            "score_int": [2, 4, 6, 3, 5, 4],
            "predicted_score": [2, 5, None, 3, 4, None],
            "parse_status": ["ok", "ok", "failed", "ok", "ok", "failed"],
            "retries": [0, 1, 2, 0, 0, 2],
            "computed_word_count": [120, 220, 300, 160, 260, 200],
            "ell_status": ["No", "Yes", "NA", "No", "Yes", "No"],
            "grade_level": [8, 8.0, np.nan, "10", 10, 10],
        }
    )

    report = evaluate_predictions_dataframe(
        df,
        partition="official_public_val",
        run_id="run_test",
        condition="E1",
        include_fairness=True,
    )
    assert report.evaluation_scope == "valid_only"
    assert report.reliability.n_total == 6
    assert report.reliability.n_valid == 4
    assert report.reliability.n_failed == 2
    assert report.reliability.scoring_success_rate == pytest.approx(4 / 6)
    assert report.reliability.failure_rate == pytest.approx(2 / 6)
    # First-pass valid (parse_status=="ok" & retries==0): e1, e4, e5 -> 3 / 6
    assert report.reliability.json_validity_rate == pytest.approx(3 / 6)

    # Metrics computed strictly on valid rows (e1, e2, e4, e5) with NO imputation for e3, e6
    assert report.overall.n_evaluated == 4
    expected_qwk = compute_qwk([2, 4, 3, 5], [2, 5, 3, 4])
    assert report.overall.qwk == pytest.approx(expected_qwk)

    assert set(report.per_prompt.keys()) == {"P1", "P2"}
    assert report.per_prompt["P1"].n_total == 3
    assert report.per_prompt["P1"].n_valid == 2
    assert report.per_prompt["P1"].n_failed == 1
    p1_qwk = report.per_prompt["P1"].metrics.qwk
    p2_qwk = report.per_prompt["P2"].metrics.qwk
    assert p1_qwk is not None and p2_qwk is not None
    assert report.prompt_macro_qwk == pytest.approx((p1_qwk + p2_qwk) / 2.0)

    assert report.fairness is not None
    assert set(report.fairness.by_attribute.keys()) == {"ell_status", "grade_level"}


def test_compute_fairness_report_preserves_na_and_small_sample_warnings() -> None:
    rows = []
    # 55 rows for GroupA (valid), 5 rows for GroupB (small), 4 rows for NA
    for i in range(55):
        rows.append(
            {
                "score_int": (i % 6) + 1,
                "predicted_score": (i % 6) + 1,
                "parse_status": "ok",
                "race_ethnicity": "GroupA",
                "grade_level": 10.0,
            }
        )
    for i in range(5):
        rows.append(
            {
                "score_int": 3,
                "predicted_score": 4 if i < 4 else None,
                "parse_status": "ok" if i < 4 else "failed",
                "race_ethnicity": "GroupB",
                "grade_level": 8,
            }
        )
    for i in range(4):
        rows.append(
            {
                "score_int": 2 + (i % 2),
                "predicted_score": 2 + (i % 2),
                "parse_status": "ok",
                "race_ethnicity": "NA",
                "grade_level": np.nan,
            }
        )
    df = pd.DataFrame(rows)

    fairness = compute_fairness_report(
        df,
        attributes=FAIRNESS_ATTRIBUTES,
        small_sample_threshold=SMALL_SUBGROUP_THRESHOLD,
    )
    assert fairness.small_sample_threshold == 50
    assert set(fairness.by_attribute.keys()) == {"race_ethnicity", "grade_level"}

    race_rows = {r.group_value: r for r in fairness.by_attribute["race_ethnicity"]}
    assert race_rows["GroupA"].small_sample_warning is False
    assert race_rows["GroupA"].is_na_group is False
    assert race_rows["GroupA"].qwk == 1.0

    assert race_rows["GroupB"].n_total == 5
    assert race_rows["GroupB"].n_valid == 4
    assert race_rows["GroupB"].n_failed == 1
    assert race_rows["GroupB"].scoring_success_rate == pytest.approx(0.8)
    assert race_rows["GroupB"].small_sample_warning is True
    assert race_rows["GroupB"].mean_signed_error == pytest.approx(1.0)
    assert race_rows["GroupB"].smd_vs_overall is not None
    assert race_rows["GroupB"].smd_vs_overall > 0.0

    assert "NA" in race_rows
    assert race_rows["NA"].is_na_group is True
    assert race_rows["NA"].small_sample_warning is True

    grade_vals = [r.group_value for r in fairness.by_attribute["grade_level"]]
    assert grade_vals == ["8", "10", "NA"]


def test_align_common_valid_intersection() -> None:
    df_a = pd.DataFrame(
        {
            "essay_id": ["e1", "e2", "e3", "e4"],
            "predicted_score": [3, None, 5, 2],
            "parse_status": ["ok", "failed", "ok", "ok"],
        }
    )
    df_b = pd.DataFrame(
        {
            "essay_id": ["e4", "e3", "e2", "e1"],
            "predicted_score": [None, 4, 2, 3],
            "parse_status": ["failed", "ok", "ok", "ok"],
        }
    )

    common_ids, aligned = align_common_valid_intersection({"A": df_a, "B": df_b})
    assert common_ids == ["e1", "e3"]
    assert aligned["A"]["essay_id"].tolist() == ["e1", "e3"]
    assert aligned["B"]["essay_id"].tolist() == ["e1", "e3"]
    assert aligned["B"]["predicted_score"].tolist() == [3, 4]
