"""Unit tests for QWK compatibility with B0b-LGBM, calibration, and iso-length metrics."""

from pathlib import Path

import numpy as np
import pandas as pd

from aes_am.data.asap import load_asap_train_and_public_val, load_source_texts
from aes_am.eval.bootstrap import load_b0b_baseline_predictions
from aes_am.eval.iso_length import evaluate_iso_length
from aes_am.eval.metrics import evaluate_predictions
from aes_am.models.calibration import (
    fit_global_thresholds,
    fit_prompt_aware_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]


def test_b0b_baseline_qwk_exact_match() -> None:
    st = load_source_texts(ROOT / "data/processed/source_texts.json")
    _, val_df = load_asap_train_and_public_val(
        ROOT / "data/ASAP_2.0-main/ASAP_2_Final_github_train.csv",
        ROOT / "data/ASAP_2.0-main/ASAP_2_Final_github_test.csv",
        st,
    )
    b0b = load_b0b_baseline_predictions(
        ROOT / "outputs/runs/baseline_b0b_lgbm_public_val/predictions.jsonl"
    )
    joined = val_df.merge(b0b[["essay_id", "b0b_pred_int", "b0b_pred_raw"]], on="essay_id", how="inner")
    assert len(joined) == 2257
    res = evaluate_predictions(
        joined,
        pred_int=joined["b0b_pred_int"].to_numpy(),
        pred_raw=joined["b0b_pred_raw"].to_numpy(),
    )
    assert abs(res["overall"]["qwk"] - 0.7966307706546997) < 1e-6
    assert abs(res["overall"]["prompt_macro_qwk"] - 0.7240732066453435) < 1e-6


def test_iso_length_neutral_on_pure_word_count() -> None:
    rng = np.random.default_rng(7)
    n = 120
    wc = rng.integers(150, 260, size=n)
    score = rng.integers(1, 6, size=n)
    df = pd.DataFrame(
        {
            "prompt_name": ["P1"] * n,
            "score": score,
            "computed_word_count": wc,
        }
    )
    # Pure word-count predictor cannot distinguish essays of similar length
    res = evaluate_iso_length(df, pred_raw=wc.astype(float), max_wc_diff=10, min_score_diff=1)
    assert res["n_pairs"] > 100
    assert 0.35 <= res["iso_length_acc"] <= 0.65


def test_threshold_monotonicity() -> None:
    rng = np.random.default_rng(123)
    y = rng.integers(1, 7, size=300)
    raw = y + rng.normal(0.0, 0.5, size=300)
    prompts = np.array(["P1"] * 150 + ["P2"] * 150)

    g_th = fit_global_thresholds(y, raw)
    assert np.all(np.diff(g_th) > 0.0)

    cal = fit_prompt_aware_thresholds(y, raw, prompts, alpha=0.05)
    for th in cal.per_prompt.values():
        assert np.all(np.diff(th) > 0.0)


def test_mean_preserving_calibration_reduces_signed_bias() -> None:
    rng = np.random.default_rng(99)
    y = rng.choice([1, 2, 3, 4], size=400, p=[0.20, 0.45, 0.25, 0.10])
    # Skewed continuous score biased slightly downward
    raw = y.astype(float) - 0.18 + rng.normal(0.0, 0.45, size=400)
    prompts = np.array(["P_skew"] * 400)

    cal_qwk = fit_prompt_aware_thresholds(y, raw, prompts, alpha=0.05, beta_mean=0.0)
    cal_mp = fit_prompt_aware_thresholds(y, raw, prompts, alpha=0.05, beta_mean=2.0)

    for th in cal_mp.per_prompt.values():
        assert np.all(np.diff(th) > 0.0)

    err_qwk = abs(float(np.mean(cal_qwk.transform(raw, prompts)) - np.mean(y)))
    err_mp = abs(float(np.mean(cal_mp.transform(raw, prompts)) - np.mean(y)))
    assert err_mp <= err_qwk + 1e-6
