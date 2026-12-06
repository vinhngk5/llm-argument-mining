"""Unified evaluation runner & JSON/Markdown report writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aes_am.eval.bootstrap import paired_bootstrap_vs_baseline
from aes_am.eval.fairness import evaluate_fairness
from aes_am.eval.iso_length import evaluate_iso_length
from aes_am.eval.metrics import evaluate_predictions


def build_full_evaluation_report(
    run_id: str,
    eval_df: pd.DataFrame,
    pred_int: np.ndarray,
    pred_raw: np.ndarray,
    baseline_df: pd.DataFrame | None = None,
    n_boot: int = 2000,
    max_wc_diff: int = 20,
    min_score_diff: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble full metric, bootstrap, iso-length, and fairness report."""
    metrics = evaluate_predictions(eval_df, pred_int=pred_int, pred_raw=pred_raw)
    iso = evaluate_iso_length(
        eval_df, pred_raw=pred_raw, max_wc_diff=max_wc_diff, min_score_diff=min_score_diff
    )
    fair = evaluate_fairness(eval_df, pred_int=pred_int, pred_raw=pred_raw)
    boot = (
        paired_bootstrap_vs_baseline(
            eval_df, pred_new_int=pred_int, baseline_df=baseline_df, n_boot=n_boot, seed=seed
        )
        if baseline_df is not None
        else None
    )
    return {
        "run_id": run_id,
        "metrics": metrics,
        "iso_length": iso,
        "fairness": fair,
        "bootstrap_vs_b0b": boot,
    }


def save_run_artifacts(
    output_dir: str | Path,
    run_id: str,
    eval_df: pd.DataFrame,
    pred_int: np.ndarray,
    pred_raw: np.ndarray,
    report: dict[str, Any],
) -> None:
    """Save predictions.parquet and metrics.json under output_dir/run_id."""
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame(
        {
            "essay_id": eval_df["essay_id"].astype(str).to_numpy(),
            "base_essay_id": eval_df["base_essay_id"].astype(str).to_numpy(),
            "prompt_name": eval_df["prompt_name"].astype(str).to_numpy(),
            "human_score": eval_df["score"].to_numpy(dtype=int),
            "pred_raw": np.asarray(pred_raw, dtype=float),
            "pred_int": np.asarray(pred_int, dtype=int),
        }
    )
    pred_df.to_parquet(run_dir / "predictions.parquet", index=False)
    (run_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
