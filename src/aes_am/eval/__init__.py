"""Evaluation and statistical testing subpackage."""

from aes_am.eval.bootstrap import load_b0b_baseline_predictions, paired_bootstrap_vs_baseline
from aes_am.eval.fairness import evaluate_fairness
from aes_am.eval.iso_length import evaluate_iso_length
from aes_am.eval.metrics import evaluate_predictions
from aes_am.eval.report import build_full_evaluation_report, save_run_artifacts

__all__ = [
    "build_full_evaluation_report",
    "evaluate_fairness",
    "evaluate_iso_length",
    "evaluate_predictions",
    "load_b0b_baseline_predictions",
    "paired_bootstrap_vs_baseline",
    "save_run_artifacts",
]
