"""Iso-Length Pairwise Accuracy test (measuring true reasoning beyond word count)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_iso_length(
    df: pd.DataFrame,
    pred_raw: np.ndarray,
    max_wc_diff: int = 20,
    min_score_diff: int = 1,
) -> dict[str, Any]:
    """Measure pairwise ranking accuracy on same-prompt pairs with |wc_i - wc_j| <= max_wc_diff."""
    scores = df["score"].to_numpy(dtype=int)
    prompts = df["prompt_name"].astype(str).to_numpy()
    wc = (
        df["computed_word_count"].to_numpy(dtype=int)
        if "computed_word_count" in df.columns
        else df["full_text"].astype(str).map(lambda s: len(s.rstrip().split())).to_numpy(dtype=int)
    )
    preds = np.asarray(pred_raw, dtype=float)

    total_pairs = 0
    total_correct = 0.0
    per_prompt: dict[str, dict[str, Any]] = {}

    for pname in sorted(np.unique(prompts).tolist()):
        idx = np.where(prompts == pname)[0]
        if len(idx) < 2:
            continue
        p_scores = scores[idx]
        p_wc = wc[idx]
        p_preds = preds[idx]

        # Vectorized upper-triangle pair masks inside prompt
        wc_diff = np.abs(p_wc[:, None] - p_wc[None, :])
        y_diff = p_scores[:, None] - p_scores[None, :]
        tri = np.triu(np.ones((len(idx), len(idx)), dtype=bool), k=1)
        valid = tri & (wc_diff <= max_wc_diff) & (np.abs(y_diff) >= min_score_diff)

        ii, jj = np.where(valid)
        n_p = len(ii)
        if n_p == 0:
            continue

        true_sign = np.sign(p_scores[ii] - p_scores[jj])
        pred_delta = p_preds[ii] - p_preds[jj]
        wins = np.where(
            pred_delta == 0.0,
            0.5,
            ((pred_delta * true_sign) > 0.0).astype(float),
        )
        p_correct = float(wins.sum())
        total_pairs += n_p
        total_correct += p_correct
        per_prompt[pname] = {
            "n_pairs": int(n_p),
            "iso_length_acc": p_correct / float(n_p),
        }

    overall_acc = total_correct / float(total_pairs) if total_pairs > 0 else 0.0
    return {
        "max_wc_diff": max_wc_diff,
        "min_score_diff": min_score_diff,
        "n_pairs": int(total_pairs),
        "iso_length_acc": overall_acc,
        "per_prompt": per_prompt,
    }
