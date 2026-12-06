"""Stratified paired bootstrap comparison against baseline B0b-LGBM predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aes_am.models.calibration import compute_qwk


def load_b0b_baseline_predictions(jsonl_path: str | Path) -> pd.DataFrame:
    """Load baseline_b0b_lgbm_public_val/predictions.jsonl aligned by essay_id."""
    records: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line_s = line.strip()
            if not line_s:
                continue
            obj = json.loads(line_s)
            payload = obj.get("parsed_payload") or {}
            records.append(
                {
                    "essay_id": str(obj["essay_id"]),
                    "prompt_name": str(obj["prompt_name"]),
                    "human_score": int(obj["human_score"]),
                    "b0b_pred_int": int(obj["predicted_score"]),
                    "b0b_pred_raw": float(payload.get("raw_continuous", obj["predicted_score"])),
                }
            )
    return pd.DataFrame(records)


def paired_bootstrap_vs_baseline(
    eval_df: pd.DataFrame,
    pred_new_int: np.ndarray,
    baseline_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute prompt-stratified paired bootstrap CI and two-sided p-value vs B0b-LGBM."""
    merged = eval_df[["essay_id", "prompt_name", "score"]].copy().reset_index(drop=True)
    merged["new_pred"] = np.asarray(pred_new_int, dtype=int)
    joined = merged.merge(
        baseline_df[["essay_id", "b0b_pred_int", "b0b_pred_raw"]],
        on="essay_id",
        how="inner",
    )
    if len(joined) != len(eval_df):
        raise ValueError(
            f"Baseline alignment mismatch: expected {len(eval_df)}, got {len(joined)}"
        )

    y_t = joined["score"].to_numpy(dtype=int)
    y_new = joined["new_pred"].to_numpy(dtype=int)
    y_base = joined["b0b_pred_int"].to_numpy(dtype=int)
    prompts = joined["prompt_name"].astype(str).to_numpy()

    obs_new_qwk = compute_qwk(y_t, y_new)
    obs_base_qwk = compute_qwk(y_t, y_base)
    obs_delta = obs_new_qwk - obs_base_qwk

    prompt_indices = [np.where(prompts == p)[0] for p in sorted(np.unique(prompts).tolist())]
    obs_macro_delta = float(
        np.mean([compute_qwk(y_t[idx], y_new[idx]) - compute_qwk(y_t[idx], y_base[idx]) for idx in prompt_indices])
    )

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    macro_deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        boot_parts = [rng.choice(idx, size=len(idx), replace=True) for idx in prompt_indices]
        boot_idx = np.concatenate(boot_parts)
        deltas[b] = compute_qwk(y_t[boot_idx], y_new[boot_idx]) - compute_qwk(
            y_t[boot_idx], y_base[boot_idx]
        )
        macro_deltas[b] = float(
            np.mean(
                [
                    compute_qwk(y_t[part], y_new[part]) - compute_qwk(y_t[part], y_base[part])
                    for part in boot_parts
                ]
            )
        )

    p_two_sided = float(
        2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))
    )
    return {
        "n_paired": len(joined),
        "n_boot": n_boot,
        "new_qwk": obs_new_qwk,
        "baseline_qwk": obs_base_qwk,
        "delta_qwk": obs_delta,
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "p_value_two_sided": min(1.0, p_two_sided),
        "delta_prompt_macro_qwk": obs_macro_delta,
        "macro_ci95_low": float(np.percentile(macro_deltas, 2.5)),
        "macro_ci95_high": float(np.percentile(macro_deltas, 97.5)),
    }
