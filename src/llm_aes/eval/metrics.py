"""Scientific AES & Argument Mining metrics: QWK, Bootstrap CI, Paired p-value, F1, and ELL Fairness."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from llm_aes.core.protocol import LABELS


def quadratic_weighted_kappa(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    min_rating: int = 1,
    max_rating: int = 6,
) -> float:
    """Compute Quadratic Weighted Kappa (QWK) on integer ordinal scores."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must have the same non-zero length.")
    k = max_rating - min_rating + 1
    conf = [[0] * k for _ in range(k)]
    hist_true = [0] * k
    hist_pred = [0] * k

    for t, p in zip(y_true, y_pred, strict=True):
        ti = max(0, min(k - 1, int(t) - min_rating))
        pi = max(0, min(k - 1, int(p) - min_rating))
        conf[ti][pi] += 1
        hist_true[ti] += 1
        hist_pred[pi] += 1

    denom_scale = float((k - 1) ** 2)
    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom_scale
            expected = (hist_true[i] * hist_pred[j]) / float(n)
            num += w * conf[i][j]
            den += w * expected
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return 1.0 - (num / den)


def mae(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Mean Absolute Error."""
    if not y_true:
        return 0.0
    return sum(abs(int(t) - int(p)) for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def exact_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Exact score match rate."""
    if not y_true:
        return 0.0
    return sum(int(t) == int(p) for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def adjacent_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Within ±1 point agreement rate."""
    if not y_true:
        return 0.0
    return sum(abs(int(t) - int(p)) <= 1 for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def stratified_bootstrap_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    strata: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_qwk, ci_low_95, ci_high_95) using stratified bootstrap resampling."""
    point = quadratic_weighted_kappa(y_true, y_pred)
    rng = random.Random(seed)
    n = len(y_true)
    groups: dict[str, list[int]] = defaultdict(list)
    if strata is not None:
        for idx, key in enumerate(strata):
            groups[str(key)].append(idx)
    else:
        groups["all"] = list(range(n))

    samples: list[float] = []
    group_lists = list(groups.values())
    for _ in range(n_bootstrap):
        picked: list[int] = []
        for idxs in group_lists:
            picked.extend(rng.choices(idxs, k=len(idxs)))
        bt = [y_true[i] for i in picked]
        bp = [y_pred[i] for i in picked]
        samples.append(quadratic_weighted_kappa(bt, bp))

    samples.sort()
    low_idx = max(0, int(0.025 * len(samples)))
    high_idx = min(len(samples) - 1, int(0.975 * len(samples)))
    return round(point, 4), round(samples[low_idx], 4), round(samples[high_idx], 4)


def paired_bootstrap_pvalue(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test comparing QWK(pred_b) - QWK(pred_a)."""
    qwk_a = quadratic_weighted_kappa(y_true, pred_a)
    qwk_b = quadratic_weighted_kappa(y_true, pred_b)
    diff = qwk_b - qwk_a
    rng = random.Random(seed)
    n = len(y_true)
    diffs: list[float] = []
    for _ in range(n_bootstrap):
        idxs = rng.choices(range(n), k=n)
        yt = [y_true[i] for i in idxs]
        qa = quadratic_weighted_kappa(yt, [pred_a[i] for i in idxs])
        qb = quadratic_weighted_kappa(yt, [pred_b[i] for i in idxs])
        diffs.append(qb - qa)

    diffs.sort()
    ci_low = diffs[max(0, int(0.025 * len(diffs)))]
    ci_high = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    p_le_zero = sum(1 for d in diffs if d <= 0.0) / len(diffs)
    p_ge_zero = sum(1 for d in diffs if d >= 0.0) / len(diffs)
    two_sided_p = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))
    return {
        "qwk_a": round(qwk_a, 4),
        "qwk_b": round(qwk_b, 4),
        "delta": round(diff, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "p_value": round(two_sided_p, 4),
    }


def macro_f1_per_class(
    y_true_labels: Sequence[str],
    y_pred_labels: Sequence[str],
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute per-class Precision/Recall/F1 and Macro-F1 across the 7 PERSUADE argument roles."""
    target_classes = list(classes) if classes is not None else [c for c in LABELS if c != "None"]
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []

    for cls in target_classes:
        tp = sum(
            1 for t, p in zip(y_true_labels, y_pred_labels, strict=True) if t == cls and p == cls
        )
        fp = sum(
            1 for t, p in zip(y_true_labels, y_pred_labels, strict=True) if t != cls and p == cls
        )
        fn = sum(
            1 for t, p in zip(y_true_labels, y_pred_labels, strict=True) if t == cls and p != cls
        )
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        support = tp + fn
        per_class[cls] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_values.append(f1)

    macro = sum(f1_values) / len(f1_values) if f1_values else 0.0
    return {"macro_f1": round(macro, 4), "per_class": per_class}


def ell_fairness_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    ell_flags: Sequence[bool],
) -> dict[str, Any]:
    """Compute Mean Signed Error (bias) and QWK split between ELL and Non-ELL groups."""
    groups: dict[str, tuple[list[int], list[int]]] = {
        "ELL": ([], []),
        "Non-ELL": ([], []),
    }
    for t, p, is_ell in zip(y_true, y_pred, ell_flags, strict=True):
        key = "ELL" if is_ell else "Non-ELL"
        groups[key][0].append(int(t))
        groups[key][1].append(int(p))

    out: dict[str, Any] = {}
    for name, (gt, gp) in groups.items():
        if not gt:
            out[name] = {"n": 0, "qwk": None, "mae": None, "mean_bias": None}
            continue
        bias = sum(p - t for t, p in zip(gt, gp, strict=True)) / len(gt)
        out[name] = {
            "n": len(gt),
            "qwk": round(quadratic_weighted_kappa(gt, gp), 4) if len(gt) >= 2 else None,
            "mae": round(mae(gt, gp), 4),
            "mean_bias": round(bias, 4),
        }

    ell_bias = out["ELL"]["mean_bias"]
    non_ell_bias = out["Non-ELL"]["mean_bias"]
    out["bias_gap_ell_minus_non_ell"] = (
        round(float(ell_bias) - float(non_ell_bias), 4)
        if ell_bias is not None and non_ell_bias is not None
        else None
    )
    return out
