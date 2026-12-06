"""Aggregate Span Effectiveness Miner predictions into Role-Only vs. Role+Effectiveness features."""

from __future__ import annotations

import pandas as pd

from aes_am.data.asap import SourcePromptData
from aes_am.data.persuade import ROLE_NAMES
from aes_am.features.source_fidelity import build_all_source_indices, sentence_copy6_ratios

ROLE_SLUG_MAP: dict[str, str] = {
    "Lead": "lead",
    "Position": "position",
    "Claim": "claim",
    "Counterclaim": "counterclaim",
    "Rebuttal": "rebuttal",
    "Evidence": "evidence",
    "Concluding Statement": "concluding_statement",
}

ROLE_ONLY_PREFIXES: tuple[str, ...] = (
    "role_span_count_",
    "role_frac_",
    "role_mean_len_",
    "role_max_len_",
)

ROLE_ONLY_SCALARS: tuple[str, ...] = (
    "role_frac_O",
    "role_total_spans",
    "role_has_counterclaim_rebuttal",
    "role_entropy",
    "role_transition_count",
    "role_transition_rate",
)

EFFECTIVENESS_PREFIXES: tuple[str, ...] = (
    "eff_mean_p_eff_",
    "eff_max_p_eff_",
    "eff_mean_p_ineff_",
    "eff_max_p_ineff_",
    "eff_net_score_",
)

EFFECTIVENESS_SCALARS: tuple[str, ...] = (
    "eff_overall_p_eff",
    "eff_overall_p_adeq",
    "eff_overall_p_ineff",
    "eff_overall_net_score",
    "eff_effective_token_count",
    "eff_ineffective_token_count",
    "eff_effective_token_ratio",
    "eff_ineffective_token_ratio",
    "eff_entropy",
    "non_copied_effective_evidence_frac",
    "copied_evidence_frac",
    "non_copied_eff_evidence_score",
)


def split_discourse_feature_columns(columns: list[str] | pd.Index) -> tuple[list[str], list[str]]:
    """Partition discourse columns cleanly into role_only and effectiveness groups."""
    role_cols: list[str] = []
    eff_cols: list[str] = []
    for col in columns:
        if col == "essay_id":
            continue
        if col in ROLE_ONLY_SCALARS or any(col.startswith(p) for p in ROLE_ONLY_PREFIXES):
            role_cols.append(col)
        elif col in EFFECTIVENESS_SCALARS or any(col.startswith(p) for p in EFFECTIVENESS_PREFIXES):
            eff_cols.append(col)
    return sorted(role_cols), sorted(eff_cols)


def compute_evidence_source_interactions(
    essays_df: pd.DataFrame,
    sent_probs_df: pd.DataFrame,
    source_texts: dict[str, SourcePromptData],
) -> pd.DataFrame:
    """Compute orthogonal Evidence x Non-Copied Source interactions at sentence granularity."""
    indices = build_all_source_indices(source_texts)
    grouped = {
        str(eid): grp.sort_values("sent_idx")
        for eid, grp in sent_probs_df.groupby("essay_id", sort=False)
    }

    rows: list[dict[str, float | str]] = []
    for row in essays_df[["essay_id", "prompt_name", "full_text"]].itertuples(index=False):
        eid = str(row.essay_id)
        pname = str(row.prompt_name)
        text = str(row.full_text)
        copy_ratios = sentence_copy6_ratios(text, indices[pname].src_6grams)
        grp = grouped.get(eid)

        if grp is None or len(grp) == 0:
            rows.append(
                {
                    "essay_id": eid,
                    "non_copied_effective_evidence_frac": 0.0,
                    "copied_evidence_frac": 0.0,
                    "non_copied_eff_evidence_score": 0.0,
                }
            )
            continue

        n = min(len(copy_ratios), len(grp))
        p_evid = grp["p_role_evidence"].to_numpy(dtype=float)[:n]
        p_eff = grp["p_eff_effective"].to_numpy(dtype=float)[:n]
        p_ineff = grp["p_eff_ineffective"].to_numpy(dtype=float)[:n]

        non_copy_w = [max(0.0, 1.0 - copy_ratios[i]) for i in range(n)]
        copy_w = [copy_ratios[i] for i in range(n)]

        evid_mask = p_evid >= 0.35
        n_sents = float(max(n, 1))
        non_copied_eff_evid = sum(
            1.0
            for i in range(n)
            if evid_mask[i] and copy_ratios[i] < 0.25 and p_eff[i] >= 0.30
        )
        copied_evid = sum(
            1.0 for i in range(n) if evid_mask[i] and copy_ratios[i] >= 0.25
        )
        # Weighted score rewarding Evidence sentences that are Effective AND paraphrased (not copied)
        weighted_score = sum(
            float(p_evid[i]) * (float(p_eff[i]) - float(p_ineff[i])) * non_copy_w[i]
            - 0.5 * float(p_evid[i]) * copy_w[i]
            for i in range(n)
        ) / n_sents

        rows.append(
            {
                "essay_id": eid,
                "non_copied_effective_evidence_frac": non_copied_eff_evid / n_sents,
                "copied_evidence_frac": copied_evid / n_sents,
                "non_copied_eff_evidence_score": float(weighted_score),
            }
        )
    return pd.DataFrame(rows)


def assemble_discourse_features(
    essays_df: pd.DataFrame,
    token_agg_df: pd.DataFrame,
    sent_probs_df: pd.DataFrame | None,
    source_texts: dict[str, SourcePromptData],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Merge token-level miner aggregations with sentence-level Evidence x Source interactions."""
    merged = essays_df[["essay_id"]].merge(token_agg_df, on="essay_id", how="left")
    if sent_probs_df is not None and len(sent_probs_df) > 0:
        inter_df = compute_evidence_source_interactions(essays_df, sent_probs_df, source_texts)
        merged = merged.merge(inter_df, on="essay_id", how="left")
    else:
        merged["non_copied_effective_evidence_frac"] = 0.0
        merged["copied_evidence_frac"] = 0.0
        merged["non_copied_eff_evidence_score"] = 0.0

    # Ensure deterministic column presence even if any role slug is absent
    for rname in ROLE_NAMES:
        slug = ROLE_SLUG_MAP[rname]
        for prefix in ("role_span_count_", "role_frac_", "eff_mean_p_eff_", "eff_mean_p_ineff_"):
            col = f"{prefix}{slug}"
            if col not in merged.columns:
                merged[col] = 0.0

    feat_df = merged.drop(columns=["essay_id"]).fillna(0.0).set_index(essays_df.index)
    role_cols, eff_cols = split_discourse_feature_columns(feat_df.columns)
    return feat_df, role_cols, eff_cols
