"""PERSUADE 2.0 span extraction and leak-safe alignment to ASAP Official Train."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from aes_am.data.asap import normalize_essay_text

DEFAULT_BLACKLIST_IDS: frozenset[str] = frozenset({"07B2C5347CF8", "4F616FEC40E0"})

ROLE_NAMES: tuple[str, ...] = (
    "Lead",
    "Position",
    "Claim",
    "Counterclaim",
    "Rebuttal",
    "Evidence",
    "Concluding Statement",
)

EFF_NAMES: tuple[str, ...] = ("Ineffective", "Adequate", "Effective")


def extract_persuade_spans(
    persuade_train_csv: str | Path,
    persuade_test_csv: str | Path,
    asap_train_df: pd.DataFrame,
    asap_public_val_df: pd.DataFrame,
    blacklist_ids: frozenset[str] | set[str] = DEFAULT_BLACKLIST_IDS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load PERSUADE 2.0 spans, drop blacklisted IDs, verify zero Val leakage, and split.

    Returns:
        matched_train_df: Spans for ASAP Official Train matched essays.
        independent_df: Spans for unmatched Independent PERSUADE essays (optional Stage-1).
        audit: Summary dictionary of counts and integrity checks.
    """
    blacklist = set(blacklist_ids)

    train_lookup: dict[str, list[dict[str, Any]]] = {}
    for eid_v, beid_v, pname_v, score_v, text_v in zip(
        asap_train_df["essay_id"].astype(str),
        asap_train_df["base_essay_id"].astype(str),
        asap_train_df["prompt_name"].astype(str),
        asap_train_df["score"].astype(int),
        asap_train_df["full_text"].astype(str),
        strict=True,
    ):
        norm = normalize_essay_text(text_v)
        train_lookup.setdefault(norm, []).append(
            {
                "essay_id": eid_v,
                "base_essay_id": beid_v,
                "prompt_name": pname_v,
                "score": int(score_v),
            }
        )

    val_norms = {normalize_essay_text(str(t)) for t in asap_public_val_df["full_text"]}

    usecols = [
        "essay_id_comp",
        "full_text",
        "holistic_essay_score",
        "discourse_start",
        "discourse_end",
        "discourse_type",
        "discourse_effectiveness",
        "task",
        "prompt_name",
    ]
    frames = [
        pd.read_csv(persuade_train_csv, usecols=usecols, encoding="utf-8-sig", low_memory=False),
        pd.read_csv(persuade_test_csv, usecols=usecols, encoding="utf-8-sig", low_memory=False),
    ]
    raw_df = pd.concat(frames, ignore_index=True)

    essays: dict[str, dict[str, Any]] = {}
    role_counts: dict[str, int] = {r: 0 for r in ROLE_NAMES}
    eff_counts: dict[str, int] = {e: 0 for e in EFF_NAMES}
    missing_eff = 0
    dropped_blacklist = 0
    val_leak_hits = 0

    for (
        pid_v,
        ft_v,
        hscore_v,
        dstart_v,
        dend_v,
        dtype_v,
        deff_v,
        task_v,
        pprompt_v,
    ) in zip(
        raw_df["essay_id_comp"].astype(str),
        raw_df["full_text"].astype(str),
        raw_df["holistic_essay_score"].astype(int),
        raw_df["discourse_start"].astype(float),
        raw_df["discourse_end"].astype(float),
        raw_df["discourse_type"].astype(str),
        raw_df["discourse_effectiveness"].fillna("").astype(str),
        raw_df["task"].astype(str),
        raw_df["prompt_name"].astype(str),
        strict=True,
    ):
        pid = pid_v
        if pid in blacklist:
            dropped_blacklist += 1
            continue

        entry = essays.get(pid)
        if entry is None:
            full_text = ft_v
            norm = normalize_essay_text(full_text)
            if norm in val_norms:
                val_leak_hits += 1
                continue
            entry = {
                "persuade_id": pid,
                "full_text": full_text,
                "norm": norm,
                "holistic_score": int(hscore_v),
                "task": task_v,
                "persuade_prompt": pprompt_v,
                "spans": [],
            }
            essays[pid] = entry

        dtype = dtype_v
        if dtype == "Unannotated" or dtype not in role_counts:
            continue

        deff_raw = deff_v.strip()
        if deff_raw in eff_counts:
            eff_counts[deff_raw] += 1
            deff = deff_raw
        else:
            missing_eff += 1
            deff = ""

        role_counts[dtype] += 1
        entry["spans"].append(
            {
                "start": int(dstart_v),
                "end": int(dend_v),
                "role": dtype,
                "eff": deff,
            }
        )

    assert val_leak_hits == 0, f"Detected {val_leak_hits} PERSUADE essays matching Public Validation!"

    matched_rows: list[dict[str, Any]] = []
    independent_rows: list[dict[str, Any]] = []
    unmatched_text_dep = 0

    for entry in essays.values():
        spans_sorted = sorted(entry["spans"], key=lambda s: (s["start"], s["end"]))
        spans_json = json.dumps(spans_sorted, ensure_ascii=False)
        asap_matches = train_lookup.get(entry["norm"])
        if asap_matches:
            # Prefer non-_cleaned or match every corresponding ASAP Train row cleanly;
            # wait: if a _cleaned duplicate exists inside Train (4 pairs), link each Train ID
            # or keep one per essay_id so fold lookup works by essay_id.
            for m in asap_matches:
                matched_rows.append(
                    {
                        "essay_id": m["essay_id"],
                        "base_essay_id": m["base_essay_id"],
                        "persuade_id": entry["persuade_id"],
                        "prompt_name": m["prompt_name"],
                        "score": m["score"],
                        "full_text": asap_train_df.loc[
                            asap_train_df["essay_id"] == m["essay_id"], "full_text"
                        ].iloc[0],
                        "spans_json": spans_json,
                        "n_spans": len(spans_sorted),
                    }
                )
        elif entry["task"] == "Independent":
            independent_rows.append(
                {
                    "persuade_id": entry["persuade_id"],
                    "prompt_name": entry["persuade_prompt"],
                    "score": entry["holistic_score"],
                    "full_text": entry["full_text"],
                    "spans_json": spans_json,
                    "n_spans": len(spans_sorted),
                }
            )
        else:
            unmatched_text_dep += 1

    matched_df = pd.DataFrame(matched_rows).drop_duplicates(subset=["essay_id"]).reset_index(drop=True)
    indep_df = pd.DataFrame(independent_rows).reset_index(drop=True)

    audit: dict[str, Any] = {
        "n_unique_persuade_kept": len(essays),
        "n_blacklisted_span_rows_dropped": dropped_blacklist,
        "n_val_leak_hits": val_leak_hits,
        "n_matched_train_essays": len(matched_df),
        "n_independent_essays": len(indep_df),
        "n_unmatched_text_dependent": unmatched_text_dep,
        "role_counts": role_counts,
        "eff_counts": eff_counts,
        "missing_eff_spans": missing_eff,
    }
    return matched_df, indep_df, audit
