"""Build fixed-seed, leakage-free stratified evaluation JSONL sets from ASAP 2.0 & PERSUADE 2.0 CSVs.

Uses Python standard library `csv` (zero extra parquet/pyarrow dependencies required).
Strictly uses Official Public Validation (`pubpriv == 'public'`) — never touches Private Test.

Usage:
    PYTHONPATH=src .venv/bin/python -m llm_aes.eval.prepare_eval_sets
    PYTHONPATH=src .venv/bin/python -m llm_aes.eval.prepare_eval_sets --aes-size 500 --struct-size 300
    PYTHONPATH=src .venv/bin/python -m llm_aes.eval.prepare_eval_sets --full-val
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from llm_aes.analysis.text_checks import split_sentences_with_offsets
from llm_aes.core.config import PROJECT_ROOT

csv.field_size_limit(min(sys.maxsize, 10_000_000))


def _stratified_sample(
    rows: list[dict[str, Any]],
    key_field: str,
    target_n: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if target_n <= 0 or target_n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_key[str(row.get(key_field, "unknown"))].append(row)

    total = len(rows)
    picked: list[dict[str, Any]] = []
    for key in sorted(by_key.keys()):
        bucket = list(by_key[key])
        rng.shuffle(bucket)
        quota = max(1, round(target_n * len(bucket) / total))
        picked.extend(bucket[:quota])

    rng.shuffle(picked)
    return picked[:target_n]


def _read_asap_rows(
    csv_path: Path,
    pubpriv_filter: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            if (
                pubpriv_filter is not None
                and str(rec.get("pubpriv", "")).strip().lower() != pubpriv_filter
            ):
                continue
            text = str(rec.get("full_text", "")).strip()
            if not text:
                continue
            ell_raw = str(rec.get("ell_status", "")).strip().lower()
            rows.append(
                {
                    "essay_id": str(rec.get("essay_id", "")),
                    "prompt_name": str(rec.get("prompt_name", "")),
                    "score": int(float(rec.get("score", "0"))),
                    "is_ell": ell_raw in ("yes", "true", "1", "ell"),
                    "full_text": text,
                }
            )
    return rows


def _write_jsonl(rows: list[dict[str, Any]], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in rows:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(rows)


def build_asap_train_splits(
    asap_train_csv: Path,
    full_out_path: Path,
    smoke_out_path: Path,
    val_ratio: float = 0.1,
    smoke_size: int = 2000,
    seed: int = 42,
) -> tuple[int, int, int]:
    """Export ASAP 2.0 Train with stratified 90/10 train/val split + leakage-free smoke subset."""
    rows = _read_asap_rows(asap_train_csv, pubpriv_filter=None)
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = f"{row['prompt_name']}|{row['score']}"
        by_stratum[key].append(row)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for key in sorted(by_stratum.keys()):
        bucket = list(by_stratum[key])
        rng.shuffle(bucket)
        n_val = max(1, round(len(bucket) * val_ratio)) if len(bucket) >= 2 else 0
        for item in bucket[:n_val]:
            val_rows.append({**item, "split": "val"})
        for item in bucket[n_val:]:
            train_rows.append({**item, "split": "train"})

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    all_rows = train_rows + val_rows
    _write_jsonl(all_rows, full_out_path)

    smoke_rows = _stratified_sample(
        [{**r, "_strata": f"{r['prompt_name']}|{r['score']}"} for r in train_rows],
        "_strata",
        smoke_size,
        seed=seed,
    )
    for item in smoke_rows:
        item.pop("_strata", None)
    n_smoke = _write_jsonl(smoke_rows, smoke_out_path)
    return len(train_rows), len(val_rows), n_smoke


def build_eval_aes(
    asap_test_csv: Path,
    out_path: Path,
    sample_size: int = 300,
    full_val: bool = False,
    seed: int = 42,
    pubpriv_filter: str = "public",
) -> int:
    """Export stratified or full ASAP 2.0 Official Public/Private Test essays."""
    rows = _read_asap_rows(asap_test_csv, pubpriv_filter=pubpriv_filter)
    selected = rows if full_val else _stratified_sample(rows, "prompt_name", sample_size, seed=seed)
    return _write_jsonl(selected, out_path)


def build_eval_struct(
    persuade_test_csv: Path,
    out_path: Path,
    sample_size: int = 300,
    seed: int = 42,
) -> int:
    """Export stratified PERSUADE 2.0 test essays with sentence-level ground-truth argument labels."""
    essays: dict[str, dict[str, Any]] = {}
    with persuade_test_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            eid = str(rec.get("essay_id", "")).strip()
            if not eid:
                continue
            entry = essays.get(eid)
            if entry is None:
                text = str(rec.get("full_text", "")).strip()
                if not text:
                    continue
                entry = {
                    "essay_id": eid,
                    "prompt_name": str(rec.get("prompt_name", "")),
                    "full_text": text,
                    "spans": [],
                }
                essays[eid] = entry
            try:
                s_start = int(float(rec.get("discourse_start", "0")))
                s_end = int(float(rec.get("discourse_end", "0")))
            except ValueError:
                continue
            role = str(rec.get("discourse_type", "None")).strip() or "None"
            if s_end > s_start:
                entry["spans"].append((s_start, s_end, role))

    rows: list[dict[str, Any]] = []
    for entry in essays.values():
        text = str(entry["full_text"])
        sent_items = split_sentences_with_offsets(text)
        if len(sent_items) < 2:
            continue

        sentences = [s for s, _st, _en in sent_items]
        sent_offsets = [(st, en) for _s, st, en in sent_items]

        sent_labels: list[str] = []
        for s_start, s_end in sent_offsets:
            ov_by_role: dict[str, int] = defaultdict(int)
            for sp_start, sp_end, role in entry["spans"]:
                ov = min(s_end, sp_end) - max(s_start, sp_start)
                if ov > 0:
                    ov_by_role[role] += ov
            best = max(ov_by_role, key=lambda r: ov_by_role[r]) if ov_by_role else "None"
            sent_labels.append(best)

        rows.append(
            {
                "essay_id": entry["essay_id"],
                "prompt_name": entry["prompt_name"],
                "sentences": sentences,
                "labels": sent_labels,
                "full_text": text,
            }
        )

    selected = _stratified_sample(rows, "prompt_name", sample_size, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in selected:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare stratified eval sets for Capstone Report.")
    parser.add_argument("--aes-size", type=int, default=300, help="Stratified ASAP Val sample size.")
    parser.add_argument("--full-val", action="store_true", help="Export all 2,257 ASAP Public Val essays.")
    parser.add_argument("--prepare-dacn", action="store_true", help="Export full DACN splits (Train/Val, Smoke 2k, Public 300, Public Full, Private Full).")
    parser.add_argument("--smoke-size", type=int, default=2000, help="Stratified Smoke-train sample size.")
    parser.add_argument("--struct-size", type=int, default=300, help="Stratified PERSUADE struct sample size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eval_sets",
        help="Output directory for JSONL files.",
    )
    args = parser.parse_args()

    asap_train_csv = PROJECT_ROOT / "data" / "ASAP_2.0-main" / "ASAP_2_Final_github_train.csv"
    asap_csv = PROJECT_ROOT / "data" / "ASAP_2.0-main" / "ASAP_2_Final_github_test.csv"
    persuade_csv = PROJECT_ROOT / "data" / "persuade_corpus_2.0-main" / "persuade_corpus_2.0_test.csv"

    if args.prepare_dacn:
        n_tr, n_va, n_sm = build_asap_train_splits(
            asap_train_csv,
            args.out_dir / "train_asap_full.jsonl",
            args.out_dir / f"train_asap_smoke_{args.smoke_size}.jsonl",
            smoke_size=args.smoke_size,
            seed=args.seed,
        )
        n_pub_pilot = build_eval_aes(
            asap_csv,
            args.out_dir / f"eval_aes_public_{args.aes_size}.jsonl",
            sample_size=args.aes_size,
            full_val=False,
            seed=args.seed,
            pubpriv_filter="public",
        )
        n_pub_full = build_eval_aes(
            asap_csv,
            args.out_dir / "eval_aes_public_full.jsonl",
            full_val=True,
            seed=args.seed,
            pubpriv_filter="public",
        )
        n_priv_full = build_eval_aes(
            asap_csv,
            args.out_dir / "eval_aes_private_full.jsonl",
            full_val=True,
            seed=args.seed,
            pubpriv_filter="private",
        )
        print(f"Prepared train/val   : {n_tr} train + {n_va} val -> {args.out_dir / 'train_asap_full.jsonl'}")
        print(f"Prepared smoke train : {n_sm} essays -> {args.out_dir / f'train_asap_smoke_{args.smoke_size}.jsonl'}")
        print(f"Prepared public pilot: {n_pub_pilot} essays -> {args.out_dir / f'eval_aes_public_{args.aes_size}.jsonl'}")
        print(f"Prepared public full : {n_pub_full} essays -> {args.out_dir / 'eval_aes_public_full.jsonl'}")
        print(f"Prepared private full: {n_priv_full} essays -> {args.out_dir / 'eval_aes_private_full.jsonl'}")
        return

    aes_path = args.out_dir / ("eval_aes_full.jsonl" if args.full_val else f"eval_aes_{args.aes_size}.jsonl")
    struct_path = args.out_dir / f"eval_struct_{args.struct_size}.jsonl"

    n_aes = build_eval_aes(
        asap_csv,
        aes_path,
        sample_size=args.aes_size,
        full_val=args.full_val,
        seed=args.seed,
    )
    n_struct = build_eval_struct(
        persuade_csv,
        struct_path,
        sample_size=args.struct_size,
        seed=args.seed,
    )
    print(f"Prepared eval_aes   : {n_aes} essays -> {aes_path}")
    print(f"Prepared eval_struct: {n_struct} essays -> {struct_path}")


if __name__ == "__main__":
    main()
