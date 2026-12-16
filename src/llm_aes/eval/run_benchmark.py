"""Resumable benchmark runner for M0/M1/M2/M3 Capstone experiments + Markdown report export.

Usage:
    PYTHONPATH=src .venv/bin/python -m llm_aes.eval.run_benchmark \
        --eval-file outputs/eval_sets/eval_aes_300.jsonl \
        --system M1 --pipeline pure_llm_2step \
        --base-url https://xxxx.trycloudflare.com/v1 --model Qwen/Qwen2.5-7B-Instruct-AWQ
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from llm_aes.analysis.text_checks import split_sentences
from llm_aes.core.config import PROJECT_ROOT, PipelineMode, Settings
from llm_aes.engines.openai_compat import OpenAICompatEngine
from llm_aes.eval.metrics import (
    adjacent_accuracy,
    ell_fairness_report,
    exact_accuracy,
    macro_f1_per_class,
    mae,
    stratified_bootstrap_ci,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_error_analysis(records: list[dict[str, Any]], out_path: Path, system_id: str) -> None:
    hard = [
        rec
        for rec in records
        if rec.get("ok") and rec.get("gold_score") is not None and rec.get("pred_score") is not None
        and abs(int(rec["pred_score"]) - int(rec["gold_score"])) >= 2
    ]
    hard.sort(key=lambda r: -abs(int(r["pred_score"]) - int(r["gold_score"])))
    lines = [
        f"# Error Analysis — {system_id}",
        "",
        f"Total valid predictions: {sum(1 for r in records if r.get('ok'))} / {len(records)}",
        f"Large errors (|pred - gold| >= 2): {len(hard)}",
        "",
    ]
    for idx, rec in enumerate(hard[:15], start=1):
        lines.extend(
            [
                f"## Case {idx}: Essay `{rec['essay_id']}` ({rec.get('prompt_name', '')})",
                f"- **Gold score**: {rec['gold_score']} | **Predicted**: {rec['pred_score']} | **ELL**: {rec.get('is_ell')}",
                f"- **Rationale**: {rec.get('because', '')}",
                f"- **Counts**: `{rec.get('label_counts', {})}`",
                "",
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_benchmark(
    eval_file: Path,
    system_id: str,
    settings: Settings,
    out_dir: Path,
    limit: int = 0,
    workers: int = 1,
) -> dict[str, Any]:
    """Run a resumable evaluation pass and write predictions, JSON summary, and Markdown report."""
    rows = _load_jsonl(eval_file)
    if limit > 0:
        rows = rows[:limit]

    pred_path = out_dir / f"preds_{system_id}.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_by_id: dict[str, dict[str, Any]] = {}
    if pred_path.exists():
        for existing in _load_jsonl(pred_path):
            done_by_id[str(existing["essay_id"])] = existing

    engine = OpenAICompatEngine(settings)
    pending = [row for row in rows if str(row["essay_id"]) not in done_by_id]
    write_lock = threading.Lock()
    processed_count = len(rows) - len(pending)

    def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
        eid = str(row["essay_id"])
        sentences = row.get("sentences") or split_sentences(str(row["full_text"]))
        t0 = time.perf_counter()
        try:
            res = engine.predict(sentences)
            total_ms = round((time.perf_counter() - t0) * 1000)
            label_counts: dict[str, int] = {}
            for lab in res.labels or []:
                label_counts[lab] = label_counts.get(lab, 0) + 1
            return {
                "essay_id": eid,
                "prompt_name": row.get("prompt_name", ""),
                "gold_score": row.get("score"),
                "gold_labels": row.get("labels"),
                "is_ell": bool(row.get("is_ell", False)),
                "ok": res.score is not None and res.labels is not None,
                "status": res.status,
                "pred_score": res.score,
                "pred_labels": res.labels,
                "label_counts": label_counts,
                "rubric_source": res.rubric_source,
                "because": res.llm_because or "",
                "step1_ms": res.step1_latency_ms,
                "step2_ms": res.step2_latency_ms,
                "total_ms": total_ms,
            }
        except Exception as exc:
            return {
                "essay_id": eid,
                "prompt_name": row.get("prompt_name", ""),
                "gold_score": row.get("score"),
                "gold_labels": row.get("labels"),
                "is_ell": bool(row.get("is_ell", False)),
                "ok": False,
                "status": "error",
                "error": str(exc),
                "total_ms": round((time.perf_counter() - t0) * 1000),
            }

    def _maybe_warn_collapse() -> None:
        scores = [
            int(r["pred_score"])
            for r in done_by_id.values()
            if r.get("ok") and r.get("pred_score") is not None
        ]
        if len(scores) >= 20 and len(set(scores)) == 1:
            print(
                f"[{system_id}] WARNING: Score collapse detected — all {len(scores)} valid "
                f"predictions equal {scores[0]} (QWK=0.0). Check prompt/model calibration!"
            )

    with pred_path.open("a", encoding="utf-8") as fh:
        if workers <= 1:
            for row in pending:
                rec = _eval_one(row)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done_by_id[str(rec["essay_id"])] = rec
                processed_count += 1
                if processed_count % 20 == 0 or processed_count == len(rows):
                    print(f"[{system_id}] {processed_count}/{len(rows)} processed...")
                    _maybe_warn_collapse()
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_eval_one, pending):
                    with write_lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        done_by_id[str(rec["essay_id"])] = rec
                        processed_count += 1
                        if processed_count % 20 == 0 or processed_count == len(rows):
                            print(f"[{system_id}] {processed_count}/{len(rows)} processed...")
                            _maybe_warn_collapse()

    ordered = [done_by_id[str(row["essay_id"])] for row in rows if str(row["essay_id"]) in done_by_id]
    valid = [r for r in ordered if r.get("ok")]
    latencies = [int(r.get("total_ms", 0)) for r in valid]
    summary: dict[str, Any] = {
        "system_id": system_id,
        "engine": engine.name,
        "n_total": len(ordered),
        "n_valid": len(valid),
        "compliance_rate": round(len(valid) / max(1, len(ordered)), 4),
        "latency_p50_ms": round(statistics.median(latencies)) if latencies else 0,
        "latency_p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))]) if latencies else 0,
    }

    # AES score metrics (when gold_score exists)
    aes_valid = [r for r in valid if r.get("gold_score") is not None and r.get("pred_score") is not None]
    if aes_valid:
        y_true = [int(r["gold_score"]) for r in aes_valid]
        y_pred = [int(r["pred_score"]) for r in aes_valid]
        prompts = [str(r.get("prompt_name", "")) for r in aes_valid]
        ells = [bool(r.get("is_ell", False)) for r in aes_valid]
        qwk, lo, hi = stratified_bootstrap_ci(y_true, y_pred, strata=prompts)
        summary["aes"] = {
            "qwk": qwk,
            "qwk_ci95": [lo, hi],
            "mae": round(mae(y_true, y_pred), 4),
            "exact_acc": round(exact_accuracy(y_true, y_pred), 4),
            "adjacent_acc": round(adjacent_accuracy(y_true, y_pred), 4),
            "fairness": ell_fairness_report(y_true, y_pred, ells),
        }
        _write_error_analysis(ordered, out_dir / f"error_analysis_{system_id}.md", system_id)

    # Argument structure F1 (when gold_labels exists)
    struct_valid = [
        r for r in valid
        if isinstance(r.get("gold_labels"), list) and isinstance(r.get("pred_labels"), list)
        and len(r["gold_labels"]) == len(r["pred_labels"])
    ]
    if struct_valid:
        flat_true = [lab for r in struct_valid for lab in r["gold_labels"]]
        flat_pred = [lab for r in struct_valid for lab in r["pred_labels"]]
        summary["structure"] = macro_f1_per_class(flat_true, flat_pred)

    summary_path = out_dir / f"summary_{system_id}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M0-M3 Capstone benchmark on eval JSONL.")
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--system", type=str, required=True, help="System ID (e.g. M0, M1, M2, M3).")
    parser.add_argument("--pipeline", type=str, default="pure_llm_2step", choices=("hybrid", "pure_llm_2step", "pure_llm_1step"))
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--hf-miner", type=str, default="")
    parser.add_argument("--no-postprocess", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "reports")
    args = parser.parse_args()

    mode: PipelineMode = args.pipeline
    cfg = Settings(
        engine="openai",
        pipeline_mode=mode,
        hf_miner_model_id=args.hf_miner,
        enable_postprocess=not args.no_postprocess,
        llm_base_url=args.base_url,
        llm_model=args.model,
        llm_api_key=args.api_key,
    )
    summary = run_benchmark(
        args.eval_file,
        args.system,
        cfg,
        args.out_dir,
        limit=args.limit,
        workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
