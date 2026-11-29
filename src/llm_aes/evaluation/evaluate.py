"""Evaluation runner, Private Test quarantine guard, and multi-run comparison (`AC-10`, `AC-14`).

Enforces:
    - Hard quarantine (`PrivateTestQuarantineError`) on `official_private_test` unless
      explicitly unlocked with BOTH `allow_private_test=True` and a non-empty `frozen_config_tag`.
    - Source-text human verification gate (`load_source_texts(require_verified=True)`).
    - `ADR-005` transparency: accepts both `E1`-`E5` and baseline (`B0a`, `B0b-*`) predictions
      without imputing median scores for failed records.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from llm_aes.core.config import LLMSettings
from llm_aes.core.llm_client import LLMClient
from llm_aes.data.extract_resources import (
    DEFAULT_RUBRIC_OUT,
    DEFAULT_SOURCES_OUT,
    load_rubric,
    load_source_texts,
)
from llm_aes.data.loader import (
    DEFAULT_RAW_DIR,
    PartitionName,
    compute_word_count,
    dataframe_to_model_inputs,
    load_partition,
    load_raw_dataset,
)
from llm_aes.data.splits import (
    DEFAULT_SPLITS_DIR,
    AnchorsManifest,
    PublicPilotIds,
)
from llm_aes.evaluation.metrics import (
    FAIRNESS_ATTRIBUTES,
    EvaluationMetricsReport,
    align_common_valid_intersection,
    evaluate_predictions_dataframe,
)
from llm_aes.evaluation.stats import (
    PairedComparisonResult,
    StratifiedBootstrapSummary,
    compare_model_sequence,
    paired_model_comparison,
    stratified_bootstrap_ci,
)
from llm_aes.scoring.prompts import AnchorPromptExample, resolve_anchor_examples
from llm_aes.scoring.schemas import ALL_CONDITIONS, ConditionName
from llm_aes.scoring.scorer import (
    DEFAULT_RUNS_DIR,
    AsyncEssayScorer,
    FailureRecord,
    ScoringItem,
    _get_peak_rss_mb,
    _write_json_atomic,
    hashlib_sha256_json,
)

_VALID_PARTITIONS: tuple[PartitionName, ...] = (
    "official_train",
    "official_public_val",
    "official_private_test",
)


class PrivateTestQuarantineError(PermissionError):
    """Raised when `official_private_test` is accessed without an explicit freeze tag."""


def validate_partition_access(
    partition: PartitionName,
    *,
    allow_private_test: bool = False,
    frozen_config_tag: str | None = None,
) -> None:
    """Enforce fail-closed Hard Quarantine on `official_private_test` (`ADR-003`).

    `official_private_test` is blocked unless BOTH `allow_private_test=True` AND
    `frozen_config_tag` is a non-empty stripped string.
    """
    if partition not in _VALID_PARTITIONS:
        raise ValueError(
            f"Unknown partition {partition!r}; expected one of {_VALID_PARTITIONS}."
        )
    if partition == "official_private_test":
        has_freeze_tag = frozen_config_tag is not None and bool(
            frozen_config_tag.strip()
        )
        if not (allow_private_test and has_freeze_tag):
            raise PrivateTestQuarantineError(
                "Access to `official_private_test` is quarantined (ADR-003). "
                "Model selection and pilot tuning must use `official_public_val` only. "
                "To run final frozen evaluation on Private Test, pass BOTH "
                "`allow_private_test=True` AND a non-empty `frozen_config_tag`."
            )


class SystemPerformanceSummary(BaseModel):
    """System latency, throughput, token, retry, and memory summary (`AC-14`)."""

    model_config = ConfigDict(frozen=True)

    mean_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    tokens_per_second: float | None = None
    essays_per_minute: float | None = None
    total_prompt_tokens: int | None = None
    total_completion_tokens: int | None = None
    total_retries: int = Field(default=0, ge=0)
    peak_rss_mb: float | None = None
    n_failures_logged: int = Field(default=0, ge=0)


class RunEvaluationArtifact(BaseModel):
    """Complete `outputs/runs/<run_id>/metrics.json` evaluation contract."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    run_id: str
    condition: str
    partition: str
    manifest_provider: str | None = None
    manifest_model_id: str | None = None
    valid_only: EvaluationMetricsReport
    bootstrap_ci: StratifiedBootstrapSummary | None = None
    system_performance: SystemPerformanceSummary


class MultiRunComparisonReport(BaseModel):
    """Common-valid intersection metrics & Holm-Bonferroni paired comparisons across runs."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    partition: str
    common_valid_count: int = Field(ge=0)
    run_ids: list[str]
    common_valid_metrics: dict[str, EvaluationMetricsReport]
    paired_comparisons: list[PairedComparisonResult]


class _FlexiblePredictionRow(BaseModel):
    """Permissive JSONL row parser supporting both `E1`-`E5` and baseline (`B0a`/`B0b-*`) outputs."""

    model_config = ConfigDict(extra="allow")

    run_id: str
    condition: str
    essay_id: str
    base_essay_id: str | None = None
    prompt_name: str
    human_score: int | None = None
    predicted_score: int | None = None
    holistic_score: int | None = None
    parse_status: Literal["ok", "failed"] = "ok"
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retries: int = 0


def _read_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid manifest.json object in {manifest_path}")
    return dict(raw)


def _read_failures(failures_path: Path) -> list[FailureRecord]:
    if not failures_path.exists():
        return []
    failures: list[FailureRecord] = []
    for line_num, raw_line in enumerate(
        failures_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            failures.append(FailureRecord.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(
                f"Invalid FailureRecord at {failures_path}:{line_num}: {exc}"
            ) from exc
    return failures


def _read_prediction_rows(predictions_path: Path) -> list[dict[str, Any]]:
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions.jsonl: {predictions_path}")
    rows: list[dict[str, Any]] = []
    for line_num, raw_line in enumerate(
        predictions_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = _FlexiblePredictionRow.model_validate_json(stripped)
        except Exception as exc:
            raise ValueError(
                f"Invalid prediction record at {predictions_path}:{line_num}: {exc}"
            ) from exc
        eff_pred = (
            parsed.predicted_score
            if parsed.predicted_score is not None
            else parsed.holistic_score
        )
        if parsed.parse_status == "failed":
            eff_pred = None
        rows.append(
            {
                "run_id": parsed.run_id,
                "condition": parsed.condition,
                "essay_id": parsed.essay_id,
                "base_essay_id": parsed.base_essay_id or parsed.essay_id,
                "prompt_name": parsed.prompt_name,
                "human_score": parsed.human_score,
                "predicted_score": eff_pred,
                "holistic_score": parsed.holistic_score,
                "parse_status": parsed.parse_status,
                "latency_ms": float(parsed.latency_ms),
                "prompt_tokens": parsed.prompt_tokens,
                "completion_tokens": parsed.completion_tokens,
                "retries": int(parsed.retries),
            }
        )
    return rows


def load_run_predictions_with_metadata(
    run_dir: Path,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    partition_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[FailureRecord], dict[str, Any]]:
    """Load `manifest.json`, `predictions.jsonl`, `failures.jsonl`, and join demographic/word-count metadata.

    Accepts any string `condition` (e.g. `E1`-`E5` as well as `B0a`, `B0b-Ridge`, `B0b-LGBM`, `B0b-Ordinal`).
    Passing `partition_df` avoids reading raw ASAP 2.0 CSVs during unit tests.
    """
    manifest = _read_manifest(run_dir)
    failures = _read_failures(run_dir / "failures.jsonl")
    pred_rows = _read_prediction_rows(run_dir / "predictions.jsonl")

    if pred_rows:
        preds_df = pd.DataFrame.from_records(pred_rows)
    else:
        preds_df = pd.DataFrame(
            columns=[
                "run_id",
                "condition",
                "essay_id",
                "base_essay_id",
                "prompt_name",
                "human_score",
                "predicted_score",
                "holistic_score",
                "parse_status",
                "latency_ms",
                "prompt_tokens",
                "completion_tokens",
                "retries",
            ]
        )

    partition = str(manifest.get("partition", ""))
    if partition_df is not None:
        meta_source = partition_df.copy()
    elif partition in _VALID_PARTITIONS:
        meta_source = load_partition(partition, raw_dir=raw_dir)
    else:
        meta_source = load_raw_dataset(raw_dir=raw_dir, verify_counts=True)

    meta_source["essay_id"] = meta_source["essay_id"].astype(str)
    if "score_int" not in meta_source.columns and "score" in meta_source.columns:
        meta_source["score_int"] = meta_source["score"].astype(int)
    if (
        "computed_word_count" not in meta_source.columns
        and "full_text" in meta_source.columns
    ):
        meta_source["computed_word_count"] = [
            compute_word_count(str(txt)) for txt in meta_source["full_text"]
        ]

    desired_meta_cols = [
        "essay_id",
        "score_int",
        "prompt_name",
        "computed_word_count",
        "paragraph_count",
        "base_essay_id",
        *FAIRNESS_ATTRIBUTES,
    ]
    available_meta_cols = [
        col for col in desired_meta_cols if col in meta_source.columns
    ]
    meta_subset = (
        meta_source.loc[:, available_meta_cols]
        .drop_duplicates(subset=["essay_id"])
        .copy()
    )

    preds_df["essay_id"] = preds_df["essay_id"].astype(str)
    merged = preds_df.merge(
        meta_subset, on="essay_id", how="left", suffixes=("", "_meta")
    )

    if "score_int" in merged.columns:
        fallback_scores = pd.to_numeric(merged["human_score"], errors="coerce")
        merged["score_int"] = pd.to_numeric(
            merged["score_int"], errors="coerce"
        ).fillna(fallback_scores)
    else:
        merged["score_int"] = pd.to_numeric(merged["human_score"], errors="coerce")

    if "prompt_name_meta" in merged.columns:
        merged["prompt_name"] = merged["prompt_name"].fillna(merged["prompt_name_meta"])
        merged = merged.drop(columns=["prompt_name_meta"])

    if "base_essay_id_meta" in merged.columns:
        merged["base_essay_id"] = merged["base_essay_id"].fillna(
            merged["base_essay_id_meta"]
        )
        merged = merged.drop(columns=["base_essay_id_meta"])

    merged["predicted_score"] = pd.to_numeric(
        merged["predicted_score"], errors="coerce"
    )
    return merged, failures, manifest


def _compute_system_performance(
    df: pd.DataFrame,
    failures: Sequence[FailureRecord],
    manifest: dict[str, Any],
) -> SystemPerformanceSummary:
    n_total = len(df)
    summary_block = manifest.get("summary")
    summary_dict = summary_block if isinstance(summary_block, dict) else {}

    if n_total > 0 and "latency_ms" in df.columns:
        latencies = sorted(
            float(x)
            for x in pd.to_numeric(df["latency_ms"], errors="coerce")
            .fillna(0.0)
            .tolist()
        )
        mean_latency_ms = round(sum(latencies) / n_total, 3)
        p95_idx = min(n_total - 1, max(0, math.ceil(0.95 * n_total) - 1))
        p95_latency_ms = round(latencies[p95_idx], 3)
        total_latency_s = sum(latencies) / 1000.0
    else:
        mean_latency_ms = float(summary_dict.get("mean_latency_ms", 0.0))
        p95_latency_ms = float(summary_dict.get("p95_latency_ms", 0.0))
        total_latency_s = (mean_latency_ms * n_total) / 1000.0

    prompt_toks = (
        pd.to_numeric(df["prompt_tokens"], errors="coerce").dropna()
        if "prompt_tokens" in df.columns
        else pd.Series(dtype="float64")
    )
    comp_toks = (
        pd.to_numeric(df["completion_tokens"], errors="coerce").dropna()
        if "completion_tokens" in df.columns
        else pd.Series(dtype="float64")
    )

    total_prompt_tokens = int(prompt_toks.sum()) if not prompt_toks.empty else None
    total_completion_tokens = int(comp_toks.sum()) if not comp_toks.empty else None

    tokens_per_second = (
        round(total_completion_tokens / total_latency_s, 3)
        if total_completion_tokens is not None and total_latency_s > 0.0
        else None
    )
    essays_per_minute = (
        round(n_total / (total_latency_s / 60.0), 3)
        if n_total > 0 and total_latency_s > 0.0
        else None
    )
    total_retries = (
        int(pd.to_numeric(df["retries"], errors="coerce").fillna(0).sum())
        if "retries" in df.columns
        else int(summary_dict.get("total_retries", 0))
    )

    raw_rss = summary_dict.get("peak_rss_mb")
    peak_rss_mb = (
        float(raw_rss) if isinstance(raw_rss, (int, float)) else _get_peak_rss_mb()
    )

    return SystemPerformanceSummary(
        mean_latency_ms=mean_latency_ms,
        p95_latency_ms=p95_latency_ms,
        tokens_per_second=tokens_per_second,
        essays_per_minute=essays_per_minute,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_retries=total_retries,
        peak_rss_mb=peak_rss_mb,
        n_failures_logged=len(failures),
    )


def evaluate_run(
    run_dir: Path,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    partition_df: pd.DataFrame | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    write_metrics_json: bool = True,
) -> RunEvaluationArtifact:
    """Evaluate a completed run directory (`valid_only`, stratified bootstrap CI, system perf)."""
    df, failures, manifest = load_run_predictions_with_metadata(
        run_dir, raw_dir=raw_dir, partition_df=partition_df
    )
    run_id = str(manifest.get("run_id") or run_dir.name)
    condition = str(
        manifest.get("condition")
        or (str(df["condition"].iloc[0]) if not df.empty else "unknown")
    )
    partition = str(manifest.get("partition") or "unknown")
    provider_raw = manifest.get("llm_provider")
    model_id_raw = manifest.get("model_id")

    valid_only = evaluate_predictions_dataframe(
        df,
        partition=partition,
        run_id=run_id,
        condition=condition,
        evaluation_scope="valid_only",
        pred_col="predicted_score",
        true_col="score_int",
        prompt_col="prompt_name",
        word_count_col="computed_word_count"
        if "computed_word_count" in df.columns
        else None,
        parse_status_col="parse_status",
        retries_col="retries" if "retries" in df.columns else None,
        include_fairness=True,
    )

    valid_mask = (
        (df["parse_status"] == "ok")
        & df["predicted_score"].notna()
        & df["score_int"].notna()
    )
    valid_df = df.loc[valid_mask]
    bootstrap_ci: StratifiedBootstrapSummary | None = None
    if len(valid_df) >= 2 and n_bootstrap >= 1000:
        bootstrap_ci = stratified_bootstrap_ci(
            valid_df["score_int"].astype(int).to_numpy(),
            valid_df["predicted_score"].astype(int).to_numpy(),
            valid_df["prompt_name"].astype(str).to_numpy(),
            n_bootstrap=n_bootstrap,
            seed=seed,
            stratified_by="prompt_name",
        )

    sys_perf = _compute_system_performance(df, failures, manifest)
    artifact = RunEvaluationArtifact(
        run_id=run_id,
        condition=condition,
        partition=partition,
        manifest_provider=str(provider_raw) if provider_raw is not None else None,
        manifest_model_id=str(model_id_raw) if model_id_raw is not None else None,
        valid_only=valid_only,
        bootstrap_ci=bootstrap_ci,
        system_performance=sys_perf,
    )
    if write_metrics_json:
        _write_json_atomic(
            run_dir / "metrics.json", artifact.model_dump_json(indent=2) + "\n"
        )
    return artifact


def compare_runs(
    run_dirs: Sequence[Path],
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    partition_df: pd.DataFrame | None = None,
    pairs: Sequence[tuple[str, str]] | None = None,
    n_bootstrap: int = 2000,
    n_permutations: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MultiRunComparisonReport:
    """Align runs on `common_valid_intersection` and run Holm-Bonferroni paired comparisons."""
    if len(run_dirs) < 2:
        raise ValueError(
            f"compare_runs requires at least 2 run directories, got {len(run_dirs)}."
        )

    run_ids: list[str] = []
    dfs_by_id: dict[str, pd.DataFrame] = {}
    conditions_by_id: dict[str, str] = {}
    partitions_seen: set[str] = set()

    for run_dir in run_dirs:
        df, _, manifest = load_run_predictions_with_metadata(
            run_dir, raw_dir=raw_dir, partition_df=partition_df
        )
        run_id = str(manifest.get("run_id") or run_dir.name)
        if run_id in dfs_by_id:
            raise ValueError(f"Duplicate run_id {run_id!r} passed to compare_runs.")
        partition = str(manifest.get("partition") or "unknown")
        partitions_seen.add(partition)
        run_ids.append(run_id)
        dfs_by_id[run_id] = df
        conditions_by_id[run_id] = str(manifest.get("condition") or run_id)

    if len(partitions_seen) != 1:
        raise ValueError(
            f"All compared runs must belong to the same partition; found {sorted(partitions_seen)}."
        )
    partition = next(iter(partitions_seen))

    common_ids, aligned_dfs = align_common_valid_intersection(dfs_by_id)
    common_valid_metrics: dict[str, EvaluationMetricsReport] = {}
    for run_id in run_ids:
        aligned_df = aligned_dfs[run_id]
        common_valid_metrics[run_id] = evaluate_predictions_dataframe(
            aligned_df,
            partition=partition,
            run_id=run_id,
            condition=conditions_by_id[run_id],
            evaluation_scope="common_valid_intersection",
            pred_col="predicted_score",
            true_col="score_int",
            prompt_col="prompt_name",
            word_count_col="computed_word_count"
            if "computed_word_count" in aligned_df.columns
            else None,
            parse_status_col="parse_status",
            retries_col="retries" if "retries" in aligned_df.columns else None,
            include_fairness=True,
        )

    eff_pairs = (
        list(pairs)
        if pairs is not None
        else [(run_ids[i], run_ids[i + 1]) for i in range(len(run_ids) - 1)]
    )
    for model_a, model_b in eff_pairs:
        if model_a not in aligned_dfs or model_b not in aligned_dfs:
            raise KeyError(
                f"Comparison pair ({model_a!r}, {model_b!r}) references unknown run_id; "
                f"available={run_ids}."
            )

    raw_comparisons: list[PairedComparisonResult] = []
    for idx, (model_a, model_b) in enumerate(eff_pairs):
        res = paired_model_comparison(
            aligned_dfs[model_a],
            aligned_dfs[model_b],
            model_a=model_a,
            model_b=model_b,
            comparison_name=f"{model_b}_vs_{model_a}",
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed + idx,
        )
        raw_comparisons.append(res)

    adjusted_comparisons = (
        compare_model_sequence(raw_comparisons, alpha=alpha) if raw_comparisons else []
    )
    return MultiRunComparisonReport(
        partition=partition,
        common_valid_count=len(common_ids),
        run_ids=run_ids,
        common_valid_metrics=common_valid_metrics,
        paired_comparisons=adjusted_comparisons,
    )


async def run_pilot_scoring(
    *,
    run_id: str,
    condition: ConditionName,
    partition: PartitionName = "official_public_val",
    allow_private_test: bool = False,
    frozen_config_tag: str | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    rubric_path: Path = DEFAULT_RUBRIC_OUT,
    sources_path: Path = DEFAULT_SOURCES_OUT,
    anchors_path: Path = DEFAULT_SPLITS_DIR / "anchors.json",
    pilot_subset_path: Path | None = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    client: LLMClient | None = None,
    settings: LLMSettings | None = None,
    partition_df: pd.DataFrame | None = None,
    train_df: pd.DataFrame | None = None,
    concurrency: int | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> RunEvaluationArtifact:
    """Execute deterministic scoring + evaluation with fail-closed quarantine & verification gates."""
    # Gate 1: Fail-closed Private Test quarantine BEFORE loading data or contacting LLM.
    validate_partition_access(
        partition,
        allow_private_test=allow_private_test,
        frozen_config_tag=frozen_config_tag,
    )
    if condition not in ALL_CONDITIONS:
        raise ValueError(
            f"Unsupported condition {condition!r}; expected one of {ALL_CONDITIONS}."
        )

    # Gate 2: Load official rubric & human-verified source texts.
    rubric = load_rubric(rubric_path)
    source_texts = load_source_texts(sources_path, require_verified=True)

    part_df = (
        partition_df.copy()
        if partition_df is not None
        else load_partition(partition, raw_dir=raw_dir)
    )
    if pilot_subset_path is not None:
        pilot_ids = PublicPilotIds.model_validate_json(
            pilot_subset_path.read_text(encoding="utf-8")
        )
        keep_ids = set(pilot_ids.essay_ids)
        part_df = part_df.loc[
            part_df["essay_id"].astype(str).isin(keep_ids)
        ].reset_index(drop=True)

    anchors_by_prompt: dict[str, list[AnchorPromptExample]] | None = None
    anchors_sha256: str | None = None
    if condition in ("E3", "E4", "E5"):
        anchors_manifest = AnchorsManifest.model_validate_json(
            anchors_path.read_text(encoding="utf-8")
        )
        eff_train_df = (
            train_df.copy()
            if train_df is not None
            else load_partition("official_train", raw_dir=raw_dir)
        )
        anchors_by_prompt = resolve_anchor_examples(anchors_manifest, eff_train_df)
        anchors_sha256 = hashlib_sha256_json(anchors_manifest.model_dump())

    model_inputs = dataframe_to_model_inputs(part_df)
    items: list[ScoringItem] = []
    for idx, model_in in enumerate(model_inputs):
        row = part_df.iloc[idx]
        raw_score = (
            row["score_int"] if "score_int" in part_df.columns else row.get("score")
        )
        human_score = int(raw_score) if pd.notna(raw_score) else None
        base_id = str(row.get("base_essay_id") or model_in.essay_id)
        items.append(
            ScoringItem(
                essay=model_in,
                base_essay_id=base_id,
                human_score=human_score,
            )
        )

    async def _run_with_client(active_client: LLMClient) -> None:
        scorer = AsyncEssayScorer(active_client, max_parse_retries=2)
        await scorer.score_batch(
            items,
            run_id=run_id,
            condition=condition,
            partition=partition,
            rubric=rubric,
            source_texts=source_texts,
            anchors_by_prompt=anchors_by_prompt,
            anchors_sha256=anchors_sha256,
            runs_dir=runs_dir,
            concurrency=concurrency,
        )

    if client is not None:
        await _run_with_client(client)
    else:
        async with LLMClient.from_settings(settings) as managed_client:
            await _run_with_client(managed_client)

    return evaluate_run(
        runs_dir / run_id,
        raw_dir=raw_dir,
        partition_df=part_df,
        n_bootstrap=n_bootstrap,
        seed=seed,
        write_metrics_json=True,
    )


def _parse_pairs(raw_pairs: Sequence[str] | None) -> list[tuple[str, str]] | None:
    if not raw_pairs:
        return None
    parsed: list[tuple[str, str]] = []
    for item in raw_pairs:
        if ":" not in item:
            raise ValueError(f"Invalid --pair {item!r}; expected format 'RUN_A:RUN_B'.")
        a, b = item.split(":", 1)
        parsed.append((a.strip(), b.strip()))
    return parsed


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `python -m llm_aes.evaluation.evaluate`."""
    parser = argparse.ArgumentParser(
        description="Evaluate, compare, or run quarantined ASAP 2.0 AES experiments."
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    eval_p = subparsers.add_parser("evaluate", help="Evaluate one completed run dir.")
    eval_p.add_argument("--run-dir", type=Path, required=True)
    eval_p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    eval_p.add_argument("--n-bootstrap", type=int, default=2000)
    eval_p.add_argument("--seed", type=int, default=42)
    eval_p.add_argument("--no-write", action="store_true")

    cmp_p = subparsers.add_parser(
        "compare", help="Compare multiple runs on common_valid_intersection."
    )
    cmp_p.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    cmp_p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    cmp_p.add_argument("--pair", action="append", dest="pairs", default=None)
    cmp_p.add_argument("--n-bootstrap", type=int, default=2000)
    cmp_p.add_argument("--n-permutations", type=int, default=2000)
    cmp_p.add_argument("--seed", type=int, default=42)
    cmp_p.add_argument("--alpha", type=float, default=0.05)
    cmp_p.add_argument("--out", type=Path, default=None)

    pilot_p = subparsers.add_parser(
        "pilot",
        help="Run scoring + evaluation on Public Validation (or frozen Private Test).",
    )
    pilot_p.add_argument("--run-id", type=str, required=True)
    pilot_p.add_argument(
        "--condition", type=str, choices=list(ALL_CONDITIONS), required=True
    )
    pilot_p.add_argument(
        "--partition",
        type=str,
        choices=list(_VALID_PARTITIONS),
        default="official_public_val",
    )
    pilot_p.add_argument("--pilot-subset-path", type=Path, default=None)
    pilot_p.add_argument("--allow-private-test", action="store_true")
    pilot_p.add_argument("--frozen-config-tag", type=str, default=None)
    pilot_p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    pilot_p.add_argument("--rubric-path", type=Path, default=DEFAULT_RUBRIC_OUT)
    pilot_p.add_argument("--sources-path", type=Path, default=DEFAULT_SOURCES_OUT)
    pilot_p.add_argument(
        "--anchors-path", type=Path, default=DEFAULT_SPLITS_DIR / "anchors.json"
    )
    pilot_p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    pilot_p.add_argument("--concurrency", type=int, default=None)
    pilot_p.add_argument("--n-bootstrap", type=int, default=2000)
    pilot_p.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand == "evaluate":
        artifact = evaluate_run(
            args.run_dir,
            raw_dir=args.raw_dir,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            write_metrics_json=not args.no_write,
        )
        print(artifact.model_dump_json(indent=2))
    elif args.subcommand == "compare":
        report = compare_runs(
            args.run_dirs,
            raw_dir=args.raw_dir,
            pairs=_parse_pairs(args.pairs),
            n_bootstrap=args.n_bootstrap,
            n_permutations=args.n_permutations,
            seed=args.seed,
            alpha=args.alpha,
        )
        payload = report.model_dump_json(indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(args.out, payload + "\n")
        print(payload)
    elif args.subcommand == "pilot":
        artifact = asyncio.run(
            run_pilot_scoring(
                run_id=args.run_id,
                condition=cast(ConditionName, args.condition),
                partition=cast(PartitionName, args.partition),
                allow_private_test=bool(args.allow_private_test),
                frozen_config_tag=args.frozen_config_tag,
                raw_dir=args.raw_dir,
                rubric_path=args.rubric_path,
                sources_path=args.sources_path,
                anchors_path=args.anchors_path,
                pilot_subset_path=args.pilot_subset_path,
                runs_dir=args.runs_dir,
                concurrency=args.concurrency,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )
        )
        print(artifact.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
