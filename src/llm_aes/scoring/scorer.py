"""Async batch scoring engine with bounded retries, atomic JSONL checkpointing & manifest (`ADR-001`, `ADR-005`, `ADR-006`)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from llm_aes.core.llm_client import LLMClient
from llm_aes.data.extract_resources import (
    PromptSourceText,
    RubricDocument,
    SourceTextsBundle,
)
from llm_aes.data.loader import EssayModelInput, PartitionName
from llm_aes.scoring.parser import ParseStatus, parse_structured_output
from llm_aes.scoring.prompts import (
    AnchorPromptExample,
    build_scoring_prompt,
    get_template_sha256,
)
from llm_aes.scoring.schemas import ConditionName

DEFAULT_RUNS_DIR = Path("outputs/runs")


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _get_peak_rss_mb() -> float | None:
    try:
        max_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    # On Linux ru_maxrss is KiB; on macOS it is bytes.
    if sys.platform == "darwin":
        return round(max_rss / (1024.0 * 1024.0), 2)
    return round(max_rss / 1024.0, 2)


def _read_git_state() -> tuple[str | None, bool | None]:
    try:
        commit_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if commit_proc.returncode != 0:
            return None, None
        commit = commit_proc.stdout.strip() or None
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        dirty = (
            bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        )
        return commit, dirty
    except Exception:
        return None, None


class ScoringItem(BaseModel):
    """Single essay scheduled for scoring (`human_score` is never added to prompts)."""

    model_config = ConfigDict(frozen=True)

    essay: EssayModelInput
    base_essay_id: str
    human_score: int | None = Field(default=None, ge=1, le=6)


class PredictionRecord(BaseModel):
    """Per-essay JSONL checkpoint record written to `outputs/runs/<run_id>/predictions.jsonl`."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    condition: ConditionName
    essay_id: str
    base_essay_id: str
    prompt_name: str
    human_score: int | None = None
    predicted_score: int | None = None
    holistic_score: int | None = None
    parse_status: ParseStatus
    finish_reason: str | None = None
    raw_output: str = ""
    parsed_payload: dict[str, Any] | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retries: int = Field(default=0, ge=0, le=2)
    prompt_sha256: str
    timestamp_utc: str


class FailureRecord(BaseModel):
    """Audit failure record written to `outputs/runs/<run_id>/failures.jsonl` (`ADR-005`)."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    essay_id: str
    prompt_name: str
    condition: ConditionName
    retries: int = Field(ge=0, le=2)
    finish_reason: str | None = None
    error_type: str
    error_message: str
    raw_output: str = ""
    timestamp_utc: str


class RunSummary(BaseModel):
    """Transparent reliability and latency summary exposing all failures (`ADR-005`)."""

    model_config = ConfigDict(frozen=True)

    n_total: int = Field(ge=0)
    n_valid: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    scoring_success_rate: float = Field(ge=0.0, le=1.0)
    failure_rate: float = Field(ge=0.0, le=1.0)
    first_try_json_validity_rate: float = Field(ge=0.0, le=1.0)
    total_retries: int = Field(ge=0)
    mean_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    total_prompt_tokens: int | None = None
    total_completion_tokens: int | None = None
    peak_rss_mb: float | None = None


class RunManifest(BaseModel):
    """Immutable run audit manifest saved at `outputs/runs/<run_id>/manifest.json`."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    run_id: str
    created_at_utc: str
    updated_at_utc: str
    git_commit: str | None = None
    dirty_tree: bool | None = None
    condition: ConditionName
    partition: PartitionName | str
    llm_provider: str
    model_id: str | None = None
    quantization: str | None = None
    context_length: int
    base_url: str
    inference_config: dict[str, Any]
    rubric_sha256: str
    source_texts_sha256: str | None = None
    anchors_sha256: str | None = None
    prompt_template_sha256: str
    summary: RunSummary


def compute_run_summary(records: Sequence[PredictionRecord]) -> RunSummary:
    """Compute exact `scoring_success_rate`, `failure_rate`, and latency statistics."""
    n_total = len(records)
    if n_total == 0:
        return RunSummary(
            n_total=0,
            n_valid=0,
            n_failed=0,
            scoring_success_rate=0.0,
            failure_rate=0.0,
            first_try_json_validity_rate=0.0,
            total_retries=0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
            peak_rss_mb=_get_peak_rss_mb(),
        )

    n_valid = sum(1 for r in records if r.parse_status == "ok")
    n_failed = n_total - n_valid
    n_first_try = sum(1 for r in records if r.parse_status == "ok" and r.retries == 0)
    latencies = sorted(r.latency_ms for r in records)
    p95_idx = min(n_total - 1, max(0, math.ceil(0.95 * n_total) - 1))

    prompt_toks = [r.prompt_tokens for r in records if r.prompt_tokens is not None]
    completion_toks = [
        r.completion_tokens for r in records if r.completion_tokens is not None
    ]

    return RunSummary(
        n_total=n_total,
        n_valid=n_valid,
        n_failed=n_failed,
        scoring_success_rate=round(n_valid / n_total, 6),
        failure_rate=round(n_failed / n_total, 6),
        first_try_json_validity_rate=round(n_first_try / n_total, 6),
        total_retries=sum(r.retries for r in records),
        mean_latency_ms=round(sum(latencies) / n_total, 3),
        p95_latency_ms=round(latencies[p95_idx], 3),
        total_prompt_tokens=sum(prompt_toks) if prompt_toks else None,
        total_completion_tokens=sum(completion_toks) if completion_toks else None,
        peak_rss_mb=_get_peak_rss_mb(),
    )


def _load_existing_predictions(
    predictions_path: Path,
    *,
    expected_run_id: str,
) -> list[PredictionRecord]:
    """Read already-checkpointed records cleanly, tolerating any truncated final line."""
    if not predictions_path.exists():
        return []
    records_by_id: dict[str, PredictionRecord] = {}
    raw_lines = predictions_path.read_text(encoding="utf-8").splitlines()
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = PredictionRecord.model_validate_json(stripped)
        except Exception:
            # Tolerate partial final line if process terminated mid-line previously.
            continue
        if rec.run_id != expected_run_id:
            raise ValueError(
                f"Checkpoint `run_id` mismatch in {predictions_path}: expected {expected_run_id!r}, found {rec.run_id!r}."
            )
        records_by_id[rec.essay_id] = rec
    return list(records_by_id.values())


def _append_jsonl_atomic(path: Path, line_payload: str) -> None:
    """Append a single JSONL line and fsync to guarantee durable checkpointing."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line_payload + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_json_atomic(path: Path, payload: str) -> None:
    """Atomically write JSON file via temp-file fsync + `os.replace`."""
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _bundle_sha256(source_texts: SourceTextsBundle | None) -> str | None:
    if source_texts is None:
        return None
    digest_map = {
        name: source_texts.prompts[name].sha256 for name in sorted(source_texts.prompts)
    }
    return hashlib_sha256_json(digest_map)


def hashlib_sha256_json(obj: Any) -> str:
    """Compute canonical UTF-8 SHA-256 hex digest for JSON-serializable metadata."""
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AsyncEssayScorer:
    """Async AES scoring engine implementing `ADR-001`, `ADR-005`, and `ADR-006`."""

    def __init__(
        self,
        client: LLMClient,
        *,
        max_parse_retries: int = 2,
        retry_backoff_base_s: float = 0.0,
        enforce_context_budget: bool = True,
    ) -> None:
        if not 0 <= max_parse_retries <= 2:
            raise ValueError(
                f"`max_parse_retries` must be in [0, 2] per ADR-005, got {max_parse_retries}"
            )
        self.client = client
        self.max_parse_retries = max_parse_retries
        self.retry_backoff_base_s = retry_backoff_base_s
        self.enforce_context_budget = enforce_context_budget

    async def score_one(
        self,
        item: ScoringItem,
        *,
        run_id: str,
        condition: ConditionName,
        rubric: RubricDocument,
        source_text: PromptSourceText | None = None,
        anchors: Sequence[AnchorPromptExample] | None = None,
    ) -> tuple[PredictionRecord, FailureRecord | None]:
        """Score a single essay deterministically with `<= 2` retries; null score on persistent failure."""
        built = build_scoring_prompt(
            condition,
            essay=item.essay,
            rubric=rubric,
            source_text=source_text,
            anchors=anchors,
            max_model_len=self.client.settings.max_model_len,
            max_output_tokens=self.client.settings.max_tokens,
            enforce_context_budget=self.enforce_context_budget,
        )

        last_raw = ""
        last_finish_reason: str | None = None
        last_error_type = "UnknownError"
        last_error_message = "Scoring failed without diagnostic message."
        total_latency_ms = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        has_token_usage = False

        for attempt in range(self.max_parse_retries + 1):
            try:
                response = await self.client.complete(
                    built.messages,
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=self.client.settings.max_tokens,
                    seed=self.client.settings.seed,
                    response_format=built.response_format,
                )
            except Exception as exc:
                last_error_type = type(exc).__name__
                last_error_message = str(exc)
            else:
                last_raw = response.raw_output
                last_finish_reason = response.finish_reason
                total_latency_ms += response.latency_ms
                if response.usage.prompt_tokens is not None:
                    total_prompt_tokens += response.usage.prompt_tokens
                    has_token_usage = True
                if response.usage.completion_tokens is not None:
                    total_completion_tokens += response.usage.completion_tokens
                    has_token_usage = True

                parsed = parse_structured_output(last_raw, condition)
                if parsed.ok and parsed.holistic_score is not None:
                    ts = _utc_now_iso()
                    rec = PredictionRecord(
                        run_id=run_id,
                        condition=condition,
                        essay_id=item.essay.essay_id,
                        base_essay_id=item.base_essay_id,
                        prompt_name=item.essay.prompt_name,
                        human_score=item.human_score,
                        predicted_score=parsed.holistic_score,
                        holistic_score=parsed.holistic_score,
                        parse_status="ok",
                        finish_reason=last_finish_reason,
                        raw_output=last_raw,
                        parsed_payload=parsed.parsed_payload,
                        latency_ms=round(total_latency_ms, 3),
                        prompt_tokens=total_prompt_tokens if has_token_usage else None,
                        completion_tokens=(
                            total_completion_tokens if has_token_usage else None
                        ),
                        retries=attempt,
                        prompt_sha256=built.prompt_sha256,
                        timestamp_utc=ts,
                    )
                    return rec, None

                last_error_type = parsed.error_type or "ValidationError"
                last_error_message = parsed.error_message or "Structured parse failed."

            if attempt < self.max_parse_retries and self.retry_backoff_base_s > 0.0:
                await asyncio.sleep(self.retry_backoff_base_s * (2**attempt))

        ts_fail = _utc_now_iso()
        failed_pred = PredictionRecord(
            run_id=run_id,
            condition=condition,
            essay_id=item.essay.essay_id,
            base_essay_id=item.base_essay_id,
            prompt_name=item.essay.prompt_name,
            human_score=item.human_score,
            predicted_score=None,
            holistic_score=None,
            parse_status="failed",
            finish_reason=last_finish_reason,
            raw_output=last_raw,
            parsed_payload=None,
            latency_ms=round(total_latency_ms, 3),
            prompt_tokens=total_prompt_tokens if has_token_usage else None,
            completion_tokens=total_completion_tokens if has_token_usage else None,
            retries=self.max_parse_retries,
            prompt_sha256=built.prompt_sha256,
            timestamp_utc=ts_fail,
        )
        failure_record = FailureRecord(
            run_id=run_id,
            essay_id=item.essay.essay_id,
            prompt_name=item.essay.prompt_name,
            condition=condition,
            retries=self.max_parse_retries,
            finish_reason=last_finish_reason,
            error_type=last_error_type,
            error_message=last_error_message,
            raw_output=last_raw,
            timestamp_utc=ts_fail,
        )
        return failed_pred, failure_record

    async def score_batch(
        self,
        items: Sequence[ScoringItem],
        *,
        run_id: str,
        condition: ConditionName,
        partition: PartitionName | str,
        rubric: RubricDocument,
        source_texts: SourceTextsBundle | None = None,
        anchors_by_prompt: dict[str, list[AnchorPromptExample]] | None = None,
        anchors_sha256: str | None = None,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        concurrency: int | None = None,
    ) -> RunManifest:
        """Score a batch concurrently with atomic JSONL checkpoint/resume and write `manifest.json`."""
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = run_dir / "predictions.jsonl"
        failures_path = run_dir / "failures.jsonl"
        manifest_path = run_dir / "manifest.json"

        # Ensure failures.jsonl always exists even on 100% success runs for clean audit tooling.
        if not failures_path.exists():
            failures_path.touch()

        existing_records = _load_existing_predictions(
            predictions_path, expected_run_id=run_id
        )
        # Heal any truncated/corrupted trailing line before appending new JSONL records.
        if predictions_path.exists():
            healed = (
                "\n".join(rec.model_dump_json() for rec in existing_records) + "\n"
                if existing_records
                else ""
            )
            _write_json_atomic(predictions_path, healed)
        seen_essay_ids: set[str] = {rec.essay_id for rec in existing_records}

        pending_items: list[ScoringItem] = []
        for item in items:
            if item.essay.essay_id in seen_essay_ids:
                continue
            seen_essay_ids.add(item.essay.essay_id)
            pending_items.append(item)

        # Preserve pre-existing created_at_utc when resuming an interrupted run.
        created_at_utc = _utc_now_iso()
        if manifest_path.exists():
            with contextlib.suppress(Exception):
                prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(prev_manifest.get("created_at_utc"), str):
                    created_at_utc = prev_manifest["created_at_utc"]

        eff_concurrency = max(1, concurrency or self.client.settings.concurrency)
        semaphore = asyncio.Semaphore(eff_concurrency)
        write_lock = asyncio.Lock()

        async def _process_item(item: ScoringItem) -> None:
            prompt_name = item.essay.prompt_name
            source_obj = (
                source_texts.prompts.get(prompt_name)
                if source_texts is not None
                else None
            )
            prompt_anchors = (
                anchors_by_prompt.get(prompt_name)
                if anchors_by_prompt is not None
                else None
            )
            async with semaphore:
                pred, fail = await self.score_one(
                    item,
                    run_id=run_id,
                    condition=condition,
                    rubric=rubric,
                    source_text=source_obj,
                    anchors=prompt_anchors,
                )
            async with write_lock:
                _append_jsonl_atomic(predictions_path, pred.model_dump_json())
                if fail is not None:
                    _append_jsonl_atomic(failures_path, fail.model_dump_json())

        tasks = [asyncio.create_task(_process_item(item)) for item in pending_items]
        if tasks:
            await asyncio.gather(*tasks)

        all_records = _load_existing_predictions(
            predictions_path, expected_run_id=run_id
        )
        summary = compute_run_summary(all_records)
        runtime_meta = self.client.settings.to_manifest_metadata()
        git_commit, dirty_tree = _read_git_state()

        manifest = RunManifest(
            run_id=run_id,
            created_at_utc=created_at_utc,
            updated_at_utc=_utc_now_iso(),
            git_commit=git_commit,
            dirty_tree=dirty_tree,
            condition=condition,
            partition=partition,
            llm_provider=str(runtime_meta["llm_provider"]),
            model_id=runtime_meta["model_id"],
            quantization=runtime_meta["quantization"],
            context_length=int(runtime_meta["context_length"]),
            base_url=str(runtime_meta["base_url"]),
            inference_config=dict(runtime_meta["inference_config"]),
            rubric_sha256=rubric.sha256,
            source_texts_sha256=_bundle_sha256(source_texts),
            anchors_sha256=anchors_sha256,
            prompt_template_sha256=get_template_sha256(condition),
            summary=summary,
        )
        _write_json_atomic(manifest_path, manifest.model_dump_json(indent=2) + "\n")
        return manifest
