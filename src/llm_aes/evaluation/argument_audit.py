"""Automated verification audit and human IAA tooling for `E5` Argument Mining (`AC-13`, `T4.4a`).

Epistemic note:
    - Automated verification checks extracted `ArgumentAnalysis` items against student
      essays and human-verified source texts (`data/processed/source_texts.json`).
    - Human audit sampling (`T4.4a`) generates a `PENDING_PILOT` template with null
      ratings (`None`); human ratings are NEVER fabricated.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import cohen_kappa_score

from llm_aes.argument_mining.schemas import ArgumentAnalysis
from llm_aes.argument_mining.verifier import (
    ArgumentVerificationReport,
    verify_argument_analysis,
)
from llm_aes.data.extract_resources import SourceTextsBundle
from llm_aes.data.loader import DEFAULT_RAW_DIR, load_raw_dataset
from llm_aes.scoring.scorer import PredictionRecord

MetricLevel = Literal["nominal", "ordinal"]

DEFAULT_AUDIT_SAMPLE_MIN = 100
DEFAULT_AUDIT_SAMPLE_MAX = 150


class ArgumentComponentCoverage(BaseModel):
    """Coverage rates of extracted `ArgumentAnalysis` components across valid essays."""

    model_config = ConfigDict(frozen=True)

    central_claim_rate: float = Field(ge=0.0, le=1.0)
    supporting_claims_rate: float = Field(ge=0.0, le=1.0)
    source_evidence_rate: float = Field(ge=0.0, le=1.0)
    reasoning_links_rate: float = Field(ge=0.0, le=1.0)
    counterclaims_present_rate: float = Field(ge=0.0, le=1.0)
    structural_completeness_rate: float = Field(ge=0.0, le=1.0)


class PromptArgumentAuditSummary(BaseModel):
    """Per-prompt automated grounding summary for `E5` predictions."""

    model_config = ConfigDict(frozen=True)

    prompt_name: str
    n_total: int = Field(ge=0)
    n_valid: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    mean_essay_quote_match_rate: float = Field(ge=0.0, le=1.0)
    mean_source_evidence_match_rate: float = Field(ge=0.0, le=1.0)
    mean_label_consistency_rate: float = Field(ge=0.0, le=1.0)


class ArgumentAuditReport(BaseModel):
    """Run-level automated grounding & coverage audit report for `E5` (`AC-13`, `ADR-005`)."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    audit_stage: str = "AUTOMATED_VERIFICATION"
    n_total: int = Field(ge=0)
    n_valid: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    scoring_success_rate: float = Field(ge=0.0, le=1.0)
    failure_rate: float = Field(ge=0.0, le=1.0)
    component_coverage: ArgumentComponentCoverage
    mean_essay_quote_match_rate: float = Field(ge=0.0, le=1.0)
    pooled_essay_quote_match_rate: float = Field(ge=0.0, le=1.0)
    meets_95pct_quote_target: bool
    mean_source_evidence_match_rate: float = Field(ge=0.0, le=1.0)
    mean_label_consistency_rate: float = Field(ge=0.0, le=1.0)
    per_prompt: dict[str, PromptArgumentAuditSummary]


class HumanAuditSampleItem(BaseModel):
    """Single stratified essay item awaiting independent second-rater audit (`T4.4a`)."""

    model_config = ConfigDict(frozen=True)

    essay_id: str
    prompt_name: str
    human_score: int | None = None
    holistic_score: int | None = None
    prompt_essay_text: str
    argument_analysis: dict[str, Any]
    rater_1_quality_rating: int | None = None
    rater_2_quality_rating: int | None = None
    rater_2_notes: str = ""


class HumanAuditTemplate(BaseModel):
    """`PENDING_PILOT` template for human argument-mining quality audit (`T4.4a`)."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    status: Literal["PENDING_PILOT"] = "PENDING_PILOT"
    seed: int
    target_size: int = Field(ge=1)
    actual_size: int = Field(ge=0)
    items: list[HumanAuditSampleItem]


class IAAReport(BaseModel):
    """Inter-annotator agreement report across two raters (`T4.4a`, `AC-13`)."""

    model_config = ConfigDict(frozen=True)

    n_items: int = Field(ge=1)
    metric_level: MetricLevel
    percent_agreement: float = Field(ge=0.0, le=1.0)
    cohen_kappa: float
    cohen_kappa_quadratic: float | None = None
    krippendorff_alpha: float


def _load_predictions_jsonl(predictions_path: Path) -> list[PredictionRecord]:
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions.jsonl: {predictions_path}")
    records: list[PredictionRecord] = []
    for line_num, raw_line in enumerate(
        predictions_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            records.append(PredictionRecord.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(
                f"Invalid PredictionRecord at {predictions_path}:{line_num}: {exc}"
            ) from exc
    return records


def _resolve_run_id(run_dir: Path, records: Sequence[PredictionRecord]) -> str:
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest_data, dict) and isinstance(
                manifest_data.get("run_id"), str
            ):
                return str(manifest_data["run_id"])
        except Exception:
            pass
    if records:
        return records[0].run_id
    return run_dir.name


def audit_e5_predictions(
    run_dir: Path,
    *,
    source_texts: SourceTextsBundle,
    essay_texts_by_id: Mapping[str, str] | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> ArgumentAuditReport:
    """Verify `E5` `predictions.jsonl` grounding against student essays and verified source texts.

    Exposes `n_failed`, `scoring_success_rate`, and `failure_rate` transparently (`ADR-005`),
    evaluating coverage and quote/source match rates over valid (`parse_status == "ok"`) rows.
    """
    records = _load_predictions_jsonl(run_dir / "predictions.jsonl")
    run_id = _resolve_run_id(run_dir, records)

    if essay_texts_by_id is None:
        raw_df = load_raw_dataset(raw_dir=raw_dir, verify_counts=True)
        resolved_essays: Mapping[str, str] = {
            str(eid): str(text)
            for eid, text in zip(
                raw_df["essay_id"], raw_df["prompt_essay_text"], strict=True
            )
        }
    else:
        resolved_essays = essay_texts_by_id

    n_total = len(records)
    n_valid = 0
    n_failed = 0

    central_claim_hits = 0
    supporting_claims_hits = 0
    source_evidence_hits = 0
    reasoning_links_hits = 0
    counterclaims_present_hits = 0
    structural_complete_hits = 0

    all_reports: list[ArgumentVerificationReport] = []
    prompt_totals: dict[str, int] = defaultdict(int)
    prompt_valids: dict[str, int] = defaultdict(int)
    prompt_faileds: dict[str, int] = defaultdict(int)
    prompt_reports: dict[str, list[ArgumentVerificationReport]] = defaultdict(list)

    for rec in records:
        prompt_totals[rec.prompt_name] += 1
        if rec.parse_status != "ok":
            n_failed += 1
            prompt_faileds[rec.prompt_name] += 1
            continue

        if rec.parsed_payload is None or "argument_analysis" not in rec.parsed_payload:
            raise ValueError(
                f"Valid E5 record {rec.essay_id!r} in run {run_id!r} lacks `parsed_payload['argument_analysis']`."
            )
        if rec.essay_id not in resolved_essays:
            raise KeyError(f"Essay {rec.essay_id!r} not found in `essay_texts_by_id`.")
        if rec.prompt_name not in source_texts.prompts:
            raise KeyError(
                f"Prompt {rec.prompt_name!r} not found in `source_texts.prompts`."
            )

        analysis = ArgumentAnalysis.model_validate(
            rec.parsed_payload["argument_analysis"]
        )
        ver_report = verify_argument_analysis(
            analysis,
            prompt_essay_text=resolved_essays[rec.essay_id],
            source_text=source_texts.prompts[rec.prompt_name],
            essay_id=rec.essay_id,
            require_verified_source=True,
        )

        n_valid += 1
        prompt_valids[rec.prompt_name] += 1
        all_reports.append(ver_report)
        prompt_reports[rec.prompt_name].append(ver_report)

        if analysis.central_claim.summary.strip():
            central_claim_hits += 1
        if len(analysis.supporting_claims) > 0:
            supporting_claims_hits += 1
        if len(analysis.source_evidence) > 0:
            source_evidence_hits += 1
        if len(analysis.reasoning_links) > 0:
            reasoning_links_hits += 1
        if analysis.counterclaims_and_rebuttal.status != "absent":
            counterclaims_present_hits += 1
        if ver_report.structural_completeness:
            structural_complete_hits += 1

    scoring_success_rate = round(n_valid / n_total, 6) if n_total > 0 else 0.0
    failure_rate = round(n_failed / n_total, 6) if n_total > 0 else 0.0

    if n_valid > 0:
        coverage = ArgumentComponentCoverage(
            central_claim_rate=round(central_claim_hits / n_valid, 6),
            supporting_claims_rate=round(supporting_claims_hits / n_valid, 6),
            source_evidence_rate=round(source_evidence_hits / n_valid, 6),
            reasoning_links_rate=round(reasoning_links_hits / n_valid, 6),
            counterclaims_present_rate=round(counterclaims_present_hits / n_valid, 6),
            structural_completeness_rate=round(structural_complete_hits / n_valid, 6),
        )
        mean_essay_q = round(
            sum(r.essay_quote_match_rate for r in all_reports) / n_valid, 6
        )
        total_quotes = sum(r.essay_quote_count for r in all_reports)
        total_matched_quotes = sum(r.essay_quote_matched_count for r in all_reports)
        pooled_essay_q = (
            round(total_matched_quotes / total_quotes, 6) if total_quotes > 0 else 0.0
        )
        mean_src_match = round(
            sum(r.source_evidence_match_rate for r in all_reports) / n_valid, 6
        )
        mean_lbl_cons = round(
            sum(r.label_consistency_rate for r in all_reports) / n_valid, 6
        )
    else:
        coverage = ArgumentComponentCoverage(
            central_claim_rate=0.0,
            supporting_claims_rate=0.0,
            source_evidence_rate=0.0,
            reasoning_links_rate=0.0,
            counterclaims_present_rate=0.0,
            structural_completeness_rate=0.0,
        )
        mean_essay_q = 0.0
        pooled_essay_q = 0.0
        mean_src_match = 0.0
        mean_lbl_cons = 0.0

    per_prompt: dict[str, PromptArgumentAuditSummary] = {}
    for prompt_name in sorted(prompt_totals):
        p_valid = prompt_valids[prompt_name]
        p_reports = prompt_reports[prompt_name]
        per_prompt[prompt_name] = PromptArgumentAuditSummary(
            prompt_name=prompt_name,
            n_total=prompt_totals[prompt_name],
            n_valid=p_valid,
            n_failed=prompt_faileds[prompt_name],
            mean_essay_quote_match_rate=(
                round(sum(r.essay_quote_match_rate for r in p_reports) / p_valid, 6)
                if p_valid > 0
                else 0.0
            ),
            mean_source_evidence_match_rate=(
                round(sum(r.source_evidence_match_rate for r in p_reports) / p_valid, 6)
                if p_valid > 0
                else 0.0
            ),
            mean_label_consistency_rate=(
                round(sum(r.label_consistency_rate for r in p_reports) / p_valid, 6)
                if p_valid > 0
                else 0.0
            ),
        )

    return ArgumentAuditReport(
        run_id=run_id,
        n_total=n_total,
        n_valid=n_valid,
        n_failed=n_failed,
        scoring_success_rate=scoring_success_rate,
        failure_rate=failure_rate,
        component_coverage=coverage,
        mean_essay_quote_match_rate=mean_essay_q,
        pooled_essay_quote_match_rate=pooled_essay_q,
        meets_95pct_quote_target=(n_valid > 0 and pooled_essay_q >= 0.95),
        mean_source_evidence_match_rate=mean_src_match,
        mean_label_consistency_rate=mean_lbl_cons,
        per_prompt=per_prompt,
    )


def _allocate_stratified_quotas(
    strata_sizes: Mapping[tuple[str, int], int],
    sample_size: int,
) -> dict[tuple[str, int], int]:
    """Allocate deterministic proportional quotas summing to `sample_size`."""
    total_available = sum(strata_sizes.values())
    if sample_size > total_available:
        raise ValueError(
            f"Requested sample_size={sample_size} exceeds available valid records ({total_available})."
        )
    keys = sorted(strata_sizes.keys())
    quotas: dict[tuple[str, int], int] = {}
    remainders: list[tuple[float, tuple[str, int]]] = []

    min_per_stratum = 1 if sample_size >= len(keys) else 0
    for key in keys:
        size = strata_sizes[key]
        exact = (size / total_available) * sample_size
        base_q = max(min_per_stratum, int(exact))
        base_q = min(base_q, size)
        quotas[key] = base_q
        remainders.append((exact - int(exact), key))

    while sum(quotas.values()) > sample_size:
        reducible = sorted(
            ((quotas[k], k) for k in keys if quotas[k] > min_per_stratum),
            reverse=True,
        )
        if not reducible:
            break
        _, drop_key = reducible[0]
        quotas[drop_key] -= 1

    if sum(quotas.values()) < sample_size:
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _, add_key in remainders:
            if sum(quotas.values()) >= sample_size:
                break
            if quotas[add_key] < strata_sizes[add_key]:
                quotas[add_key] += 1

    # Second pass if rounding/capping left any deficit
    if sum(quotas.values()) < sample_size:
        for key in keys:
            while (
                quotas[key] < strata_sizes[key] and sum(quotas.values()) < sample_size
            ):
                quotas[key] += 1

    return quotas


def generate_human_audit_sample(
    predictions: Sequence[PredictionRecord],
    essay_texts_by_id: Mapping[str, str],
    *,
    sample_size: int = 120,
    seed: int = 42,
    allow_small_sample: bool = False,
) -> HumanAuditTemplate:
    """Draw a deterministic stratified sample (`100`-`150`) of valid `E5` outputs for human audit (`T4.4a`).

    Only `parse_status == "ok"` predictions are eligible. Ratings remain `None` (`PENDING_PILOT`).
    """
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}")
    if not allow_small_sample and not (
        DEFAULT_AUDIT_SAMPLE_MIN <= sample_size <= DEFAULT_AUDIT_SAMPLE_MAX
    ):
        raise ValueError(
            f"Human audit sample_size must be in [{DEFAULT_AUDIT_SAMPLE_MIN}, {DEFAULT_AUDIT_SAMPLE_MAX}] "
            f"(got {sample_size}); pass `allow_small_sample=True` only for unit tests."
        )

    valid_records = sorted(
        (
            rec
            for rec in predictions
            if rec.parse_status == "ok"
            and rec.parsed_payload is not None
            and "argument_analysis" in rec.parsed_payload
        ),
        key=lambda r: r.essay_id,
    )
    if len(valid_records) < sample_size:
        raise ValueError(
            f"Insufficient valid E5 records ({len(valid_records)}) to sample {sample_size} items."
        )

    strata: dict[tuple[str, int], list[PredictionRecord]] = defaultdict(list)
    for rec in valid_records:
        score_key = rec.human_score if rec.human_score is not None else -1
        strata[(rec.prompt_name, score_key)].append(rec)

    strata_sizes = {key: len(recs) for key, recs in strata.items()}
    quotas = _allocate_stratified_quotas(strata_sizes, sample_size)

    rng = np.random.default_rng(seed)
    chosen_records: list[PredictionRecord] = []
    for key in sorted(strata.keys()):
        recs = strata[key]
        q = quotas[key]
        if q == 0:
            continue
        picked_idx = rng.choice(len(recs), size=q, replace=False)
        for idx in sorted(int(i) for i in picked_idx):
            chosen_records.append(recs[idx])

    chosen_records.sort(key=lambda r: r.essay_id)
    items: list[HumanAuditSampleItem] = []
    for rec in chosen_records:
        if rec.essay_id not in essay_texts_by_id:
            raise KeyError(f"Essay {rec.essay_id!r} missing from `essay_texts_by_id`.")
        assert rec.parsed_payload is not None
        items.append(
            HumanAuditSampleItem(
                essay_id=rec.essay_id,
                prompt_name=rec.prompt_name,
                human_score=rec.human_score,
                holistic_score=rec.holistic_score,
                prompt_essay_text=essay_texts_by_id[rec.essay_id],
                argument_analysis=dict(rec.parsed_payload["argument_analysis"]),
                rater_1_quality_rating=None,
                rater_2_quality_rating=None,
                rater_2_notes="",
            )
        )

    return HumanAuditTemplate(
        status="PENDING_PILOT",
        seed=seed,
        target_size=sample_size,
        actual_size=len(items),
        items=items,
    )


def _validate_and_order_ratings(
    rater_a: Sequence[int | str],
    rater_b: Sequence[int | str],
    *,
    level: MetricLevel,
) -> tuple[list[int | str], list[int | str], list[int | str]]:
    if len(rater_a) != len(rater_b):
        raise ValueError(
            f"Rater sequences must have equal length: {len(rater_a)} != {len(rater_b)}."
        )
    if len(rater_a) == 0:
        raise ValueError("Rater sequences must not be empty.")
    if level not in ("nominal", "ordinal"):
        raise ValueError(f"Unsupported metric level: {level!r}")

    a_list = list(rater_a)
    b_list = list(rater_b)
    all_vals = a_list + b_list
    if any(isinstance(v, bool) for v in all_vals):
        raise TypeError("Boolean ratings are not supported; use int or str categories.")

    has_int = any(isinstance(v, int) for v in all_vals)
    has_str = any(isinstance(v, str) for v in all_vals)
    if has_int and has_str:
        raise TypeError("Mixed int and str categories are not supported across raters.")

    categories = sorted(set(all_vals))
    return a_list, b_list, categories


def krippendorff_alpha(
    rater_a: Sequence[int | str],
    rater_b: Sequence[int | str],
    *,
    level: MetricLevel = "nominal",
) -> float:
    """Compute exact two-rater Krippendorff's alpha for `nominal` or `ordinal` ratings."""
    a_list, b_list, categories = _validate_and_order_ratings(
        rater_a, rater_b, level=level
    )
    if len(categories) == 1:
        return 1.0

    cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
    n_cats = len(categories)
    n_units = len(a_list)
    n_total_vals = 2 * n_units

    marginals = np.zeros(n_cats, dtype=np.float64)
    for a_val, b_val in zip(a_list, b_list, strict=True):
        marginals[cat_to_idx[a_val]] += 1.0
        marginals[cat_to_idx[b_val]] += 1.0

    delta2 = np.zeros((n_cats, n_cats), dtype=np.float64)
    if level == "nominal":
        for i in range(n_cats):
            for j in range(n_cats):
                if i != j:
                    delta2[i, j] = 1.0
    else:
        cum_marginals = np.cumsum(marginals)
        for i in range(n_cats):
            for j in range(i + 1, n_cats):
                mid_sum = cum_marginals[j] - (cum_marginals[i - 1] if i > 0 else 0.0)
                diff = mid_sum - 0.5 * (marginals[i] + marginals[j])
                val = diff * diff
                delta2[i, j] = val
                delta2[j, i] = val

    observed_disagreement = 0.0
    for a_val, b_val in zip(a_list, b_list, strict=True):
        observed_disagreement += float(delta2[cat_to_idx[a_val], cat_to_idx[b_val]])
    observed_disagreement /= float(n_units)

    expected_num = float(np.sum(np.outer(marginals, marginals) * delta2))
    expected_disagreement = expected_num / float(n_total_vals * (n_total_vals - 1))

    if expected_disagreement == 0.0:
        return 1.0 if observed_disagreement == 0.0 else 0.0
    return float(1.0 - (observed_disagreement / expected_disagreement))


def compute_inter_annotator_agreement(
    rater_a: Sequence[int | str],
    rater_b: Sequence[int | str],
    *,
    level: MetricLevel = "nominal",
) -> IAAReport:
    """Compute percent agreement, Cohen's kappa, optional quadratic kappa, and Krippendorff's alpha."""
    a_list, b_list, categories = _validate_and_order_ratings(
        rater_a, rater_b, level=level
    )
    n_items = len(a_list)
    agree_count = sum(1 for a, b in zip(a_list, b_list, strict=True) if a == b)
    percent_agreement = agree_count / float(n_items)

    if len(categories) == 1:
        kappa = 1.0
        kappa_q: float | None = 1.0 if level == "ordinal" else None
    else:
        cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
        ranks_a = [cat_to_idx[v] for v in a_list]
        ranks_b = [cat_to_idx[v] for v in b_list]
        labels = list(range(len(categories)))

        raw_kappa = float(cohen_kappa_score(ranks_a, ranks_b, labels=labels))
        if math.isnan(raw_kappa):
            kappa = 1.0 if percent_agreement == 1.0 else 0.0
        else:
            kappa = raw_kappa

        if level == "ordinal":
            raw_kappa_q = float(
                cohen_kappa_score(ranks_a, ranks_b, labels=labels, weights="quadratic")
            )
            if math.isnan(raw_kappa_q):
                kappa_q = 1.0 if percent_agreement == 1.0 else 0.0
            else:
                kappa_q = raw_kappa_q
        else:
            kappa_q = None

    alpha = krippendorff_alpha(a_list, b_list, level=level)
    return IAAReport(
        n_items=n_items,
        metric_level=level,
        percent_agreement=round(percent_agreement, 6),
        cohen_kappa=round(kappa, 6),
        cohen_kappa_quadratic=round(kappa_q, 6) if kappa_q is not None else None,
        krippendorff_alpha=round(alpha, 6),
    )
