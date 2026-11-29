"""Unit tests for `argument_audit` and `evaluate` (`AC-10`, `AC-13`, `AC-14`, `T4.4a`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pandas as pd
import pytest

from llm_aes.core.config import LLMSettings
from llm_aes.core.llm_client import LLMClient
from llm_aes.data.extract_resources import (
    DEFAULT_SOURCES_OUT,
    UnverifiedSourceTextError,
    load_source_texts,
)
from llm_aes.evaluation.argument_audit import (
    ArgumentAuditReport,
    HumanAuditTemplate,
    audit_e5_predictions,
    compute_inter_annotator_agreement,
    generate_human_audit_sample,
    krippendorff_alpha,
)
from llm_aes.evaluation.evaluate import (
    MultiRunComparisonReport,
    PrivateTestQuarantineError,
    RunEvaluationArtifact,
    compare_runs,
    evaluate_run,
    load_run_predictions_with_metadata,
    run_pilot_scoring,
    validate_partition_access,
)
from llm_aes.scoring.scorer import FailureRecord, PredictionRecord


def _sample_essay_texts() -> dict[str, str]:
    return {
        "E_DC_01": (
            "Driverless cars should not replace human drivers yet. "
            "According to the article, in 2010 Google’s cars read positive and negative polarity "
            "as messages in binary code via magnets embedded in highways. "
            "This shows cars can follow routes reliably when infrastructure is built. "
            "Although supporters claim automated systems save time, "
            "unexpected weather sensors may still fail."
        ),
        "E_DC_02": (
            "Autonomous vehicles could reduce accidents on highways. "
            "Engineers tested radar and laser sensors to detect nearby obstacles. "
            "Even though sensors work in clear weather, fog can disrupt navigation."
        ),
        "E_DC_03": (
            "Self-driving technology needs stricter rules before wide adoption."
        ),
        "E_FM_01": (
            "The Face on Mars is a natural landform rather than an alien monument. "
            "NASA images showed that shadows created the illusion of a human face."
        ),
    }


def _valid_e5_payload(
    *,
    holistic_score: int,
    central_quote: str,
    supporting_quote: str | None = None,
    with_source_evidence: bool = True,
    with_counterclaim: bool = True,
) -> dict[str, Any]:
    return {
        "argument_analysis": {
            "central_claim": {
                "summary": "Writer takes a clear position on the prompt.",
                "essay_quote": central_quote,
            },
            "supporting_claims": (
                [
                    {
                        "claim": "Supporting point drawn from essay.",
                        "essay_quote": supporting_quote,
                    }
                ]
                if supporting_quote is not None
                else []
            ),
            "source_evidence": (
                [
                    {
                        "essay_quote": "via magnets embedded in highways.",
                        "source_reference": "IN2_P1 [3]",
                        "source_quote": (
                            "The car read the positive and negative polarity as messages in binary code."
                        ),
                        "grounding_label": "accurate_and_attributed",
                        "notes": "Verified against IN2 passage.",
                    }
                ]
                if with_source_evidence
                else []
            ),
            "reasoning_links": (
                [
                    {
                        "claim_ref": "Supporting point drawn from essay.",
                        "evidence_ref": "via magnets embedded in highways.",
                        "explanation_quality": "partial_warrant",
                        "analysis": "Links highway magnets to route reliability.",
                    }
                ]
                if with_source_evidence
                else []
            ),
            "counterclaims_and_rebuttal": {
                "status": "present_addressed" if with_counterclaim else "absent",
                "essay_quote": (
                    "Although supporters claim automated systems save time"
                    if with_counterclaim
                    else None
                ),
                "rebuttal_analysis": (
                    "Addresses opposing view." if with_counterclaim else ""
                ),
            },
        },
        "analytic_evaluation": {
            "point_of_view_and_critical_thinking": "Clear perspective.",
            "source_evidence_and_reasoning": "Uses source evidence effectively.",
            "organization_and_coherence": "Coherent structure.",
            "language_facility_and_style": "Appropriate academic vocabulary.",
            "grammar_usage_and_mechanics": "Minor mechanical errors only.",
        },
        "holistic_score": holistic_score,
    }


def _make_e5_record(
    *,
    run_id: str,
    essay_id: str,
    prompt_name: str,
    human_score: int,
    predicted_score: int | None,
    parse_status: str,
    payload: dict[str, Any] | None,
    retries: int = 0,
    latency_ms: float = 120.0,
) -> PredictionRecord:
    return PredictionRecord(
        run_id=run_id,
        condition="E5",
        essay_id=essay_id,
        base_essay_id=essay_id,
        prompt_name=prompt_name,
        human_score=human_score,
        predicted_score=predicted_score,
        holistic_score=predicted_score,
        parse_status="ok" if parse_status == "ok" else "failed",
        finish_reason="stop" if parse_status == "ok" else "length",
        raw_output=json.dumps(payload) if payload is not None else "{bad json",
        parsed_payload=payload,
        latency_ms=latency_ms,
        prompt_tokens=200,
        completion_tokens=80,
        retries=retries,
        prompt_sha256="sha-test",
        timestamp_utc="2026-11-29T10:00:00Z",
    )


def test_audit_e5_predictions_with_failed_record_and_verified_source(
    tmp_path: Path,
) -> None:
    """`audit_e5_predictions` verifies valid E5 items against real verified sources and exposes failures."""
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    essays = _sample_essay_texts()
    run_dir = tmp_path / "e5_pilot"
    run_dir.mkdir(parents=True)

    rec1 = _make_e5_record(
        run_id="e5_pilot",
        essay_id="E_DC_01",
        prompt_name="Driverless cars",
        human_score=5,
        predicted_score=5,
        parse_status="ok",
        payload=_valid_e5_payload(
            holistic_score=5,
            central_quote="Driverless cars should not replace human drivers yet.",
            supporting_quote="This shows cars can follow routes reliably when infrastructure is built.",
            with_source_evidence=True,
            with_counterclaim=True,
        ),
    )
    rec2 = _make_e5_record(
        run_id="e5_pilot",
        essay_id="E_FM_01",
        prompt_name="The Face on Mars",
        human_score=4,
        predicted_score=4,
        parse_status="ok",
        payload=_valid_e5_payload(
            holistic_score=4,
            central_quote="The Face on Mars is a natural landform rather than an alien monument.",
            supporting_quote="NASA images showed that shadows created the illusion of a human face.",
            with_source_evidence=False,
            with_counterclaim=False,
        ),
    )
    rec_failed = _make_e5_record(
        run_id="e5_pilot",
        essay_id="E_DC_03",
        prompt_name="Driverless cars",
        human_score=2,
        predicted_score=None,
        parse_status="failed",
        payload=None,
        retries=2,
    )

    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "e5_pilot",
                "condition": "E5",
                "partition": "official_public_val",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "predictions.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in (rec1, rec2, rec_failed)) + "\n",
        encoding="utf-8",
    )

    report = audit_e5_predictions(
        run_dir,
        source_texts=sources,
        essay_texts_by_id=essays,
    )
    assert isinstance(report, ArgumentAuditReport)
    assert report.run_id == "e5_pilot"
    assert report.audit_stage == "AUTOMATED_VERIFICATION"
    assert report.n_total == 3
    assert report.n_valid == 2
    assert report.n_failed == 1
    assert report.scoring_success_rate == pytest.approx(2 / 3, abs=1e-5)
    assert report.failure_rate == pytest.approx(1 / 3, abs=1e-5)
    assert report.component_coverage.central_claim_rate == 1.0
    assert report.component_coverage.supporting_claims_rate == 1.0
    assert report.component_coverage.source_evidence_rate == 0.5
    assert report.component_coverage.reasoning_links_rate == 0.5
    assert report.component_coverage.counterclaims_present_rate == 0.5
    assert report.component_coverage.structural_completeness_rate == 1.0
    assert report.mean_essay_quote_match_rate == 1.0
    assert report.pooled_essay_quote_match_rate == 1.0
    assert report.meets_95pct_quote_target is True
    assert report.per_prompt["Driverless cars"].n_total == 2
    assert report.per_prompt["Driverless cars"].n_valid == 1
    assert report.per_prompt["Driverless cars"].n_failed == 1
    assert report.per_prompt["Driverless cars"].mean_source_evidence_match_rate == 1.0
    assert report.per_prompt["The Face on Mars"].n_valid == 1

    # Fail-closed when source text is unverified
    unverified_prompts = dict(sources.prompts)
    unverified_prompts["Driverless cars"] = unverified_prompts[
        "Driverless cars"
    ].model_copy(update={"verified_by_human": False})
    unverified_bundle = sources.model_copy(update={"prompts": unverified_prompts})
    with pytest.raises(UnverifiedSourceTextError):
        audit_e5_predictions(
            run_dir, source_texts=unverified_bundle, essay_texts_by_id=essays
        )


def test_generate_human_audit_sample_pending_pilot_and_reproducible() -> None:
    """`generate_human_audit_sample` draws stratified `PENDING_PILOT` samples with null ratings."""
    essays: dict[str, str] = {}
    records: list[PredictionRecord] = []
    prompts = ["Driverless cars", "The Face on Mars"]
    for idx in range(24):
        eid = f"STRAT_{idx:03d}"
        prompt_name = prompts[idx % 2]
        score = (idx % 4) + 2
        text = f"Essay {idx} on {prompt_name} taking a clear position."
        essays[eid] = text
        is_failed = idx in (3, 19)
        payload = (
            None
            if is_failed
            else _valid_e5_payload(
                holistic_score=score,
                central_quote=text,
                with_source_evidence=False,
                with_counterclaim=False,
            )
        )
        records.append(
            _make_e5_record(
                run_id="e5_strat",
                essay_id=eid,
                prompt_name=prompt_name,
                human_score=score,
                predicted_score=None if is_failed else score,
                parse_status="failed" if is_failed else "ok",
                payload=payload,
            )
        )

    # Default size gate requires 100..150 unless allow_small_sample=True
    with pytest.raises(ValueError, match="100, 150"):
        generate_human_audit_sample(records, essays, sample_size=10)

    sample_a = generate_human_audit_sample(
        records, essays, sample_size=10, seed=42, allow_small_sample=True
    )
    sample_b = generate_human_audit_sample(
        records, essays, sample_size=10, seed=42, allow_small_sample=True
    )
    assert isinstance(sample_a, HumanAuditTemplate)
    assert sample_a.status == "PENDING_PILOT"
    assert sample_a.target_size == 10
    assert sample_a.actual_size == 10
    assert [it.essay_id for it in sample_a.items] == [
        it.essay_id for it in sample_b.items
    ]
    # Failed essays must NEVER appear in human audit sample, and ratings must remain null
    sampled_ids = {it.essay_id for it in sample_a.items}
    assert "STRAT_003" not in sampled_ids
    assert "STRAT_019" not in sampled_ids
    assert all(it.rater_1_quality_rating is None for it in sample_a.items)
    assert all(it.rater_2_quality_rating is None for it in sample_a.items)
    assert all(it.rater_2_notes == "" for it in sample_a.items)


def test_iaa_perfect_nominal_and_ordinal_agreement() -> None:
    """`compute_inter_annotator_agreement` & `krippendorff_alpha` handle perfect and ordinal cases."""
    perfect_a = [1, 2, 3, 4, 2, 3]
    perfect_b = [1, 2, 3, 4, 2, 3]
    rep_perf_nom = compute_inter_annotator_agreement(
        perfect_a, perfect_b, level="nominal"
    )
    assert rep_perf_nom.percent_agreement == 1.0
    assert rep_perf_nom.cohen_kappa == 1.0
    assert rep_perf_nom.cohen_kappa_quadratic is None
    assert rep_perf_nom.krippendorff_alpha == 1.0

    rep_perf_ord = compute_inter_annotator_agreement(
        perfect_a, perfect_b, level="ordinal"
    )
    assert rep_perf_ord.cohen_kappa == 1.0
    assert rep_perf_ord.cohen_kappa_quadratic == 1.0
    assert rep_perf_ord.krippendorff_alpha == 1.0

    # Constant ratings must cleanly yield 1.0 without NaN
    rep_const = compute_inter_annotator_agreement(
        [3, 3, 3, 3], [3, 3, 3, 3], level="ordinal"
    )
    assert rep_const.cohen_kappa == 1.0
    assert rep_const.cohen_kappa_quadratic == 1.0
    assert rep_const.krippendorff_alpha == 1.0

    # Partial ordinal agreement: close off-by-1 errors have higher weighted kappa than unweighted
    ord_a = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    ord_b = [1, 2, 4, 4, 5, 2, 2, 3, 5, 5]
    rep_partial = compute_inter_annotator_agreement(ord_a, ord_b, level="ordinal")
    assert 0.5 < rep_partial.percent_agreement < 1.0
    assert rep_partial.cohen_kappa_quadratic is not None
    assert rep_partial.cohen_kappa_quadratic > rep_partial.cohen_kappa
    assert 0.5 < rep_partial.krippendorff_alpha < 1.0
    assert krippendorff_alpha(ord_a, ord_b, level="ordinal") > krippendorff_alpha(
        ord_a, ord_b, level="nominal"
    )

    # Opposite two-category nominal check: alpha = -0.5 for [1, 2] vs [2, 1]
    assert krippendorff_alpha([1, 2], [2, 1], level="nominal") == pytest.approx(-0.5)


def _synthetic_partition_df(n: int = 24) -> pd.DataFrame:
    prompts = ["Driverless cars", "The Face on Mars"]
    ells = ["Yes", "No"]
    econs = ["Economically disadvantaged", "Not economically disadvantaged"]
    rows: list[dict[str, Any]] = []
    for idx in range(n):
        eid = f"SYNTH_{idx:03d}"
        prompt_name = prompts[idx % 2]
        score = (idx % 6) + 1
        text = " ".join(["word"] * (30 + idx * 3))
        rows.append(
            {
                "essay_id": eid,
                "base_essay_id": eid,
                "partition": "official_public_val",
                "prompt_name": prompt_name,
                "assignment": f"Assignment for {prompt_name}",
                "assignment_for_prompt": f"Assignment for {prompt_name}",
                "full_text": text,
                "prompt_essay_text": text,
                "score": str(score),
                "score_int": score,
                "computed_word_count": len(text.split()),
                "paragraph_count": 1,
                "ell_status": ells[idx % 2],
                "economically_disadvantaged": econs[idx % 2],
                "student_disability_status": "Not identified",
                "gender": "F" if idx % 2 == 0 else "M",
                "race_ethnicity": "White" if idx % 3 != 0 else "NA",
                "grade_level": 10 if prompt_name == "Driverless cars" else 8,
            }
        )
    return pd.DataFrame(rows)


def _write_synthetic_run(
    run_dir: Path,
    *,
    run_id: str,
    condition: str,
    partition_df: pd.DataFrame,
    pred_fn: Any,
    failed_ids: set[str] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    failed = failed_ids or set()
    pred_lines: list[str] = []
    fail_lines: list[str] = []
    for _, row in partition_df.iterrows():
        eid = str(row["essay_id"])
        y = int(row["score_int"])
        if eid in failed:
            pred_lines.append(
                json.dumps(
                    {
                        "run_id": run_id,
                        "condition": condition,
                        "essay_id": eid,
                        "base_essay_id": eid,
                        "prompt_name": str(row["prompt_name"]),
                        "human_score": y,
                        "predicted_score": None,
                        "holistic_score": None,
                        "parse_status": "failed",
                        "latency_ms": 150.0,
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "retries": 2,
                    }
                )
            )
            if condition in ("E1", "E2", "E3", "E4", "E5"):
                fail_lines.append(
                    FailureRecord(
                        run_id=run_id,
                        essay_id=eid,
                        prompt_name=str(row["prompt_name"]),
                        condition=condition,  # type: ignore[arg-type]
                        retries=2,
                        finish_reason="length",
                        error_type="ValidationError",
                        error_message="Bad JSON",
                        raw_output="{",
                        timestamp_utc="2026-11-29T10:00:00Z",
                    ).model_dump_json()
                )
        else:
            yhat = int(pred_fn(y))
            pred_lines.append(
                json.dumps(
                    {
                        "run_id": run_id,
                        "condition": condition,
                        "essay_id": eid,
                        "base_essay_id": eid,
                        "prompt_name": str(row["prompt_name"]),
                        "human_score": y,
                        "predicted_score": yhat,
                        "holistic_score": yhat,
                        "parse_status": "ok",
                        "latency_ms": 100.0,
                        "prompt_tokens": 120,
                        "completion_tokens": 40,
                        "retries": 0,
                    }
                )
            )

    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "condition": condition,
                "partition": "official_public_val",
                "llm_provider": "ollama",
                "model_id": "mock-slm",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "predictions.jsonl").write_text(
        "\n".join(pred_lines) + "\n", encoding="utf-8"
    )
    (run_dir / "failures.jsonl").write_text(
        ("\n".join(fail_lines) + "\n") if fail_lines else "", encoding="utf-8"
    )


def test_evaluate_run_and_compare_runs_with_baseline_and_llm_runs(
    tmp_path: Path,
) -> None:
    """`evaluate_run` & `compare_runs` support baselines + LLM runs, common-valid intersection, and Holm-Bonferroni."""
    part_df = _synthetic_partition_df(24)

    # Baseline run (B0b-Ridge) + two LLM runs (E1, E2) with distinct failure sets
    b0b_dir = tmp_path / "b0b_ridge"
    e1_dir = tmp_path / "e1_run"
    e2_dir = tmp_path / "e2_run"

    _write_synthetic_run(
        b0b_dir,
        run_id="b0b_ridge",
        condition="B0b-Ridge",
        partition_df=part_df,
        pred_fn=lambda y: max(1, min(6, y - 1 if y > 2 else y)),
        failed_ids=set(),
    )
    _write_synthetic_run(
        e1_dir,
        run_id="e1_run",
        condition="E1",
        partition_df=part_df,
        pred_fn=lambda y: max(1, min(6, y + (1 if y % 2 == 1 and y < 6 else 0))),
        failed_ids={"SYNTH_000", "SYNTH_001"},
    )
    _write_synthetic_run(
        e2_dir,
        run_id="e2_run",
        condition="E2",
        partition_df=part_df,
        pred_fn=lambda y: y,
        failed_ids={"SYNTH_001", "SYNTH_002"},
    )

    loaded_df, loaded_fails, _ = load_run_predictions_with_metadata(
        b0b_dir, partition_df=part_df
    )
    assert len(loaded_df) == 24
    assert loaded_fails == []
    assert loaded_df["condition"].iloc[0] == "B0b-Ridge"

    eval_e1 = evaluate_run(
        e1_dir, partition_df=part_df, n_bootstrap=1000, seed=42, write_metrics_json=True
    )
    assert isinstance(eval_e1, RunEvaluationArtifact)
    assert eval_e1.valid_only.reliability.n_total == 24
    assert eval_e1.valid_only.reliability.n_valid == 22
    assert eval_e1.valid_only.reliability.n_failed == 2
    assert eval_e1.system_performance.n_failures_logged == 2
    assert eval_e1.system_performance.total_retries == 4
    assert eval_e1.system_performance.tokens_per_second is not None
    assert eval_e1.bootstrap_ci is not None
    assert eval_e1.bootstrap_ci.n_bootstrap == 1000
    assert (e1_dir / "metrics.json").exists()

    cmp_report = compare_runs(
        [b0b_dir, e1_dir, e2_dir],
        partition_df=part_df,
        n_bootstrap=1000,
        n_permutations=200,
        seed=42,
    )
    assert isinstance(cmp_report, MultiRunComparisonReport)
    # SYNTH_000 (failed in E1), SYNTH_001 (failed in E1 & E2), SYNTH_002 (failed in E2) excluded from intersection
    assert cmp_report.common_valid_count == 21
    assert cmp_report.run_ids == ["b0b_ridge", "e1_run", "e2_run"]
    assert len(cmp_report.paired_comparisons) == 2
    assert cmp_report.common_valid_metrics["e2_run"].overall.qwk == pytest.approx(1.0)
    for pair_res in cmp_report.paired_comparisons:
        assert pair_res.n_common_valid == 21
        assert pair_res.delta_qwk_p_adjusted is not None
        assert pair_res.wilcoxon_p_adjusted is not None


async def test_private_test_quarantine_and_pilot_scoring_gate(
    tmp_path: Path,
) -> None:
    """`official_private_test` fails closed without freeze tag; `run_pilot_scoring` runs cleanly on public subset."""
    with pytest.raises(PrivateTestQuarantineError):
        validate_partition_access("official_private_test")
    with pytest.raises(PrivateTestQuarantineError):
        validate_partition_access(
            "official_private_test", allow_private_test=True, frozen_config_tag=None
        )
    with pytest.raises(PrivateTestQuarantineError):
        validate_partition_access(
            "official_private_test", allow_private_test=True, frozen_config_tag="   "
        )

    validate_partition_access("official_public_val")
    validate_partition_access(
        "official_private_test",
        allow_private_test=True,
        frozen_config_tag="frozen-v1.0",
    )

    # `run_pilot_scoring` must raise PrivateTestQuarantineError BEFORE touching missing files or LLM
    with pytest.raises(PrivateTestQuarantineError):
        await run_pilot_scoring(
            run_id="blocked_private",
            condition="E1",
            partition="official_private_test",
            allow_private_test=False,
            rubric_path=tmp_path / "nonexistent_rubric.json",
            sources_path=tmp_path / "nonexistent_sources.json",
            runs_dir=tmp_path,
        )

    # Mocked end-to-end E1 pilot run on a synthetic 2-essay public val subset
    part_df = _synthetic_partition_df(4)
    subset_path = tmp_path / "pilot_ids.json"
    subset_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "source_partition": "official_public_val",
                "target_size": 2,
                "actual_size": 2,
                "essay_ids": ["SYNTH_000", "SYNTH_001"],
                "counts_by_prompt": {"Driverless cars": 1, "The Face on Mars": 1},
                "counts_by_score": {"1": 1, "2": 1},
            }
        ),
        encoding="utf-8",
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "cmpl-pilot",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-slm",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"holistic_score": 2, "brief_rationale": "Solid draft."}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            },
        )

    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider="ollama",
        base_url="http://mock.local/v1",
        model="mock-slm",
        max_retries=0,
    )
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        artifact = await run_pilot_scoring(
            run_id="pilot_e1_mock",
            condition="E1",
            partition="official_public_val",
            pilot_subset_path=subset_path,
            runs_dir=tmp_path,
            client=client,
            partition_df=part_df,
            n_bootstrap=1000,
        )

    assert artifact.run_id == "pilot_e1_mock"
    assert artifact.valid_only.reliability.n_total == 2
    assert artifact.valid_only.reliability.n_valid == 2
    assert (tmp_path / "pilot_e1_mock" / "metrics.json").exists()


def test_evaluate_cli_quarantine_and_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`evaluate.main` CLI enforces Private Test quarantine and executes `evaluate`/`compare`."""
    from llm_aes.evaluation import evaluate as eval_mod

    with pytest.raises(PrivateTestQuarantineError):
        eval_mod.main(
            [
                "pilot",
                "--run-id",
                "cli_blocked",
                "--condition",
                "E1",
                "--partition",
                "official_private_test",
            ]
        )

    part_df = _synthetic_partition_df(12)
    run_a = tmp_path / "cli_a"
    run_b = tmp_path / "cli_b"
    _write_synthetic_run(
        run_a,
        run_id="cli_a",
        condition="B0a",
        partition_df=part_df,
        pred_fn=lambda y: max(1, min(6, y - 1 if y > 1 else y)),
    )
    _write_synthetic_run(
        run_b,
        run_id="cli_b",
        condition="E1",
        partition_df=part_df,
        pred_fn=lambda y: y,
    )

    # Patch load_partition inside evaluate module so CLI avoids reading full raw CSVs in unit tests
    monkeypatch.setattr(
        eval_mod, "load_partition", lambda partition, raw_dir=None: part_df
    )

    eval_mod.main(["evaluate", "--run-dir", str(run_a), "--n-bootstrap", "1000"])
    assert (run_a / "metrics.json").exists()

    cmp_out = tmp_path / "compare.json"
    eval_mod.main(
        [
            "compare",
            "--run-dirs",
            str(run_a),
            str(run_b),
            "--n-bootstrap",
            "1000",
            "--n-permutations",
            "200",
            "--out",
            str(cmp_out),
        ]
    )
    assert cmp_out.exists()
    parsed_cmp = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert parsed_cmp["common_valid_count"] == 12
    assert parsed_cmp["run_ids"] == ["cli_a", "cli_b"]
