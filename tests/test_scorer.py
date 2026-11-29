"""Offline mocked integration tests for `llm_aes.scoring.scorer` (`AC-08`, `ADR-005`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest

from llm_aes.core.config import LLMSettings
from llm_aes.core.llm_client import LLMClient
from llm_aes.data.extract_resources import (
    DEFAULT_RUBRIC_OUT,
    DEFAULT_SOURCES_OUT,
    UnverifiedSourceTextError,
    load_rubric,
    load_source_texts,
)
from llm_aes.data.loader import EssayModelInput
from llm_aes.scoring.prompts import AnchorPromptExample
from llm_aes.scoring.scorer import (
    AsyncEssayScorer,
    FailureRecord,
    PredictionRecord,
    RunManifest,
    ScoringItem,
)


def _make_items(count: int = 3) -> list[ScoringItem]:
    items: list[ScoringItem] = []
    for idx in range(1, count + 1):
        text = (
            f"Essay {idx}: Driverless cars can improve traffic safety, "
            "as discussed in the article on automated navigation."
        )
        essay = EssayModelInput(
            essay_id=f"TEST_ESSAY_{idx:03d}",
            prompt_name="Driverless cars",
            assignment_for_prompt="Create an argument for or against driverless cars.",
            prompt_essay_text=text,
            computed_word_count=len(text.split()),
            paragraph_count=1,
        )
        items.append(
            ScoringItem(
                essay=essay,
                base_essay_id=essay.essay_id,
                human_score=((idx + 2) % 6) + 1,
            )
        )
    return items


def _e5_valid_payload(score: int = 5) -> str:
    return json.dumps(
        {
            "argument_analysis": {
                "central_claim": {
                    "summary": "Driverless cars improve safety.",
                    "essay_quote": "Driverless cars can improve traffic safety",
                },
                "supporting_claims": [],
                "source_evidence": [],
                "reasoning_links": [],
                "counterclaims_and_rebuttal": {"status": "absent"},
            },
            "analytic_evaluation": {
                "point_of_view_and_critical_thinking": "Clear point of view.",
                "source_evidence_and_reasoning": "References automated navigation.",
                "organization_and_coherence": "Logical sentence structure.",
                "language_facility_and_style": "Clear and concise diction.",
                "grammar_usage_and_mechanics": "No distracting grammar errors.",
            },
            "holistic_score": score,
        }
    )


async def test_scorer_retries_max_2_and_logs_null_and_failures_jsonl(
    tmp_path: Path,
) -> None:
    """Verify retries <= 2, null score + failures.jsonl on persistent fail (no median imputation), and manifest."""
    rubric = load_rubric(DEFAULT_RUBRIC_OUT)
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    items = _make_items(3)

    # Track calls per essay based on message content.
    call_counts: dict[str, int] = {
        "TEST_ESSAY_001": 0,
        "TEST_ESSAY_002": 0,
        "TEST_ESSAY_003": 0,
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_prompt = body["messages"][1]["content"]
        essay_id = next(
            eid
            for eid in call_counts
            if eid.replace("TEST_", "") in user_prompt
            or f"Essay {int(eid[-3:])}:" in user_prompt
        )
        call_counts[essay_id] += 1
        attempt = call_counts[essay_id]

        # Ensure deterministic params per ADR-005
        assert body["temperature"] == 0.0
        assert body["top_p"] == 1.0

        if essay_id == "TEST_ESSAY_001":
            # Passes immediately on first call
            content = (
                '{"holistic_score": 5, "brief_rationale": "Strong use of evidence."}'
            )
            finish_reason = "stop"
        elif essay_id == "TEST_ESSAY_002":
            # Fails 1st attempt with broken JSON, succeeds on 1st retry (attempt == 2)
            content = (
                "not-json"
                if attempt == 1
                else '{"holistic_score": 4, "brief_rationale": "Adequate reasoning."}'
            )
            finish_reason = "stop"
        else:
            # Persistent parse failure across 1 initial + 2 retries (= 3 calls total)
            content = '{"holistic_score": 99, "brief_rationale": "Invalid score every attempt"}'
            finish_reason = "length"

        return httpx2.Response(
            200,
            json={
                "id": f"cmpl-{essay_id}-{attempt}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 30,
                    "total_tokens": 230,
                },
            },
        )

    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider="ollama",
        base_url="http://mock.local/v1",
        model="qwen2.5:7b-instruct-q4_K_M",
        quantization="Q4_K_M",
        max_model_len=16384,
        max_tokens=1024,
        concurrency=2,
        max_retries=0,
    )

    runs_dir = tmp_path / "runs"
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        scorer = AsyncEssayScorer(client, max_parse_retries=2)
        manifest = await scorer.score_batch(
            items,
            run_id="mock_e2_run",
            condition="E2",
            partition="official_public_val",
            rubric=rubric,
            source_texts=sources,
            runs_dir=runs_dir,
        )

    assert call_counts == {
        "TEST_ESSAY_001": 1,
        "TEST_ESSAY_002": 2,
        "TEST_ESSAY_003": 3,
    }

    # Check manifest contract
    loaded_manifest = RunManifest.model_validate_json(
        (runs_dir / "mock_e2_run" / "manifest.json").read_text(encoding="utf-8")
    )
    assert loaded_manifest.llm_provider == "ollama"
    assert loaded_manifest.model_id == "qwen2.5:7b-instruct-q4_K_M"
    assert loaded_manifest.quantization == "Q4_K_M"
    assert loaded_manifest.context_length == 16384
    assert loaded_manifest.inference_config["temperature"] == 0.0
    assert loaded_manifest.inference_config["top_p"] == 1.0
    assert manifest.summary.n_total == 3
    assert manifest.summary.n_valid == 2
    assert manifest.summary.n_failed == 1
    assert manifest.summary.scoring_success_rate == pytest.approx(2 / 3, rel=1e-4)
    assert manifest.summary.failure_rate == pytest.approx(1 / 3, rel=1e-4)
    assert manifest.summary.first_try_json_validity_rate == pytest.approx(
        1 / 3, rel=1e-4
    )
    assert manifest.summary.total_retries == 3  # 0 + 1 + 2

    # Check predictions.jsonl (no median imputation; failed row must hold null score)
    preds = [
        PredictionRecord.model_validate_json(line)
        for line in (runs_dir / "mock_e2_run" / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_id = {p.essay_id: p for p in preds}
    assert len(by_id) == 3
    assert by_id["TEST_ESSAY_001"].predicted_score == 5
    assert by_id["TEST_ESSAY_002"].predicted_score == 4
    assert by_id["TEST_ESSAY_002"].retries == 1
    assert by_id["TEST_ESSAY_003"].parse_status == "failed"
    assert by_id["TEST_ESSAY_003"].predicted_score is None
    assert by_id["TEST_ESSAY_003"].holistic_score is None
    assert by_id["TEST_ESSAY_003"].retries == 2
    assert by_id["TEST_ESSAY_003"].finish_reason == "length"

    # Check failures.jsonl
    fails = [
        FailureRecord.model_validate_json(line)
        for line in (runs_dir / "mock_e2_run" / "failures.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(fails) == 1
    assert fails[0].essay_id == "TEST_ESSAY_003"
    assert fails[0].retries == 2
    assert fails[0].finish_reason == "length"
    assert "99" in fails[0].raw_output


async def test_scorer_checkpoint_resume_prevents_duplicates_and_respects_concurrency(
    tmp_path: Path,
) -> None:
    """Interrupted runs resume strictly from missing `essay_id`s without duplicate records."""
    rubric = load_rubric(DEFAULT_RUBRIC_OUT)
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    items = _make_items(4)
    anchors = {
        "Driverless cars": [
            AnchorPromptExample(
                essay_id=f"ANC_{s}",
                prompt_name="Driverless cars",
                score=s,
                prompt_essay_text=f"Anchor text for score {s}.",
            )
            for s in (2, 4, 6)
        ]
    }

    in_flight = 0
    max_observed_concurrency = 0
    served_requests: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal in_flight, max_observed_concurrency
        in_flight += 1
        max_observed_concurrency = max(max_observed_concurrency, in_flight)
        await asyncio.sleep(0.01)
        body = json.loads(request.content.decode("utf-8"))
        user_prompt = body["messages"][1]["content"]
        served_requests.append(user_prompt[:80])
        in_flight -= 1
        return httpx2.Response(
            200,
            json={
                "id": "cmpl-e5",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": _e5_valid_payload(5),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 400,
                    "completion_tokens": 90,
                    "total_tokens": 490,
                },
            },
        )

    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider="vllm",
        base_url="http://mock-vllm.local/v1",
        model="Qwen/Qwen2.5-7B-Instruct",
        max_model_len=16384,
        max_tokens=1024,
        concurrency=2,
        max_retries=0,
    )

    runs_dir = tmp_path / "runs"
    run_id = "resume_e5_run"

    # Pass 1: score first 2 essays
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        scorer = AsyncEssayScorer(client, max_parse_retries=2)
        m1 = await scorer.score_batch(
            items[:2],
            run_id=run_id,
            condition="E5",
            partition="official_public_val",
            rubric=rubric,
            source_texts=sources,
            anchors_by_prompt=anchors,
            runs_dir=runs_dir,
            concurrency=2,
        )
    assert m1.summary.n_total == 2
    assert len(served_requests) == 2
    assert max_observed_concurrency <= 2

    # Simulate partial corrupted trailing line at EOF after crash
    pred_file = runs_dir / run_id / "predictions.jsonl"
    with pred_file.open("a", encoding="utf-8") as f:
        f.write('{"partial_corrupted_line": ')

    # Pass 2: resume with all 4 items (plus duplicate item[0]) -> must call HTTP ONLY twice for items[2:4]!
    served_requests.clear()
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        scorer = AsyncEssayScorer(client, max_parse_retries=2)
        m2 = await scorer.score_batch(
            [items[0], *items],
            run_id=run_id,
            condition="E5",
            partition="official_public_val",
            rubric=rubric,
            source_texts=sources,
            anchors_by_prompt=anchors,
            runs_dir=runs_dir,
            concurrency=2,
        )

    assert len(served_requests) == 2
    assert m2.summary.n_total == 4
    assert m2.summary.n_valid == 4
    assert m2.summary.n_failed == 0
    assert m2.summary.scoring_success_rate == 1.0
    assert m2.summary.failure_rate == 0.0

    # Ensure unique essay_ids persisted
    persisted_lines = [
        PredictionRecord.model_validate_json(line)
        for line in pred_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith('{"partial')
    ]
    assert sorted(p.essay_id for p in persisted_lines) == [
        "TEST_ESSAY_001",
        "TEST_ESSAY_002",
        "TEST_ESSAY_003",
        "TEST_ESSAY_004",
    ]


async def test_scorer_fail_closed_blocks_unverified_source_texts() -> None:
    """`AsyncEssayScorer` blocks `E2`-`E5` when `verified_by_human=False`."""
    rubric = load_rubric(DEFAULT_RUBRIC_OUT)
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    unverified = sources.prompts["Driverless cars"].model_copy(
        update={"verified_by_human": False}
    )
    item = _make_items(1)[0]

    def fail_if_called(request: httpx2.Request) -> Any:
        raise AssertionError(
            "HTTP transport must not be called when source text is unverified."
        )

    settings = LLMSettings(
        _env_file=None,  # type: ignore[call-arg]
        provider="ollama",
        model="mock-slm",
        max_model_len=16384,
    )
    async with (
        httpx2.AsyncClient(
            transport=httpx2.MockTransport(fail_if_called)
        ) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        scorer = AsyncEssayScorer(client)
        with pytest.raises(UnverifiedSourceTextError):
            await scorer.score_one(
                item,
                run_id="blocked_run",
                condition="E2",
                rubric=rubric,
                source_text=unverified,
            )
