"""Offline mocked unit tests for `argument_mining.verifier` and `argument_mining.extractor` (`AC-13`)."""

from __future__ import annotations

import json

import httpx2
import pytest

from llm_aes.argument_mining.extractor import AsyncArgumentExtractor
from llm_aes.argument_mining.schemas import ArgumentAnalysis
from llm_aes.argument_mining.verifier import verify_argument_analysis
from llm_aes.core.config import LLMSettings
from llm_aes.core.llm_client import LLMClient
from llm_aes.data.extract_resources import (
    DEFAULT_SOURCES_OUT,
    UnverifiedSourceTextError,
    load_source_texts,
)
from llm_aes.data.loader import EssayModelInput


def _driverless_essay() -> EssayModelInput:
    text = (
        "Driverless cars should not yet replace human drivers completely. "
        "According to the article, in 2010 Google’s cars read positive and negative polarity "
        "as messages in binary code via magnets embedded in highways. "
        "This shows that cars can follow routes reliably when infrastructure supports them. "
        "Although supporters claim automated systems save time, "
        "unexpected weather sensors may still fail."
    )
    return EssayModelInput(
        essay_id="ARG_TEST_01",
        prompt_name="Driverless cars",
        assignment_for_prompt="Create an argument for or against driverless cars.",
        prompt_essay_text=text,
        computed_word_count=len(text.split()),
        paragraph_count=1,
    )


def test_verify_argument_analysis_exact_fuzzy_and_fabricated_quotes() -> None:
    """`verifier.py` verifies exact/smart-quote matches and flags fabricated quotes/references."""
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    source = sources.prompts["Driverless cars"]
    essay = _driverless_essay()

    # Exact + smart-quote variant match against student essay & verified IN2 source text.
    analysis = ArgumentAnalysis.model_validate(
        {
            "central_claim": {
                "summary": "Driverless cars should not replace human drivers yet.",
                "essay_quote": "Driverless cars should not yet replace human drivers completely.",
            },
            "supporting_claims": [
                {
                    "claim": "Cars can follow routes via highway magnets.",
                    # Straight apostrophe vs smart apostrophe in essay text tests normalization/fuzzy match.
                    "essay_quote": "Google's cars read positive and negative polarity as messages in binary code",
                }
            ],
            "source_evidence": [
                {
                    "essay_quote": "via magnets embedded in highways.",
                    "source_reference": "IN2_P1 [3]",
                    "source_quote": "The car read the positive and negative polarity as messages in binary code.",
                    "grounding_label": "accurate_and_attributed",
                    "notes": "Confirmed against restored IN2 paragraph [3].",
                }
            ],
            "reasoning_links": [
                {
                    "claim_ref": "Cars can follow routes",
                    "evidence_ref": "via magnets embedded in highways.",
                    "explanation_quality": "partial_warrant",
                    "analysis": "Connects binary magnet tracking to route reliability.",
                }
            ],
            "counterclaims_and_rebuttal": {
                "status": "present_addressed",
                "essay_quote": "Although supporters claim automated systems save time",
                "rebuttal_analysis": "Counters time-saving benefit with sensor weather risk.",
            },
        }
    )

    report = verify_argument_analysis(
        analysis,
        prompt_essay_text=essay.prompt_essay_text,
        source_text=source,
        essay_id=essay.essay_id,
    )
    assert report.structural_completeness is True
    assert report.essay_quote_count == 4
    assert report.essay_quote_matched_count == 4
    assert report.essay_quote_match_rate == 1.0
    assert report.source_evidence_count == 1
    assert report.source_evidence_matched_count == 1
    assert report.source_evidence_match_rate == 1.0
    assert report.label_consistency_rate == 1.0
    assert report.evidence_checks[0].source_reference_valid is True

    # Now test fabricated quote + fabricated source claim mislabeled as accurate.
    fabricated = ArgumentAnalysis.model_validate(
        {
            "central_claim": {
                "summary": "Claims cars fly over oceans.",
                "essay_quote": "Totally nonexistent hallucinated quote from Mars.",
            },
            "supporting_claims": [],
            "source_evidence": [
                {
                    "essay_quote": "Hallucinated statistic of 99.9 percent flying cars.",
                    "source_reference": "IN2_P99 [99]",
                    "source_quote": "Nonexistent source sentence about flying nuclear cars.",
                    "grounding_label": "accurate_and_attributed",
                }
            ],
            "reasoning_links": [],
            "counterclaims_and_rebuttal": {"status": "absent"},
        }
    )
    bad_report = verify_argument_analysis(
        fabricated,
        prompt_essay_text=essay.prompt_essay_text,
        source_text=source,
        essay_id=essay.essay_id,
    )
    assert bad_report.essay_quote_match_rate == 0.0
    assert bad_report.source_evidence_match_rate == 0.0
    assert bad_report.label_consistency_rate == 0.0
    assert bad_report.evidence_checks[0].source_reference_valid is False

    # Fail-closed when unverified source passed to verifier.
    unverified = source.model_copy(update={"verified_by_human": False})
    with pytest.raises(UnverifiedSourceTextError):
        verify_argument_analysis(
            analysis, prompt_essay_text=essay.prompt_essay_text, source_text=unverified
        )


async def test_async_argument_extractor_retries_and_fail_records() -> None:
    """`AsyncArgumentExtractor` retries up to 2 times and handles persistent parse failures cleanly."""
    sources = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    source = sources.prompts["Driverless cars"]
    essay = _driverless_essay()

    valid_json = json.dumps(
        {
            "central_claim": {
                "summary": "Driverless cars still need human oversight.",
                "essay_quote": "Driverless cars should not yet replace human drivers completely.",
            },
            "supporting_claims": [],
            "source_evidence": [],
            "reasoning_links": [],
            "counterclaims_and_rebuttal": {"status": "present_addressed"},
        }
    )

    calls = 0

    def flaky_then_ok_handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        content = "not valid json {" if calls == 1 else f"```json\n{valid_json}\n```"
        return httpx2.Response(
            200,
            json={
                "id": f"cmpl-{calls}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-slm",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 25,
                    "total_tokens": 75,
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
        httpx2.AsyncClient(
            transport=httpx2.MockTransport(flaky_then_ok_handler)
        ) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        extractor = AsyncArgumentExtractor(client, max_retries=2)
        res = await extractor.extract(essay, source)

    assert calls == 2
    assert res.parse_status == "ok"
    assert res.retries == 1
    assert res.argument_analysis is not None
    assert res.argument_analysis.central_claim.summary.startswith("Driverless")

    # Persistent failure exhausts 1 + 2 = 3 attempts and returns argument_analysis=None.
    fail_calls = 0

    def always_bad_handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal fail_calls
        fail_calls += 1
        return httpx2.Response(
            200,
            json={
                "id": f"cmpl-fail-{fail_calls}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "mock-slm",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"bad": true}'},
                        "finish_reason": "length",
                    }
                ],
            },
        )

    async with (
        httpx2.AsyncClient(
            transport=httpx2.MockTransport(always_bad_handler)
        ) as http_client,
        LLMClient(settings, http_client=http_client) as client,
    ):
        extractor = AsyncArgumentExtractor(client, max_retries=2)
        batch_res = await extractor.extract_batch([(essay, source)])

    assert fail_calls == 3
    assert len(batch_res) == 1
    assert batch_res[0].parse_status == "failed"
    assert batch_res[0].argument_analysis is None
    assert batch_res[0].retries == 2
    assert batch_res[0].finish_reason == "length"
