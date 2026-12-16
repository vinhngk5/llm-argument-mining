"""API integration tests for the ArguScore FastAPI web application (No-Mock 503 policy)."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from llm_aes.core.config import clear_runtime_settings
from llm_aes.engines.base import LLMScoringEngine, PredictionResult, reset_engine

web_app_module = importlib.import_module("llm_aes.web.app")
config_module = importlib.import_module("llm_aes.core.config")
service_module = importlib.import_module("llm_aes.analysis.service")

SAMPLE_ESSAY = (
    "Should schools require students to wear uniforms? "
    "I believe school uniforms should be required because they promote equality and focus. "
    "For example, research in several school districts shows that uniforms reduce daily distractions. "
    "Some people argue that uniforms restrict student creativity. "
    "However, students have many other ways to express their individuality through art, sports, and writing. "
    "In conclusion, adopting a uniform policy creates a healthier learning environment."
)


class _FakeRealEngine(LLMScoringEngine):
    """Test-only stub representing a connected Hybrid/LLM engine."""

    name = "Hybrid (stub/miner [+PostProc] -> Qwen/Qwen2.5-7B-Instruct)"

    def predict(self, sentences: Sequence[str]) -> PredictionResult:
        labels = ["Lead", "Position", "Evidence", "Counterclaim", "Rebuttal", "Concluding Statement"]
        used = (labels * 2)[: len(sentences)]
        return PredictionResult(
            labels=used,
            score=5,
            status="ok",
            probs=[0.01, 0.02, 0.07, 0.20, 0.60, 0.10],
            effectiveness=["Adequate"] * len(sentences),
            llm_rubric={"content": 5, "organization": 5, "language": 4, "argument": 5},
            llm_because="Clear position [2], evidence [3], and rebuttal [5].",
            llm_feedback=["Add one more specific study in [3]."],
            rubric_source="llm",
            step1_source="HF Encoder + Post-proc",
            step1_latency_ms=45,
            step2_latency_ms=820,
        )


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    for env_key in ("LLM_ENGINE", "LLM_BASE_URL", "LLM_API_KEY", "HF_MINER_MODEL_ID", "ARGUE_ADAPTER"):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setattr(config_module, "DEFAULT_RUNTIME_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config_module, "DEFAULT_ADAPTER_DIR", tmp_path / "no_adapter")
    monkeypatch.setattr(web_app_module, "POSTS_FILE", tmp_path / "discussion.json")
    clear_runtime_settings()
    reset_engine()
    return TestClient(web_app_module.app)


def test_index_serves_arguescore_html_without_mock_option(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "ArguScore" in resp.text
    assert "LLM Settings" in resp.text
    assert "Demo Heuristic" not in resp.text
    assert "Rule-based Estimate" not in resp.text
    assert "Simulated distribution" not in resp.text


def test_info_reports_unconfigured_and_score_returns_503(client: TestClient) -> None:
    info = client.get("/api/info").json()
    assert info["configured"] is False
    assert info["real_model"] is False

    resp = client.post("/api/score", json={"text": SAMPLE_ESSAY, "target": 300})
    assert resp.status_code == 503
    assert "LLM Settings" in resp.json()["detail"]


def test_settings_update_hybrid_and_test_connection(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_check(base_url: str, api_key: str = "") -> dict[str, Any]:
        assert base_url == "https://demo.trycloudflare.com/v1"
        return {
            "ok": True,
            "models": ["Qwen/Qwen2.5-7B-Instruct-AWQ"],
            "latency_ms": 42,
            "error": "",
        }

    monkeypatch.setattr(web_app_module, "check_openai_endpoint", _fake_check)
    ping = client.post(
        "/api/settings/test",
        json={"llm_base_url": "https://demo.trycloudflare.com/v1"},
    ).json()
    assert ping["ok"] is True

    updated = client.post(
        "/api/settings",
        json={
            "engine": "openai",
            "pipeline_mode": "hybrid",
            "hf_miner_model_id": "nonsodev/essay-coach",
            "enable_postprocess": True,
            "llm_base_url": "https://demo.trycloudflare.com/v1",
            "llm_model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
            "llm_api_key": "sk-secret-token-1234",
        },
    ).json()
    assert updated["ok"] is True
    assert updated["real_model"] is True
    assert updated["pipeline_mode"] == "hybrid"
    assert updated["hf_miner_model_id"] == "nonsodev/essay-coach"
    assert updated["enable_postprocess"] is True
    assert updated["llm_api_key_masked"] == "sk-s...1234"


def test_score_with_connected_real_engine(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service_module, "get_engine", lambda: _FakeRealEngine())
    resp = client.post("/api/score", json={"text": SAMPLE_ESSAY, "target": 300})
    assert resp.status_code == 200
    data = resp.json()
    assert data["score"] == 5
    assert data["rubric_source"] == "llm"
    assert data["step1_source"] == "HF Encoder + Post-proc"
    assert data["latency"]["step1_ms"] == 45
    assert data["latency"]["step2_ms"] == 820
    assert set(data["rubric"].keys()) == {"content", "organization", "language", "argument"}


def test_prompt_exam_resources_and_discussion(client: TestClient) -> None:
    assert client.get("/api/resources").json()["has_rubric"] is True
    assert client.get("/api/prompt", params={"type": "argumentative"}).json()["target"] == 300
    assert len(client.get("/api/exam").json()["tasks"]) == 3

    post_resp = client.post("/api/discussion", json={"author": "Tester", "message": "Hello!"})
    assert post_resp.status_code == 200
    assert any(item["author"] == "Tester" for item in client.get("/api/discussion").json())
