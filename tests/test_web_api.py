"""API integration tests for the ArguScore FastAPI web application."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from llm_aes.core.config import clear_runtime_settings
from llm_aes.engines.base import reset_engine

web_app_module = importlib.import_module("llm_aes.web.app")
config_module = importlib.import_module("llm_aes.core.config")

SAMPLE_ESSAY = (
    "Should schools require students to wear uniforms? "
    "I believe school uniforms should be required because they promote equality and focus. "
    "For example, research in several school districts shows that uniforms reduce daily distractions. "
    "Some people argue that uniforms restrict student creativity. "
    "However, students have many other ways to express their individuality through art, sports, and writing. "
    "In conclusion, adopting a uniform policy creates a healthier learning environment."
)


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.delenv("ARGUE_MOCK", raising=False)
    monkeypatch.setenv("LLM_ENGINE", "mock")
    monkeypatch.setattr(config_module, "DEFAULT_RUNTIME_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(web_app_module, "POSTS_FILE", tmp_path / "discussion.json")
    clear_runtime_settings()
    reset_engine()
    return TestClient(web_app_module.app)


def test_index_serves_arguescore_html_with_settings_modal(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "ArguScore" in resp.text
    assert "LLM Settings" in resp.text


def test_info_and_resources_endpoints(client: TestClient) -> None:
    info = client.get("/api/info").json()
    assert info["engine"] == "heuristic-mock"
    assert info["real_model"] is False
    assert info["pipeline_mode"] == "structured_2step"

    res = client.get("/api/resources").json()
    assert res["has_rubric"] is True
    assert res["source_prompt_count"] > 0


def test_settings_get_update_and_test_connection(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = client.get("/api/settings").json()
    assert initial["engine"] == "mock"
    assert initial["real_model"] is False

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
    assert ping["models"] == ["Qwen/Qwen2.5-7B-Instruct-AWQ"]

    updated = client.post(
        "/api/settings",
        json={
            "engine": "openai",
            "pipeline_mode": "structured_2step",
            "llm_base_url": "https://demo.trycloudflare.com/v1",
            "llm_model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
            "llm_api_key": "sk-secret-token-1234",
        },
    ).json()
    assert updated["ok"] is True
    assert updated["real_model"] is True
    assert updated["has_api_key"] is True
    assert updated["llm_api_key_masked"] == "sk-s...1234"
    assert "Qwen/Qwen2.5-7B-Instruct-AWQ" in updated["active_engine_name"]


def test_prompt_and_exam_endpoints(client: TestClient) -> None:
    prompt_res = client.get("/api/prompt", params={"type": "argumentative"}).json()
    assert prompt_res["type"] == "argumentative"
    assert prompt_res["prompt"]
    assert prompt_res["target"] == 300

    exam_res = client.get("/api/exam").json()
    assert exam_res["minutes"] == 60
    assert len(exam_res["tasks"]) == 3


def test_score_endpoint_returns_expected_ui_contract(client: TestClient) -> None:
    resp = client.post("/api/score", json={"text": SAMPLE_ESSAY, "target": 300})
    assert resp.status_code == 200
    data = resp.json()
    assert 1 <= data["score"] <= 6
    assert data["engine"] == "heuristic-mock"
    assert data["rubric_source"] == "rule_based"
    assert len(data["sentences"]) >= 5
    assert all("effectiveness" in s for s in data["sentences"])
    assert "effectiveness_counts" in data
    assert set(data["rubric"].keys()) == {"content", "organization", "language", "argument"}
    assert len(data["confidence"]["probs"]) == 6
    assert "reasoning" in data and "fairness" in data and "feedback" in data


def test_score_rejects_very_short_essay(client: TestClient) -> None:
    data = client.post("/api/score", json={"text": "Too short.", "target": 200}).json()
    assert "error" in data


def test_discussion_roundtrip(client: TestClient) -> None:
    post_resp = client.post(
        "/api/discussion",
        json={"author": "Tester", "message": "Great essay structure tips!"},
    )
    assert post_resp.status_code == 200
    assert post_resp.json() == {"ok": True}

    items = client.get("/api/discussion").json()
    assert any(item["author"] == "Tester" for item in items)
