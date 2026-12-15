"""API integration tests for the ArguScore FastAPI web application."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_aes.engines.base import reset_engine

web_app_module = importlib.import_module("llm_aes.web.app")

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
    monkeypatch.setenv("ARGUE_MOCK", "1")
    monkeypatch.setattr(web_app_module, "POSTS_FILE", tmp_path / "discussion.json")
    reset_engine()
    return TestClient(web_app_module.app)


def test_index_serves_arguescore_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "ArguScore" in resp.text


def test_info_and_resources_endpoints(client: TestClient) -> None:
    info = client.get("/api/info").json()
    assert info["engine"] == "heuristic-mock"
    assert info["real_model"] is False

    res = client.get("/api/resources").json()
    assert res["has_rubric"] is True
    assert res["source_prompt_count"] > 0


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
    assert len(data["sentences"]) >= 5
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
