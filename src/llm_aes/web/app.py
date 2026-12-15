"""ArguScore FastAPI web application backed by real Hybrid & Pure-LLM engines (no mock scoring)."""

from __future__ import annotations

import io
import json
import os
import random
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from llm_aes.analysis.service import analyze
from llm_aes.core.config import (
    EngineKind,
    PipelineMode,
    PromptModeSetting,
    get_settings,
    update_runtime_settings,
)
from llm_aes.core.resources import load_rubric, load_source_texts
from llm_aes.engines.base import (
    EngineNotConfiguredError,
    LLMInferenceError,
    reset_engine,
    try_get_engine,
)
from llm_aes.engines.openai_compat import check_openai_endpoint

WEB_ROOT = Path(__file__).resolve().parent
STATIC_INDEX = WEB_ROOT / "static" / "index.html"
POSTS_FILE = WEB_ROOT / "discussion.json"

PROMPTS: dict[str, list[str]] = {
    "argumentative": [
        "Should schools require students to wear uniforms? Take a position and defend it with reasons and evidence.",
        "Some people think the Electoral College should be abolished. Do you agree or disagree? Support your argument.",
        "Is it better for students to learn online or in a classroom? Argue for one side.",
        "Should cars be banned from city centers? Write an essay that argues your position.",
        "Do social media platforms do more harm than good to teenagers? Support your position with evidence.",
    ],
    "opinion": [
        "Do you agree or disagree: homework should be limited to one hour per night? Explain your opinion.",
        "In your opinion, is it more important to be creative or to be disciplined? Give reasons.",
        "Some people say that space exploration is a waste of money. What is your view?",
        "Is a four-day school week a good idea? Share your opinion and justify it.",
    ],
    "narrative": [
        "Write about a time when you changed your mind about something important. What made you change it?",
        "Describe a challenge you overcame and what it taught you. Use specific details.",
        "Tell the story of a day that did not go as planned. How did you respond?",
        "Write about a person who taught you a valuable lesson.",
    ],
    "independent": [
        "Do you agree or disagree with the following statement? A person should never make an important decision alone. Use specific reasons and examples.",
        "Some people prefer to live in a small town; others prefer a big city. Which do you prefer and why?",
        "It is better to have a few close friends than many casual friends. Do you agree? Use reasons and examples.",
        "Universities should require every student to take a course in computer programming. Do you agree or disagree?",
    ],
}

TARGETS: dict[str, int] = {
    "argumentative": 300,
    "opinion": 200,
    "narrative": 250,
    "independent": 300,
}


class ScoreIn(BaseModel):
    """Request payload for `POST /api/score`."""

    text: str
    target: int = 0


class PostIn(BaseModel):
    """Request payload for `POST /api/discussion`."""

    author: str = "Anonymous"
    message: str


class SettingsIn(BaseModel):
    """Request payload for updating runtime LLM / Hybrid settings from the Web UI."""

    engine: EngineKind | None = None
    pipeline_mode: PipelineMode | None = None
    prompt_mode: PromptModeSetting | None = None
    hf_miner_model_id: str | None = None
    enable_postprocess: bool | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_timeout_seconds: float | None = None


class TestConnectionIn(BaseModel):
    """Request payload for testing connectivity to an OpenAI-compatible / vLLM server."""

    llm_base_url: str
    llm_api_key: str = ""


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try_get_engine()
    yield


app = FastAPI(title="ArguScore (Hybrid & LLM AES)", lifespan=_lifespan)


@app.get("/")
def index() -> FileResponse:
    """Serve the ArguScore single-file web UI."""
    return FileResponse(STATIC_INDEX)


@app.get("/api/info")
def info() -> dict[str, Any]:
    """Report active engine status without ever falling back to heuristic mock."""
    cfg = get_settings()
    eng = try_get_engine(cfg)
    return {
        "configured": eng is not None,
        "engine": eng.name if eng is not None else "Not configured",
        "real_model": eng is not None,
        "pipeline_mode": cfg.pipeline_mode,
        "hf_miner_model_id": cfg.hf_miner_model_id,
        "enable_postprocess": cfg.enable_postprocess,
    }


@app.get("/api/settings")
def read_settings() -> dict[str, Any]:
    """Return current LLM & Hybrid configuration with API key masked."""
    cfg = get_settings()
    eng = try_get_engine(cfg)
    return {
        **cfg.to_public_dict(),
        "active_engine_name": eng.name if eng is not None else "Not configured",
        "real_model": eng is not None,
    }


@app.post("/api/settings")
def save_settings(body: SettingsIn) -> dict[str, Any]:
    """Update runtime LLM / Hybrid settings and reload the active engine."""
    updates: dict[str, Any] = {}
    if body.engine is not None:
        updates["engine"] = body.engine
    if body.pipeline_mode is not None:
        updates["pipeline_mode"] = body.pipeline_mode
    if body.prompt_mode is not None:
        updates["prompt_mode"] = body.prompt_mode
    if body.hf_miner_model_id is not None:
        updates["hf_miner_model_id"] = body.hf_miner_model_id.strip()
    if body.enable_postprocess is not None:
        updates["enable_postprocess"] = body.enable_postprocess
    if body.llm_base_url is not None:
        updates["llm_base_url"] = body.llm_base_url.strip()
    if body.llm_model is not None and body.llm_model.strip():
        updates["llm_model"] = body.llm_model.strip()
    if body.llm_api_key is not None and body.llm_api_key.strip():
        updates["llm_api_key"] = body.llm_api_key.strip()
    if body.llm_timeout_seconds is not None and body.llm_timeout_seconds > 0:
        updates["llm_timeout_seconds"] = body.llm_timeout_seconds

    cfg = update_runtime_settings(updates)
    reset_engine()
    eng = try_get_engine(cfg)
    return {
        "ok": True,
        **cfg.to_public_dict(),
        "active_engine_name": eng.name if eng is not None else "Not configured",
        "real_model": eng is not None,
    }


@app.post("/api/settings/test")
def test_settings_connection(body: TestConnectionIn) -> dict[str, Any]:
    """Check connectivity to a vLLM / OpenAI-compatible endpoint and list served models."""
    api_key = body.llm_api_key.strip() or get_settings().llm_api_key
    return check_openai_endpoint(body.llm_base_url, api_key=api_key)


@app.get("/api/resources")
def resources() -> dict[str, Any]:
    """Expose loaded ASAP 2.0 rubric and source-text prompt names."""
    rubric_data = load_rubric()
    sources = load_source_texts()
    return {
        "has_rubric": bool(rubric_data),
        "source_prompt_count": len(sources),
        "source_prompts": sorted(sources.keys()),
    }


@app.get("/api/prompt")
def prompt(type: str = "argumentative", exclude: str = "") -> dict[str, Any]:
    """Return a random writing prompt for the selected task type."""
    base_pool = PROMPTS.get(type, PROMPTS["argumentative"])
    pool = [item for item in base_pool if item != exclude] or PROMPTS["argumentative"]
    return {"type": type, "prompt": random.choice(pool), "target": TARGETS.get(type, 250)}


@app.get("/api/exam")
def exam() -> dict[str, Any]:
    """Return three timed tasks for the 60-minute Mock Exam mode."""
    kinds = ("argumentative", "opinion", "independent")
    return {
        "minutes": 60,
        "tasks": [
            {"type": kind, "prompt": random.choice(PROMPTS[kind]), "target": TARGETS[kind]}
            for kind in kinds
        ],
    }


@app.post("/api/score")
def score(body: ScoreIn) -> dict[str, Any]:
    """Analyze argument structure and score the submitted essay using a real engine (HTTP 503 if unconfigured)."""
    if len(body.text) > 20_000:
        raise HTTPException(status_code=413, detail="Essay too long (max 20,000 characters).")
    try:
        return analyze(body.text, body.target)
    except EngineNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMInferenceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


_ocr_reader: Any = None


@app.post("/api/ocr")
async def ocr(file: UploadFile = File(...)) -> dict[str, str]:  # noqa: B008
    """Extract text from an uploaded essay photo using optional EasyOCR or Tesseract."""
    global _ocr_reader
    data = await file.read()
    if len(data) > 10_000_000:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB.")
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read this image.") from exc

    try:
        if _ocr_reader is None:
            import easyocr

            _ocr_reader = easyocr.Reader(["en"], gpu=False)
        import numpy as np

        lines = _ocr_reader.readtext(np.array(img), detail=0, paragraph=True)
        return {"text": "\n".join(str(line) for line in lines), "engine": "easyocr"}
    except ImportError:
        pass

    try:
        import pytesseract

        return {"text": str(pytesseract.image_to_string(img)), "engine": "tesseract"}
    except Exception as exc:
        raise HTTPException(
            status_code=501,
            detail="OCR is not installed on the server. Run: pip install easyocr",
        ) from exc


def _load_posts() -> list[dict[str, Any]]:
    try:
        raw: list[dict[str, Any]] = json.loads(POSTS_FILE.read_text(encoding="utf-8"))
        return raw
    except Exception:
        return [
            {
                "id": 1,
                "author": "ArguScore team",
                "ts": int(time.time()),
                "message": "Welcome! Share essay tips, favourite prompts, or questions about your feedback here.",
            }
        ]


@app.get("/api/discussion")
def posts() -> list[dict[str, Any]]:
    """List discussion board posts in reverse chronological order."""
    return sorted(_load_posts(), key=lambda post: -int(post["ts"]))


@app.post("/api/discussion")
def add_post(body: PostIn) -> dict[str, bool]:
    """Append a message to the discussion board."""
    msg = body.message.strip()[:1000]
    if not msg:
        raise HTTPException(status_code=400, detail="Message is empty.")
    items = _load_posts()
    next_id = max([int(post["id"]) for post in items] + [0]) + 1
    items.append(
        {
            "id": next_id,
            "author": (body.author.strip() or "Anonymous")[:40],
            "ts": int(time.time()),
            "message": msg,
        }
    )
    POSTS_FILE.write_text(
        json.dumps(items[-200:], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return {"ok": True}


def main() -> None:
    """CLI entrypoint for starting the ArguScore web server."""
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    uvicorn.run("llm_aes.web.app:app", host=host, port=port, reload=False)
