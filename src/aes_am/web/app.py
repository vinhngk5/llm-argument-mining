"""FastAPI server exposing the Neuro-Symbolic AES pipeline and single-page web demo."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from aes_am.inference import DebertaSpanMinerBackend, EssayScoringPipeline, SpanMinerBackend
from aes_am.web.schemas import (
    HealthResponse,
    PromptItem,
    PromptsResponse,
    ScoreRequest,
    ScoreResponse,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

AUDITED_BENCHMARKS: dict[str, Any] = {
    "public_val": {"n": 2257, "b0b_lgbm_qwk": 0.7966, "ns_blend_qwk": 0.8132, "ns_prompt_agnostic_qwk": 0.8110, "fast_1fold_qwk": 0.8110},
    "lopo_unseen_5prompts": {"s0_source_macro_qwk": 0.6179, "ns_prompt_agnostic_macro_qwk": 0.7432, "ns_prompt_agnostic_pooled_qwk": 0.8010},
    "private_test": {"n": 5164, "b0b_lgbm_qwk": 0.8114, "ns_prompt_agnostic_qwk": 0.8286, "ns_pure_qwk": 0.8277, "ns_blend_qwk": 0.8263, "ns_nosource_qwk": 0.8258},
}


def _discover_checkpoints(miner_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for k in range(5):
        p = miner_dir / f"fold{k}/fold{k}_best.pt"
        if p.exists():
            paths.append(p)
    return paths


def create_app(
    bundle_dir: str | Path = "artifacts/bundle",
    miner_dir: str | Path = "artifacts/miner",
    source_texts_json: str | Path = "artifacts/resources/source_texts.json",
    rubric_json: str | Path = "artifacts/resources/rubric.json",
    demo_samples_json: str | Path | None = None,
    miner_backend: SpanMinerBackend | None = None,
) -> FastAPI:
    """Build FastAPI app with optional injected SpanMinerBackend for testing."""
    bundle_path = Path(bundle_dir)
    miner_path = Path(miner_dir)
    sources_path = Path(source_texts_json)
    rubric_path = Path(rubric_json)
    samples_path = Path(demo_samples_json) if demo_samples_json else (bundle_path / "demo_samples.json")

    state_lock = threading.Lock()
    runtime: dict[str, Any] = {"pipeline": None, "backend": miner_backend}

    def _get_pipeline() -> EssayScoringPipeline:
        with state_lock:
            if runtime["pipeline"] is not None:
                return runtime["pipeline"]  # type: ignore[no-any-return]
            backend = runtime["backend"]
            if backend is None:
                ckpts = _discover_checkpoints(miner_path)
                if not ckpts:
                    raise RuntimeError(f"No Span Miner checkpoints found under {miner_path}")
                fast_idx = next((i for i, p in enumerate(ckpts) if p.name == "fold1_best.pt"), 0)
                backend = DebertaSpanMinerBackend(
                    ckpt_paths=ckpts,
                    model_name=os.environ.get("AES_MINER_MODEL", "microsoft/deberta-v3-base"),
                    device=os.environ.get("AES_DEVICE"),
                    fast_fold_idx=fast_idx,
                )
                runtime["backend"] = backend
            pipe = EssayScoringPipeline(
                bundle_dir=bundle_path,
                source_texts_json=sources_path,
                miner_backend=backend,
                rubric_json=rubric_path if rubric_path.exists() else None,
            )
            runtime["pipeline"] = pipe
            return pipe

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if os.environ.get("AES_LAZY_LOAD", "0") != "1":
            await run_in_threadpool(_get_pipeline)
        yield

    app = FastAPI(
        title="ASAP 2.0 Neuro-Symbolic AES & Argument Mining Demo",
        version="2.0.0",
        description=(
            "Chấm điểm bài luận dựa trên văn bản nguồn kết hợp phân tích vai trò & chất lượng lập luận "
            "(DeBERTa-v3-base Span Miner + Source-Fidelity + LightGBM/Ordinal/Ridge + TreeSHAP)."
        ),
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pipe = _get_pipeline()
        backend = pipe.miner
        device = str(getattr(backend, "device_label", "offline/mock"))
        folds = [str(f) for f in getattr(backend, "available_folds", [])]
        return HealthResponse(
            status="ok",
            device=device,
            available_folds=folds,
            bundle_version=str(pipe.manifest.get("bundle_version", "v2.0-frozen")),
            default_miner_mode="fast_1fold",
            benchmarks=AUDITED_BENCHMARKS,
        )

    @app.get("/api/prompts", response_model=PromptsResponse)
    def list_prompts() -> PromptsResponse:
        pipe = _get_pipeline()
        items: list[PromptItem] = []
        for pname in sorted(pipe.source_texts.keys()):
            pdata = pipe.source_texts[pname]
            items.append(
                PromptItem(
                    prompt_name=pdata.prompt_name,
                    grade_level=pdata.grade_level,
                    assignment=pdata.assignment,
                    source_text=pdata.combined_source_text,
                    paragraphs=list(pdata.paragraphs),
                    word_count=len(pdata.combined_source_text.split()),
                )
            )
        return PromptsResponse(prompts=items)

    @app.get("/api/samples")
    def get_samples() -> dict[str, Any]:
        if not samples_path.exists():
            return {"schema_version": "1.0", "asap_samples_by_prompt": {}, "custom_examples": {}}
        return json.loads(samples_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    @app.post("/api/score", response_model=ScoreResponse)
    async def score_essay(req: ScoreRequest) -> ScoreResponse:
        pipe = _get_pipeline()
        mode_override = None if req.mode == "auto" else req.mode
        try:
            result = await run_in_threadpool(
                pipe.score_essay,
                essay_text=req.essay_text,
                source_text=req.source_text,
                prompt_name=req.prompt_name,
                assignment=req.assignment,
                calibration_mode=req.calibration_mode,
                top_k_explanations=req.top_k_explanations,
                mode_override=mode_override,
                miner_mode=req.miner_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return ScoreResponse(**result)

    return app


def main() -> None:
    """CLI entrypoint (`aes-demo`) to run local FastAPI demo server."""
    import uvicorn

    host = os.environ.get("AES_HOST", "127.0.0.1")
    port = int(os.environ.get("AES_PORT", "8000"))
    uvicorn.run("aes_am.web.app:create_app", factory=True, host=host, port=port, reload=False)


# Defer real PyTorch loading until lifespan startup or first request when imported by uvicorn
app = create_app() if os.environ.get("AES_DISABLE_MODULE_APP", "0") != "1" else None
