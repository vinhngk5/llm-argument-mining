"""ArguScore web demo - FastAPI backend.   Run:  python -m uvicorn app:app --port 8765   (from this folder; CUDA GPU required)"""
import io
import json
import random
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import scorer

ROOT = Path(__file__).resolve().parent
POSTS_FILE = ROOT / "discussion.json"
app = FastAPI(title="ArguScore")

PROMPTS = {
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
TARGETS = {"argumentative": 300, "opinion": 200, "narrative": 250, "independent": 300}


class ScoreIn(BaseModel):
    text: str
    prompt: str = ""
    target: int = 0
    lang: str = "en"
    compare: bool = False   # also run the untuned base model on the same essay
    feedback: bool = True   # let the model write tips (the Teacher batch turns it off to save time)


class PostIn(BaseModel):
    author: str = "Anonymous"
    message: str


@app.on_event("startup")
def _preload():
    scorer.get_engine()  # load the model at startup; raises (server does not start) without adapter or CUDA GPU


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/calibration")
def calibration():
    """static/calibration.json from tools/calibrate_val.py (Public Validation); {"available": false} until it is run."""
    if not scorer.CALIBRATION_FILE.exists():
        return {"available": False}
    try:
        data = json.loads(scorer.CALIBRATION_FILE.read_text(encoding="utf-8"))
    except ValueError:
        return {"available": False, "error": "calibration.json is not valid JSON"}
    # in_use: the thresholds were loaded when the server started (restart after writing a new file)
    return dict(data, available=True, in_use=bool(scorer._CAL))


@app.get("/api/prompt")
def prompt(type: str = "argumentative", exclude: str = ""):
    pool = [p for p in PROMPTS.get(type, PROMPTS["argumentative"]) if p != exclude] or PROMPTS["argumentative"]
    return {"type": type, "prompt": random.choice(pool), "target": TARGETS.get(type, 250)}


@app.get("/api/exam")
def exam():
    kinds = ["argumentative", "opinion", "independent"]
    return {"minutes": 60, "tasks": [{"type": k, "prompt": random.choice(PROMPTS[k]), "target": TARGETS[k]} for k in kinds]}


@app.post("/api/score")
def score(body: ScoreIn):
    if len(body.text) > 20000:
        raise HTTPException(413, "Essay too long (max 20,000 characters).")
    return scorer.analyze(body.text, body.target, "vi" if body.lang == "vi" else "en", body.compare,
                          tips=body.feedback, prompt=body.prompt[:2000])


@app.post("/api/score_stream")
def score_stream(body: ScoreIn):
    """Same scoring as /api/score, sent step by step as newline-delimited JSON (see scorer.analyze_stream)."""
    if len(body.text) > 20000:
        raise HTTPException(413, "Essay too long (max 20,000 characters).")
    return StreamingResponse(scorer.analyze_stream(body.text, body.target, "vi" if body.lang == "vi" else "en",
                                                   body.compare, body.feedback, body.prompt[:2000]),
                             media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


_ocr = None


@app.post("/api/ocr")
async def ocr(file: UploadFile = File(...)):
    """Handwritten/typed photo -> text. Needs `pip install easyocr` (or pytesseract + Tesseract)."""
    global _ocr
    data = await file.read()
    if len(data) > 10_000_000:
        raise HTTPException(413, "Image larger than 10 MB.")
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read this image.")
    try:  # best option for handwriting: EasyOCR finds the lines, TrOCR reads them (see ocr_hw.py)
        import ocr_hw
        if ocr_hw.available():
            from starlette.concurrency import run_in_threadpool
            text = await run_in_threadpool(ocr_hw.read_handwriting, img)
            if text.strip():
                return {"text": text, "engine": "trocr-handwritten"}
    except Exception as e:  # fall back to plain OCR below
        print("TrOCR failed, falling back:", repr(e))
    try:
        if _ocr is None:
            import easyocr
            import torch
            _ocr = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
        import numpy as np
        lines = _ocr.readtext(np.array(img), detail=0, paragraph=True)
        return {"text": "\n".join(lines), "engine": "easyocr"}
    except ImportError:
        pass
    try:
        import pytesseract
        return {"text": pytesseract.image_to_string(img), "engine": "tesseract"}
    except Exception:
        raise HTTPException(501, "OCR is not installed on the server. Run: pip install easyocr")


def _load_posts():
    try:
        return json.loads(POSTS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return [{"id": 1, "author": "ArguScore team", "ts": int(time.time()),
                 "message": "Welcome! Share essay tips, favourite prompts, or questions about your feedback here."}]


@app.get("/api/discussion")
def posts():
    return sorted(_load_posts(), key=lambda p: -p["ts"])


@app.post("/api/discussion")
def add_post(body: PostIn):
    msg = body.message.strip()[:1000]
    if not msg:
        raise HTTPException(400, "Message is empty.")
    items = _load_posts()
    items.append({"id": max([p["id"] for p in items] + [0]) + 1, "author": (body.author.strip() or "Anonymous")[:40],
                  "ts": int(time.time()), "message": msg})
    POSTS_FILE.write_text(json.dumps(items[-200:], ensure_ascii=False, indent=1), encoding="utf-8")
    return {"ok": True}
