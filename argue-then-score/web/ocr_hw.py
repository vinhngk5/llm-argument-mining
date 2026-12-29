"""Handwriting OCR: EasyOCR (CRAFT) finds the text boxes, TrOCR (handwritten) reads each short line segment.

TrOCR squashes its input to 384x384, so a whole page line (very wide) is unreadable. We therefore group the
detected word boxes into lines and read each line in chunks of a few words.

Model folder: env TROCR_DIR, default ~/trocr_model (~1.3 GB, not part of the repo).
"""
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

TROCR_DIR = Path(os.environ.get("TROCR_DIR", str(Path.home() / "trocr_model")))
_LOCK = threading.Lock()
_state = {}


def available():
    return (TROCR_DIR / "model.safetensors").exists()


def _models():
    if "trocr" not in _state:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
        _state["proc"] = TrOCRProcessor.from_pretrained(str(TROCR_DIR))
        _state["dev"] = "cuda" if torch.cuda.is_available() else "cpu"   # GPU on Colab, CPU elsewhere
        _state["trocr"] = VisionEncoderDecoderModel.from_pretrained(str(TROCR_DIR)).to(_state["dev"]).eval()
        _state["torch"] = torch
    return _state


def _reader(existing=None):
    if existing is not None:
        _state["reader"] = existing
    if "reader" not in _state:
        import easyocr
        import torch
        _state["reader"] = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    return _state["reader"]


def clean_ink(img: Image.Image) -> Image.Image:
    """Remove paper colour, shadows and faint grid lines; keep the pen strokes (white background, dark ink).

    Measured on a phone photo of cursive handwriting on squared paper: CER 19.3% -> 8.5%, WER 35.2% -> 21.6%.
    """
    import cv2
    a = np.array(img.convert("RGB"))
    k = max(31, (min(a.shape[:2]) // 8) | 1)
    bg = np.stack([cv2.medianBlur(a[..., c], k) for c in range(3)], -1).astype(np.float32) + 1
    n = np.clip(a.astype(np.float32) / bg, 0, 1).min(axis=2)
    out = np.clip((n - 0.55) / 0.35, 0, 1)
    return Image.fromarray((np.stack([out] * 3, -1) * 255).astype(np.uint8))


def _group_lines(boxes):
    """boxes: [x_min, x_max, y_min, y_max] -> list of lines, each a list of boxes sorted left->right."""
    boxes = sorted(boxes, key=lambda b: (b[2] + b[3]) / 2)
    lines = []
    for b in boxes:
        cy, h = (b[2] + b[3]) / 2, b[3] - b[2]
        for ln in lines:
            if abs(cy - ln["cy"]) < 0.55 * max(h, ln["h"]):
                ln["boxes"].append(b)
                n = len(ln["boxes"])
                ln["cy"] += (cy - ln["cy"]) / n
                ln["h"] += (h - ln["h"]) / n
                break
        else:
            lines.append({"cy": cy, "h": h, "boxes": [b]})
    lines.sort(key=lambda l: l["cy"])
    return [sorted(l["boxes"], key=lambda b: b[0]) for l in lines]


def _chunks(line, max_aspect=5.5):
    """Split one line of word boxes into crops whose width/height stays small enough for TrOCR."""
    y0 = min(b[2] for b in line)
    y1 = max(b[3] for b in line)
    h = max(1, y1 - y0)
    out, cur = [], []
    for b in line:
        if cur and (b[1] - cur[0][0]) / h > max_aspect:
            out.append(cur)
            cur = []
        cur.append(b)
    if cur:
        out.append(cur)
    return [(min(b[0] for b in c), max(b[1] for b in c), y0, y1) for c in out]


def read_handwriting(img: Image.Image, easyocr_reader=None, max_side=1800):
    """Return the recognised text (one line per handwritten line)."""
    img = img.convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((int(img.size[0] * s), int(img.size[1] * s)))
    arr = np.array(img)
    with _LOCK:
        reader = _reader(easyocr_reader)
        horiz, free = reader.detect(arr, width_ths=0.3, add_margin=0.1)
        boxes = [list(map(float, b)) for b in horiz[0]]
        for poly in free[0]:  # tilted boxes -> axis-aligned
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            boxes.append([min(xs), max(xs), min(ys), max(ys)])
        if not boxes:
            return ""
        st = _models()
        proc, model, torch = st["proc"], st["trocr"], st["torch"]
        W, H = img.size
        pad = 6
        try:
            src = clean_ink(img)   # detection ran on the original; recognition reads the cleaned strokes
        except Exception:
            src = img
        crops, layout = [], []
        for li, line in enumerate(_group_lines(boxes)):
            for (x0, x1, y0, y1) in _chunks(line):
                box = (max(0, int(x0) - pad), max(0, int(y0) - pad), min(W, int(x1) + pad), min(H, int(y1) + pad))
                crops.append(src.crop(box))
                layout.append(li)
        texts = []
        for i in range(0, len(crops), 8):
            pv = proc(images=crops[i:i + 8], return_tensors="pt").pixel_values.to(st["dev"])
            with torch.no_grad():
                ids = model.generate(pv, max_new_tokens=48, num_beams=3)
            texts += proc.batch_decode(ids, skip_special_tokens=True)
    lines = {}
    for li, t in zip(layout, texts):
        lines.setdefault(li, []).append(t.strip())
    return "\n".join(" ".join(v) for _, v in sorted(lines.items()))
