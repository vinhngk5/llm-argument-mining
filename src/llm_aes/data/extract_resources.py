"""Extract ASAP 2.0 official rubric and source texts with OCR review artifacts (`ADR-002`)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import docx
import numpy as np
import pymupdf
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

from llm_aes.data.loader import DEFAULT_RAW_DIR, build_prompt_assignment_map

_PYMUPDF: Any = pymupdf

DEFAULT_RUBRIC_OUT = Path("data/processed/rubric.json")
DEFAULT_SOURCES_OUT = Path("data/processed/source_texts.json")
DEFAULT_OCR_REVIEW_DIR = Path("data/processed/ocr_review")
RUBRIC_DOCX_NAME = "asap_scoring_rubric.docx"
SOURCE_PDF_SUBDIR = "ASAP2_source-texts"

OCR_UPSCALE_NOTE = (
    "Tiền xử lý ảnh hỗ trợ upscale, deskew và contrast enhancement nhằm cải thiện độ rõ cho "
    "Tesseract OCR; KHÔNG coi upscale là phương pháp khôi phục thông tin bị mất. "
    "Con người BẮT BUỘC đối chiếu 100% với ảnh gốc trước khi đặt verified_by_human=true."
)

OFFICIAL_FIVE_FACETS: tuple[dict[str, str], ...] = (
    {
        "id": "point_of_view_and_critical_thinking",
        "label_vi": "Quan điểm & Tư duy phản biện",
        "label_en": "Point of view & Critical thinking",
    },
    {
        "id": "source_evidence_and_reasoning",
        "label_vi": "Bằng chứng nguồn & Lý lẽ",
        "label_en": "Source evidence & Reasoning",
    },
    {
        "id": "organization_and_coherence",
        "label_vi": "Tổ chức & Tính mạch lạc",
        "label_en": "Organization & Coherence",
    },
    {
        "id": "language_facility_and_style",
        "label_vi": "Năng lực ngôn ngữ & Phong cách diễn đạt",
        "label_en": "Language facility & Style",
    },
    {
        "id": "grammar_usage_and_mechanics",
        "label_vi": "Ngữ pháp, Cách dùng từ & Quy chuẩn viết",
        "label_en": "Grammar, Usage & Mechanics",
    },
)


@dataclass(frozen=True)
class PromptResourceSpec:
    """Static metadata describing an ASAP 2.0 prompt and its source-text PDF."""

    prompt_name: str
    code: str
    grade_level: int
    pdf_filename: str
    is_image_only: bool
    low_resolution_pages: tuple[int, ...]
    non_source_ui_pages: tuple[int, ...] = ()


PROMPT_RESOURCE_SPECS: tuple[PromptResourceSpec, ...] = (
    PromptResourceSpec(
        prompt_name='"A Cowboy Who Rode the Waves"',
        code="IN5",
        grade_level=6,
        pdf_filename="IN5_a_cowboy_who_rode_the_waves.pdf",
        is_image_only=True,
        low_resolution_pages=(),
    ),
    PromptResourceSpec(
        prompt_name="Car-free cities",
        code="FL2",
        grade_level=10,
        pdf_filename="FL2_car-free_cities.pdf",
        is_image_only=False,
        low_resolution_pages=(),
    ),
    PromptResourceSpec(
        prompt_name="Does the electoral college work?",
        code="FL1",
        grade_level=9,
        pdf_filename="FL1_does_the_electoral_college_work.pdf",
        is_image_only=False,
        low_resolution_pages=(),
    ),
    PromptResourceSpec(
        prompt_name="Driverless cars",
        code="IN2",
        grade_level=10,
        pdf_filename="IN2_driverless_cars.pdf",
        is_image_only=True,
        low_resolution_pages=(2, 3),
        non_source_ui_pages=(2, 3, 4),
    ),
    PromptResourceSpec(
        prompt_name="Exploring Venus",
        code="IN3",
        grade_level=10,
        pdf_filename="IN3_exploring_venus.pdf",
        is_image_only=True,
        low_resolution_pages=(2, 3),
        non_source_ui_pages=(2, 3, 4),
    ),
    PromptResourceSpec(
        prompt_name="Facial action coding system",
        code="IN1",
        grade_level=10,
        pdf_filename="IN1_facial_action_coding_system.pdf",
        is_image_only=True,
        low_resolution_pages=(2, 3),
        non_source_ui_pages=(2, 3, 4),
    ),
    PromptResourceSpec(
        prompt_name="The Face on Mars",
        code="IN6",
        grade_level=8,
        pdf_filename="IN6_the_face_on_mars.pdf",
        is_image_only=True,
        low_resolution_pages=(),
    ),
)


class UnverifiedSourceTextError(ValueError):
    """Raised when `E2`-`E5` or downstream callers request unverified source texts."""


class RubricFacet(BaseModel):
    """One of the 5 recurring official rubric facets."""

    model_config = ConfigDict(frozen=True)

    id: str
    label_vi: str
    label_en: str


class RubricDocument(BaseModel):
    """Verbatim extracted ASAP 2.0 `Holistic Rating Form` (`1`-`6`) + facet catalog."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    title: str
    intro: str
    scale_min: int = 1
    scale_max: int = 6
    levels: dict[str, str]
    official_five_facets: list[RubricFacet]
    source_docx: str
    source_docx_sha256: str
    sha256: str


class SourcePassage(BaseModel):
    """Single source passage or OCR page extracted from an ASAP 2.0 source PDF."""

    model_config = ConfigDict(frozen=True)

    passage_id: str
    title: str
    author: str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    is_low_resolution: bool = False
    is_source_content: bool = True
    text: str
    word_count: int = Field(ge=0)


class PromptSourceText(BaseModel):
    """Source-text package for one prompt with verification gate metadata."""

    model_config = ConfigDict(frozen=True)

    prompt_name: str
    grade_level: int
    source_pdf: str
    extraction_method: str
    ocr_preprocessing: list[str] = Field(default_factory=list)
    ocr_upscale_note: str | None = None
    low_resolution_pages: list[int] = Field(default_factory=list)
    non_source_ui_pages: list[int] = Field(default_factory=list)
    paragraph_numbering_convention: str | None = None
    verified_by_human: bool = False
    verified_at_utc: str | None = None
    assignment: str
    passages: list[SourcePassage]
    combined_text: str
    sha256: str


class SourceTextsBundle(BaseModel):
    """Top-level `data/processed/source_texts.json` contract (`ADR-002`)."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    prompts: dict[str, PromptSourceText]


@dataclass(frozen=True)
class RenderedPageInfo:
    """Metadata recorded for each rendered image-only PDF page."""

    prompt_name: str
    code: str
    pdf_filename: str
    page_num: int
    image_path: Path
    native_width: int
    native_height: int
    native_ppi_x: float
    native_ppi_y: float
    is_low_resolution: bool
    upscale_factor: int
    skew_angle_deg: float
    ocr_word_count: int
    ocr_text: str


OCRFn = Callable[[Image.Image], str]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    without_hash = {k: v for k, v in payload.items() if k != "sha256"}
    encoded = json.dumps(without_hash, sort_keys=True, ensure_ascii=False).encode(
        "utf-8"
    )
    return _sha256_bytes(encoded)


def extract_rubric_from_docx(docx_path: Path) -> RubricDocument:
    """Extract verbatim `Holistic Rating Form` (`1`-`6`) from `asap_scoring_rubric.docx`."""
    if not docx_path.exists():
        raise FileNotFoundError(f"Missing official rubric DOCX: {docx_path}")

    doc = docx.Document(str(docx_path))
    non_empty = [p.text for p in doc.paragraphs if p.text.strip()]
    if len(non_empty) < 8:
        raise ValueError(f"Unexpected rubric DOCX paragraph count: {len(non_empty)}")

    title = non_empty[0].strip()
    intro = non_empty[1].strip()
    score_pattern = re.compile(r"^SCORE OF ([1-6]):")

    level_chunks: dict[str, list[str]] = {}
    current_level: str | None = None
    for raw_para in non_empty[2:]:
        match = score_pattern.match(raw_para.lstrip())
        if match:
            current_level = match.group(1)
            level_chunks[current_level] = [raw_para]
        elif current_level is not None:
            level_chunks[current_level].append(raw_para)

    expected_levels = ("6", "5", "4", "3", "2", "1")
    missing = [lvl for lvl in expected_levels if lvl not in level_chunks]
    if missing:
        raise ValueError(f"Missing rubric score levels in DOCX: {missing}")

    levels: dict[str, str] = {}
    for lvl in expected_levels:
        joined = ""
        for part in level_chunks[lvl]:
            if not joined:
                joined = part
            elif joined.endswith((" ", "\t")) or part.startswith((" ", "\t")):
                joined += part
            else:
                joined += " " + part
        levels[lvl] = joined.strip()

    facets = [RubricFacet.model_validate(item) for item in OFFICIAL_FIVE_FACETS]
    source_sha = _sha256_bytes(docx_path.read_bytes())

    draft_dict: dict[str, Any] = {
        "schema_version": "1.0",
        "title": title,
        "intro": intro,
        "scale_min": 1,
        "scale_max": 6,
        "levels": levels,
        "official_five_facets": [f.model_dump() for f in facets],
        "source_docx": docx_path.name,
        "source_docx_sha256": source_sha,
    }
    return RubricDocument(
        **draft_dict,
        sha256=_canonical_sha256(draft_dict),
    )


def _join_wrapped_lines(lines: Sequence[str]) -> str:
    joined = ""
    for line in lines:
        chunk = line.strip()
        if not chunk:
            continue
        if not joined:
            joined = chunk
        elif joined.endswith("-") and chunk[0].islower():
            joined = joined + chunk
        else:
            joined = f"{joined} {chunk}"
    return joined


def _rebuild_paragraphs(body_lines: Sequence[str]) -> str:
    paragraphs: list[str] = []
    current: list[str] = []
    for raw in body_lines:
        stripped = raw.strip()
        if not stripped:
            if current:
                paragraphs.append(_join_wrapped_lines(current))
                current = []
            continue
        is_indented = raw.startswith(("      ", "\t"))
        if is_indented and current:
            paragraphs.append(_join_wrapped_lines(current))
            current = [stripped]
        else:
            current.append(stripped)
    if current:
        paragraphs.append(_join_wrapped_lines(current))
    return "\n\n".join(paragraphs)


def extract_fl_passages(pdf_path: Path, code: str) -> list[SourcePassage]:
    """Extract clean passages from text-searchable `FL*` source PDFs using `pymupdf`."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing FL source PDF: {pdf_path}")

    doc: Any = _PYMUPDF.open(str(pdf_path))
    tagged_lines: list[tuple[int, str]] = []
    for page_idx, page in enumerate(doc, 1):
        raw_text = str(page.get_text("text"))
        page_lines = raw_text.splitlines()
        if any("# Words 0/4000" in ln for ln in page_lines):
            # Final page replicates the student prompt instruction box, not source text.
            continue
        for ln in page_lines:
            stripped = ln.strip()
            if re.fullmatch(r"Stimulus\s+\d+", stripped):
                continue
            if re.fullmatch(r"\d{1,5}", stripped):
                continue
            tagged_lines.append((page_idx, ln))

    source_header_re = re.compile(r"^Source\s+(\d+):\s*(.*)$")
    blocks: list[list[tuple[int, str]]] = []
    current_block: list[tuple[int, str]] = []
    started = False
    for page_idx, ln in tagged_lines:
        if source_header_re.match(ln.strip()):
            if current_block:
                blocks.append(current_block)
            current_block = [(page_idx, ln)]
            started = True
        elif started:
            current_block.append((page_idx, ln))
    if current_block:
        blocks.append(current_block)

    passages: list[SourcePassage] = []
    for idx, block in enumerate(blocks, 1):
        page_nums = sorted({p for p, _ in block})
        raw_lines = [ln for _, ln in block]

        # Separate Source header + optional `by Author` block from passage body.
        title_lines: list[str] = []
        author_lines: list[str] = []
        body_start_idx = len(raw_lines)
        in_author = False
        for li, raw in enumerate(raw_lines):
            stripped = raw.strip()
            if not stripped:
                if title_lines:
                    body_start_idx = li + 1
                    break
                continue
            if raw.startswith(("        ", "\t")):
                body_start_idx = li
                break
            if li == 0:
                m_src = source_header_re.match(stripped)
                title_lines.append(m_src.group(2).strip() if m_src else stripped)
            elif not in_author and stripped.lower().startswith("by "):
                in_author = True
                author_lines.append(stripped[3:].strip())
            elif in_author:
                author_lines.append(stripped)
            else:
                title_lines.append(stripped)

        title = " ".join(part for part in title_lines if part).strip()
        author = " ".join(part for part in author_lines if part).strip() or None
        clean_text = _rebuild_paragraphs(raw_lines[body_start_idx:])
        passages.append(
            SourcePassage(
                passage_id=f"{code}_S{idx}",
                title=title or f"Source {idx}",
                author=author,
                page_numbers=page_nums,
                is_low_resolution=False,
                text=clean_text,
                word_count=len(clean_text.split()),
            )
        )
    return passages


def _extract_native_page_image(
    doc: Any, page: Any
) -> tuple[Image.Image, int, int, float, float]:
    """Extract embedded RGB image composited over white, preserving native scan pixels."""
    w_in = float(page.rect.width) / 72.0
    h_in = float(page.rect.height) / 72.0

    raw_images: list[tuple[Any, ...]] = list(page.get_images(full=True))
    best_info: tuple[int, int, int, int] | None = None  # (area, xref, smask, w)
    for img in raw_images:
        xref = int(img[0])
        smask = int(img[1])
        w = int(img[2])
        h = int(img[3])
        cs_name = str(img[5])
        if (
            "Gray" in cs_name
            and smask == 0
            and any(int(im[1]) == xref for im in raw_images)
        ):
            # Skip standalone SMask channel referenced by an RGB parent image.
            continue
        area = w * h
        if best_info is None or area > best_info[0]:
            best_info = (area, xref, smask, w)

    if best_info is not None:
        _, xref, smask, _ = best_info
        base_pix: Any = _PYMUPDF.Pixmap(doc, xref)
        if smask > 0:
            mask_pix: Any = _PYMUPDF.Pixmap(doc, smask)
            rgba_pix: Any = _PYMUPDF.Pixmap(base_pix, mask_pix)
            pil_rgba = Image.open(
                io.BytesIO(cast(bytes, rgba_pix.tobytes("png")))
            ).convert("RGBA")
            white_bg = Image.new("RGBA", pil_rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(white_bg, pil_rgba).convert("RGB")
        else:
            rgb_pix: Any = (
                base_pix
                if int(base_pix.n) == 3
                else _PYMUPDF.Pixmap(_PYMUPDF.csRGB, base_pix)
            )
            composited = Image.open(
                io.BytesIO(cast(bytes, rgb_pix.tobytes("png")))
            ).convert("RGB")
        ppi_x = round(composited.width / w_in, 1) if w_in > 0 else 0.0
        ppi_y = round(composited.height / h_in, 1) if h_in > 0 else 0.0
        return composited, composited.width, composited.height, ppi_x, ppi_y

    fallback_pix: Any = page.get_pixmap(dpi=300, alpha=False)
    img_fb = Image.open(io.BytesIO(cast(bytes, fallback_pix.tobytes("png")))).convert(
        "RGB"
    )
    ppi_x = round(img_fb.width / w_in, 1) if w_in > 0 else 300.0
    ppi_y = round(img_fb.height / h_in, 1) if h_in > 0 else 300.0
    return img_fb, img_fb.width, img_fb.height, ppi_x, ppi_y


def _estimate_skew_angle(gray_image: Image.Image) -> float:
    """Estimate tiny scan skew within `[-3.0, +3.0]` degrees via projection variance."""
    scale_w = min(600, gray_image.width)
    scale_h = max(32, int(gray_image.height * (scale_w / max(gray_image.width, 1))))
    small = gray_image.resize((scale_w, scale_h), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    ink = (arr < 200.0).astype(np.float32)
    if float(ink.sum()) < 25.0:
        return 0.0

    best_angle = 0.0
    best_score = -1.0
    for angle in np.arange(-3.0, 3.01, 0.25):
        rotated = ndimage.rotate(
            ink,
            float(angle),
            reshape=False,
            order=0,
            mode="constant",
            cval=0.0,
        )
        row_sums = rotated.sum(axis=1)
        variance = float(np.var(row_sums))
        if variance > best_score:
            best_score = variance
            best_angle = float(angle)
    return best_angle if abs(best_angle) >= 0.25 else 0.0


def preprocess_image_for_ocr(image: Image.Image) -> tuple[Image.Image, int, float]:
    """Apply upscale, deskew, and contrast enhancement prior to Tesseract OCR.

    Note: Upscaling improves Tesseract character segmentation heuristics only;
    it NEVER recovers lost source pixel information.
    """
    rgb = image.convert("RGB")
    if rgb.width <= 650:
        upscale_factor = 3
    elif rgb.width <= 1400:
        upscale_factor = 2
    else:
        upscale_factor = 1

    if upscale_factor > 1:
        resized = rgb.resize(
            (rgb.width * upscale_factor, rgb.height * upscale_factor),
            Image.Resampling.LANCZOS,
        )
    else:
        resized = rgb

    gray = ImageOps.grayscale(resized)
    skew_angle = _estimate_skew_angle(gray)
    if abs(skew_angle) >= 0.25:
        gray = gray.rotate(
            skew_angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=255,
        )

    contrasted = ImageOps.autocontrast(gray, cutoff=1)
    contrasted = ImageEnhance.Contrast(contrasted).enhance(1.4)
    sharpened = contrasted.filter(ImageFilter.SHARPEN)
    return sharpened, upscale_factor, skew_angle


def _default_tesseract_ocr(image: Image.Image) -> str:
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "System binary `tesseract` is not installed. Request human approval "
            "and install `tesseract-ocr` before running OCR extraction."
        )
    return str(pytesseract.image_to_string(image, lang="eng", config="--psm 3"))


def _clean_ocr_text(raw_ocr: str) -> str:
    lines = [ln.rstrip() for ln in raw_ocr.splitlines()]
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


_UI_TAIL_MARKER_RE = re.compile(
    r"^(?:Prewriting/Planning|Now check your writing using this Editing Checklist\.|"
    r"You have (?:just )?read the article|Final Draft)\b",
    re.IGNORECASE,
)


def strip_in_ui_chrome(raw_text: str) -> str:
    """Strip assessment UI headers, tab bars, photo credits, and trailing editor boxes."""
    cleaned_lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if _UI_TAIL_MARKER_RE.match(stripped):
            break
        if "| Prewriting/Planning" in stripped and "| Checklist" in stripped:
            continue
        if re.match(
            r'^Read the article\s+[“"].+[”"]\s*Then answer the questions?\.?$',
            stripped,
        ):
            continue
        if stripped == "Leo Macario / Alamy Stock Photo":
            continue
        cleaned_lines.append(line.rstrip())
    text = "\n".join(cleaned_lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def render_and_ocr_image_pdf(
    spec: PromptResourceSpec,
    pdf_path: Path,
    pages_dir: Path,
    *,
    ocr_fn: OCRFn | None = None,
) -> tuple[list[SourcePassage], list[RenderedPageInfo]]:
    """Render all pages of an image-only PDF to PNG and run preprocessed OCR."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing IN* source PDF: {pdf_path}")

    pages_dir.mkdir(parents=True, exist_ok=True)
    effective_ocr = ocr_fn or _default_tesseract_ocr
    doc: Any = _PYMUPDF.open(str(pdf_path))

    passages: list[SourcePassage] = []
    page_infos: list[RenderedPageInfo] = []
    for page_num, page in enumerate(doc, 1):
        native_img, w_px, h_px, ppi_x, ppi_y = _extract_native_page_image(doc, page)
        png_path = pages_dir / f"{spec.code}_p{page_num:02d}.png"
        native_img.save(png_path, format="PNG")

        preprocessed, upscale_factor, skew_angle = preprocess_image_for_ocr(native_img)
        raw_ocr = effective_ocr(preprocessed)
        clean_ocr = _clean_ocr_text(raw_ocr)
        is_low_res = page_num in spec.low_resolution_pages
        is_source = page_num not in spec.non_source_ui_pages
        final_text = strip_in_ui_chrome(clean_ocr) if is_source else clean_ocr
        wc = len(final_text.split())
        pdf_label = str(page.get_text("text")).strip() or f"{spec.code} Page {page_num}"

        passages.append(
            SourcePassage(
                passage_id=f"{spec.code}_P{page_num}",
                title=pdf_label,
                author=None,
                page_numbers=[page_num],
                is_low_resolution=is_low_res,
                is_source_content=is_source,
                text=final_text,
                word_count=wc,
            )
        )
        page_infos.append(
            RenderedPageInfo(
                prompt_name=spec.prompt_name,
                code=spec.code,
                pdf_filename=spec.pdf_filename,
                page_num=page_num,
                image_path=png_path,
                native_width=w_px,
                native_height=h_px,
                native_ppi_x=ppi_x,
                native_ppi_y=ppi_y,
                is_low_resolution=is_low_res,
                upscale_factor=upscale_factor,
                skew_angle_deg=skew_angle,
                ocr_word_count=wc,
                ocr_text=clean_ocr,
            )
        )
    return passages, page_infos


def build_ocr_review_guide(
    page_infos: Sequence[RenderedPageInfo],
    review_dir: Path,
) -> Path:
    """Write Vietnamese manual OCR verification guide (`T2.1c`) under `ocr_review/`."""
    guide_path = review_dir / "review_guide.md"
    lines: list[str] = [
        "# Hướng dẫn Xác minh Thủ công OCR Văn bản Nguồn (`T2.1c` — `ADR-002`)",
        "",
        f"> **Cảnh báo Quan trọng**: {OCR_UPSCALE_NOTE}",
        "> **Quy trình**: Mở từng ảnh PNG bên dưới, đối chiếu từng câu/chữ với bản OCR nháp tương ứng trong `data/processed/source_texts.json`, chỉnh sửa sai sót (đặc biệt trên **6 trang độ phân giải thấp `52–55 PPI`** được đánh dấu `LOW-RES 52-55 PPI`), rồi mới cập nhật `verified_by_human: true` và `verified_at_utc`.",
        "",
        "## 1. Bảng Tổng hợp 14 Trang Ảnh Cần Xác minh",
        "",
        "| Mã | Đề bài | Trang | Độ phân giải Gốc | Flag `52–55 PPI` | Upscale | Skew (°) | Số từ OCR nháp | File Ảnh PNG |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for info in page_infos:
        rel_img = f"pages/{info.image_path.name}"
        flag = "⚠️ **LOW-RES 52–55 PPI**" if info.is_low_resolution else "Bình thường"
        dims = f"{info.native_width}×{info.native_height} (~{info.native_ppi_x:.0f}×{info.native_ppi_y:.0f} ppi)"
        lines.append(
            f"| `{info.code}` | `{info.prompt_name}` | `{info.page_num}` | `{dims}` | {flag} | `{info.upscale_factor}x` | `{info.skew_angle_deg:+.2f}` | `{info.ocr_word_count}` | [`{info.image_path.name}`]({rel_img}) |"
        )

    lines.extend(["", "## 2. Chi tiết Từng Trang Để Đối chiếu & Ký Xác nhận", ""])
    for info in page_infos:
        rel_img = f"pages/{info.image_path.name}"
        badge = (
            " ⚠️ `[LOW-RES 52–55 PPI — KIỂM TRA KỸ TỪNG CHỮ]`"
            if info.is_low_resolution
            else ""
        )
        lines.extend(
            [
                f"### `- [ ]` `{info.code}` Trang {info.page_num} — `{info.prompt_name}`{badge}",
                f"- **Ảnh đối chiếu**: [`{rel_img}`]({rel_img}) (`{info.native_width}×{info.native_height}`, upscale `{info.upscale_factor}x`, deskew `{info.skew_angle_deg:+.2f}°`)",
                "- **Văn bản OCR nháp**:",
                "```text",
                info.ocr_text,
                "```",
                "",
            ]
        )

    guide_path.write_text("\n".join(lines), encoding="utf-8")
    return guide_path


def build_combined_source_text(passages: Sequence[SourcePassage]) -> str:
    """Join only genuine reading-source passages into prompt `combined_text`."""
    source_only = [p for p in passages if p.is_source_content]
    if len(source_only) == 1 and source_only[0].text.lstrip().startswith(
        source_only[0].title
    ):
        return f"[{source_only[0].passage_id}]\n{source_only[0].text}"
    return "\n\n".join(f"[{p.passage_id}] {p.title}\n{p.text}" for p in source_only)


def recompute_prompt_integrity(prompt: PromptSourceText) -> PromptSourceText:
    """Recalculate word counts, `combined_text` (excluding UI pages), and canonical `sha256`."""
    fixed_passages = [
        p.model_copy(update={"word_count": len(p.text.split())})
        for p in prompt.passages
    ]
    combined = build_combined_source_text(fixed_passages)
    payload = prompt.model_copy(
        update={"passages": fixed_passages, "combined_text": combined}
    ).model_dump()
    return PromptSourceText(
        **{k: v for k, v in payload.items() if k != "sha256"},
        sha256=_canonical_sha256(payload),
    )


def extract_all_resources(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    rubric_out: Path = DEFAULT_RUBRIC_OUT,
    sources_out: Path = DEFAULT_SOURCES_OUT,
    ocr_review_dir: Path = DEFAULT_OCR_REVIEW_DIR,
    ocr_fn: OCRFn | None = None,
) -> tuple[RubricDocument, SourceTextsBundle, list[RenderedPageInfo]]:
    """Extract `rubric.json`, draft `source_texts.json` (`verified_by_human=False`), and OCR review PNGs."""
    rubric = extract_rubric_from_docx(raw_dir / RUBRIC_DOCX_NAME)
    rubric_out.parent.mkdir(parents=True, exist_ok=True)
    rubric_out.write_text(rubric.model_dump_json(indent=2) + "\n", encoding="utf-8")

    assignment_map = build_prompt_assignment_map(raw_dir=raw_dir)
    pdf_dir = raw_dir / SOURCE_PDF_SUBDIR
    pages_dir = ocr_review_dir / "pages"

    prompts_dict: dict[str, PromptSourceText] = {}
    all_page_infos: list[RenderedPageInfo] = []

    for spec in PROMPT_RESOURCE_SPECS:
        pdf_path = pdf_dir / spec.pdf_filename
        if spec.is_image_only:
            passages, page_infos = render_and_ocr_image_pdf(
                spec, pdf_path, pages_dir, ocr_fn=ocr_fn
            )
            all_page_infos.extend(page_infos)
            extraction_method = (
                "pymupdf_render_tesseract_ocr_pending_human_verification"
            )
            ocr_steps = ["upscale", "deskew", "contrast_enhancement"]
            upscale_note: str | None = OCR_UPSCALE_NOTE
            numbering_note: str | None = (
                "[1]..[N] (chuẩn hóa từ ký hiệu số đoạn khoanh tròn trên ảnh PNG gốc)"
            )
        else:
            passages = extract_fl_passages(pdf_path, spec.code)
            extraction_method = "pymupdf_text"
            ocr_steps = []
            upscale_note = None
            numbering_note = None

        combined_text = build_combined_source_text(passages)
        draft_prompt: dict[str, Any] = {
            "prompt_name": spec.prompt_name,
            "grade_level": spec.grade_level,
            "source_pdf": spec.pdf_filename,
            "extraction_method": extraction_method,
            "ocr_preprocessing": ocr_steps,
            "ocr_upscale_note": upscale_note,
            "low_resolution_pages": list(spec.low_resolution_pages),
            "non_source_ui_pages": list(spec.non_source_ui_pages),
            "paragraph_numbering_convention": numbering_note,
            # NEVER set verified_by_human=True automatically; T2.1c requires 100% human verification.
            "verified_by_human": False,
            "verified_at_utc": None,
            "assignment": assignment_map[spec.prompt_name],
            "passages": [p.model_dump() for p in passages],
            "combined_text": combined_text,
        }
        prompts_dict[spec.prompt_name] = PromptSourceText(
            **draft_prompt,
            sha256=_canonical_sha256(draft_prompt),
        )

    bundle = SourceTextsBundle(prompts=prompts_dict)
    sources_out.parent.mkdir(parents=True, exist_ok=True)
    sources_out.write_text(bundle.model_dump_json(indent=2) + "\n", encoding="utf-8")

    ocr_review_dir.mkdir(parents=True, exist_ok=True)
    build_ocr_review_guide(all_page_infos, ocr_review_dir)
    return rubric, bundle, all_page_infos


def load_rubric(path: Path = DEFAULT_RUBRIC_OUT) -> RubricDocument:
    """Load extracted `rubric.json` and validate schema."""
    return RubricDocument.model_validate_json(path.read_text(encoding="utf-8"))


def load_source_texts(
    path: Path = DEFAULT_SOURCES_OUT,
    *,
    require_verified: bool = True,
    prompt_names: Sequence[str] | None = None,
) -> SourceTextsBundle:
    """Load `source_texts.json`, failing closed if `verified_by_human != True`."""
    bundle = SourceTextsBundle.model_validate_json(path.read_text(encoding="utf-8"))
    if require_verified:
        targets = (
            list(prompt_names)
            if prompt_names is not None
            else list(bundle.prompts.keys())
        )
        unverified = [
            name
            for name in targets
            if name not in bundle.prompts or not bundle.prompts[name].verified_by_human
        ]
        if unverified:
            raise UnverifiedSourceTextError(
                "Source text gate blocked: `verified_by_human != true` for prompts "
                f"{unverified}. Complete manual OCR verification (T2.1c) first."
            )
    return bundle


def main() -> None:
    """CLI entrypoint extracting `rubric.json`, draft `source_texts.json`, and OCR review PNGs."""
    parser = argparse.ArgumentParser(
        description="Extract ASAP 2.0 rubric DOCX and source PDFs (with OCR draft + review PNGs)."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--rubric-out", type=Path, default=DEFAULT_RUBRIC_OUT)
    parser.add_argument("--sources-out", type=Path, default=DEFAULT_SOURCES_OUT)
    parser.add_argument("--ocr-review-dir", type=Path, default=DEFAULT_OCR_REVIEW_DIR)
    args = parser.parse_args()

    rubric, bundle, page_infos = extract_all_resources(
        raw_dir=args.raw_dir,
        rubric_out=args.rubric_out,
        sources_out=args.sources_out,
        ocr_review_dir=args.ocr_review_dir,
    )
    print(f"Rubric extracted ({len(rubric.levels)} levels) -> {args.rubric_out}")
    print(
        f"Draft source texts extracted ({len(bundle.prompts)} prompts, verified_by_human=False) -> "
        f"{args.sources_out}"
    )
    print(
        f"Rendered {len(page_infos)} image-only pages + review guide -> "
        f"{args.ocr_review_dir / 'review_guide.md'}"
    )


if __name__ == "__main__":
    main()
