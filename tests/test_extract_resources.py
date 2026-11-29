"""Unit and integration tests for `llm_aes.data.extract_resources` (`AC-04`, `ADR-002`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from llm_aes.data.extract_resources import (
    DEFAULT_RAW_DIR,
    DEFAULT_RUBRIC_OUT,
    DEFAULT_SOURCES_OUT,
    OFFICIAL_FIVE_FACETS,
    PromptResourceSpec,
    UnverifiedSourceTextError,
    extract_fl_passages,
    extract_rubric_from_docx,
    load_rubric,
    load_source_texts,
    preprocess_image_for_ocr,
    recompute_prompt_integrity,
    render_and_ocr_image_pdf,
    strip_in_ui_chrome,
)


def test_rubric_json_preserves_verbatim_docx_and_merges_score_1() -> None:
    """`rubric.json` reproduces verbatim ASAP 2.0 `Holistic Rating Form` (`1`-`6`) + SHA-256."""
    assert DEFAULT_RUBRIC_OUT.exists(), "Run `extract_resources` CLI first."
    doc_direct = extract_rubric_from_docx(DEFAULT_RAW_DIR / "asap_scoring_rubric.docx")
    loaded = load_rubric(DEFAULT_RUBRIC_OUT)

    assert loaded.title == "Holistic Rating Form"
    assert loaded.scale_min == 1
    assert loaded.scale_max == 6
    assert list(loaded.levels.keys()) == ["6", "5", "4", "3", "2", "1"]
    assert loaded.sha256 == doc_direct.sha256

    # Verbatim retention checks including original DOCX quirks and merged SCORE OF 1
    assert "generally using appropriate examples" in loaded.levels["5"]
    assert "exhibits adequate;" in loaded.levels["4"]
    assert "displays;" in loaded.levels["3"]
    assert "disjointed or incoherent essay;" in loaded.levels["1"]
    assert loaded.levels["1"].endswith("persistently interfere with meaning.")

    assert [f.id for f in loaded.official_five_facets] == [
        f["id"] for f in OFFICIAL_FIVE_FACETS
    ]


def test_fl_pdf_extractions_clean_ui_chrome() -> None:
    """`FL1` (3 passages) and `FL2` (4 passages) extract cleanly without prompt/UI noise."""
    pdf_dir = DEFAULT_RAW_DIR / "ASAP2_source-texts"
    fl1 = extract_fl_passages(
        pdf_dir / "FL1_does_the_electoral_college_work.pdf", "FL1"
    )
    fl2 = extract_fl_passages(pdf_dir / "FL2_car-free_cities.pdf", "FL2")

    assert len(fl1) == 3
    assert [p.passage_id for p in fl1] == ["FL1_S1", "FL1_S2", "FL1_S3"]
    assert "Electoral College" in fl1[0].title
    assert fl1[1].author == "Bradford Plumer"
    assert fl1[2].author == "Judge Richard A. Posner"

    assert len(fl2) == 4
    assert [p.passage_id for p in fl2] == ["FL2_S1", "FL2_S2", "FL2_S3", "FL2_S4"]

    for passage in fl1 + fl2:
        assert passage.word_count > 100
        assert "Stimulus 15" not in passage.text
        assert "# Words 0/4000" not in passage.text


def test_source_texts_verified_schema_and_fail_closed_gate(tmp_path: Path) -> None:
    """Verified `source_texts.json` passes `require_verified=True`, keeps UI pages isolated, and fail-closes unverified JSON."""
    assert DEFAULT_SOURCES_OUT.exists(), "Run `extract_resources` CLI first."
    bundle = load_source_texts(DEFAULT_SOURCES_OUT, require_verified=True)
    assert len(bundle.prompts) == 7

    for low_res_prompt in (
        "Facial action coding system",
        "Driverless cars",
        "Exploring Venus",
    ):
        item = bundle.prompts[low_res_prompt]
        assert item.low_resolution_pages == [2, 3]
        assert item.non_source_ui_pages == [2, 3, 4]
        assert len(item.passages) == 4
        assert [p.is_low_resolution for p in item.passages] == [
            False,
            True,
            True,
            False,
        ]
        assert [p.is_source_content for p in item.passages] == [
            True,
            False,
            False,
            False,
        ]
        assert item.verified_by_human is True
        assert item.verified_at_utc is not None
        assert item.ocr_upscale_note is not None
        assert "không coi upscale" in item.ocr_upscale_note.lower()

    # Check UI chrome & known OCR artifact elimination across all combined_text payloads
    forbidden_ui_or_typos = (
        "Prewriting/Planning",
        "Editing Checklist",
        "Final Draft",
        "10000",
        "Read the article",
        "Leo Macario / Alamy Stock Photo",
        "Magszine",
        "| was",
        "| had",
        "run ona",
        "World War Il",
        "powertul",
        "lllinois",
        "vaww.cricketmedia",
        "hitps://",
        "werel",
        "science.nssa.gov",
        "€D",
        "€9",
        "€>",
        "©}",
        "€}",
        "amateur Stargazer",
        "|f our sister",
    )
    for prompt_name, item in bundle.prompts.items():
        assert item.verified_by_human is True
        assert item.verified_at_utc is not None
        assert "pending_human" not in item.extraction_method
        assert item.sha256 == recompute_prompt_integrity(item).sha256
        assert item.assignment != "NA" and len(item.assignment) > 20
        for bad in forbidden_ui_or_typos:
            assert bad not in item.combined_text, (
                f"Found unexpected {bad!r} in {prompt_name}"
            )

    # Confirm dropped sentence in IN2 paragraph [3] is restored
    assert (
        "The car read the positive and negative polarity as messages in binary code."
        in bundle.prompts["Driverless cars"].combined_text
    )
    # Confirm standardized [1]..[N] paragraph badges across all 5 IN* sources
    for in_prompt in (
        '"A Cowboy Who Rode the Waves"',
        "Driverless cars",
        "Exploring Venus",
        "Facial action coding system",
        "The Face on Mars",
    ):
        assert "[1] " in bundle.prompts[in_prompt].combined_text

    # Confirm fail-closed gate still blocks synthetic unverified JSON
    unverified_raw = json.loads(DEFAULT_SOURCES_OUT.read_text(encoding="utf-8"))
    for pdata in unverified_raw["prompts"].values():
        pdata["verified_by_human"] = False
        pdata["verified_at_utc"] = None
    unverified_path = tmp_path / "unverified_source_texts.json"
    unverified_path.write_text(json.dumps(unverified_raw, indent=2), encoding="utf-8")

    with pytest.raises(UnverifiedSourceTextError, match="verified_by_human"):
        load_source_texts(unverified_path, require_verified=True)


def test_strip_in_ui_chrome_removes_headers_and_trailing_boxes() -> None:
    """`strip_in_ui_chrome` strips tab bars, article headers, and Prewriting/Editing tail boxes."""
    sample = (
        "A Cowboy Who Rode the Waves | Prewriting/Planning | Checklist\n\n"
        "Read the article “A Cowboy Who Rode the Waves.” Then answer the questions.\n\n"
        "A Cowboy Who Rode the Waves\n"
        "by Peggy Reif Miller\n\n"
        "[1] Real source paragraph.\n\n"
        "Prewriting/Planning\n"
        "Use the blank Prewriting/Planning space below\n"
        "10000\n"
    )
    cleaned = strip_in_ui_chrome(sample)
    assert (
        cleaned
        == "A Cowboy Who Rode the Waves\nby Peggy Reif Miller\n\n[1] Real source paragraph."
    )


def test_load_source_texts_allows_verified_subset_and_blocks_unverified_subset(
    tmp_path: Path,
) -> None:
    """`load_source_texts` succeeds only when all requested prompts are human-verified."""
    raw = json.loads(DEFAULT_SOURCES_OUT.read_text(encoding="utf-8"))
    raw["prompts"]["Car-free cities"]["verified_by_human"] = True
    raw["prompts"]["Driverless cars"]["verified_by_human"] = False
    raw["prompts"]["Driverless cars"]["verified_at_utc"] = None
    tmp_file = tmp_path / "source_texts.json"
    tmp_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    ok = load_source_texts(
        tmp_file, require_verified=True, prompt_names=["Car-free cities"]
    )
    assert ok.prompts["Car-free cities"].verified_by_human is True

    with pytest.raises(UnverifiedSourceTextError, match="Driverless cars"):
        load_source_texts(
            tmp_file, require_verified=True, prompt_names=["Driverless cars"]
        )


def test_preprocess_and_mocked_ocr_pipeline_independent_of_tesseract(
    tmp_path: Path,
) -> None:
    """OCR preprocessing + PDF pipeline run cleanly with an injected mock `ocr_fn`."""
    sample = Image.new("RGB", (550, 200), color="white")
    draw = ImageDraw.Draw(sample)
    draw.rectangle((40, 60, 480, 90), fill=(60, 60, 60))

    processed, upscale_factor, skew_angle = preprocess_image_for_ocr(sample)
    assert upscale_factor == 3
    assert processed.width >= 1650
    assert processed.mode == "L"
    assert -3.0 <= skew_angle <= 3.0

    spec = PromptResourceSpec(
        prompt_name='"A Cowboy Who Rode the Waves"',
        code="IN5",
        grade_level=6,
        pdf_filename="IN5_a_cowboy_who_rode_the_waves.pdf",
        is_image_only=True,
        low_resolution_pages=(),
    )
    seen_sizes: list[tuple[int, int]] = []

    def fake_ocr(img: Image.Image) -> str:
        seen_sizes.append(img.size)
        return "Mock OCR line 1.\n\nMock OCR line 2."

    passages, page_infos = render_and_ocr_image_pdf(
        spec,
        DEFAULT_RAW_DIR / "ASAP2_source-texts" / spec.pdf_filename,
        tmp_path / "pages",
        ocr_fn=fake_ocr,
    )
    assert len(passages) == 1
    assert len(page_infos) == 1
    assert seen_sizes[0][0] >= 1170 * 2
    assert passages[0].text == "Mock OCR line 1.\n\nMock OCR line 2."
    assert page_infos[0].image_path.exists()
