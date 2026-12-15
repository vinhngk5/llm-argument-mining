"""Unit tests for Argument Mining BIO post-processing (Viterbi, rare-class boost, filtering, alignment)."""

from __future__ import annotations

import pytest

from llm_aes.miners.postprocess import (
    ArgumentSpan,
    PostprocessConfig,
    align_spans_to_sentences,
    apply_rare_class_boost,
    argmax_decode_bio,
    extract_spans_from_bio,
    filter_and_merge_spans,
    postprocess_bio_predictions,
    viterbi_decode_bio,
)

ID2LABEL = {
    0: "O",
    1: "B-Claim",
    2: "I-Claim",
    3: "B-Counterclaim",
    4: "I-Counterclaim",
}


def test_viterbi_prevents_illegal_bio_transitions() -> None:
    # Token 0 strongly favors I-Claim (illegal start); Token 1 favors I-Counterclaim after Claim (illegal)
    probs = [
        [0.30, 0.25, 0.45, 0.00, 0.00],
        [0.10, 0.15, 0.25, 0.05, 0.45],
    ]
    raw_tags, _ = argmax_decode_bio(probs, ID2LABEL)
    assert raw_tags == ["I-Claim", "I-Counterclaim"]  # invalid BIO sequence!

    vit_tags, _ = viterbi_decode_bio(probs, ID2LABEL)
    assert not vit_tags[0].startswith("I-")
    assert vit_tags[1] != "I-Counterclaim"  # cannot jump into I-Counterclaim without B-Counterclaim


def test_rare_class_boost_recovers_counterclaim() -> None:
    probs = [[0.10, 0.48, 0.00, 0.42, 0.00]]
    boosted = apply_rare_class_boost(probs, ID2LABEL, boosts={"Counterclaim": 1.4})
    assert pytest.approx(sum(boosted[0]), abs=1e-6) == 1.0
    assert boosted[0][3] > boosted[0][1]


def test_filter_and_merge_spans_and_sentence_alignment() -> None:
    text = "First claim here, still same claim. Short. Some people argue uniforms restrict freedom."
    spans = [
        ArgumentSpan(label="Claim", start=0, end=16, confidence=0.9),
        ArgumentSpan(label="Claim", start=18, end=35, confidence=0.8),  # 2-char gap -> merge
        ArgumentSpan(label="Evidence", start=36, end=42, confidence=0.95),  # 1 word -> drop
        ArgumentSpan(label="Counterclaim", start=43, end=85, confidence=0.85),
    ]
    cleaned = filter_and_merge_spans(spans, text, min_words=3, max_gap_chars=4)
    assert len(cleaned) == 2
    assert cleaned[0].label == "Claim" and cleaned[0].start == 0 and cleaned[0].end == 35
    assert cleaned[1].label == "Counterclaim"

    sentences = [
        "First claim here, still same claim.",
        "Short.",
        "Some people argue uniforms restrict freedom.",
    ]
    offsets = [(0, 35), (36, 42), (43, 85)]
    labels, confs = align_spans_to_sentences(sentences, offsets, cleaned)
    assert labels == ["Claim", "None", "Counterclaim"]
    assert confs[0] == 1.0 and confs[1] == 0.0 and confs[2] == 1.0


def test_full_postprocess_pipeline_ablation() -> None:
    text = "Some people argue uniforms hurt."
    sentences = [text]
    offsets = [(0, len(text))]
    # 5 tokens slightly favoring B-Claim/I-Claim, but Counterclaim is close enough for rare boost
    tok_offsets = [(0, 4), (5, 11), (12, 17), (18, 26), (27, 32)]
    tok_probs = [
        [0.05, 0.46, 0.01, 0.44, 0.04],
        [0.05, 0.05, 0.44, 0.05, 0.41],
        [0.05, 0.05, 0.44, 0.05, 0.41],
        [0.05, 0.05, 0.44, 0.05, 0.41],
        [0.05, 0.05, 0.44, 0.05, 0.41],
    ]
    raw_labels, _, _ = postprocess_bio_predictions(
        text,
        sentences,
        offsets,
        tok_probs,
        tok_offsets,
        ID2LABEL,
        config=PostprocessConfig(
            use_rare_class_boost=False,
            use_viterbi_bio=False,
            use_span_filter_merge=False,
        ),
    )
    pp_labels, _, spans = postprocess_bio_predictions(
        text,
        sentences,
        offsets,
        tok_probs,
        tok_offsets,
        ID2LABEL,
        config=PostprocessConfig(use_rare_class_boost=True, use_viterbi_bio=True),
    )
    assert raw_labels == ["Claim"]
    assert pp_labels == ["Counterclaim"]
    assert len(spans) == 1
    assert extract_spans_from_bio(["O"], [(0, 1)]) == []
