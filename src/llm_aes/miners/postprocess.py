"""Argument Mining post-processing: Rare-class boosting, Viterbi BIO decoding, span filtering, and sentence alignment.

All functions are pure Python (no heavy ML dependencies) so they can be unit-tested and ablated independently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

_CANONICAL_ROLE_MAP: dict[str, str] = {
    "lead": "Lead",
    "position": "Position",
    "claim": "Claim",
    "counterclaim": "Counterclaim",
    "rebuttal": "Rebuttal",
    "evidence": "Evidence",
    "concluding statement": "Concluding Statement",
    "concluding_statement": "Concluding Statement",
    "conclusion": "Concluding Statement",
    "none": "None",
    "o": "None",
}

DEFAULT_RARE_CLASS_BOOSTS: dict[str, float] = {
    "Counterclaim": 1.35,
    "Rebuttal": 1.45,
}


@dataclass(frozen=True, slots=True)
class PostprocessConfig:
    """Ablation switches controlling each Argument Mining post-processing stage."""

    use_rare_class_boost: bool = True
    use_viterbi_bio: bool = True
    use_span_filter_merge: bool = True
    rare_class_boosts: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RARE_CLASS_BOOSTS)
    )
    min_span_words: int = 3
    max_merge_gap_chars: int = 4


@dataclass(frozen=True, slots=True)
class ArgumentSpan:
    """A decoded character-level argument span."""

    label: str
    start: int
    end: int
    confidence: float = 1.0


def parse_bio_tag(tag: str) -> tuple[str, str]:
    """Parse a BIO tag like 'B-Counterclaim' or 'I-Concluding_Statement' into (prefix, canonical_role)."""
    clean = tag.strip()
    if not clean or clean.upper() == "O":
        return "O", "None"
    if len(clean) >= 2 and clean[1] == "-" and clean[0].upper() in ("B", "I"):
        prefix = clean[0].upper()
        raw_role = clean[2:].strip().lower().replace("_", " ")
        return prefix, _CANONICAL_ROLE_MAP.get(raw_role, clean[2:].strip())
    raw_role = clean.lower().replace("_", " ")
    return "B", _CANONICAL_ROLE_MAP.get(raw_role, clean)


def apply_rare_class_boost(
    probs: Sequence[Sequence[float]],
    id2label: Mapping[int, str],
    boosts: Mapping[str, float] = DEFAULT_RARE_CLASS_BOOSTS,
) -> list[list[float]]:
    """Multiply probabilities of rare argument roles (e.g. Counterclaim, Rebuttal) and renormalize."""
    if not probs:
        return []
    n_labels = len(probs[0])
    multipliers = [1.0] * n_labels
    for idx in range(n_labels):
        _, role = parse_bio_tag(id2label.get(idx, "O"))
        if role in boosts:
            multipliers[idx] = float(boosts[role])

    adjusted: list[list[float]] = []
    for row in probs:
        scaled = [max(0.0, float(p)) * multipliers[i] for i, p in enumerate(row)]
        total = sum(scaled)
        if total > 0.0:
            adjusted.append([val / total for val in scaled])
        else:
            adjusted.append([1.0 / n_labels] * n_labels)
    return adjusted


def _is_valid_bio_transition(prev_tag: str, next_tag: str) -> bool:
    prev_p, prev_role = parse_bio_tag(prev_tag)
    next_p, next_role = parse_bio_tag(next_tag)
    if next_p == "I":
        return prev_p in ("B", "I") and prev_role == next_role
    return True


def argmax_decode_bio(
    probs: Sequence[Sequence[float]],
    id2label: Mapping[int, str],
) -> tuple[list[str], list[float]]:
    """Greedy per-token argmax decoding (raw baseline without BIO transition constraints)."""
    tags: list[str] = []
    confs: list[float] = []
    for row in probs:
        best_idx = max(range(len(row)), key=lambda i: row[i])
        tags.append(id2label.get(best_idx, "O"))
        confs.append(float(row[best_idx]))
    return tags, confs


def viterbi_decode_bio(
    probs: Sequence[Sequence[float]],
    id2label: Mapping[int, str],
) -> tuple[list[str], list[float]]:
    """Decode the highest-probability valid BIO sequence using Viterbi dynamic programming."""
    n_tokens = len(probs)
    if n_tokens == 0:
        return [], []
    n_labels = len(probs[0])
    labels_by_idx = [id2label.get(i, "O") for i in range(n_labels)]
    neg_inf = -1e18

    allowed_prev: list[list[int]] = [
        [
            prev_i
            for prev_i in range(n_labels)
            if _is_valid_bio_transition(labels_by_idx[prev_i], labels_by_idx[curr_i])
        ]
        for curr_i in range(n_labels)
    ]

    def _logp(val: float) -> float:
        return math.log(max(val, 1e-12))

    # Step 0: cannot start with an I-* tag
    dp: list[float] = [
        neg_inf if parse_bio_tag(labels_by_idx[i])[0] == "I" else _logp(probs[0][i])
        for i in range(n_labels)
    ]
    backpointers: list[list[int]] = []

    for t in range(1, n_tokens):
        new_dp = [neg_inf] * n_labels
        bp = [0] * n_labels
        row = probs[t]
        for curr_i in range(n_labels):
            best_score = neg_inf
            best_prev = 0
            for prev_i in allowed_prev[curr_i]:
                cand = dp[prev_i]
                if cand > best_score:
                    best_score = cand
                    best_prev = prev_i
            if best_score > neg_inf / 2:
                new_dp[curr_i] = best_score + _logp(row[curr_i])
                bp[curr_i] = best_prev
        dp = new_dp
        backpointers.append(bp)

    best_last = max(range(n_labels), key=lambda i: dp[i])
    path = [best_last]
    for bp in reversed(backpointers):
        best_last = bp[best_last]
        path.append(best_last)
    path.reverse()

    tags = [labels_by_idx[idx] for idx in path]
    confs = [float(probs[t][idx]) for t, idx in enumerate(path)]
    return tags, confs


def extract_spans_from_bio(
    tags: Sequence[str],
    token_offsets: Sequence[tuple[int, int]],
    token_confs: Sequence[float] | None = None,
) -> list[ArgumentSpan]:
    """Convert BIO tags and token character offsets into contiguous ArgumentSpan objects."""
    spans: list[ArgumentSpan] = []
    confs = list(token_confs) if token_confs is not None else [1.0] * len(tags)

    active_role: str | None = None
    active_start = 0
    active_end = 0
    active_confs: list[float] = []

    def _flush() -> None:
        nonlocal active_role, active_confs
        if active_role is not None and active_end > active_start:
            mean_conf = sum(active_confs) / max(1, len(active_confs))
            spans.append(
                ArgumentSpan(
                    label=active_role,
                    start=active_start,
                    end=active_end,
                    confidence=mean_conf,
                )
            )
        active_role = None
        active_confs = []

    for tag, (start, end), conf in zip(tags, token_offsets, confs, strict=True):
        if end <= start:
            continue
        prefix, role = parse_bio_tag(tag)
        if prefix == "O" or role == "None":
            _flush()
        elif prefix == "B" or role != active_role:
            _flush()
            active_role = role
            active_start = start
            active_end = end
            active_confs = [conf]
        else:
            active_end = end
            active_confs.append(conf)

    _flush()
    return spans


def filter_and_merge_spans(
    spans: Sequence[ArgumentSpan],
    text: str,
    min_words: int = 3,
    max_gap_chars: int = 4,
) -> list[ArgumentSpan]:
    """Merge adjacent same-label spans separated by tiny punctuation gaps, then drop short noise spans."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    merged: list[ArgumentSpan] = [ordered[0]]

    for span in ordered[1:]:
        prev = merged[-1]
        gap = span.start - prev.end
        if span.label == prev.label and 0 <= gap <= max_gap_chars:
            combined_conf = (prev.confidence + span.confidence) / 2.0
            merged[-1] = ArgumentSpan(
                label=prev.label,
                start=prev.start,
                end=max(prev.end, span.end),
                confidence=combined_conf,
            )
        else:
            merged.append(span)

    return [
        span
        for span in merged
        if len(text[span.start : span.end].split()) >= min_words
    ]


def align_spans_to_sentences(
    sentences: Sequence[str],
    sentence_offsets: Sequence[tuple[int, int]],
    spans: Sequence[ArgumentSpan],
) -> tuple[list[str], list[float]]:
    """Map character-level spans to sentence-level labels via confidence-weighted overlap pooling."""
    labels: list[str] = []
    confidences: list[float] = []

    for _sent, (s_start, s_end) in zip(sentences, sentence_offsets, strict=True):
        scores_by_role: dict[str, float] = {}
        overlap_by_role: dict[str, int] = {}
        sent_len = max(1, s_end - s_start)

        for span in spans:
            ov = min(s_end, span.end) - max(s_start, span.start)
            if ov > 0:
                scores_by_role[span.label] = (
                    scores_by_role.get(span.label, 0.0) + ov * span.confidence
                )
                overlap_by_role[span.label] = overlap_by_role.get(span.label, 0) + ov

        if not scores_by_role:
            labels.append("None")
            confidences.append(0.0)
        else:
            best_role = max(scores_by_role, key=lambda role: scores_by_role[role])
            coverage = min(1.0, overlap_by_role[best_role] / sent_len)
            labels.append(best_role)
            confidences.append(round(coverage, 3))

    return labels, confidences


def postprocess_bio_predictions(
    text: str,
    sentences: Sequence[str],
    sentence_offsets: Sequence[tuple[int, int]],
    token_probs: Sequence[Sequence[float]],
    token_offsets: Sequence[tuple[int, int]],
    id2label: Mapping[int, str],
    config: PostprocessConfig | None = None,
) -> tuple[list[str], list[float], list[ArgumentSpan]]:
    """Run the configurable BIO post-processing pipeline from token probabilities to sentence labels."""
    cfg = config or PostprocessConfig()
    probs = (
        apply_rare_class_boost(token_probs, id2label, cfg.rare_class_boosts)
        if cfg.use_rare_class_boost
        else [list(row) for row in token_probs]
    )
    tags, confs = (
        viterbi_decode_bio(probs, id2label)
        if cfg.use_viterbi_bio
        else argmax_decode_bio(probs, id2label)
    )
    spans = extract_spans_from_bio(tags, token_offsets, confs)
    if cfg.use_span_filter_merge:
        spans = filter_and_merge_spans(
            spans,
            text,
            min_words=cfg.min_span_words,
            max_gap_chars=cfg.max_merge_gap_chars,
        )
    sent_labels, sent_confs = align_spans_to_sentences(sentences, sentence_offsets, spans)
    return sent_labels, sent_confs, spans
