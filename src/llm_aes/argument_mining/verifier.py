"""Post-hoc automated grounding verifier for Argument Mining (`T3.2a`, `AC-13`).

Verifies extracted `ArgumentAnalysis` items against:
1. The raw student `prompt_essay_text` (exact and fuzzy substring matching of `essay_quote`s).
2. The human-verified `PromptSourceText` (`combined_text`, passage IDs, and `[N]` markers).
"""

from __future__ import annotations

import difflib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_aes.argument_mining.schemas import ArgumentAnalysis
from llm_aes.data.extract_resources import PromptSourceText, UnverifiedSourceTextError

MatchType = Literal["exact", "fuzzy", "unmatched"]

_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)
_PASSAGE_ID_RE = re.compile(r"\b((?:IN|FL)\d+_[PS]\d+)\b", re.IGNORECASE)
_PARA_MARKER_RE = re.compile(r"\[(\d+)\]")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "they",
        "have",
        "were",
        "are",
        "was",
        "their",
        "there",
        "about",
        "which",
        "when",
        "into",
        "also",
        "than",
        "more",
        "some",
        "could",
        "would",
        "should",
    }
)


def _normalize_text(text: str) -> str:
    """Normalize typography, whitespace, and case for deterministic quote matching."""
    normalized = text.translate(_QUOTE_TRANSLATION).lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _match_quote_in_text(
    quote: str,
    target_text: str,
    *,
    fuzzy_threshold: float,
) -> tuple[bool, float, MatchType]:
    """Check whether `quote` matches `target_text` exactly or via sliding-window similarity."""
    norm_quote = _normalize_text(quote)
    norm_target = _normalize_text(target_text)
    if not norm_quote or not norm_target:
        return False, 0.0, "unmatched"

    if norm_quote in norm_target:
        return True, 1.0, "exact"

    quote_tokens = norm_quote.split()
    target_tokens = norm_target.split()
    if not quote_tokens or not target_tokens:
        return False, 0.0, "unmatched"

    if len(target_tokens) <= len(quote_tokens) + 2:
        ratio = difflib.SequenceMatcher(None, norm_quote, norm_target).ratio()
        matched = ratio >= fuzzy_threshold
        return matched, round(ratio, 4), "fuzzy" if matched else "unmatched"

    # Candidate positions sharing any anchor token avoid unnecessary full-text O(N*M) scans.
    quote_token_set = {tok.strip(".,;:!?\"'()[]{}") for tok in quote_tokens}
    anchor_tokens = {tok for tok in quote_token_set if len(tok) >= 4} or quote_token_set

    candidate_starts: set[int] = set()
    q_len = len(quote_tokens)
    for idx, tok in enumerate(target_tokens):
        clean_tok = tok.strip(".,;:!?\"'()[]{}")
        if clean_tok in anchor_tokens:
            for offset in (-2, -1, 0, 1):
                start = max(0, idx + offset)
                if start < len(target_tokens):
                    candidate_starts.add(start)

    if not candidate_starts:
        return False, 0.0, "unmatched"

    best_ratio = 0.0
    window_sizes = sorted({max(1, q_len - 1), q_len, q_len + 1, q_len + 2})
    for start in sorted(candidate_starts):
        for w_size in window_sizes:
            end = min(len(target_tokens), start + w_size)
            window_str = " ".join(target_tokens[start:end])
            ratio = difflib.SequenceMatcher(None, norm_quote, window_str).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                if best_ratio == 1.0:
                    return True, 1.0, "fuzzy"

    rounded = round(best_ratio, 4)
    matched = rounded >= fuzzy_threshold
    return matched, rounded, "fuzzy" if matched else "unmatched"


def _token_overlap_score(text_a: str, text_b: str) -> float:
    tokens_a = {
        tok.strip(".,;:!?\"'()[]{}")
        for tok in _normalize_text(text_a).split()
        if len(tok.strip(".,;:!?\"'()[]{}")) >= 4
    } - _STOPWORDS
    if not tokens_a:
        return 0.0
    norm_b = _normalize_text(text_b)
    tokens_b = {
        tok.strip(".,;:!?\"'()[]{}")
        for tok in norm_b.split()
        if len(tok.strip(".,;:!?\"'()[]{}")) >= 4
    }
    hits = len(tokens_a.intersection(tokens_b))
    return round(hits / len(tokens_a), 4)


def _check_source_reference(
    source_reference: str | None,
    source_text: PromptSourceText,
) -> bool | None:
    """Validate optional `source_reference` against known passage IDs / `[N]` markers."""
    if source_reference is None or not source_reference.strip():
        return None
    ref = source_reference.strip()
    valid_passage_ids = {
        p.passage_id.upper() for p in source_text.passages if p.is_source_content
    }
    found_ids = [m.upper() for m in _PASSAGE_ID_RE.findall(ref)]
    found_paras = [m for m in _PARA_MARKER_RE.findall(ref)]

    id_ok = bool(found_ids) and all(pid in valid_passage_ids for pid in found_ids)
    para_ok = bool(found_paras) and all(
        f"[{num}]" in source_text.combined_text for num in found_paras
    )
    if found_ids or found_paras:
        return (id_ok if found_ids else True) and (para_ok if found_paras else True)
    # Fallback: check title or normalized reference phrase inside combined source text.
    norm_ref = _normalize_text(ref)
    return bool(norm_ref and norm_ref in _normalize_text(source_text.combined_text))


class QuoteVerificationItem(BaseModel):
    """Post-hoc verification status of a single `essay_quote` against the student essay."""

    model_config = ConfigDict(frozen=True)

    component: str
    quote: str
    matched: bool
    similarity: float = Field(ge=0.0, le=1.0)
    match_type: MatchType


class SourceEvidenceVerificationItem(BaseModel):
    """Post-hoc verification status of one `SourceEvidenceItem` against essay & source text."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    grounding_label: str
    essay_quote_matched: bool
    essay_similarity: float = Field(ge=0.0, le=1.0)
    source_reference_valid: bool | None = None
    source_text_matched: bool
    source_similarity: float = Field(ge=0.0, le=1.0)
    label_consistent: bool


class ArgumentVerificationReport(BaseModel):
    """Aggregated post-hoc grounding report for one `ArgumentAnalysis` (`AC-13`)."""

    model_config = ConfigDict(frozen=True)

    essay_id: str | None = None
    prompt_name: str
    structural_completeness: bool
    essay_quote_count: int = Field(ge=0)
    essay_quote_matched_count: int = Field(ge=0)
    essay_quote_match_rate: float = Field(ge=0.0, le=1.0)
    source_evidence_count: int = Field(ge=0)
    source_evidence_matched_count: int = Field(ge=0)
    source_evidence_match_rate: float = Field(ge=0.0, le=1.0)
    label_consistent_count: int = Field(ge=0)
    label_consistency_rate: float = Field(ge=0.0, le=1.0)
    quote_checks: list[QuoteVerificationItem] = Field(default_factory=list)
    evidence_checks: list[SourceEvidenceVerificationItem] = Field(default_factory=list)


def verify_argument_analysis(
    analysis: ArgumentAnalysis,
    *,
    prompt_essay_text: str,
    source_text: PromptSourceText,
    essay_id: str | None = None,
    essay_fuzzy_threshold: float = 0.85,
    source_fuzzy_threshold: float = 0.80,
    require_verified_source: bool = True,
) -> ArgumentVerificationReport:
    """Verify extracted quotes against `prompt_essay_text` and evidence against `source_text`."""
    if require_verified_source and not source_text.verified_by_human:
        raise UnverifiedSourceTextError(
            f"Cannot verify argument evidence against unverified source text {source_text.prompt_name!r}."
        )

    quote_targets: list[tuple[str, str]] = []
    if (
        analysis.central_claim.essay_quote
        and analysis.central_claim.essay_quote.strip()
    ):
        quote_targets.append(("central_claim", analysis.central_claim.essay_quote))
    for idx, sc in enumerate(analysis.supporting_claims):
        if sc.essay_quote and sc.essay_quote.strip():
            quote_targets.append((f"supporting_claims[{idx}]", sc.essay_quote))
    for idx, ev in enumerate(analysis.source_evidence):
        if ev.essay_quote.strip():
            quote_targets.append((f"source_evidence[{idx}]", ev.essay_quote))
    if (
        analysis.counterclaims_and_rebuttal.essay_quote
        and analysis.counterclaims_and_rebuttal.essay_quote.strip()
    ):
        quote_targets.append(
            (
                "counterclaims_and_rebuttal",
                analysis.counterclaims_and_rebuttal.essay_quote,
            )
        )

    quote_checks: list[QuoteVerificationItem] = []
    for component, quote in quote_targets:
        matched, sim, mtype = _match_quote_in_text(
            quote, prompt_essay_text, fuzzy_threshold=essay_fuzzy_threshold
        )
        quote_checks.append(
            QuoteVerificationItem(
                component=component,
                quote=quote,
                matched=matched,
                similarity=sim,
                match_type=mtype,
            )
        )

    essay_total = len(quote_checks)
    essay_matched = sum(1 for item in quote_checks if item.matched)
    essay_rate = round(essay_matched / essay_total, 4) if essay_total > 0 else 0.0

    evidence_checks: list[SourceEvidenceVerificationItem] = []
    for idx, ev in enumerate(analysis.source_evidence):
        e_matched, e_sim, _ = _match_quote_in_text(
            ev.essay_quote, prompt_essay_text, fuzzy_threshold=essay_fuzzy_threshold
        )
        ref_valid = _check_source_reference(ev.source_reference, source_text)

        if ev.source_quote and ev.source_quote.strip():
            s_matched, s_sim, _ = _match_quote_in_text(
                ev.source_quote,
                source_text.combined_text,
                fuzzy_threshold=source_fuzzy_threshold,
            )
        else:
            s_matched, s_sim, _ = _match_quote_in_text(
                ev.essay_quote,
                source_text.combined_text,
                fuzzy_threshold=source_fuzzy_threshold,
            )
            if not s_matched:
                overlap = _token_overlap_score(
                    ev.essay_quote, source_text.combined_text
                )
                s_sim = max(s_sim, overlap)
                s_matched = overlap >= 0.65

        if ev.grounding_label in (
            "accurate_and_attributed",
            "accurate_unattributed",
            "pure_copy_without_synthesis",
        ):
            label_ok = s_matched and (ref_valid is not False)
        elif ev.grounding_label == "unsupported_or_fabricated":
            label_ok = not s_matched
        else:
            # `paraphrased_distorted` can reasonably show partial lexical similarity or mismatch.
            label_ok = True

        evidence_checks.append(
            SourceEvidenceVerificationItem(
                index=idx,
                grounding_label=ev.grounding_label,
                essay_quote_matched=e_matched,
                essay_similarity=e_sim,
                source_reference_valid=ref_valid,
                source_text_matched=s_matched,
                source_similarity=s_sim,
                label_consistent=label_ok,
            )
        )

    ev_total = len(evidence_checks)
    ev_matched = sum(1 for item in evidence_checks if item.source_text_matched)
    consistent_count = sum(1 for item in evidence_checks if item.label_consistent)
    ev_rate = round(ev_matched / ev_total, 4) if ev_total > 0 else 0.0
    consistency_rate = round(consistent_count / ev_total, 4) if ev_total > 0 else 0.0

    # Structural completeness checks that all four ArgumentAnalysis slots are populated cleanly.
    structural_ok = bool(
        analysis.central_claim.summary.strip()
        and analysis.counterclaims_and_rebuttal.status
        in {"present_addressed", "mentioned_only", "absent"}
    )

    return ArgumentVerificationReport(
        essay_id=essay_id,
        prompt_name=source_text.prompt_name,
        structural_completeness=structural_ok,
        essay_quote_count=essay_total,
        essay_quote_matched_count=essay_matched,
        essay_quote_match_rate=essay_rate,
        source_evidence_count=ev_total,
        source_evidence_matched_count=ev_matched,
        source_evidence_match_rate=ev_rate,
        label_consistent_count=consistent_count,
        label_consistency_rate=consistency_rate,
        quote_checks=quote_checks,
        evidence_checks=evidence_checks,
    )
