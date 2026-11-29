"""Incremental `E1`->`E5` prompt builder, leakage guardrails, token budget & SHA-256 (`ADR-002`, `ADR-004`)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import pandas as pd
import tiktoken
from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_aes.argument_mining.prompts import ARGUMENT_MINING_INSTRUCTIONS
from llm_aes.core.llm_client import ChatMessage
from llm_aes.data.extract_resources import (
    PromptSourceText,
    RubricDocument,
    UnverifiedSourceTextError,
)
from llm_aes.data.loader import EssayModelInput, sanitize_prompt_essay_text
from llm_aes.data.splits import AnchorsManifest
from llm_aes.scoring.schemas import (
    OFFICIAL_FACET_IDS,
    ConditionName,
    condition_response_format,
)

PROMPT_TEMPLATE_VERSION = "1.0.0"

_CONDITION_SYSTEM_INSTRUCTIONS: dict[ConditionName, str] = {
    "E1": (
        "You are an expert human-aligned essay rater for ASAP 2.0 source-based essays. "
        "Grade strictly using the Official Holistic Rating Form (integer scale 1 to 6). "
        "Return ONLY a single valid JSON object matching `ScoreOnlyOutput` (`holistic_score`, `brief_rationale`)."
    ),
    "E2": (
        "You are an expert human-aligned essay rater for ASAP 2.0 source-based essays. "
        "Grade strictly using the Official Holistic Rating Form (integer scale 1 to 6) and check factual accuracy, "
        "use of examples, and source fidelity against the provided VERIFIED SOURCE TEXT(S). "
        "Return ONLY a single valid JSON object matching `ScoreOnlyOutput` (`holistic_score`, `brief_rationale`)."
    ),
    "E3": (
        "You are an expert human-aligned essay rater for ASAP 2.0 source-based essays. "
        "Grade strictly using the Official Holistic Rating Form (integer scale 1 to 6), the VERIFIED SOURCE TEXT(S), "
        "and the provided Reference Calibration Examples from Official Train. "
        "Return ONLY a single valid JSON object matching `ScoreOnlyOutput` (`holistic_score`, `brief_rationale`)."
    ),
    "E4": (
        "You are an expert human-aligned essay rater for ASAP 2.0 source-based essays. "
        "Using the Official Holistic Rating Form (1 to 6), VERIFIED SOURCE TEXT(S), and Reference Calibration Examples, "
        "first produce a qualitative `analytic_evaluation` covering all five official rubric facets: "
        "`point_of_view_and_critical_thinking`, `source_evidence_and_reasoning`, `organization_and_coherence`, "
        "`language_facility_and_style`, and `grammar_usage_and_mechanics`, then assign an integer `holistic_score` (1..6). "
        "Do NOT reveal hidden Chain-of-Thought reasoning and do NOT output numeric subscores for individual facets. "
        "Return ONLY a single valid JSON object matching `StructuredAnalyticOutput`."
    ),
    "E5": (
        "You are an expert human-aligned essay rater and NLP argument analyst for ASAP 2.0 source-based essays. "
        "Using the Official Holistic Rating Form (1 to 6), VERIFIED SOURCE TEXT(S), and Reference Calibration Examples: "
        "first extract `argument_analysis` (`central_claim`, `supporting_claims`, `source_evidence`, `reasoning_links`, "
        "`counterclaims_and_rebuttal`), next provide a qualitative five-facet `analytic_evaluation` (NO hidden Chain-of-Thought "
        "and NO numeric subscores), and finally assign an integer `holistic_score` (1..6). "
        "Return ONLY a single valid JSON object matching `ArgumentMiningGradingOutput`."
    ),
}


class ContextBudgetExceededError(ValueError):
    """Raised when `estimated_input_tokens + max_output_tokens` exceeds `max_model_len`."""


class AnchorPromptExample(BaseModel):
    """Sanitized calibration example selected strictly from `official_train`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    essay_id: str
    prompt_name: str
    score: int = Field(ge=1, le=6)
    prompt_essay_text: str = Field(min_length=1)

    @field_validator("prompt_essay_text", mode="after")
    @classmethod
    def _ensure_sanitized(cls, value: str) -> str:
        if value != sanitize_prompt_essay_text(value):
            raise ValueError("Anchor `prompt_essay_text` must be rstrip-sanitized.")
        return value


class BuiltPrompt(BaseModel):
    """Complete rendered prompt, token budget check, and deterministic SHA-256 digests."""

    model_config = ConfigDict(frozen=True)

    condition: ConditionName
    essay_id: str
    prompt_name: str
    messages: list[ChatMessage]
    estimated_input_tokens: int = Field(ge=1)
    max_output_tokens: int = Field(ge=1)
    max_model_len: int = Field(ge=1)
    within_context_budget: bool
    tokenizer_used: str
    prompt_sha256: str
    template_sha256: str
    response_format: dict[str, Any]


@lru_cache(maxsize=4)
def _load_tiktoken_encoding(encoding_name: str) -> Any | None:
    """Attempt loading `tiktoken` encoding without crashing in offline sandboxes."""
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return None


def estimate_tokens(
    text: str,
    *,
    encoding_name: str = "cl100k_base",
) -> tuple[int, str]:
    """Count tokens using cached `tiktoken`, falling back deterministically offline."""
    if not text:
        return 0, f"tiktoken:{encoding_name}"
    enc = _load_tiktoken_encoding(encoding_name)
    if enc is not None:
        return len(enc.encode(text)), f"tiktoken:{encoding_name}"

    word_est = math.ceil(len(text.split()) * 1.35)
    char_est = math.ceil(len(text) / 3.8)
    return max(1, word_est, char_est), "heuristic_offline_fallback"


def estimate_messages_tokens(
    messages: Sequence[ChatMessage],
    *,
    encoding_name: str = "cl100k_base",
) -> tuple[int, str]:
    """Estimate total prompt tokens across chat messages including chat framing overhead."""
    total = 2
    tokenizer_label = f"tiktoken:{encoding_name}"
    for msg in messages:
        role_tokens, _ = estimate_tokens(msg.role, encoding_name=encoding_name)
        content_tokens, content_tok_label = estimate_tokens(
            msg.content, encoding_name=encoding_name
        )
        tokenizer_label = content_tok_label
        total += 4 + role_tokens + content_tokens
    return total, tokenizer_label


def format_official_rubric(rubric: RubricDocument) -> str:
    """Format the verbatim `Holistic Rating Form` (`6` down to `1`) for prompt inclusion."""
    facet_ids = tuple(facet.id for facet in rubric.official_five_facets)
    if facet_ids != OFFICIAL_FACET_IDS:
        raise ValueError(
            f"Rubric facets {facet_ids!r} do not match expected official 5 facets {OFFICIAL_FACET_IDS!r}."
        )
    parts = [
        rubric.title,
        "",
        rubric.intro,
        "",
    ]
    for level_key in ("6", "5", "4", "3", "2", "1"):
        if level_key not in rubric.levels:
            raise ValueError(f"Missing official rubric level {level_key!r}.")
        parts.append(rubric.levels[level_key])
    return "\n".join(parts)


def resolve_anchor_examples(
    anchors_manifest: AnchorsManifest,
    train_df: pd.DataFrame,
) -> dict[str, list[AnchorPromptExample]]:
    """Resolve `anchors.json` IDs into sanitized `AnchorPromptExample` lists from `official_train`."""
    if anchors_manifest.source_partition != "official_train":
        raise ValueError(
            f"Anchors manifest must come from 'official_train', got {anchors_manifest.source_partition!r}."
        )
    if "partition" in train_df.columns:
        non_train = train_df.loc[train_df["partition"] != "official_train"]
        if not non_train.empty:
            raise ValueError(
                "Anchor resolution received non-train rows; only `official_train` may supply anchors."
            )

    indexed = train_df.set_index("essay_id", drop=False)
    resolved: dict[str, list[AnchorPromptExample]] = {}
    for prompt_name in sorted(anchors_manifest.anchors_by_prompt):
        examples: list[AnchorPromptExample] = []
        for entry in sorted(
            anchors_manifest.anchors_by_prompt[prompt_name], key=lambda item: item.score
        ):
            if entry.essay_id not in indexed.index:
                raise KeyError(
                    f"Anchor essay_id {entry.essay_id!r} not found in Official Train DataFrame."
                )
            row = indexed.loc[entry.essay_id]
            full_text = str(row["full_text"])
            actual_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
            if actual_sha != entry.raw_text_sha256:
                raise ValueError(
                    f"Anchor text SHA-256 mismatch for {entry.essay_id!r}: expected {entry.raw_text_sha256}, got {actual_sha}."
                )
            examples.append(
                AnchorPromptExample(
                    essay_id=entry.essay_id,
                    prompt_name=entry.prompt_name,
                    score=entry.score,
                    prompt_essay_text=sanitize_prompt_essay_text(full_text),
                )
            )
        resolved[prompt_name] = examples
    return resolved


def get_template_sha256(condition: ConditionName) -> str:
    """Compute a deterministic SHA-256 digest for the static template specification of `condition`."""
    payload = {
        "template_version": PROMPT_TEMPLATE_VERSION,
        "condition": condition,
        "system_instruction": _CONDITION_SYSTEM_INSTRUCTIONS[condition],
        "argument_mining_instructions": (
            ARGUMENT_MINING_INSTRUCTIONS if condition == "E5" else None
        ),
        "response_format": condition_response_format(condition),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _format_anchor_block(anchors: Sequence[AnchorPromptExample]) -> str:
    lines = [
        "Use the following Official Train essays strictly as Reference Calibration Examples illustrating how the holistic score scale applies to this prompt:"
    ]
    for idx, anchor in enumerate(sorted(anchors, key=lambda item: item.score), 1):
        lines.extend(
            [
                "",
                f"[Reference Calibration Example {idx} | Assigned Human Holistic Score: {anchor.score}/6]",
                anchor.prompt_essay_text,
            ]
        )
    return "\n".join(lines)


def _format_analytic_instructions() -> str:
    return (
        "Provide a concise qualitative `analytic_evaluation` object assessing the essay across ALL FIVE official rubric facets "
        "(prose ONLY — do NOT output numeric subscores for individual facets, and do NOT expose hidden Chain-of-Thought):\n"
        "- `point_of_view_and_critical_thinking`\n"
        "- `source_evidence_and_reasoning`\n"
        "- `organization_and_coherence`\n"
        "- `language_facility_and_style`\n"
        "- `grammar_usage_and_mechanics`"
    )


def build_scoring_prompt(
    condition: ConditionName,
    *,
    essay: EssayModelInput,
    rubric: RubricDocument,
    source_text: PromptSourceText | None = None,
    anchors: Sequence[AnchorPromptExample] | None = None,
    max_model_len: int = 8192,
    max_output_tokens: int = 2048,
    enforce_context_budget: bool = True,
    encoding_name: str = "cl100k_base",
) -> BuiltPrompt:
    """Assemble incremental prompt for `E1`-`E5` enforcing verification, leakage, and context gates."""
    if not isinstance(essay, EssayModelInput):
        raise TypeError(
            "Scoring prompts require a sanitized `EssayModelInput` instance "
            "to guarantee demographic columns, `set`, and `pubpriv` cannot enter LLM context."
        )
    if essay.prompt_essay_text != sanitize_prompt_essay_text(essay.prompt_essay_text):
        raise ValueError(
            f"Essay {essay.essay_id!r} contains trailing whitespace padding; sanitize via `sanitize_prompt_essay_text`."
        )

    if condition in ("E2", "E3", "E4", "E5"):
        if source_text is None:
            raise ValueError(
                f"Condition {condition} requires `source_text` (`PromptSourceText`)."
            )
        if not source_text.verified_by_human:
            raise UnverifiedSourceTextError(
                f"Condition {condition} blocked: source text for {source_text.prompt_name!r} has `verified_by_human=False`."
            )
        if source_text.prompt_name != essay.prompt_name:
            raise ValueError(
                f"Prompt mismatch: essay prompt {essay.prompt_name!r} != source prompt {source_text.prompt_name!r}."
            )

    if condition in ("E3", "E4", "E5"):
        if not anchors:
            raise ValueError(
                f"Condition {condition} requires non-empty Few-shot `anchors` from Official Train."
            )
        for anchor in anchors:
            if anchor.prompt_name != essay.prompt_name:
                raise ValueError(
                    f"Anchor prompt mismatch: {anchor.prompt_name!r} != {essay.prompt_name!r}."
                )
            if anchor.essay_id == essay.essay_id:
                raise ValueError(
                    f"Target essay {essay.essay_id!r} must not appear inside its own calibration anchors."
                )

    sections: list[str] = [
        f"### EXPERIMENTAL CONDITION\n{condition} (template v{PROMPT_TEMPLATE_VERSION})",
        f"### OFFICIAL HOLISTIC RUBRIC\n{format_official_rubric(rubric)}",
        f"### PROMPT NAME\n{essay.prompt_name}",
        f"### WRITING ASSIGNMENT\n{essay.assignment_for_prompt}",
    ]

    if condition in ("E2", "E3", "E4", "E5") and source_text is not None:
        sections.append(f"### VERIFIED SOURCE TEXT(S)\n{source_text.combined_text}")

    if condition in ("E3", "E4", "E5") and anchors:
        sections.append(
            f"### REFERENCE CALIBRATION EXAMPLES (OFFICIAL TRAIN)\n{_format_anchor_block(anchors)}"
        )

    if condition in ("E4", "E5"):
        sections.append(
            f"### STRUCTURED ANALYTIC EVALUATION INSTRUCTIONS (PROPOSED)\n{_format_analytic_instructions()}"
        )

    if condition == "E5":
        sections.append(
            f"### STRUCTURED ARGUMENT MINING INSTRUCTIONS (PROPOSED)\n{ARGUMENT_MINING_INSTRUCTIONS}"
        )

    sections.append(
        f"### TARGET STUDENT ESSAY (verbatim, {essay.computed_word_count} words)\n{essay.prompt_essay_text}"
    )

    response_format = condition_response_format(condition)
    output_schema_name = response_format["json_schema"]["name"]
    sections.append(
        f"### OUTPUT CONTRACT\nReturn ONLY a single valid JSON object conforming to `{output_schema_name}`."
    )

    messages = [
        ChatMessage(
            role="system",
            content=_CONDITION_SYSTEM_INSTRUCTIONS[condition],
        ),
        ChatMessage(role="user", content="\n\n".join(sections)),
    ]

    estimated_input_tokens, tokenizer_used = estimate_messages_tokens(
        messages, encoding_name=encoding_name
    )
    within_budget = (estimated_input_tokens + max_output_tokens) <= max_model_len
    if enforce_context_budget and not within_budget:
        raise ContextBudgetExceededError(
            f"Prompt for condition {condition} ({essay.essay_id}) requires "
            f"{estimated_input_tokens} input + {max_output_tokens} output = "
            f"{estimated_input_tokens + max_output_tokens} tokens, exceeding `max_model_len={max_model_len}`."
        )

    canonical_prompt = json.dumps(
        {
            "version": PROMPT_TEMPLATE_VERSION,
            "condition": condition,
            "messages": [msg.model_dump() for msg in messages],
            "response_format": response_format,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    return BuiltPrompt(
        condition=condition,
        essay_id=essay.essay_id,
        prompt_name=essay.prompt_name,
        messages=messages,
        estimated_input_tokens=estimated_input_tokens,
        max_output_tokens=max_output_tokens,
        max_model_len=max_model_len,
        within_context_budget=within_budget,
        tokenizer_used=tokenizer_used,
        prompt_sha256=hashlib.sha256(canonical_prompt).hexdigest(),
        template_sha256=get_template_sha256(condition),
        response_format=response_format,
    )
