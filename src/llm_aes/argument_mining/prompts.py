"""Reusable Argument Mining prompt instructions and standalone prompt builder (`T3.2a`, `ADR-004`)."""

from __future__ import annotations

from llm_aes.core.llm_client import ChatMessage
from llm_aes.data.extract_resources import PromptSourceText, UnverifiedSourceTextError
from llm_aes.data.loader import EssayModelInput, sanitize_prompt_essay_text

ARGUMENT_MINING_INSTRUCTIONS = """Extract the essay's explicit argument structure using ONLY what is written in the student essay and the verified source text(s). Return structured fields for ALL FOUR components:
1. Claim (`central_claim`, `supporting_claims`):
   - Summarize the student's central claim addressing the assignment (`summary`) and provide an exact verbatim `essay_quote` if explicitly stated.
   - List distinct supporting claims (`claim`) with exact verbatim `essay_quote` substrings when present.
2. Evidence (`source_evidence`):
   - Extract specific facts, examples, or quotations taken from (or purportedly taken from) the verified source text(s), using exact verbatim `essay_quote` substrings from the student essay.
   - Identify `source_reference` (passage ID like `[IN2_P1]` or `[FL1_S2]` and/or paragraph number like `[3]`) and a verbatim `source_quote` from the verified source text when matched.
   - Classify each item's `grounding_label` strictly as one of:
     * `accurate_and_attributed`: accurate to the source text and explicitly attributed/contextualized.
     * `accurate_unattributed`: accurate to the source text without clear attribution.
     * `paraphrased_distorted`: alters or misrepresents facts/meaning from the source text.
     * `unsupported_or_fabricated`: cannot be substantiated by the verified source text(s).
     * `pure_copy_without_synthesis`: copied almost verbatim from the source without integration or explanation.
3. Reasoning (`reasoning_links`):
   - Connect claims (`claim_ref`) to cited evidence (`evidence_ref`) and classify `explanation_quality` as `strong_warrant`, `partial_warrant`, or `missing_or_disconnected` with a brief `analysis`.
4. Counterargument (`counterclaims_and_rebuttal`):
   - Classify `status` as `present_addressed`, `mentioned_only`, or `absent` (note that purely explanatory prompts may legitimately be `absent`), include a verbatim `essay_quote` if present, and describe the handling in `rebuttal_analysis`.

Strict Rules:
- Copy `essay_quote` and `source_quote` verbatim (do NOT silently fix student spelling, grammar, or punctuation).
- Do NOT invent claims or source evidence not present in the texts.
- Do NOT output hidden Chain-of-Thought reasoning or invent numeric subscores."""


def _validate_essay_and_source(
    essay: EssayModelInput,
    source_text: PromptSourceText,
) -> None:
    if not isinstance(essay, EssayModelInput):
        raise TypeError(
            "Argument extraction requires a sanitized `EssayModelInput` instance "
            "to prevent demographic or split metadata leakage."
        )
    if essay.prompt_essay_text != sanitize_prompt_essay_text(essay.prompt_essay_text):
        raise ValueError(
            f"Essay {essay.essay_id!r} contains unsanitized trailing whitespace padding."
        )
    if not source_text.verified_by_human:
        raise UnverifiedSourceTextError(
            f"Source text for prompt {source_text.prompt_name!r} has `verified_by_human=False`. "
            "Complete Gate 2 human verification (T2.1c) before running argument extraction."
        )
    if source_text.prompt_name != essay.prompt_name:
        raise ValueError(
            f"Prompt mismatch: essay prompt {essay.prompt_name!r} != source prompt {source_text.prompt_name!r}."
        )


def build_argument_extraction_messages(
    essay: EssayModelInput,
    source_text: PromptSourceText,
) -> list[ChatMessage]:
    """Build leakage-free chat messages for standalone Argument Mining extraction."""
    _validate_essay_and_source(essay, source_text)

    system_content = (
        "You are an NLP Argument Mining analyzer for source-based student essays. "
        "Your output MUST be a single valid JSON object matching the requested ArgumentAnalysis schema. "
        "Never alter student prose inside verbatim quotes, never fabricate facts, and never output numeric subscores."
    )
    user_content = "\n\n".join(
        [
            "### EXTRACTION INSTRUCTIONS (PROPOSED ARGUMENT SCHEMA)",
            ARGUMENT_MINING_INSTRUCTIONS,
            f"### PROMPT NAME\n{essay.prompt_name}",
            f"### ASSIGNMENT\n{essay.assignment_for_prompt}",
            f"### VERIFIED SOURCE TEXT(S)\n{source_text.combined_text}",
            f"### STUDENT ESSAY (verbatim, {essay.computed_word_count} words)\n{essay.prompt_essay_text}",
            "Return ONLY the JSON object conforming to `ArgumentAnalysis`.",
        ]
    )
    return [
        ChatMessage(role="system", content=system_content),
        ChatMessage(role="user", content=user_content),
    ]
