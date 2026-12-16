"""Shared Argue-then-Score prompt formatting and structured JSON output parsing.

Supports both:
- Compact single-step JSON protocol (ported from `duong/argue-then-score` / `argue_score_lib.py`).
- Multi-step Structured LLM Scoring protocol (Step 1: Role + Effectiveness, Step 2: Rubric + Coaching).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from llm_aes.core.schemas import (
    ArgumentMapOutput,
    EffectivenessLabel,
    RubricEvaluationOutput,
)

PromptMode = Literal["full", "score_first", "score_only"]
ParseStatus = Literal["ok", "partial", "bad_labels", "no_json", "bad_keys", "bad_score"]

LABELS: tuple[str, ...] = (
    "Lead",
    "Position",
    "Claim",
    "Counterclaim",
    "Rebuttal",
    "Evidence",
    "Concluding Statement",
    "None",
)

CODE: dict[str, str] = {
    "Lead": "LD",
    "Position": "PO",
    "Claim": "CL",
    "Counterclaim": "CC",
    "Rebuttal": "RB",
    "Evidence": "EV",
    "Concluding Statement": "CS",
    "None": "NO",
}
DECODE: dict[str, str] = {code: label for label, code in CODE.items()}
CODES: tuple[str, ...] = tuple(DECODE.keys())

SYSTEM = (
    "You are an expert writing assessor for U.S. middle- and high-school argumentative essays."
)

INSTRUCTION = (
    "The essay below is split into numbered sentences. Do two things.\n"
    "1) Label every sentence with exactly one code: LD=Lead, PO=Position, CL=Claim, "
    "CC=Counterclaim, RB=Rebuttal, EV=Evidence, CS=Concluding Statement, NO=none of these.\n"
    "2) Give the holistic score from 1 (lowest) to 6 (highest).\n"
    'Answer only with JSON, writing every sentence as "<sentence number>:<code>" in order, e.g. '
    '{"labels": "1:LD 2:PO 3:EV", "score": <1-6>}\n\n'
    "Essay:\n"
)

INSTRUCTION_SCORE_ONLY = (
    "The essay below is split into numbered sentences. Give the holistic score from 1 (lowest) "
    "to 6 (highest).\n"
    'Answer only with JSON: {"score": <1-6>}\n\n'
    "Essay:\n"
)

INSTRUCTION_SCORE_FIRST = (
    "The essay below is split into numbered sentences. Do two things.\n"
    "1) Give the holistic score from 1 (lowest) to 6 (highest).\n"
    "2) Label every sentence with exactly one code: LD=Lead, PO=Position, CL=Claim, "
    "CC=Counterclaim, RB=Rebuttal, EV=Evidence, CS=Concluding Statement, NO=none of these.\n"
    'Answer only with JSON, giving the score first, then every sentence as '
    '"<sentence number>:<code>" in order, e.g. '
    '{"score": <1-6>, "labels": "1:LD 2:PO 3:EV"}\n\n'
    "Essay:\n"
)

MODES: tuple[PromptMode, ...] = ("full", "score_only", "score_first")
_INSTR: dict[PromptMode, str] = {
    "full": INSTRUCTION,
    "score_only": INSTRUCTION_SCORE_ONLY,
    "score_first": INSTRUCTION_SCORE_FIRST,
}

STEP1_SYSTEM = (
    "You are an expert argument-mining annotator trained on the PERSUADE 2.0 rubric for student "
    "argumentative essays. Return ONLY valid JSON matching the requested schema."
)

STEP2_SYSTEM = (
    "You are an expert ASAP 2.0 essay rater and constructive writing coach. Evaluate essays fairly "
    "against the 1-6 rubric using the original essay and its sentence-level argument map. Return "
    "ONLY valid JSON matching the requested schema."
)

_ITEM_RE = re.compile(r"^(\d+):([A-Z]{2})$")


def _extract_json_object(text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the first valid JSON object from raw LLM output using JSONDecoder.raw_decode."""
    if not text:
        return None, None
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj, stripped
        except Exception:
            pass

    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = stripped.find("{", idx)
        if start < 0:
            return None, None
        try:
            obj, end = decoder.raw_decode(stripped, start)
            if isinstance(obj, dict):
                return obj, stripped[start:end]
            idx = end
        except json.JSONDecodeError:
            idx = start + 1


def format_numbered_essay(sentences: Sequence[str]) -> str:
    """Format sentences with 1-based bracketed indices."""
    return "\n".join(f"[{i + 1}] {sentence}" for i, sentence in enumerate(sentences))


def build_user_text(sentences: Sequence[str], mode: PromptMode = "full") -> str:
    """Format numbered sentences into the compact single-step LLM user prompt."""
    return _INSTR[mode] + format_numbered_essay(sentences)


def build_target(
    labels: Sequence[str] | None,
    score: int,
    mode: PromptMode = "full",
) -> str:
    """Format ground-truth JSON string for SFT/evaluation."""
    lab = (
        " ".join(f"{i + 1}:{CODE[label]}" for i, label in enumerate(labels))
        if labels is not None
        else ""
    )
    if mode == "score_only":
        return json.dumps({"score": int(score)}, ensure_ascii=False)
    if mode == "score_first":
        return json.dumps({"score": int(score), "labels": lab}, ensure_ascii=False)
    return json.dumps({"labels": lab, "score": int(score)}, ensure_ascii=False)


def build_step1_messages(sentences: Sequence[str]) -> list[dict[str, str]]:
    """Build chat messages for Step 1: sentence-level argument role + effectiveness mining."""
    n = len(sentences)
    user_prompt = (
        f"Analyze all {n} numbered sentences below.\n"
        "For EVERY sentence id from 1 to "
        f"{n}, assign:\n"
        "1) `role` (one of: Lead, Position, Claim, Counterclaim, Rebuttal, Evidence, "
        "Concluding Statement, None):\n"
        "   - Lead: opening hook or background context before the main stance.\n"
        "   - Position: the writer's main thesis / overall stance on the topic.\n"
        "   - Claim: a supporting reason or sub-argument advancing the position.\n"
        "   - Counterclaim: an opposing viewpoint or objection acknowledged by the writer.\n"
        "   - Rebuttal: a direct refutation explaining why a counterclaim is weak or outweighed.\n"
        "   - Evidence: specific examples, facts, data, anecdotes, or explanations backing a claim/rebuttal.\n"
        "   - Concluding Statement: closing summary or restatement of the position.\n"
        "   - None: filler or off-topic sentence with no argumentative function.\n"
        "2) `effectiveness` (one of: Effective, Adequate, Ineffective, None):\n"
        "   - Effective: clear, specific, well-developed, and logically compelling.\n"
        "   - Adequate: understandable and relevant, but somewhat general or only partially developed.\n"
        "   - Ineffective: vague, circular, unsupported, contradictory, or hard to follow.\n"
        "   - None: use ONLY when role is None.\n\n"
        'Return JSON: {"sentences": [{"id": 1, "role": "...", "effectiveness": "..."}, ...]}\n\n'
        "Essay:\n"
        f"{format_numbered_essay(sentences)}"
    )
    return [
        {"role": "system", "content": STEP1_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]


def _format_rubric_summary(rubric_data: dict[str, Any] | None) -> str:
    if not rubric_data or "levels" not in rubric_data:
        return (
            "Score 6: Clear, consistent mastery with insightful argument, strong evidence, smooth organization, and skillful language.\n"
            "Score 5: Reasonably consistent mastery with strong argument, appropriate evidence, clear organization, and occasional minor errors.\n"
            "Score 4: Adequate mastery with competent argument, adequate evidence, generally clear organization, and some language errors.\n"
            "Score 3: Developing mastery with inconsistent reasoning/evidence, limited organization, or noticeable language weaknesses.\n"
            "Score 2: Little mastery with vague position, insufficient evidence, poor organization, or frequent serious errors.\n"
            "Score 1: Very little or no mastery; no viable position, disorganized, and pervasive language errors."
        )
    levels = rubric_data["levels"]
    lines: list[str] = []
    for k in ("6", "5", "4", "3", "2", "1"):
        desc = str(levels.get(k, "")).strip()
        if desc:
            lines.append(f"- {desc}")
    return "\n".join(lines)


def build_step2_messages(
    sentences: Sequence[str],
    labels: Sequence[str],
    effectiveness: Sequence[str],
    rubric_data: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for Step 2: rubric-anchored scoring and essay-specific feedback."""
    annotated_lines: list[str] = []
    for i, (sent, role, eff) in enumerate(zip(sentences, labels, effectiveness, strict=True)):
        tag = f"{role} | {eff}" if eff and eff != "None" else role
        annotated_lines.append(f"[{i + 1}] ({tag}) {sent}")
    rubric_summary = _format_rubric_summary(rubric_data)
    user_prompt = (
        "Evaluate the essay below using its sentence-level argument map and the 1-6 holistic rubric.\n\n"
        "Rubric Summary (scale 1 to 6):\n"
        f"{rubric_summary}\n\n"
        "Annotated Essay:\n"
        f"{chr(10).join(annotated_lines)}\n\n"
        "Provide a JSON object with these exact keys:\n"
        "1) `because`: 1-2 concise sentences explaining WHY this essay earned this score, citing specific sentence numbers (e.g., [2], [4]).\n"
        "2) `score`: integer 1-6 holistic score aligned with the rubric and reasoning above.\n"
        "3) `rubric`: object with integer scores (1-6) for `content`, `organization`, `language`, and `argument`.\n"
        "4) `feedback`: list of 2-4 concrete, actionable tips tailored to this essay's arguments, citing specific sentence numbers.\n\n"
        "Return ONLY valid raw JSON (no markdown fences) matching this schema:\n"
        '{"because": "...", "score": <int 1-6>, "rubric": {"content": <int>, "organization": <int>, "language": <int>, "argument": <int>}, "feedback": ["..."]}'
    )
    return [
        {"role": "system", "content": STEP2_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]


def parse_step1_output(
    text: str | None,
    n_sent: int,
) -> tuple[list[str] | None, list[EffectivenessLabel] | None, ParseStatus]:
    """Parse Step 1 structured JSON into aligned (labels, effectiveness, status)."""
    obj, _raw = _extract_json_object(text)
    if obj is None:
        return None, None, "no_json"
    try:
        parsed = ArgumentMapOutput.model_validate(obj)
    except Exception:
        return None, None, "bad_keys"

    by_id: dict[int, tuple[str, EffectivenessLabel]] = {}
    extra = 0
    for item in parsed.sentences:
        if 1 <= item.id <= n_sent and item.id not in by_id:
            eff: EffectivenessLabel = "None" if item.role == "None" else item.effectiveness
            by_id[item.id] = (item.role, eff)
        else:
            extra += 1

    if not by_id:
        return None, None, "bad_labels"

    labels = [by_id[i + 1][0] if (i + 1) in by_id else "None" for i in range(n_sent)]
    effs: list[EffectivenessLabel] = [
        by_id[i + 1][1] if (i + 1) in by_id else "None" for i in range(n_sent)
    ]
    status: ParseStatus = "ok" if len(by_id) == n_sent and extra == 0 else "partial"
    return labels, effs, status


def parse_step2_output(text: str | None) -> RubricEvaluationOutput | None:
    """Parse Step 2 structured JSON into a validated RubricEvaluationOutput."""
    obj, _raw = _extract_json_object(text)
    if obj is None:
        return None
    try:
        return RubricEvaluationOutput.model_validate(obj)
    except Exception:
        return None


def parse_score_only(text: str | None) -> tuple[int | None, ParseStatus]:
    """Parse JSON containing only a holistic score 1..6."""
    obj, _raw = _extract_json_object(text)
    if obj is None:
        return None, "no_json"
    if "score" not in obj:
        return None, "bad_keys"
    raw_score = obj["score"]
    if isinstance(raw_score, bool):
        return None, "bad_score"
    try:
        score = int(raw_score)
    except Exception:
        return None, "bad_score"
    if 1 <= score <= 6:
        return score, "ok"
    return None, "bad_score"


def _parse_items(lab_str: object, n_sent: int) -> tuple[dict[int, str], int]:
    """Parse '<sentence_idx>:<CODE>' tokens into a map and count invalid/extra tokens."""
    got: dict[int, str] = {}
    junk = 0
    for token in str(lab_str).replace(",", " ").split():
        match = _ITEM_RE.match(token)
        if match:
            idx = int(match.group(1))
            code = match.group(2)
            if code in DECODE and 1 <= idx <= n_sent and idx not in got:
                got[idx] = DECODE[code]
                continue
        junk += 1
    return got, junk


def parse_output(
    text: str | None,
    n_sent: int,
) -> tuple[list[str] | None, int | None, ParseStatus]:
    """Parse compact single-step score + sentence-level argument labels JSON output."""
    obj, _raw = _extract_json_object(text)
    if obj is None:
        return None, None, "no_json"
    if "labels" not in obj or "score" not in obj:
        return None, None, "bad_keys"
    lab_str = obj["labels"]
    raw_score = obj["score"]
    if isinstance(raw_score, bool):
        return None, None, "bad_score"
    try:
        score = int(raw_score)
    except Exception:
        return None, None, "bad_score"
    if not (1 <= score <= 6):
        return None, None, "bad_score"

    got, junk = _parse_items(lab_str, n_sent)
    if not got:
        return None, score, "bad_labels"
    labels = [got.get(i + 1, "None") for i in range(n_sent)]
    status: ParseStatus = "ok" if len(got) == n_sent and junk == 0 else "partial"
    return labels, score, status


def parse_by_mode(
    text: str | None,
    n_sent: int,
    mode: PromptMode = "full",
) -> tuple[list[str] | None, int | None, ParseStatus]:
    """Parse single-step LLM output according to the active prompt mode."""
    if mode == "score_only":
        score, status = parse_score_only(text)
        return None, score, status
    return parse_output(text, n_sent)
