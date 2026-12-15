"""Shared Argue-then-Score prompt formatting and structured JSON output parsing.

Ported from `duong/argue-then-score` (`argue_score_lib.py`) with strict type annotations.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Literal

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

_JSON_RE = re.compile(r"\{.*?\}", re.S)
_ITEM_RE = re.compile(r"^(\d+):([A-Z]{2})$")


def build_user_text(sentences: Sequence[str], mode: PromptMode = "full") -> str:
    """Format numbered sentences into the LLM user prompt for the chosen mode."""
    numbered = "\n".join(f"[{i + 1}] {sentence}" for i, sentence in enumerate(sentences))
    return _INSTR[mode] + numbered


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


def parse_score_only(text: str | None) -> tuple[int | None, ParseStatus]:
    """Parse JSON containing only a holistic score 1..6."""
    match = _JSON_RE.search(text or "")
    if not match:
        return None, "no_json"
    try:
        obj = json.loads(match.group(0))
        raw_score = obj["score"]
    except Exception:
        return None, "bad_keys"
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
    """Parse combined score + sentence-level argument labels JSON output."""
    match = _JSON_RE.search(text or "")
    if not match:
        return None, None, "no_json"
    try:
        obj = json.loads(match.group(0))
        lab_str = obj["labels"]
        raw_score = obj["score"]
    except Exception:
        return None, None, "bad_keys"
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
    """Parse LLM output according to the active prompt mode."""
    if mode == "score_only":
        score, status = parse_score_only(text)
        return None, score, status
    return parse_output(text, n_sent)
