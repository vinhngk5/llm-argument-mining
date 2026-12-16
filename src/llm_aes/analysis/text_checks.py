"""Sentence segmentation and lightweight surface language checks."""

from __future__ import annotations

import re
from typing import TypedDict


class LanguageIssue(TypedDict):
    """A surface-level spelling, grammar, or style highlight on the original text."""

    start: int
    end: int
    type: str
    message: str
    suggestion: str


_ABBREV: set[str] = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "u.s.",
    "u.s.a.",
    "u.k.",
    "a.m.",
    "p.m.",
    "fig.",
    "no.",
}
_PARA_RE = re.compile(r"[^\n]+")
_SENT_END_RE = re.compile(r'([.!?]+["\')\]]*)(\s+)')

COMMON_MISSPELL: dict[str, str] = {
    "teh": "the",
    "recieve": "receive",
    "definately": "definitely",
    "alot": "a lot",
    "becuase": "because",
    "beleive": "believe",
    "occured": "occurred",
    "seperate": "separate",
    "wich": "which",
    "thier": "their",
    "untill": "until",
    "goverment": "government",
    "enviroment": "environment",
    "dont": "don't",
    "cant": "can't",
    "wont": "won't",
    "im": "I'm",
    "ive": "I've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "peice": "piece",
}

INFORMAL: set[str] = {"gonna", "wanna", "kinda", "stuff", "things", "lots", "guys"}


def split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split an essay into (sentence_text, start, end) preserving exact character offsets.

    - Respects paragraph breaks (`\\n`) even when a student omits end punctuation.
    - Splits after `.`, `!`, `?` even if the next sentence starts with a lowercase letter.
    - Avoids false splits on common abbreviations (`Mr.`, `U.S.`, `e.g.`, etc.).
    - Never modifies spelling, grammar, or wording.
    """
    results: list[tuple[str, int, int]] = []
    for para_match in _PARA_RE.finditer(text):
        p_start, p_end = para_match.span()
        para = text[p_start:p_end]
        if not para.strip():
            continue

        sent_rel_start = 0
        for m in _SENT_END_RE.finditer(para):
            punct_end = m.end(1)
            # Check trailing word before punctuation for common abbreviations
            prefix = para[sent_rel_start:punct_end].rstrip()
            last_token = prefix.split()[-1].lower().strip("\"'()[]") if prefix else ""
            if last_token in _ABBREV:
                continue

            raw_seg = para[sent_rel_start:punct_end]
            lead_ws = len(raw_seg) - len(raw_seg.lstrip())
            stripped = raw_seg.strip()
            if stripped:
                abs_start = p_start + sent_rel_start + lead_ws
                abs_end = abs_start + len(stripped)
                results.append((stripped, abs_start, abs_end))
            sent_rel_start = m.end()

        tail = para[sent_rel_start:]
        lead_ws = len(tail) - len(tail.lstrip())
        stripped_tail = tail.strip()
        if stripped_tail:
            abs_start = p_start + sent_rel_start + lead_ws
            abs_end = abs_start + len(stripped_tail)
            results.append((stripped_tail, abs_start, abs_end))

    return results


def split_sentences(text: str) -> list[str]:
    """Split an essay into sentences without modifying wording or spelling."""
    return [sent for sent, _start, _end in split_sentences_with_offsets(text)]


def language_issues(text: str) -> list[LanguageIssue]:
    """Return spelling, grammar, and style highlights with character offsets on original text."""
    issues: list[LanguageIssue] = []

    for match in re.finditer(r"\b([A-Za-z']+)\b", text):
        word = match.group(1)
        lower = word.lower()
        if lower in COMMON_MISSPELL:
            issues.append(
                LanguageIssue(
                    start=match.start(),
                    end=match.end(),
                    type="spelling",
                    message=f"Possible spelling/apostrophe error: '{word}'",
                    suggestion=COMMON_MISSPELL[lower],
                )
            )
        elif lower in INFORMAL:
            issues.append(
                LanguageIssue(
                    start=match.start(),
                    end=match.end(),
                    type="style",
                    message=f"Informal word for academic writing: '{word}'",
                    suggestion="",
                )
            )

    for match in re.finditer(r"\b(\w+)\s+\1\b", text, flags=re.I):
        issues.append(
            LanguageIssue(
                start=match.start(),
                end=match.end(),
                type="grammar",
                message=f"Repeated word: '{match.group(1)}'",
                suggestion=match.group(1),
            )
        )

    for match in re.finditer(r"\bi\b(?!')", text):
        issues.append(
            LanguageIssue(
                start=match.start(),
                end=match.end(),
                type="grammar",
                message="The pronoun 'I' must be capitalised.",
                suggestion="I",
            )
        )

    for match in re.finditer(r"(?:^|[.!?]\s+)([a-z])", text):
        issues.append(
            LanguageIssue(
                start=match.start(1),
                end=match.end(1),
                type="grammar",
                message="A sentence should start with a capital letter.",
                suggestion=match.group(1).upper(),
            )
        )

    for sentence, start, end in split_sentences_with_offsets(text):
        word_count = len(sentence.split())
        if word_count > 45:
            issues.append(
                LanguageIssue(
                    start=start,
                    end=end,
                    type="style",
                    message=f"Very long sentence ({word_count} words). Consider splitting it.",
                    suggestion="",
                )
            )

    issues.sort(key=lambda item: item["start"])
    return issues
