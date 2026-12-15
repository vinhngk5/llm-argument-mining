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


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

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


def split_sentences(text: str) -> list[str]:
    """Split an essay into sentences without modifying wording or spelling."""
    normalized = re.sub(r"\s+", " ", text.strip())
    return [sentence for sentence in _SENT_RE.split(normalized) if sentence]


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

    pos = 0
    for sentence in split_sentences(text):
        idx = text.find(sentence[:20], pos)
        word_count = len(sentence.split())
        if idx >= 0 and word_count > 45:
            issues.append(
                LanguageIssue(
                    start=idx,
                    end=idx + len(sentence),
                    type="style",
                    message=f"Very long sentence ({word_count} words). Consider splitting it.",
                    suggestion="",
                )
            )
            pos = idx + len(sentence)

    issues.sort(key=lambda item: item["start"])
    return issues
