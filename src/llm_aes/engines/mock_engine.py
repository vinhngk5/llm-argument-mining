"""Fast heuristic demo engine for UI development without a GPU or LLM API key."""

from __future__ import annotations

import math
from collections.abc import Sequence

from llm_aes.engines.base import LLMScoringEngine, PredictionResult

_CLAIM_CUES = (
    "should",
    "must",
    "because",
    "therefore",
    "important",
    "believe",
    "is essential",
    "can lead",
    "helps",
    "benefit",
)
_EVID_CUES = (
    "for example",
    "for instance",
    "according to",
    "such as",
    "studies",
    "research",
    "percent",
    "%",
    "in fact",
)
_COUNTER_CUES = ("some people", "others argue", "critics", "opponents", "some may")
_REBUT_CUES = ("however", "but ", "although", "nevertheless", "on the other hand", "yet ")
_CONC_CUES = ("in conclusion", "to conclude", "in summary", "overall", "all in all", "finally")


def _heuristic_effectiveness(sentence: str, label: str) -> str:
    if label == "None":
        return "None"
    n_words = len(sentence.split())
    ls = sentence.lower()
    if n_words < 7:
        return "Ineffective"
    if label in ("Evidence", "Rebuttal") and (
        n_words >= 14 or any(cue in ls for cue in ("percent", "%", "research", "studies", "for example"))
    ):
        return "Effective"
    if label in ("Position", "Claim", "Concluding Statement") and n_words >= 15:
        return "Effective"
    return "Adequate"


class MockEngine(LLMScoringEngine):
    """Heuristic demo engine (not a real LLM) used for UI testing and fallback."""

    name = "heuristic-mock"
    is_mock = True

    def predict(self, sentences: Sequence[str]) -> PredictionResult:
        n = len(sentences)
        labels: list[str] = []
        for i, sentence in enumerate(sentences):
            ls = sentence.lower()
            if i == 0:
                lab = (
                    "Lead"
                    if (n > 3 and "?" in sentence) or (len(sentence.split()) > 12 and n > 4)
                    else "Position"
                )
            elif i == 1 and n > 4 and labels[0] == "Lead":
                lab = "Position"
            elif any(cue in ls for cue in _CONC_CUES) or (i == n - 1 and n > 4):
                lab = "Concluding Statement"
            elif any(cue in ls for cue in _COUNTER_CUES):
                lab = "Counterclaim"
            elif labels and labels[-1] == "Counterclaim" and any(cue in ls for cue in _REBUT_CUES):
                lab = "Rebuttal"
            elif any(cue in ls for cue in _EVID_CUES):
                lab = "Evidence"
            elif any(cue in ls for cue in _CLAIM_CUES):
                lab = "Claim"
            else:
                lab = "Evidence" if labels and labels[-1] in ("Claim", "Evidence") else "Claim"
            labels.append(lab)

        effectiveness = [
            _heuristic_effectiveness(sentence, label)
            for sentence, label in zip(sentences, labels, strict=True)
        ]

        words = sum(len(s.split()) for s in sentences)
        kinds = set(labels)
        score = 1 + min(2, words // 150) + min(1, len(kinds & {"Claim", "Evidence"}) // 2)
        score += int("Concluding Statement" in kinds) + int({"Counterclaim", "Rebuttal"} <= kinds)
        score = max(1, min(6, score))

        weights = [math.exp(-((k - score) ** 2) / 1.2) for k in range(1, 7)]
        total = sum(weights)
        probs = [w / total for w in weights]
        return PredictionResult(
            labels=labels,
            score=score,
            status="ok",
            probs=probs,
            simulated_confidence=True,
            effectiveness=effectiveness,
            rubric_source="rule_based",
        )
