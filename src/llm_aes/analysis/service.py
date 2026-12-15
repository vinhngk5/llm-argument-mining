"""End-to-end essay analysis service backing the ArguScore web UI."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llm_aes.analysis.text_checks import LanguageIssue, language_issues, split_sentences
from llm_aes.core.protocol import LABELS
from llm_aes.core.schemas import EFFECTIVENESS_LEVELS
from llm_aes.engines.base import LLMScoringEngine, RubricSource, get_engine
from llm_aes.engines.mock_engine import MockEngine


def _clamp_score(value: float) -> int:
    return max(1, min(6, round(value)))


def rubric(
    sentences: Sequence[str],
    labels: Sequence[str],
    score: int,
    issues: Sequence[LanguageIssue],
) -> dict[str, int]:
    """Derive 4 interpretive rubric bars anchored to the holistic score (rule-based fallback)."""
    n = max(1, len(sentences))
    words = sum(len(s.split()) for s in sentences)
    kinds = set(labels)
    cnt = {label: labels.count(label) for label in LABELS}

    content = 1.5 + min(2.5, words / 120) + min(1.5, cnt["Evidence"] / 3) + 0.5 * ("Position" in kinds)
    organisation = (
        1.0
        + 1.2 * ("Lead" in kinds or "Position" in kinds)
        + 1.2 * ("Concluding Statement" in kinds)
        + 1.6 * min(1.0, len(kinds - {"None"}) / 5)
        + 1.0 * (n >= 5)
    )
    language = 6.0 - min(4.5, len(issues) / max(1.0, words / 40) * 1.5)
    argument = (
        1.0
        + 1.3 * ("Claim" in kinds)
        + 1.5 * min(1.0, cnt["Evidence"] / 2)
        + 1.2 * ("Counterclaim" in kinds)
        + 1.0 * ("Rebuttal" in kinds)
    )

    parts = [content, organisation, language, argument]
    shift = score - sum(parts) / 4.0
    anchored = [_clamp_score(part + shift * 0.6) for part in parts]
    return {
        "content": anchored[0],
        "organization": anchored[1],
        "language": anchored[2],
        "argument": anchored[3],
    }


def feedback(
    labels: Sequence[str],
    rub: dict[str, int],
    issues: Sequence[LanguageIssue],
    words: int,
    target: int,
) -> list[str]:
    """Generate rule-based writing tips when LLM-generated coaching tips are unavailable."""
    tips: list[str] = []
    kinds = set(labels)
    if "Position" not in kinds:
        tips.append("State your position clearly in the introduction (one sentence that answers the prompt).")
    if labels.count("Evidence") < 2:
        tips.append("Add more evidence: examples, facts, or studies that support each claim.")
    if "Counterclaim" not in kinds:
        tips.append("Address an opposing view (counterclaim) to make the argument more convincing.")
    elif "Rebuttal" not in kinds:
        tips.append("You mention an opposing view; add a rebuttal that explains why your position still holds.")
    if "Concluding Statement" not in kinds:
        tips.append("Finish with a concluding statement that restates your position.")
    if target and words < target * 0.8:
        tips.append(f"Your essay is {words} words; aim for about {target}.")
    if len(issues) > 3:
        tips.append(f"Proofread: {len(issues)} language issues are highlighted in the editor.")
    if rub["language"] <= 2:
        tips.append("Language accuracy is the weakest area - check spelling, capitalisation and sentence length.")
    return tips or ["Strong structure. Keep refining word choice and transitions."]


def confidence(probs: Sequence[float], score: int) -> dict[str, Any]:
    """Compute confidence summary from P(score=1..6)."""
    p_top = probs[score - 1]
    near = sum(probs[k - 1] for k in (score - 1, score, score + 1) if 1 <= k <= 6)
    mean = sum((idx + 1) * p for idx, p in enumerate(probs))
    level = "high" if p_top >= 0.6 else "medium" if p_top >= 0.4 or near >= 0.85 else "low"
    return {
        "probs": [round(p, 4) for p in probs],
        "p_top": round(p_top, 3),
        "near": round(near, 3),
        "expected": round(mean, 2),
        "level": level,
    }


def reasoning(
    labels: Sequence[str],
    score: int,
    because_override: str | None = None,
) -> dict[str, Any]:
    """Build step-1 structural explanation tied to 1-based sentence numbers."""
    found: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    spec = (
        ("Position", "a clear position", "No clear position (thesis) was detected."),
        ("Claim", "claims that develop the position", "No supporting claims were detected."),
        ("Evidence", "evidence for the claims", "Little or no evidence was detected."),
        ("Counterclaim", "an opposing view (counterclaim)", "No opposing view was addressed."),
        ("Rebuttal", "a rebuttal of the opposing view", "The opposing view is not rebutted."),
        ("Concluding Statement", "a concluding statement", "No concluding statement was detected."),
    )
    for lab, good, bad in spec:
        ids = [i + 1 for i, current in enumerate(labels) if current == lab]
        if lab == "Evidence" and len(ids) < 2:
            ids = []
        if ids:
            found.append({"label": lab, "text": f"The essay contains {good}.", "sentences": ids})
        else:
            missing.append({"label": lab, "text": bad})

    ratio = (labels.count("Evidence") + labels.count("Claim")) / max(1, len(labels))
    present_names = ", ".join(str(item["label"]) for item in found) or "none"
    summary = (
        f"{len(found)} of 6 key argument components are present ({present_names}); "
        f"{round(ratio * 100)}% of sentences develop claims or evidence."
    )
    because_text = (
        because_override.strip()
        if because_override and because_override.strip()
        else f"Because of this structure, the model rates the essay {score} out of 6."
    )
    return {
        "found": found,
        "missing": missing,
        "summary": summary,
        "because": because_text,
    }


def fairness(issues: Sequence[LanguageIssue], words: int) -> dict[str, Any]:
    """Return fairness notice highlighting potential ELL underestimation."""
    density = len(issues) / max(1, words) * 100
    signals: list[str] = []
    if density >= 3:
        signals.append(f"{len(issues)} spelling/grammar patterns found ({density:.1f} per 100 words)")
    level = "notice" if signals else "info"
    text = (
        "In our validation study, LLM scorers rated essays by English-language learners about 0.11 "
        "standard deviations lower on average than comparable essays by other students (Qwen T1b). "
        "If English is your second language, treat this score as a possible underestimate and ask "
        "a teacher to review it."
    )
    return {"level": level, "signals": signals, "text": text}


def analyze(
    text: str,
    target: int = 0,
    engine: LLMScoringEngine | None = None,
) -> dict[str, Any]:
    """Run full Argue-then-Score analysis and return the JSON payload expected by the UI."""
    sentences = split_sentences(text)
    words = len(text.split())
    if len(sentences) < 2 or words < 20:
        return {"error": "Please write at least 20 words (2 sentences) before submitting."}

    eng = engine or get_engine()
    pred = eng.predict(sentences)
    labels = pred.labels
    score = pred.score
    probs = pred.probs
    effectiveness = pred.effectiveness
    llm_rubric = pred.llm_rubric
    llm_because = pred.llm_because
    llm_feedback = pred.llm_feedback
    rubric_source: RubricSource = pred.rubric_source
    simulated = pred.simulated_confidence or eng.is_mock
    low_conf = False
    engine_name = eng.name

    if labels is None or score is None:
        fallback = MockEngine().predict(sentences)
        labels = fallback.labels or ["None"] * len(sentences)
        score = fallback.score or 3
        probs = fallback.probs
        effectiveness = fallback.effectiveness
        llm_rubric = None
        llm_because = None
        llm_feedback = None
        rubric_source = "rule_based"
        low_conf = True
        simulated = True
        engine_name = f"{eng.name} (fallback: heuristic-mock)"
    elif pred.status != "ok":
        low_conf = True

    if effectiveness is None or len(effectiveness) != len(labels):
        effectiveness = ["None" for _ in labels]

    issues = language_issues(text)
    rub = llm_rubric if llm_rubric is not None else rubric(sentences, labels, score, issues)
    tips = (
        llm_feedback
        if llm_feedback
        else feedback(labels, rub, issues, words, target)
    )

    spans: list[tuple[int, int]] = []
    pos = 0
    for sentence in sentences:
        idx = text.find(sentence[: min(len(sentence), 25)], pos)
        start = pos if idx < 0 else idx
        end = start + len(sentence)
        spans.append((start, end))
        pos = end

    counts = {label: labels.count(label) for label in LABELS if labels.count(label)}
    eff_counts = {
        level: effectiveness.count(level)
        for level in EFFECTIVENESS_LEVELS
        if level != "None" and effectiveness.count(level)
    }
    conf = confidence(probs, score)
    if conf["level"] == "low":
        low_conf = True

    return {
        "engine": engine_name,
        "rubric_source": rubric_source,
        "score": int(score),
        "low_confidence": low_conf,
        "words": words,
        "sentences": [
            {
                "text": sentence,
                "label": label,
                "effectiveness": eff,
                "start": start,
                "end": end,
            }
            for sentence, label, eff, (start, end) in zip(
                sentences,
                labels,
                effectiveness,
                spans,
                strict=True,
            )
        ],
        "counts": counts,
        "effectiveness_counts": eff_counts,
        "rubric": rub,
        "issues": issues,
        "feedback": tips,
        "reasoning": reasoning(labels, score, because_override=llm_because),
        "confidence": {**conf, "simulated": simulated},
        "fairness": fairness(issues, words),
    }
