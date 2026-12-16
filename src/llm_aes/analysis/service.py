"""End-to-end essay analysis service backing the ArguScore web UI (no mock scoring)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from llm_aes.analysis.text_checks import (
    LanguageIssue,
    language_issues,
    split_sentences_with_offsets,
)
from llm_aes.core.protocol import LABELS
from llm_aes.core.schemas import EFFECTIVENESS_LEVELS
from llm_aes.engines.base import (
    LLMInferenceError,
    LLMScoringEngine,
    RubricSource,
    get_engine,
)

REQUIRED_RUBRIC_KEYS = ("content", "organization", "language", "argument")


def _validate_llm_rubric(raw: dict[str, int] | None, engine_name: str) -> dict[str, int]:
    """Ensure the model returned all 4 rubric scores (1..6) without any rule-based fallback."""
    if not isinstance(raw, dict):
        raise LLMInferenceError(
            f"Engine '{engine_name}' did not return LLM rubric scores (rule-based fallback is disabled). "
            "Use 'pure_llm_2step' or 'hybrid' pipeline mode for full rubric & feedback analysis."
        )
    validated: dict[str, int] = {}
    for key in REQUIRED_RUBRIC_KEYS:
        val = raw.get(key)
        if not isinstance(val, int) or not (1 <= val <= 6):
            raise LLMInferenceError(
                f"Engine '{engine_name}' returned invalid rubric score for '{key}': {val!r}."
            )
        validated[key] = val
    return validated


def _validate_llm_feedback(raw: list[str] | None, engine_name: str) -> list[str]:
    """Ensure the model returned non-empty coaching feedback without any rule-based fallback."""
    cleaned = [str(item).strip() for item in (raw or []) if str(item).strip()]
    if not cleaned:
        raise LLMInferenceError(
            f"Engine '{engine_name}' did not return LLM feedback (rule-based fallback is disabled)."
        )
    return cleaned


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
        "Automated essay scoring models can exhibit systematic bias on essays written by "
        "English-language learners (ELL) or non-standard dialects. Treat this automated score as "
        "formative feedback and consider asking a teacher to review borderline cases."
    )
    return {"level": level, "signals": signals, "text": text}


def analyze(
    text: str,
    target: int = 0,
    engine: LLMScoringEngine | None = None,
) -> dict[str, Any]:
    """Run full Hybrid or Pure-LLM Argue-then-Score analysis (raises on missing/failed engine)."""
    t_total = time.perf_counter()
    sent_items = split_sentences_with_offsets(text)
    sentences = [s for s, _start, _end in sent_items]
    spans = [(start, end) for _s, start, end in sent_items]
    words = len(text.split())
    if len(sentences) < 2 or words < 20:
        return {"error": "Please write at least 20 words (2 sentences) before submitting."}

    eng = engine or get_engine()
    pred = eng.predict(sentences)
    if pred.labels is None or pred.score is None:
        raise LLMInferenceError(
            f"Engine '{eng.name}' did not return a valid score and label sequence (status={pred.status})."
        )

    labels = pred.labels
    score = pred.score
    probs = pred.probs
    effectiveness = pred.effectiveness
    if effectiveness is None or len(effectiveness) != len(labels):
        effectiveness = ["None" for _ in labels]

    rubric_source: RubricSource = pred.rubric_source
    low_conf = pred.status != "ok"

    rub = _validate_llm_rubric(pred.llm_rubric, eng.name)
    tips = _validate_llm_feedback(pred.llm_feedback, eng.name)
    because_text = (pred.llm_because or "").strip()
    if not because_text:
        raise LLMInferenceError(
            f"Engine '{eng.name}' did not return a score explanation (`because`)."
        )
    # Language checks are strictly for UI spelling/grammar highlighting, never used for scoring.
    issues = language_issues(text)

    counts = {label: labels.count(label) for label in LABELS if labels.count(label)}
    eff_counts = {
        level: effectiveness.count(level)
        for level in EFFECTIVENESS_LEVELS
        if level != "None" and effectiveness.count(level)
    }
    conf: dict[str, Any] | None = None
    if probs is not None and len(probs) == 6:
        conf = confidence(probs, score)
        if conf["level"] == "low":
            low_conf = True

    total_latency_ms = round((time.perf_counter() - t_total) * 1000)
    return {
        "engine": eng.name,
        "step1_source": pred.step1_source,
        "rubric_source": rubric_source,
        "latency": {
            "step1_ms": pred.step1_latency_ms,
            "step2_ms": pred.step2_latency_ms,
            "total_ms": total_latency_ms,
        },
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
        "reasoning": reasoning(labels, score, because_override=because_text),
        "confidence": conf,
        "fairness": fairness(issues, words),
    }
