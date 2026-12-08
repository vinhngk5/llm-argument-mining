"""Scoring backend for the Argue-then-Score web demo.

Two engines behind one function `analyze(text)`:
  * MockEngine  - fast heuristics, runs anywhere (default, for UI development).
  * ModelEngine - Qwen2.5-3B + LoRA adapter (T1b). Enabled automatically when the adapter is found in ./adapter
                  (or in the folder given by env ARGUE_ADAPTER). Needs requirements-model.txt; a GPU is strongly advised.
  Set ARGUE_MOCK=1 to force the demo engine even if an adapter is present.
Both return the same dict, so the frontend never changes.
"""
import math
import os
import re
import sys
import threading
from pathlib import Path

_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parent
# argue_score_lib.py: next to this file (standalone copy) or in ../src (when this folder lives inside the
# llm-argument-mining repository, argue-then-score/web/)
for _p in (ROOT, ROOT.parent / "src"):
    if (_p / "argue_score_lib.py").exists():
        sys.path.insert(0, str(_p))
        break
import argue_score_lib as lib  # noqa: E402

BASE_MODEL = os.environ.get("ARGUE_BASE", "Qwen/Qwen2.5-3B-Instruct")


def _find_adapter():
    if os.environ.get("ARGUE_MOCK") == "1":
        return ""
    cand = os.environ.get("ARGUE_ADAPTER") or str(ROOT / "adapter")
    return cand if (Path(cand) / "adapter_model.safetensors").exists() else ""


ADAPTER = _find_adapter()

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text):
    text = re.sub(r"\s+", " ", text.strip())
    return [s for s in _SENT_RE.split(text) if s]


# ---------------------------------------------------------------- language checks
COMMON_MISSPELL = {
    "teh": "the", "recieve": "receive", "definately": "definitely", "alot": "a lot",
    "becuase": "because", "beleive": "believe", "occured": "occurred", "seperate": "separate",
    "wich": "which", "thier": "their", "untill": "until", "goverment": "government",
    "enviroment": "environment", "dont": "don't", "cant": "can't", "wont": "won't",
    "im": "I'm", "ive": "I've", "didnt": "didn't", "doesnt": "doesn't", "peice": "piece",
}
INFORMAL = {"gonna", "wanna", "kinda", "stuff", "things", "lots", "guys"}


def language_issues(text):
    """Return list of {start,end,type,message,suggestion} on the ORIGINAL text."""
    issues = []
    for m in re.finditer(r"\b([A-Za-z']+)\b", text):
        w = m.group(1)
        lw = w.lower()
        if lw in COMMON_MISSPELL:
            issues.append(dict(start=m.start(), end=m.end(), type="spelling",
                               message=f"Possible spelling/apostrophe error: '{w}'", suggestion=COMMON_MISSPELL[lw]))
        elif lw in INFORMAL:
            issues.append(dict(start=m.start(), end=m.end(), type="style",
                               message=f"Informal word for academic writing: '{w}'", suggestion=""))
    for m in re.finditer(r"\b(\w+)\s+\1\b", text, flags=re.I):
        issues.append(dict(start=m.start(), end=m.end(), type="grammar",
                           message=f"Repeated word: '{m.group(1)}'", suggestion=m.group(1)))
    for m in re.finditer(r"\bi\b(?!')", text):
        issues.append(dict(start=m.start(), end=m.end(), type="grammar",
                           message="The pronoun 'I' must be capitalised.", suggestion="I"))
    for m in re.finditer(r"(?:^|[.!?]\s+)([a-z])", text):
        issues.append(dict(start=m.start(1), end=m.end(1), type="grammar",
                           message="A sentence should start with a capital letter.", suggestion=m.group(1).upper()))
    # run-on sentences
    pos = 0
    for s in split_sentences(text):
        i = text.find(s[:20], pos)
        if i >= 0 and len(s.split()) > 45:
            issues.append(dict(start=i, end=i + len(s), type="style",
                               message=f"Very long sentence ({len(s.split())} words). Consider splitting it.", suggestion=""))
            pos = i + len(s)
    issues.sort(key=lambda d: d["start"])
    return issues


# ---------------------------------------------------------------- engines
_CLAIM_CUES = ("should", "must", "because", "therefore", "important", "believe", "is essential", "can lead", "helps", "benefit")
_EVID_CUES = ("for example", "for instance", "according to", "such as", "studies", "research", "percent", "%", "in fact")
_COUNTER_CUES = ("some people", "others argue", "critics", "opponents", "some may")
_REBUT_CUES = ("however", "but ", "although", "nevertheless", "on the other hand", "yet ")
_CONC_CUES = ("in conclusion", "to conclude", "in summary", "overall", "all in all", "finally")


class MockEngine:
    name = "heuristic-mock"

    def predict(self, sentences):
        n = len(sentences)
        labels = []
        for i, s in enumerate(sentences):
            ls = s.lower()
            if i == 0:
                lab = "Lead" if n > 3 and "?" in s or len(s.split()) > 12 and n > 4 else "Position"
            elif i == 1 and n > 4 and labels[0] == "Lead":
                lab = "Position"
            elif any(c in ls for c in _CONC_CUES) or (i == n - 1 and n > 4):
                lab = "Concluding Statement"
            elif any(c in ls for c in _COUNTER_CUES):
                lab = "Counterclaim"
            elif labels and labels[-1] == "Counterclaim" and any(c in ls for c in _REBUT_CUES):
                lab = "Rebuttal"
            elif any(c in ls for c in _EVID_CUES):
                lab = "Evidence"
            elif any(c in ls for c in _CLAIM_CUES):
                lab = "Claim"
            else:
                lab = "Evidence" if labels and labels[-1] in ("Claim", "Evidence") else "Claim"
            labels.append(lab)
        words = sum(len(s.split()) for s in sentences)
        kinds = set(labels)
        score = 1 + min(2, words // 150) + min(1, len(kinds & {"Claim", "Evidence"}) // 2)
        score += int("Concluding Statement" in kinds) + int({"Counterclaim", "Rebuttal"} <= kinds)
        score = max(1, min(6, score))
        # SIMULATED distribution (demo engine only): a bell curve around the heuristic score
        w = [math.exp(-((k - score) ** 2) / 1.2) for k in range(1, 7)]
        return labels, score, "ok", [x / sum(w) for x in w]


class ModelEngine:
    """Qwen2.5-3B-Instruct + LoRA adapter T1b (score_first). Same prompt/decoding as the evaluation notebooks.

    Confidence is REAL: after the prefix '{"score": ' we read the model's next-token distribution over the
    digits 1-6 (one extra forward pass), so we get P(score=k) instead of only the greedy answer.
    """
    name = "qwen2.5-3b + LoRA T1b (score-first)"

    def __init__(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        if torch.cuda.is_available():  # same setup as the experiments: 4-bit NF4 base, fp16 compute
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                     bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto",
                                                        torch_dtype=torch.float16)
            self.name += " [GPU, 4-bit]"
        else:                          # CPU fallback: slow (tens of seconds per essay), bf16 to fit in ~7 GB RAM
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
            self.name += " [CPU, bf16]"
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()
        self.digit_ids = [self.tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 7)]

    def predict(self, sentences):
        with _LOCK:  # one request at a time on the model (web server handles requests in threads)
            return self._predict(sentences)

    def _predict(self, sentences):
        torch = self.torch
        msgs = [{"role": "system", "content": lib.SYSTEM},
                {"role": "user", "content": lib.build_user_text(sentences, mode="score_first")}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prefix = '{"score": '
        ids = self.tok(prompt + prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(self.model.device)
        with torch.no_grad():
            logits = self.model(ids).logits[0, -1]
            probs = torch.softmax(logits[self.digit_ids].float(), -1).cpu().tolist()   # P(score = 1..6)
            best = int(max(range(6), key=lambda k: probs[k])) + 1
            ids2 = torch.cat([ids, torch.tensor([[self.digit_ids[best - 1]]], device=ids.device)], 1)
            out = self.model.generate(ids2, max_new_tokens=min(7 * len(sentences) + 40, 800), do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        text = prefix + str(best) + self.tok.decode(out[0, ids2.shape[1]:], skip_special_tokens=True)
        labels, score, status = lib.parse_output(text, len(sentences))
        return labels, score, status, probs


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = ModelEngine() if ADAPTER else MockEngine()
    return _engine


# ---------------------------------------------------------------- rubric
def rubric(sentences, labels, score, issues):
    n = max(1, len(sentences))
    words = sum(len(s.split()) for s in sentences)
    kinds = set(labels)
    cnt = {k: labels.count(k) for k in lib.LABELS}
    clamp = lambda v: max(1, min(6, round(v)))  # noqa: E731
    content = 1.5 + min(2.5, words / 120) + min(1.5, cnt["Evidence"] / 3) + 0.5 * ("Position" in kinds)
    organisation = 1 + 1.2 * ("Lead" in kinds or "Position" in kinds) + 1.2 * ("Concluding Statement" in kinds) \
        + 1.6 * min(1, len(kinds - {"None"}) / 5) + 1.0 * (n >= 5)
    language = 6 - min(4.5, len(issues) / max(1, words / 40) * 1.5)
    argument = 1 + 1.3 * ("Claim" in kinds) + 1.5 * min(1, cnt["Evidence"] / 2) \
        + 1.2 * ("Counterclaim" in kinds) + 1.0 * ("Rebuttal" in kinds)
    # anchor the average to the model's holistic score so rubric and overall agree
    parts = [content, organisation, language, argument]
    shift = score - sum(parts) / 4
    parts = [clamp(p + shift * 0.6) for p in parts]
    return dict(content=parts[0], organization=parts[1], language=parts[2], argument=parts[3])


def feedback(labels, rub, issues, words, target):
    tips = []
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


def analyze(text, target=0):
    sentences = split_sentences(text)
    if len(sentences) < 2 or len(text.split()) < 20:
        return dict(error="Please write at least 20 words (2 sentences) before submitting.")
    eng = get_engine()
    simulated = isinstance(eng, MockEngine)
    labels, score, status, probs = eng.predict(sentences)
    low_conf = False
    if labels is None or score is None:  # model output unusable -> heuristic backup, flagged
        labels, score, _, probs = MockEngine().predict(sentences)
        low_conf, simulated = True, True
    elif status != "ok":
        low_conf = True
    issues = language_issues(text)
    words = len(text.split())
    rub = rubric(sentences, labels, score, issues)
    spans, pos = [], 0                       # character offsets of each sentence in the original text
    for s in sentences:
        i = text.find(s[: min(len(s), 25)], pos)
        i = pos if i < 0 else i
        spans.append([i, i + len(s)])
        pos = i + len(s)
    counts = {k: labels.count(k) for k in lib.LABELS if labels.count(k)}
    conf = confidence(probs, score)
    if conf["level"] == "low":
        low_conf = True
    return dict(engine=eng.name, score=int(score), low_confidence=low_conf, words=words,
                sentences=[dict(text=s, label=l, start=a, end=b) for s, l, (a, b) in zip(sentences, labels, spans)],
                counts=counts, rubric=rub, issues=issues, feedback=feedback(labels, rub, issues, words, target),
                reasoning=reasoning(sentences, labels, score), confidence=dict(conf, simulated=simulated),
                fairness=fairness(issues, words))


def confidence(probs, score):
    """probs[k-1] = P(score=k). Level from the probability mass within +-1 of the chosen score."""
    p_top = probs[score - 1]
    near = sum(probs[k - 1] for k in (score - 1, score, score + 1) if 1 <= k <= 6)
    mean = sum((k + 1) * p for k, p in enumerate(probs))
    level = "high" if p_top >= 0.6 else "medium" if p_top >= 0.4 or near >= 0.85 else "low"
    return dict(probs=[round(p, 4) for p in probs], p_top=round(p_top, 3), near=round(near, 3),
                expected=round(mean, 2), level=level)


def reasoning(sentences, labels, score):
    """Step 1 of 'argue, then score': what the detected structure shows, tied to sentence numbers."""
    idx = lambda lab: [i + 1 for i, l in enumerate(labels) if l == lab]  # noqa: E731
    found, missing = [], []
    spec = [("Position", "a clear position", "No clear position (thesis) was detected."),
            ("Claim", "claims that develop the position", "No supporting claims were detected."),
            ("Evidence", "evidence for the claims", "Little or no evidence was detected."),
            ("Counterclaim", "an opposing view (counterclaim)", "No opposing view was addressed."),
            ("Rebuttal", "a rebuttal of the opposing view", "The opposing view is not rebutted."),
            ("Concluding Statement", "a concluding statement", "No concluding statement was detected.")]
    for lab, good, bad in spec:
        ids = idx(lab)
        if lab == "Evidence" and len(ids) < 2:
            ids = []
        if ids:
            found.append(dict(label=lab, text=f"The essay contains {good}.", sentences=ids))
        else:
            missing.append(dict(label=lab, text=bad))
    ratio = (labels.count("Evidence") + labels.count("Claim")) / max(1, len(labels))
    summary = (f"{len(found)} of 6 key argument components are present"
               f" ({', '.join(f['label'] for f in found) or 'none'}); "
               f"{round(ratio * 100)}% of sentences develop claims or evidence.")
    return dict(found=found, missing=missing, summary=summary,
                because=f"Because of this structure, the model rates the essay {score} out of 6.")


def fairness(issues, words):
    density = len(issues) / max(1, words) * 100
    signals = []
    if density >= 3:
        signals.append(f"{len(issues)} spelling/grammar patterns found ({density:.1f} per 100 words)")
    level = "notice" if signals else "info"
    text = ("In our validation study, LLM scorers rated essays by English-language learners about 0.11 standard "
            "deviations lower on average than comparable essays by other students (Qwen T1b). If English is your "
            "second language, treat this score as a possible underestimate and ask a teacher to review it.")
    return dict(level=level, signals=signals, text=text)
