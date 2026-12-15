"""Scoring backend for the Argue-then-Score web demo.

There is ONE engine: Qwen2.5-3B-Instruct + LoRA adapter T1b (score-first), loaded in 4-bit NF4 on a CUDA GPU,
exactly as in the experiments. Sentence labels, the score and the probability of each score all come from the
model. There is no rule-based scorer, no rubric estimate, no spelling checker and no fallback engine:
  * the server refuses to start if ARGUE_ADAPTER is missing or no CUDA GPU is visible;
  * a request whose model output cannot be parsed returns an error instead of a made-up score.
Optional comparison: analyze(..., compare=True) also runs the untuned base Qwen2.5-3B-Instruct (adapter switched off).

Adapter: env ARGUE_ADAPTER=<adapter dir>, else ./adapter or ./adapter_T1b_s43 next to this file.
Optional ARGUE_BASE (default Qwen/Qwen2.5-3B-Instruct).
"""
import os
import re
import sys
import threading
from pathlib import Path

_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parent
# argue_score_lib.py: next to this file, in ../src (repository: argue-then-score/web) or ../ma_nguon (DACN_web.zip)
for _p in (ROOT, ROOT.parent / "src", ROOT.parent / "ma_nguon"):
    if (_p / "argue_score_lib.py").exists():
        sys.path.insert(0, str(_p))
        break
import argue_score_lib as lib  # noqa: E402

BASE_MODEL = os.environ.get("ARGUE_BASE", "Qwen/Qwen2.5-3B-Instruct")
ADAPTER = os.environ.get("ARGUE_ADAPTER") or next(
    (str(d) for d in (ROOT / "adapter", ROOT / "adapter_T1b_s43") if (d / "adapter_config.json").is_file()), "")

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text):
    text = re.sub(r"\s+", " ", text.strip())
    return [s for s in _SENT_RE.split(text) if s]


# ---------------------------------------------------------------- model (the only engine)
class ModelEngine:
    """Qwen2.5-3B-Instruct + LoRA adapter T1b (score_first). Same prompt/decoding as the evaluation notebooks.

    Confidence is REAL: after the prefix '{"score": ' we read the model's next-token distribution over the
    digits 1-6 (one extra forward pass), so we get P(score=k) instead of only the greedy answer.
    """
    name = "qwen2.5-3b + LoRA T1b (score-first)"

    def __init__(self):
        if not ADAPTER or not Path(ADAPTER, "adapter_config.json").is_file():
            raise RuntimeError("T1b adapter not found: put adapter_config.json and adapter_model.safetensors in "
                               f"./adapter or set ARGUE_ADAPTER (got {ADAPTER!r}).")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("ArguScore needs a CUDA GPU (torch.cuda.is_available() is False). "
                               "Run it on a Colab T4 GPU (see the notebook in README).")
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        # same setup as the experiments: 4-bit NF4 base, fp16 compute
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto",
                                                    torch_dtype=torch.float16)
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()
        self.name += f" [GPU {torch.cuda.get_device_name(0)}, 4-bit]"
        self.digit_ids = [self.tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 7)]

    base_name = "qwen2.5-3b-instruct (base, no LoRA)"

    def predict(self, sentences, base=False):
        """base=False: T1b. base=True: the same 4-bit Qwen2.5-3B weights with the LoRA adapter switched off
        (PeftModel.disable_adapter), same prompt and decoding. No extra GPU memory is needed for the comparison."""
        with _LOCK:  # one request at a time on the model (web server handles requests in threads)
            if base:
                with self.model.disable_adapter():
                    return self._predict(sentences)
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
        _engine = ModelEngine()
    return _engine


# ---------------------------------------------------------------- text built from the model's output
def feedback(labels, words, target, lang="en"):
    """Writing tips built from the labels the model assigned (plus the task's word target)."""
    vi = lang == "vi"
    tips = []
    kinds = set(labels)
    if "Position" not in kinds:
        tips.append("Nêu rõ quan điểm ở phần mở bài (một câu trả lời trực tiếp cho đề bài)." if vi else
                    "State your position clearly in the introduction (one sentence that answers the prompt).")
    if labels.count("Evidence") < 2:
        tips.append("Bổ sung thêm bằng chứng: ví dụ, số liệu hoặc nghiên cứu hỗ trợ cho mỗi luận điểm." if vi else
                    "Add more evidence: examples, facts, or studies that support each claim.")
    if "Counterclaim" not in kinds:
        tips.append("Đề cập một quan điểm đối lập (phản luận điểm) để lập luận thuyết phục hơn." if vi else
                    "Address an opposing view (counterclaim) to make the argument more convincing.")
    elif "Rebuttal" not in kinds:
        tips.append("Bạn đã nhắc đến quan điểm đối lập; hãy thêm phần phản bác để giải thích vì sao quan điểm của bạn vẫn đúng." if vi else
                    "You mention an opposing view; add a rebuttal that explains why your position still holds.")
    if "Concluding Statement" not in kinds:
        tips.append("Kết bài bằng một câu kết luận nhắc lại quan điểm của bạn." if vi else
                    "Finish with a concluding statement that restates your position.")
    if target and words < target * 0.8:
        tips.append(f"Bài của bạn có {words} từ; hãy viết khoảng {target} từ." if vi else
                    f"Your essay is {words} words; aim for about {target}.")
    return tips or (["Cấu trúc tốt. Hãy tiếp tục trau chuốt từ ngữ và từ nối."] if vi else
                    ["Strong structure. Keep refining word choice and transitions."])


def analyze(text, target=0, lang="en", compare=False):
    sentences = split_sentences(text)
    if len(sentences) < 2 or len(text.split()) < 20:
        return dict(error="Hãy viết ít nhất 20 từ (2 câu) trước khi nộp bài." if lang == "vi" else
                    "Please write at least 20 words (2 sentences) before submitting.")
    eng = get_engine()
    labels, score, status, probs = eng.predict(sentences)
    if labels is None or score is None:      # no backup scorer: report the failure instead of inventing a score
        return dict(error=(f"Mô hình không trả về kết quả hợp lệ (trạng thái: {status}). Hãy nộp lại bài."
                           if lang == "vi" else
                           f"The model did not return a valid result (status: {status}). Please submit again."))
    low_conf = status != "ok"                # 'partial': the model left some sentences without a label
    words = len(text.split())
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
    out = dict(engine=eng.name, score=int(score), status=status, low_confidence=low_conf, words=words,
               sentences=[dict(text=s, label=l, start=a, end=b) for s, l, (a, b) in zip(sentences, labels, spans)],
               counts=counts, feedback=feedback(labels, words, target, lang),
               reasoning=reasoning(sentences, labels, score, lang), confidence=conf, fairness=fairness(lang))
    if compare:
        out["compare"] = compare_base(eng, sentences, labels)
    return out


def compare_base(eng, sentences, t1b_labels):
    """Run the untuned base model on the same essay. Its score is the most probable digit after '{"score": '
    (the same way T1b's score is chosen); its labels are shown only if its JSON parses."""
    b_labels, _, b_status, b_probs = eng.predict(sentences, base=True)
    b_score = int(max(range(6), key=lambda k: b_probs[k])) + 1
    res = dict(name=eng.base_name, score=b_score, status=b_status, confidence=confidence(b_probs, b_score),
               labels=b_labels, counts=None, agreement=None)
    if b_labels is not None:
        res["counts"] = {k: b_labels.count(k) for k in lib.LABELS if b_labels.count(k)}
        res["agreement"] = round(sum(a == b for a, b in zip(t1b_labels, b_labels)) / len(t1b_labels), 3)
    return res


def confidence(probs, score):
    """probs[k-1] = P(score=k). Level from the probability mass within +-1 of the chosen score."""
    p_top = probs[score - 1]
    near = sum(probs[k - 1] for k in (score - 1, score, score + 1) if 1 <= k <= 6)
    mean = sum((k + 1) * p for k, p in enumerate(probs))
    level = "high" if p_top >= 0.6 else "medium" if p_top >= 0.4 or near >= 0.85 else "low"
    return dict(probs=[round(p, 4) for p in probs], p_top=round(p_top, 3), near=round(near, 3),
                expected=round(mean, 2), level=level)


def reasoning(sentences, labels, score, lang="en"):
    """Step 1 of 'argue, then score': what the detected structure shows, tied to sentence numbers."""
    vi = lang == "vi"
    idx = lambda lab: [i + 1 for i, l in enumerate(labels) if l == lab]  # noqa: E731
    found, missing = [], []
    if vi:
        spec = [("Position", "quan điểm rõ ràng", "Không phát hiện quan điểm (luận đề) rõ ràng."),
                ("Claim", "các luận điểm phát triển quan điểm", "Không phát hiện luận điểm hỗ trợ."),
                ("Evidence", "bằng chứng cho các luận điểm", "Có rất ít hoặc không có bằng chứng."),
                ("Counterclaim", "quan điểm đối lập (phản luận điểm)", "Chưa đề cập quan điểm đối lập."),
                ("Rebuttal", "phần phản bác quan điểm đối lập", "Quan điểm đối lập chưa được phản bác."),
                ("Concluding Statement", "câu kết luận", "Không phát hiện câu kết luận.")]
        names = {"Position": "Quan điểm", "Claim": "Luận điểm", "Evidence": "Bằng chứng", "Counterclaim": "Phản luận điểm",
                 "Rebuttal": "Phản bác", "Concluding Statement": "Kết luận"}
    else:
        spec = [("Position", "a clear position", "No clear position (thesis) was detected."),
                ("Claim", "claims that develop the position", "No supporting claims were detected."),
                ("Evidence", "evidence for the claims", "Little or no evidence was detected."),
                ("Counterclaim", "an opposing view (counterclaim)", "No opposing view was addressed."),
                ("Rebuttal", "a rebuttal of the opposing view", "The opposing view is not rebutted."),
                ("Concluding Statement", "a concluding statement", "No concluding statement was detected.")]
        names = {k: k for k, _, _ in spec}
    for lab, good, bad in spec:
        ids = idx(lab)
        if lab == "Evidence" and len(ids) < 2:
            ids = []
        if ids:
            found.append(dict(label=lab, text=(f"Bài viết có {good}." if vi else f"The essay contains {good}."), sentences=ids))
        else:
            missing.append(dict(label=lab, text=bad))
    ratio = (labels.count("Evidence") + labels.count("Claim")) / max(1, len(labels))
    listed = ', '.join(names[f['label']] for f in found) or ("không có" if vi else "none")
    if vi:
        summary = (f"Có {len(found)}/6 thành phần lập luận chính ({listed}); "
                   f"{round(ratio * 100)}% số câu phát triển luận điểm hoặc bằng chứng.")
        because = f"Dựa trên cấu trúc này, mô hình chấm bài {score}/6 điểm."
    else:
        summary = (f"{len(found)} of 6 key argument components are present"
                   f" ({listed}); "
                   f"{round(ratio * 100)}% of sentences develop claims or evidence.")
        because = f"Because of this structure, the model rates the essay {score} out of 6."
    return dict(found=found, missing=missing, summary=summary, because=because)


def fairness(lang="en"):
    """Fixed note from the validation study (Qwen T1b, English-language learners about -0.11 SD)."""
    vi = lang == "vi"
    if vi:
        text = ("Trong nghiên cứu kiểm định của chúng tôi, các mô hình LLM chấm bài của người học tiếng Anh thấp hơn "
                "trung bình khoảng 0,11 độ lệch chuẩn so với bài tương đương của học sinh khác (Qwen T1b). Nếu tiếng Anh "
                "là ngôn ngữ thứ hai của bạn, hãy xem điểm này có thể bị đánh giá thấp và nhờ giáo viên xem lại.")
    else:
        text = ("In our validation study, LLM scorers rated essays by English-language learners about 0.11 standard "
                "deviations lower on average than comparable essays by other students (Qwen T1b). If English is your "
                "second language, treat this score as a possible underestimate and ask a teacher to review it.")
    return dict(text=text)
