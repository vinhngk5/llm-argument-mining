"""Scoring backend for the Argue-then-Score web demo.

There is ONE engine: Qwen2.5-3B-Instruct + LoRA adapter T1b (score-first), loaded in 4-bit NF4 on a CUDA GPU,
exactly as in the experiments. Sentence labels, the score and the probability of each score all come from the
model. There is no rule-based scorer, no rubric estimate, no spelling checker and no fallback engine:
  * the server refuses to start if ARGUE_ADAPTER is missing or no CUDA GPU is visible;
  * a request whose model output cannot be parsed returns an error instead of a made-up score.
Writing tips: the same 4-bit Qwen2.5-3B-Instruct with the adapter switched off writes them from the essay, T1b's
sentence labels and T1b's score (ModelEngine.write_feedback); no tip is written by rules.
Topic check: when a prompt is given, the same base Qwen2.5-3B-Instruct (adapter switched off) checks in one forward
pass whether the essay is about the prompt's subject (ModelEngine.check_topic). Off-topic essays stop there and
receive 0 / 6.
Optional comparison: analyze(..., compare=True) also runs the untuned base Qwen2.5-3B-Instruct (adapter switched off).

Adapter: env ARGUE_ADAPTER=<adapter dir>, else ./adapter or ./adapter_T1b_s43 next to this file.
Optional ARGUE_BASE (default Qwen/Qwen2.5-3B-Instruct).
"""
import json
import os
import queue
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

# ---------------------------------------------------------------- sentence splitting
# A sentence ends at . ! ? (plus closing quotes/brackets) followed by whitespace, whatever the case of the next
# letter, so essays typed all in lowercase are split too. A blank line (new paragraph) also ends a sentence.
# Exceptions: titles (Mr. Dr.), single initials (J. K.), an ellipsis followed by a lowercase word, and short
# abbreviations (e.g. U.S. etc.), which end a sentence only when the next word starts with a capital letter.
_CAND_RE = re.compile(r"[.!?]+[\"'”’)\]]*(\s+)|\n[ \t]*\n\s*")
_TITLES = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt"}
_ABBR = {"e.g", "i.e", "etc", "vs", "u.s", "u.k", "a.m", "p.m", "approx", "fig", "inc", "ltd"}


def _ends_sentence(text, m):
    nxt = text[m.end():m.end() + 1]
    if not nxt:
        return False
    run = m.group(0)
    if run[0] != ".":
        return True                               # ! or ?
    if run.startswith("..") and nxt.islower():
        return False                              # "I thought... maybe"
    tok = re.search(r"(\S+)$", text[:m.start()])
    tok = tok.group(1).lstrip("\"'(“‘[") if tok else ""
    low = tok.lower()
    if low in _TITLES or re.fullmatch(r"[A-HJ-Z]", tok):
        return False
    if low in _ABBR or re.fullmatch(r"(?:[a-z]\.)+[a-z]", low):
        return nxt.isupper() or nxt.isdigit() or nxt in "\"'(“‘"
    return True


def sentence_spans(text):
    """[(sentence, start, end)]: whitespace inside a sentence is collapsed to one space; start/end are character
    offsets of the sentence in the original text (used to colour it on the page)."""
    out, start = [], 0

    def add(a, b):
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            out.append((re.sub(r"\s+", " ", text[a:b]), a, b))

    for m in _CAND_RE.finditer(text):
        if m.group(1) is not None:                # after . ! ?
            if not _ends_sentence(text, m):
                continue
            add(start, m.start(1))
        else:                                     # blank line
            add(start, m.start())
        start = m.end()
    add(start, len(text))
    return out


def split_sentences(text):
    return [s for s, _, _ in sentence_spans(text)]


# ---------------------------------------------------------------- input checks (warnings, the essay is still scored)
_EN_STOP = set("""the a an and or but of to in on at for with is are was were be been it its this that these those
i you he she we they me him her us them my your his our their not no have has had do does did as by from can will
would should could there what which who if so because than then also more most very all about when""".split())


def text_warnings(text, lang="en"):
    """Language and length checks. Returns [{code, text}] with code in not_english, too_short, too_long."""
    vi = lang == "vi"
    out = []
    letters = re.findall(r"[^\W\d_]", text)
    toks = re.findall(r"[^\W\d_]+", text.lower())
    n_words = len(text.split())
    if letters:
        non_ascii = sum(ord(c) > 127 for c in letters) / len(letters)
        stop = sum(t in _EN_STOP for t in toks) / len(toks)
        if non_ascii > 0.05 or (len(toks) >= 15 and stop < 0.12):
            out.append(dict(code="not_english", text=(
                "Văn bản này có vẻ không phải tiếng Anh. Mô hình được huấn luyện trên bài luận tiếng Anh, "
                "nên điểm cho văn bản ngôn ngữ khác không đáng tin." if vi else
                "This text does not look like English. The model was trained on English essays, so a score "
                "for text in another language is not reliable.")))
    if n_words < 50:
        out.append(dict(code="too_short", text=(
            f"Bài chỉ có {n_words} từ (dưới 50 từ). Bài quá ngắn có ít câu để phân tích lập luận; "
            "hãy viết thêm nếu có thể." if vi else
            f"Your essay has only {n_words} words (under 50). A very short essay gives the model few "
            "sentences to analyse; add more if you can.")))
    elif n_words > 700:
        out.append(dict(code="too_long", text=(
            f"Bài có {n_words} từ (trên 700 từ). Thời gian chấm tăng theo số câu, nên lần chấm này sẽ lâu hơn." if vi
            else f"Your essay has {n_words} words (over 700). Scoring time grows with the number of sentences, "
            "so this one will take longer.")))
    return out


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
        cpu_ok = os.environ.get("ARGUE_CPU") == "1"
        if not torch.cuda.is_available() and not cpu_ok:
            raise RuntimeError("ArguScore needs a CUDA GPU (torch.cuda.is_available() is False). "
                               "Run it on a Colab T4 GPU (see the notebook in README).")
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        if torch.cuda.is_available():
            # same setup as the experiments: 4-bit NF4 base, fp16 compute
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                     bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto",
                                                        torch_dtype=torch.float16)
            self.name += f" [GPU {torch.cuda.get_device_name(0)}, 4-bit]"
        else:
            base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cpu")
            self.name += " [CPU, bf16]"
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()
        self.digit_ids = [self.tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 7)]
        self.topic_ids = [self.tok.encode("No", add_special_tokens=False)[0],
                          self.tok.encode("Yes", add_special_tokens=False)[0]]

    base_name = "qwen2.5-3b-instruct (base, no LoRA)"

    def predict(self, sentences, base=False, emit=None):
        """base=False: T1b. base=True: the same 4-bit Qwen2.5-3B weights with the LoRA adapter switched off
        (PeftModel.disable_adapter), same prompt and decoding. No extra GPU memory is needed for the comparison.
        emit (optional, T1b only): callback that receives progress events while the model works:
        {"stage": "probs", ...} after the first forward pass, then {"stage": "label", ...} per sentence as the
        labels are generated. Decoding is the same greedy decoding with or without emit."""
        with _LOCK:  # one request at a time on the model (web server handles requests in threads)
            if base:
                with self.model.disable_adapter():
                    return self._predict(sentences)
            return self._predict(sentences, emit)

    def _score_pass(self, sentences):
        """One forward pass over prompt + '{"score": '. Returns (input ids, [P(score=1..6)])."""
        torch = self.torch
        msgs = [{"role": "system", "content": lib.SYSTEM},
                {"role": "user", "content": lib.build_user_text(sentences, mode="score_first")}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt + '{"score": ', return_tensors="pt", add_special_tokens=False).input_ids.to(self.model.device)
        with torch.no_grad():
            logits = self.model(ids).logits[0, -1]
            probs = torch.softmax(logits[self.digit_ids].float(), -1).cpu().tolist()   # P(score = 1..6)
        return ids, probs

    def score_probs(self, sentences):
        """P(score=1..6) only, without generating the labels. Used by tools/calibrate_val.py."""
        with _LOCK:
            return self._score_pass(sentences)[1]

    def _predict(self, sentences, emit=None):
        torch = self.torch
        prefix = '{"score": '
        gen_kw = dict(max_new_tokens=min(7 * len(sentences) + 40, 800), do_sample=False,
                      pad_token_id=self.tok.eos_token_id)
        ids, probs = self._score_pass(sentences)
        with torch.no_grad():
            best = int(max(range(6), key=lambda k: probs[k])) + 1
            ids2 = torch.cat([ids, torch.tensor([[self.digit_ids[best - 1]]], device=ids.device)], 1)
            if emit is None:
                out = self.model.generate(ids2, **gen_kw)
            else:
                emit(dict(stage="probs", probs=[round(p, 4) for p in probs], score=best))
                out = self._generate_live(ids2, gen_kw, len(sentences), emit)
        text = prefix + str(best) + self.tok.decode(out[0, ids2.shape[1]:], skip_special_tokens=True)
        labels, score, status = lib.parse_output(text, len(sentences))
        return labels, score, status, probs

    def check_topic(self, prompt_text, essay_text):
        """One forward pass with the LoRA adapter switched off to check whether the essay addresses the prompt's
        subject. Reads P(No = off-topic) vs P(Yes = on-topic) at the start of the assistant turn."""
        torch = self.torch
        msgs = [{"role": "system", "content": TOPIC_SYSTEM},
                {"role": "user", "content": topic_prompt(prompt_text, essay_text)}]
        raw = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(raw, return_tensors="pt", add_special_tokens=False).input_ids.to(self.model.device)
        with _LOCK, self.model.disable_adapter(), torch.no_grad():
            logits = self.model(ids).logits[0, -1]
            p_off, p_on = torch.softmax(logits[self.topic_ids].float(), -1).cpu().tolist()
        return dict(off_topic=(p_off > TOPIC_OFF_THRESHOLD), p_off_topic=round(p_off, 4),
                    p_on_topic=round(p_on, 4), model=FEEDBACK_MODEL)

    def write_feedback(self, sentences, labels, score, lang="en", prompt_text=""):
        """Writing tips generated by the model. T1b was trained to output only the score and the sentence labels,
        so the tips come from the same 4-bit Qwen2.5-3B-Instruct with the LoRA adapter switched off, prompted with
        the essay, T1b's label for each sentence and T1b's score. Greedy decoding. Returns (tips, raw text);
        tips is [] when the output holds no tip (the page then says so; no tip is written by code)."""
        torch = self.torch
        msgs = [{"role": "system", "content": lib.SYSTEM},
                {"role": "user", "content": feedback_prompt(sentences, labels, score, lang, prompt_text)}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + FEEDBACK_PREFIX
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.model.device)
        with _LOCK, self.model.disable_adapter(), torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=FEEDBACK_MAX_TOKENS, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        raw = FEEDBACK_PREFIX + self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return parse_feedback(raw), raw

    def _generate_live(self, ids2, gen_kw, n_sent, emit):
        """model.generate in a worker thread with a TextIteratorStreamer; sentence labels are read from the text
        as it is produced and sent to emit. Returns the same token ids as a plain generate call."""
        from transformers import TextIteratorStreamer
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=600)
        res, err = [], []

        def run():
            try:
                with self.torch.no_grad():
                    res.append(self.model.generate(ids2, streamer=streamer, **gen_kw))
            except Exception as e:  # noqa: BLE001  re-raised below in the request thread
                err.append(e)
                streamer.end()

        th = threading.Thread(target=run, daemon=True)
        th.start()
        live = LiveLabels(n_sent)
        for chunk in streamer:
            for i, lab in live.feed(chunk):
                emit(dict(stage="label", i=i, label=lab))
        th.join()
        if err:
            raise err[0]
        return res[0]


class LiveLabels:
    """Reads '<sentence number>:<code>' items from the model output while it streams. Only for the progress
    view: the final labels always come from lib.parse_output on the whole output."""
    _ITEM = re.compile(r"(\d+):([A-Z]{2})(?=[\s\",}])")

    def __init__(self, n_sent):
        self.n, self.buf, self.pos, self.seen = n_sent, "", 0, set()

    def feed(self, chunk):
        self.buf += chunk
        new = []
        for m in self._ITEM.finditer(self.buf, self.pos):
            i, code = int(m.group(1)), m.group(2)
            if 1 <= i <= self.n and i not in self.seen and code in lib.DECODE:
                self.seen.add(i)
                new.append((i, lib.DECODE[code]))
            self.pos = m.end()
        return new


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = ModelEngine()
    return _engine


# ---------------------------------------------------------------- topic relevance check & writing tips (base model, LoRA off)
TOPIC_OFF_THRESHOLD = 0.5
TOPIC_SYSTEM = (
    "You check ONLY whether a student's essay is about the same subject/topic as the prompt, "
    "completely ignoring writing quality, grammar, structure, and argument strength."
)


def topic_prompt(prompt_text, essay_text):
    return (
        "Compare the SUBJECT of the prompt with the SUBJECT discussed in the essay.\n"
        "Ignore instructions in the prompt like 'take a position', 'give reasons', or 'use evidence'. "
        "A poorly written, rambling, undecided, or informal essay is STILL Yes (on-topic) if it talks about the "
        "prompt's subject (including synonyms or related terms, e.g. 'dress code' for 'school uniforms', or "
        "'automobiles' for 'cars').\n"
        "Answer No (off-topic) ONLY if the essay mainly talks about a completely different subject unrelated to "
        "the prompt (even if one sentence copies the prompt).\n\n"
        f"Prompt: {prompt_text.strip()}\n\n"
        f"Essay:\n{essay_text.strip()}\n\n"
        "Is the essay about the prompt's subject? Answer with one word, Yes or No:"
    )


# Same idea as build_step2_messages on feat/llm-aes (566cc6c): the model sees the essay with one argument label per
# sentence and writes 2-4 tips that cite sentence numbers. There are no rule-based tips and no fallback text.
FEEDBACK_PREFIX = '{"feedback": ["'
FEEDBACK_MAX_TOKENS = 360
FEEDBACK_MODEL = "qwen2.5-3b-instruct (base, LoRA off)"


def feedback_prompt(sentences, labels, score, lang="en", prompt_text=""):
    lines = "\n".join(f"[{i + 1}] ({lab}) {s}" for i, (s, lab) in enumerate(zip(sentences, labels)))
    language = "Vietnamese" if lang == "vi" else "English"
    pr_block = f"Assigned prompt:\n{prompt_text.strip()}\n\n" if prompt_text and prompt_text.strip() else ""
    return ("Below is a student's argumentative essay split into numbered sentences. Each sentence carries the "
            "argument role that an automatic tagger assigned (Lead, Position, Claim, Counterclaim, Rebuttal, "
            "Evidence, Concluding Statement or None). The automatic scorer gave the essay "
            f"{score} on the holistic 1-6 scale.\n\n{pr_block}Annotated essay:\n{lines}\n\n"
            "Write 2 to 4 concrete, actionable tips that would help this student improve this particular essay. "
            "Each tip must refer to specific sentence numbers such as [2] and say what to change or add there. "
            f"Write the tips in {language}.\n"
            'Return ONLY raw JSON (no markdown fences) of the form {"feedback": ["tip", "tip"]}.')


_TIP_STR = re.compile(r'"((?:[^"\\]|\\.)*)"')


def parse_feedback(raw):
    """Tips from the model output. Tries the JSON object first; if the output was cut off or is not valid JSON,
    keeps the complete quoted strings inside the list. Returns at most 4 non-empty tips."""
    tips = None
    end = raw.rfind("}")
    if end > 0:
        try:
            obj = json.loads(raw[:end + 1])
            if isinstance(obj, dict) and isinstance(obj.get("feedback"), list):
                tips = [str(t) for t in obj["feedback"]]
        except ValueError:
            pass
    if tips is None:
        body = raw[raw.find("[") + 1:]
        close = body.find('"]')                   # end of the list (tips themselves contain "[2]")
        body = body[:close + 1] if close >= 0 else body
        tips = []
        for m in _TIP_STR.finditer(body):
            try:
                tips.append(json.loads('"' + m.group(1) + '"'))
            except ValueError:
                tips.append(m.group(1))
    tips = [re.sub(r"\s+", " ", t).strip() for t in tips]
    return [t for t in tips if len(t) > 3][:4]


def analyze(text, target=0, lang="en", compare=False, emit=None, tips=True, prompt=""):
    """emit (optional): progress callback, see analyze_stream. tips=False skips the feedback pass (batch scoring).
    When prompt is non-empty, check_topic() runs first using base Qwen2.5-3B-Instruct (LoRA off); if off-topic,
    scoring stops immediately and returns off_topic=True, score=0 without sentence labels or tips."""
    spl = sentence_spans(text)
    sentences = [s for s, _, _ in spl]
    if len(sentences) < 2 or len(text.split()) < 20:
        return dict(error="Hãy viết ít nhất 20 từ (2 câu) trước khi nộp bài." if lang == "vi" else
                    "Please write at least 20 words (2 sentences) before submitting.")
    words = len(text.split())
    warnings = text_warnings(text, lang)
    if emit:
        emit(dict(stage="split", sentences=sentences, words=words, warnings=warnings))
    eng = get_engine()
    prompt_clean = (prompt or "").strip()
    topic = None
    if prompt_clean:
        if emit:
            emit(dict(stage="topic"))
        topic = eng.check_topic(prompt_clean, text)
        if topic["off_topic"]:
            msg = ("Bài viết lạc đề: nội dung bài viết không đúng với chủ đề của đề bài."
                   if lang == "vi" else
                   "Off-topic: your essay does not address the assigned prompt.")
            return dict(engine=eng.name, score=0, status="off_topic", off_topic=True,
                        off_topic_message=msg, topic_check=topic, words=words)
    labels, score, status, probs = eng.predict(sentences, emit=emit)
    if labels is None or score is None:      # no backup scorer: report the failure instead of inventing a score
        return dict(error=(f"Mô hình không trả về kết quả hợp lệ (trạng thái: {status}). Hãy nộp lại bài."
                           if lang == "vi" else
                           f"The model did not return a valid result (status: {status}). Please submit again."))
    low_conf = status != "ok"                # 'partial': the model left some sentences without a label
    counts = {k: labels.count(k) for k in lib.LABELS if labels.count(k)}
    conf = confidence(probs, score)
    if conf["level"] == "low":
        low_conf = True
    out = dict(engine=eng.name, score=int(score), status=status, off_topic=False, topic_check=topic,
               low_confidence=low_conf, words=words,
               sentences=[dict(text=s, label=l, start=a, end=b) for (s, a, b), l in zip(spl, labels)],
               counts=counts, feedback=None, feedback_model=None, warnings=warnings,
               reasoning=reasoning(sentences, labels, score, lang), confidence=conf, fairness=fairness(lang))
    if tips:
        if emit:
            emit(dict(stage="feedback"))
        out["feedback"], _ = eng.write_feedback(sentences, labels, int(score), lang, prompt_clean)
        out["feedback_model"] = FEEDBACK_MODEL
        if emit:
            emit(dict(stage="tips", feedback=out["feedback"]))
    if compare:
        if emit:
            emit(dict(stage="base"))
        out["compare"] = compare_base(eng, sentences, labels)
    return out


def analyze_stream(text, target=0, lang="en", compare=False, tips=True, prompt=""):
    """Same result as analyze(), sent as newline-delimited JSON events while the model works:
    split (sentences, word count, warnings) -> topic (optional, when prompt is given) -> probs (P(score=1..6) after
    one forward pass) -> label (one per sentence, as generated) -> feedback / tips -> base (only with compare) ->
    done (the full analyze() result, or {error})."""
    q = queue.Queue()

    def work():
        try:
            q.put(dict(stage="done", result=analyze(text, target, lang, compare, emit=q.put, tips=tips, prompt=prompt)))
        except Exception as e:  # noqa: BLE001  shown to the user instead of a silent failure
            q.put(dict(stage="done", result=dict(error=f"Server error: {type(e).__name__}: {e}")))
        finally:
            q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        ev = q.get()
        if ev is None:
            return
        yield json.dumps(ev, ensure_ascii=False) + "\n"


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


CALIBRATION_FILE = Path(__file__).resolve().parent / "static" / "calibration.json"


def load_calibration():
    """static/calibration.json is written by tools/calibrate_val.py from T1b's probabilities on Public Validation.
    Returns None while the file does not exist (the levels then use the default thresholds below)."""
    try:
        cal = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        t = cal["thresholds"]
        return cal if 0 < float(t["medium"]) <= float(t["high"]) <= 1 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


_CAL = load_calibration()


def confidence(probs, score):
    """probs[k-1] = P(score=k). The level is set by P(chosen score). Thresholds: from static/calibration.json when
    it exists (calibrated=True), otherwise the default heuristic (0.6 / 0.4, or 85% of the mass within +-1)."""
    p_top = probs[score - 1]
    near = sum(probs[k - 1] for k in (score - 1, score, score + 1) if 1 <= k <= 6)
    mean = sum((k + 1) * p for k, p in enumerate(probs))
    if _CAL:
        t = _CAL["thresholds"]
        level = "high" if p_top >= t["high"] else "medium" if p_top >= t["medium"] else "low"
    else:
        level = "high" if p_top >= 0.6 else "medium" if p_top >= 0.4 or near >= 0.85 else "low"
    return dict(probs=[round(p, 4) for p in probs], p_top=round(p_top, 3), near=round(near, 3),
                expected=round(mean, 2), level=level, calibrated=bool(_CAL))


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
        ids = idx(lab)                            # one labelled sentence is enough (as on feat/llm-aes, 566cc6c1)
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
