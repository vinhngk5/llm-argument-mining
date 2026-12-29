"""Thư viện dùng chung cho Argue-then-Score: định dạng prompt, đầu ra, bộ phân tích và hàm thưởng.

Quyết định thiết kế (đã chốt 29/11/2026):
- Cấu trúc lập luận được gán THEO CÂU (7 loại thành phần của PERSUADE + "None").
- Mô hình đọc bài đã đánh số câu và xuất JSON gọn: {"labels": "1:LD 2:PO 3:CL 4:EV ...", "score": 3}
  (mỗi mục "số câu:mã nhãn"; kèm số câu để mô hình không phải tự đếm — bản v1 chỉ ghi mã nên 55% bài sai độ dài).
- Bộ phân tích khoan dung: thiếu/thừa mục vẫn chấm phần đúng (trạng thái "partial"), nhưng chỉ "ok" mới tính là đúng định dạng.
- Chỉ số cấu trúc là F1 theo câu (xấp xỉ F1 theo đoạn văn).
Hàm thưởng không cần giám khảo LLM, chỉ so với nhãn chuẩn.
"""
import json
import re

LABELS = ["Lead", "Position", "Claim", "Counterclaim", "Rebuttal", "Evidence", "Concluding Statement", "None"]
CODE = {"Lead": "LD", "Position": "PO", "Claim": "CL", "Counterclaim": "CC", "Rebuttal": "RB",
        "Evidence": "EV", "Concluding Statement": "CS", "None": "NO"}
DECODE = {v: k for k, v in CODE.items()}
CODES = list(DECODE)

SYSTEM = "You are an expert writing assessor for U.S. middle- and high-school argumentative essays."
INSTRUCTION = (
    "The essay below is split into numbered sentences. Do two things.\n"
    "1) Label every sentence with exactly one code: LD=Lead, PO=Position, CL=Claim, CC=Counterclaim, "
    "RB=Rebuttal, EV=Evidence, CS=Concluding Statement, NO=none of these.\n"
    "2) Give the holistic score from 1 (lowest) to 6 (highest).\n"
    'Answer only with JSON, writing every sentence as "<sentence number>:<code>" in order, e.g. '
    '{"labels": "1:LD 2:PO 3:EV", "score": <1-6>}\n\n'
    "Essay:\n"
)


INSTRUCTION_SCORE_ONLY = (
    "The essay below is split into numbered sentences. Give the holistic score from 1 (lowest) to 6 (highest).\n"
    'Answer only with JSON: {"score": <1-6>}\n\n'
    "Essay:\n"
)
INSTRUCTION_SCORE_FIRST = (
    "The essay below is split into numbered sentences. Do two things.\n"
    "1) Give the holistic score from 1 (lowest) to 6 (highest).\n"
    "2) Label every sentence with exactly one code: LD=Lead, PO=Position, CL=Claim, CC=Counterclaim, "
    "RB=Rebuttal, EV=Evidence, CS=Concluding Statement, NO=none of these.\n"
    'Answer only with JSON, giving the score first, then every sentence as "<sentence number>:<code>" in order, e.g. '
    '{"score": <1-6>, "labels": "1:LD 2:PO 3:EV"}\n\n'
    "Essay:\n"
)
# full = nhãn rồi điểm (Argue-then-Score); score_only = chỉ điểm (đối chứng); score_first = điểm rồi nhãn (nhãn chỉ là nhiệm vụ phụ)
MODES = ("full", "score_only", "score_first")
_INSTR = {"full": INSTRUCTION, "score_only": INSTRUCTION_SCORE_ONLY, "score_first": INSTRUCTION_SCORE_FIRST}


def build_user_text(sentences, mode="full"):
    return _INSTR[mode] + "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sentences))


def build_target(labels, score, mode="full"):
    """labels: danh sách tên nhãn đầy đủ (theo câu) hoặc None; score: int."""
    lab = " ".join(f"{i + 1}:{CODE[x]}" for i, x in enumerate(labels)) if labels is not None else ""
    if mode == "score_only":
        return json.dumps({"score": int(score)}, ensure_ascii=False)
    if mode == "score_first":
        return json.dumps({"score": int(score), "labels": lab}, ensure_ascii=False)
    return json.dumps({"labels": lab, "score": int(score)}, ensure_ascii=False)


def parse_score_only(text):
    """Trả (score|None, status) với status: ok | no_json | bad_keys | bad_score."""
    m = _JSON_RE.search(text or "")
    if not m:
        return None, "no_json"
    try:
        score = json.loads(m.group(0))["score"]
    except Exception:
        return None, "bad_keys"
    try:
        score = int(score)
    except Exception:
        return None, "bad_score"
    return (score, "ok") if 1 <= score <= 6 else (None, "bad_score")


def parse_by_mode(text, n_sent, mode="full"):
    """Trả (labels|None, score|None, status) cho mọi chế độ. score_only không có nhãn (labels luôn None)."""
    if mode == "score_only":
        score, status = parse_score_only(text)
        return None, score, status
    return parse_output(text, n_sent)       # full và score_first dùng chung (thứ tự khóa JSON không quan trọng)


_JSON_RE = re.compile(r"\{.*?\}", re.S)
_ITEM_RE = re.compile(r"^(\d+):([A-Z]{2})$")


def _parse_items(lab_str, n_sent):
    """Đọc các mục 'số:mã'. Trả (dict số câu -> nhãn, số mục không hợp lệ/trùng/ngoài phạm vi)."""
    got, junk = {}, 0
    for t in str(lab_str).replace(",", " ").split():
        m = _ITEM_RE.match(t)
        if m and m.group(2) in DECODE and 1 <= int(m.group(1)) <= n_sent and int(m.group(1)) not in got:
            got[int(m.group(1))] = DECODE[m.group(2)]
        else:
            junk += 1
    return got, junk


def parse_output(text, n_sent):
    """Trả (labels|None, score|None, status).

    status:
      ok         đủ n_sent mục hợp lệ, không thừa -> labels đầy đủ
      partial    có điểm hợp lệ và ít nhất một mục hợp lệ, nhưng thiếu/thừa/lỗi mục -> labels dài n_sent,
                 câu thiếu được điền "None" (KHÔNG tính là đúng định dạng; dùng để chấm phần đúng và để làm tín hiệu thưởng)
      bad_labels điểm hợp lệ nhưng không có mục nhãn nào hợp lệ -> labels None
      no_json | bad_keys | bad_score
    """
    m = _JSON_RE.search(text or "")
    if not m:
        return None, None, "no_json"
    try:
        obj = json.loads(m.group(0))
        lab_str, score = obj["labels"], obj["score"]
    except Exception:
        return None, None, "bad_keys"
    try:
        score = int(score)
    except Exception:
        return None, None, "bad_score"
    if not 1 <= score <= 6:
        return None, None, "bad_score"
    got, junk = _parse_items(lab_str, n_sent)
    if not got:
        return None, score, "bad_labels"
    labels = [got.get(i + 1, "None") for i in range(n_sent)]
    return labels, score, ("ok" if len(got) == n_sent and junk == 0 else "partial")


def sentence_f1(gold, pred):
    """F1 macro theo câu cho MỘT bài: trung bình F1 của các lớp xuất hiện trong gold hoặc pred (có thể loại 'None')."""
    classes = (set(gold) | set(pred)) - {"None"}
    if not classes:
        return 1.0
    f1s = []
    for c in classes:
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s)


def macro_f1_dataset(golds, preds):
    """F1 macro theo câu trên TOÀN tập (gộp mọi câu), bỏ lớp 'None'. Dùng để báo cáo trong bài."""
    g = [x for gs in golds for x in gs]
    p = [x for ps in preds for x in ps]
    out = {}
    for c in LABELS:
        if c == "None":
            continue
        tp = sum(1 for a, b in zip(g, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(g, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(g, p) if a == c and b != c)
        out[c] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    out["macro"] = sum(out.values()) / len(out)
    return out


# ------------------------------------------------------------ hàm thưởng (mỗi hàm trả giá trị trong [0, 1])
def reward_format(text, n_sent):
    labels, score, status = parse_output(text, n_sent)
    if status == "ok":
        return 1.0
    return 0.3 if status == "partial" else 0.0   # có điểm hợp lệ và một phần nhãn đúng cú pháp, nhưng thiếu/thừa mục


def reward_struct(text, n_sent, gold_labels):
    labels, score, status = parse_output(text, n_sent)
    # partial: câu thiếu đã được điền "None" nên tự bị phạt qua F1
    return sentence_f1(gold_labels, labels) if status in ("ok", "partial") else 0.0


def reward_score(text, n_sent, gold_score):
    _, score, status = parse_output(text, n_sent)
    if score is None:
        return 0.0
    d = abs(score - gold_score)
    return 1.0 if d == 0 else (0.5 if d == 1 else 0.0)


def reward_score_quad(text, n_sent, gold_score):
    """Thưởng điểm theo bình phương sai số (cùng tinh thần QWK): 1 nếu đúng, 8/9 lệch 1, 5/9 lệch 2, 0 nếu lệch từ 3 trở lên."""
    _, score, status = parse_output(text, n_sent)
    if score is None:
        return 0.0
    d = min(abs(score - gold_score), 3)
    return 1.0 - d * d / 9.0


def total_reward(text, n_sent, gold_score, gold_labels=None, w_format=0.2, w_struct=0.4, w_score=0.4):
    """Bài không có nhãn lập luận (gold_labels=None): bỏ phần cấu trúc, chia lại trọng số."""
    rf, rs = reward_format(text, n_sent), reward_score(text, n_sent, gold_score)
    if gold_labels is None:
        return (w_format * rf + (w_struct + w_score) * rs) / (w_format + w_struct + w_score)
    return w_format * rf + w_struct * reward_struct(text, n_sent, gold_labels) + w_score * rs


# ------------------------------------------------------------ tiện ích
def load_jsonl(path, limit=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            out.append(json.loads(line))
    return out


def qwk(y_true, y_pred):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=[1, 2, 3, 4, 5, 6])


# ------------------------------------------------------------ đánh giá và bootstrap (dùng trong notebook 04)
_CLASSES = [c for c in LABELS if c != "None"]


def counts_matrix(golds, preds):
    """Ma trận (N, 7, 3) chứa (tp, fp, fn) của từng bài theo từng lớp (bỏ 'None').
    Cộng theo bài rồi gọi macro_f1_from_counts cho ra đúng macro_f1_dataset; resample theo bài để bootstrap nhanh."""
    import numpy as np
    M = np.zeros((len(golds), len(_CLASSES), 3))
    for i, (g, p) in enumerate(zip(golds, preds)):
        for j, c in enumerate(_CLASSES):
            tp = sum(1 for a, b in zip(g, p) if a == c and b == c)
            fp = sum(1 for a, b in zip(g, p) if a != c and b == c)
            fn = sum(1 for a, b in zip(g, p) if a == c and b != c)
            M[i, j] = (tp, fp, fn)
    return M


def macro_f1_from_counts(S):
    """S: (..., 7, 3) đã cộng theo bài. Trả F1 macro, cùng định nghĩa với macro_f1_dataset."""
    import numpy as np
    tp, fp, fn = S[..., 0], S[..., 1], S[..., 2]
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return f1.mean(axis=-1)


def _boot_indices(n, B, seed, strata=None):
    """Ma trận (B, n) chỉ số lấy mẫu lại theo bài; nếu có strata thì lấy mẫu lại TRONG TỪNG tầng (ví dụ theo đề)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(B, n))
    strata = np.asarray(strata)
    parts = []
    for s in np.unique(strata):
        g = np.flatnonzero(strata == s)
        parts.append(g[rng.integers(0, len(g), size=(B, len(g)))])
    return np.concatenate(parts, axis=1)


def bootstrap_f1_ci(M, B=1000, seed=42, strata=None):
    """F1 macro và khoảng tin cậy 95% (bootstrap theo bài, tùy chọn phân tầng)."""
    import numpy as np
    idx = _boot_indices(len(M), B, seed, strata)
    vals = macro_f1_from_counts(M[idx].sum(axis=1))
    return float(macro_f1_from_counts(M.sum(axis=0))), [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_bootstrap_f1(Ma, Mb, B=1000, seed=42, strata=None):
    """Chênh lệch F1 macro (b - a) trên CÙNG các bài. Trả (chênh lệch, [CI 95%], p bootstrap hai phía xấp xỉ)."""
    import numpy as np
    assert len(Ma) == len(Mb)
    idx = _boot_indices(len(Ma), B, seed, strata)
    d = macro_f1_from_counts(Mb[idx].sum(axis=1)) - macro_f1_from_counts(Ma[idx].sum(axis=1))
    point = float(macro_f1_from_counts(Mb.sum(axis=0)) - macro_f1_from_counts(Ma.sum(axis=0)))
    p = min(1.0, 2 * min(float((d <= 0).mean()), float((d >= 0).mean())))
    return point, [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p


def bootstrap_qwk_ci(y, pred, B=1000, seed=42, strata=None):
    import numpy as np
    y, pred = np.asarray(y), np.asarray(pred)
    idx = _boot_indices(len(y), B, seed, strata)
    vals = np.array([qwk(y[i], pred[i]) for i in idx], dtype=float)
    vals = vals[~np.isnan(vals)]
    return float(qwk(y, pred)), [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_bootstrap_qwk(y, pa, pb, B=1000, seed=42, strata=None):
    """Chênh lệch QWK (b - a) trên CÙNG các bài có điểm hợp lệ ở cả hai hệ."""
    import numpy as np
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    idx = _boot_indices(len(y), B, seed, strata)
    ds = np.array([qwk(y[i], pb[i]) - qwk(y[i], pa[i]) for i in idx], dtype=float)
    ds = ds[~np.isnan(ds)]
    point = float(qwk(y, pb) - qwk(y, pa))
    p = min(1.0, 2 * min(float((ds <= 0).mean()), float((ds >= 0).mean())))
    return point, [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], p


def paired_bootstrap_qwk_multi(y, preds_a, preds_b, B=1000, seed=42, strata=None):
    """Chênh lệch QWK (b - a) TRUNG BÌNH QUA CÁC SEED, trên cùng các bài.
    preds_a, preds_b: danh sách (mỗi seed một mảng điểm dự đoán, cùng thứ tự bài, ghép cặp theo vị trí).
    Khoảng tin cậy phản ánh việc chọn bài (bootstrap theo bài, mọi seed dùng chung mẫu lại); không thay cho phương sai giữa các seed."""
    import numpy as np
    y = np.asarray(y)
    A = [np.asarray(p) for p in preds_a]
    Bm = [np.asarray(p) for p in preds_b]
    assert len(A) == len(Bm) and len(A) >= 1
    idx = _boot_indices(len(y), B, seed, strata)
    ds = np.array([np.mean([qwk(y[i], pb[i]) - qwk(y[i], pa[i]) for pa, pb in zip(A, Bm)]) for i in idx], dtype=float)
    ds = ds[~np.isnan(ds)]
    point = float(np.mean([qwk(y, pb) - qwk(y, pa) for pa, pb in zip(A, Bm)]))
    p = min(1.0, 2 * min(float((ds <= 0).mean()), float((ds >= 0).mean())))
    return point, [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], p


def holm(pvals):
    """Hiệu chỉnh Holm-Bonferroni: dict tên -> p thô; trả dict tên -> p đã hiệu chỉnh (đơn điệu, tối đa 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p))
        out[name] = run
    return out


def score_metrics(y, p):
    """Chỉ số chấm điểm cho một tập bài có điểm hợp lệ."""
    import numpy as np
    y, p = np.asarray(y), np.asarray(p)
    d = p - y
    out = {"n": int(len(y)), "qwk": float(qwk(y, p)), "mae": float(np.abs(d).mean()), "exact": float((d == 0).mean()),
           "adjacent": float((np.abs(d) <= 1).mean()), "mean_signed_error": float(d.mean()),
           "pred_mean": float(p.mean()), "pred_std": float(p.std()), "gold_mean": float(y.mean()), "gold_std": float(y.std())}
    out["pearson"] = float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else None
    return out


def per_prompt_qwk(groups, y, p):
    """QWK theo từng đề và trung bình macro theo đề."""
    import numpy as np
    groups, y, p = np.asarray(groups), np.asarray(y), np.asarray(p)
    out = {str(g): float(qwk(y[groups == g], p[groups == g])) for g in np.unique(groups)}
    out["macro_mean"] = float(np.mean([v for k, v in out.items()]))
    return out


def confusion6(y, p):
    """Ma trận nhầm lẫn 6x6: hàng = điểm chuẩn 1..6, cột = điểm dự đoán 1..6."""
    import numpy as np
    M = np.zeros((6, 6), dtype=int)
    for a, b in zip(y, p):
        M[int(a) - 1, int(b) - 1] += 1
    return M.tolist()


def summarize_predictions(golds, gold_scores, preds):
    """golds: nhãn chuẩn theo câu của từng bài; gold_scores: điểm chuẩn; preds: danh sách dict(status, labels|None, score|None).
    Bài lỗi nặng (labels None) tính là toàn 'None'; bài partial dùng nhãn đã điền 'None' cho câu thiếu."""
    n = len(golds)
    cnt, pl, g_ok, p_ok, st, sp = {}, [], [], [], [], []
    for g, s, p in zip(golds, gold_scores, preds):
        cnt[p["status"]] = cnt.get(p["status"], 0) + 1
        labs = p["labels"] if p["labels"] is not None else ["None"] * len(g)
        pl.append(labs)
        if p["status"] == "ok":
            g_ok.append(g); p_ok.append(labs)
        if p["score"] is not None:
            st.append(s); sp.append(p["score"])
    res = {"n": n, "status": cnt, "format_ok_rate": cnt.get("ok", 0) / n, "score_valid_rate": len(st) / n,
           "sentence_f1": macro_f1_dataset(golds, pl), "n_ok": len(g_ok)}
    if g_ok:
        res["sentence_f1_ok_only"] = macro_f1_dataset(g_ok, p_ok)
    if len(st) > 5:
        res["n_score_valid"] = len(st)
        res["qwk_score_valid"] = float(qwk(st, sp))
        res["exact_score_valid"] = sum(a == b for a, b in zip(st, sp)) / len(st)
        res["adjacent_score_valid"] = sum(abs(a - b) <= 1 for a, b in zip(st, sp)) / len(st)
    return res


def _selftest():
    sents = ["Intro.", "I think X.", "Because Y.", "In conclusion."]
    labs = ["Lead", "Position", "Evidence", "Concluding Statement"]
    tgt = build_target(labs, 4)
    assert parse_output(tgt, 4) == (labs, 4, "ok"), parse_output(tgt, 4)
    assert parse_output("noise " + tgt + " tail", 4)[2] == "ok"
    assert tgt == '{"labels": "1:LD 2:PO 3:EV 4:CS", "score": 4}', tgt
    # thiếu câu (mô hình dự đoán 5 câu mà bài có 5 -> thiếu mục 5): partial, câu thiếu điền None
    p5 = parse_output(tgt, 5)
    assert p5[2] == "partial" and p5[0][:4] == labs and p5[0][4] == "None" and p5[1] == 4, p5
    # thừa mục (bài chỉ có 3 câu): mục 4 ngoài phạm vi -> partial
    assert parse_output(tgt, 3)[2] == "partial"
    # mã sai / số câu sai / trùng mục: partial nếu còn mục hợp lệ
    assert parse_output('{"labels": "1:XX 2:LD", "score": 3}', 2) == (["None", "Lead"], 3, "partial")
    assert parse_output('{"labels": "1:LD 1:PO", "score": 3}', 2) == (["Lead", "None"], 3, "partial")
    # chỉ ghi mã không có số câu (định dạng cũ) -> không có mục hợp lệ
    assert parse_output('{"labels": "LD PO", "score": 3}', 2) == (None, 3, "bad_labels")
    assert parse_output('{"labels": "1:LD", "score": 9}', 1)[2] == "bad_score"
    assert parse_output("hello", 1)[2] == "no_json"
    assert parse_output('{"a": 1}', 1)[2] == "bad_keys"
    # lệch số thứ tự không làm sai nhãn các câu còn lại
    assert parse_output('{"labels": "1:LD 3:EV", "score": 2}', 3) == (["Lead", "None", "Evidence"], 2, "partial")
    # phần thưởng
    assert reward_format(tgt, 4) == 1.0 and reward_format("x", 4) == 0.0 and reward_format(tgt, 5) == 0.3
    assert reward_format('{"labels": "LD PO", "score": 3}', 2) == 0.0
    assert 0 < reward_struct(tgt, 5, labs + ["Evidence"]) < 1.0   # thiếu câu 5 bị phạt qua F1
    assert reward_struct(tgt, 4, labs) == 1.0
    wrong = build_target(["None"] * 4, 4)
    assert reward_struct(wrong, 4, labs) == 0.0
    assert reward_score(tgt, 4, 4) == 1.0 and reward_score(tgt, 4, 5) == 0.5 and reward_score(tgt, 4, 6) == 0.0
    assert reward_score_quad(tgt, 4, 4) == 1.0 and abs(reward_score_quad(tgt, 4, 5) - 8 / 9) < 1e-12
    assert abs(reward_score_quad(tgt, 4, 6) - 5 / 9) < 1e-12 and reward_score_quad(tgt, 4, 1) == 0.0 and reward_score_quad("x", 4, 4) == 0.0
    assert abs(total_reward(tgt, 4, 4, labs) - 1.0) < 1e-9
    assert abs(total_reward(tgt, 4, 4, None) - 1.0) < 1e-9
    # kiểm tra gian lận: xuất toàn "EV" cho mọi câu không được điểm cấu trúc cao nếu gold đa dạng
    cheat = build_target(["Evidence"] * 4, 4)
    assert reward_struct(cheat, 4, labs) < 0.5
    # trả lời rỗng/lặp không được thưởng
    assert total_reward("", 4, 4, labs) == 0.0
    assert "[1] Intro." in build_user_text(sents)
    # chế độ prompt/đáp án: cùng văn bản đầu vào, khác hướng dẫn và đích
    assert build_user_text(sents).endswith(build_user_text(sents, "score_only")[len(INSTRUCTION_SCORE_ONLY):])
    assert build_target(labs, 4) == build_target(labs, 4, "full")
    t_so, t_sf = build_target(labs, 4, "score_only"), build_target(labs, 4, "score_first")
    assert t_so == '{"score": 4}' and t_sf == '{"score": 4, "labels": "1:LD 2:PO 3:EV 4:CS"}', (t_so, t_sf)
    assert parse_by_mode(t_so, 4, "score_only") == (None, 4, "ok")
    assert parse_by_mode(t_sf, 4, "score_first") == (labs, 4, "ok")           # thứ tự khóa không quan trọng
    assert parse_by_mode(tgt, 4, "full") == (labs, 4, "ok")
    assert parse_by_mode('{"score": 9}', 4, "score_only") == (None, None, "bad_score")
    assert parse_by_mode("hello", 4, "score_only") == (None, None, "no_json")
    assert parse_by_mode('{"a": 1}', 4, "score_only") == (None, None, "bad_keys")
    assert parse_by_mode('{"score": 3, "labels": "1:LD 2:PO"}', 4, "score_first")[2] == "partial"
    for md in MODES:
        assert build_user_text(sents, md).startswith(_INSTR[md])
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
