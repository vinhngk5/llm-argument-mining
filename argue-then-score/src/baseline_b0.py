"""Mốc cổ điển B0a / B0b cho ASAP 2.0 (chạy được trên máy cá nhân và trên Colab, chỉ cần CPU).

B0a: Ridge trên đặc trưng độ dài/độ phong phú từ vựng (+ one-hot đề).
B0b: B0a + TF-IDF (từ đơn và cặp từ).

Huấn luyện CHỈ trên Official Train; chọn alpha bằng GroupKFold 5 lần trong Train (nhóm theo mã bài gốc);
dự đoán CHỈ trên Official Public Validation. Private Test KHÔNG được dùng ở đây (theo giao thức: chạy đúng một lần sau khi đóng băng).
Điểm dự đoán liên tục được làm tròn về 1..6 trước khi tính QWK (ghi rõ trong báo cáo).

Đây là bản cài đặt của người soạn, KHÔNG phải mã gốc B0a/B0b của Vinh; muốn so chính thức cần đối chiếu đặc trưng và siêu tham số với mã của Vinh.

Cách chạy:
  python baseline_b0.py <ASAP_train.csv> <ASAP_test.csv> <thư_mục_ra>
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
_WORD = re.compile(r"[A-Za-z']+")
_SENT = re.compile(r"[.!?]+")


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=[1, 2, 3, 4, 5, 6])


def to_label(x):
    return np.clip(np.rint(x), 1, 6).astype(int)


def length_features(texts):
    rows = []
    for t in texts:
        words = _WORD.findall(t)
        n_w = len(words)
        n_c = len(t)
        n_s = max(1, len(_SENT.findall(t)))
        n_p = t.count("\n") + 1
        uniq = len({w.lower() for w in words})
        rows.append([np.log1p(n_w), np.log1p(n_c), np.log1p(n_s), np.log1p(n_p),
                     (sum(len(w) for w in words) / n_w) if n_w else 0.0, (uniq / n_w) if n_w else 0.0, n_w / n_s])
    return np.asarray(rows, dtype=float)


def main(train_csv, test_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tr = pd.read_csv(train_csv, dtype=str, keep_default_na=False)
    te = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
    tr["score"] = tr["score"].astype(int)
    te["score"] = te["score"].astype(int)
    val = te[te["pubpriv"] == "public"].reset_index(drop=True)          # Private Test không được động tới
    assert len(tr) == 17307 and len(val) == 2257, (len(tr), len(val))
    tr["base_id"] = tr["essay_id"].str.replace("_cleaned$", "", regex=True)

    prompts = sorted(tr["prompt_name"].unique())
    def onehot(df):
        return np.asarray([[1.0 if p == q else 0.0 for q in prompts] for p in df["prompt_name"]])

    Ltr, Lva = length_features(tr["full_text"]), length_features(val["full_text"])
    sc = StandardScaler().fit(Ltr)
    Xa_tr = np.hstack([sc.transform(Ltr), onehot(tr)])
    Xa_va = np.hstack([sc.transform(Lva), onehot(val)])

    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True, lowercase=True)
    T_tr = tf.fit_transform(tr["full_text"])                              # từ vựng học trên Train
    T_va = tf.transform(val["full_text"])
    Xb_tr = sparse.hstack([sparse.csr_matrix(Xa_tr), T_tr]).tocsr()
    Xb_va = sparse.hstack([sparse.csr_matrix(Xa_va), T_va]).tocsr()

    y = tr["score"].values
    groups = tr["base_id"].values
    alphas = [0.1, 1.0, 10.0, 100.0]
    gkf = GroupKFold(n_splits=5)
    results = {}
    for name, Xtr, Xva in (("B0a", Xa_tr, Xa_va), ("B0b", Xb_tr, Xb_va)):
        cv = {}
        for a in alphas:
            oof = np.zeros(len(y))
            for i_tr, i_va in gkf.split(Xtr, y, groups):
                oof[i_va] = Ridge(alpha=a, random_state=SEED).fit(Xtr[i_tr], y[i_tr]).predict(Xtr[i_va])
            cv[a] = float(qwk(y, to_label(oof)))
        best = max(cv, key=cv.get)
        model = Ridge(alpha=best, random_state=SEED).fit(Xtr, y)
        raw = model.predict(Xva)
        results[name] = {"cv_qwk_by_alpha": cv, "alpha": best, "raw": raw, "pred": to_label(raw)}

    yv = val["score"].values
    out = {"n_train": int(len(tr)), "n_val": int(len(val)), "note": "tự cài đặt, chưa đối chiếu với B0a/B0b của Vinh; điểm làm tròn về 1..6"}
    B = 1000
    rng = np.random.default_rng(SEED)
    pv = val["prompt_name"].values
    # bootstrap phân tầng theo đề
    parts = [np.flatnonzero(pv == p) for p in np.unique(pv)]
    idx = np.concatenate([g[rng.integers(0, len(g), size=(B, len(g)))] for g in parts], axis=1)
    for name, r in results.items():
        p = r["pred"]
        boots = np.array([qwk(yv[i], p[i]) for i in idx])
        per = {q: float(qwk(yv[pv == q], p[pv == q])) for q in np.unique(pv)}
        out[name] = {"alpha": r["alpha"], "cv_qwk_by_alpha": r["cv_qwk_by_alpha"], "val_qwk": float(qwk(yv, p)),
                     "val_qwk_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "val_qwk_per_prompt": per, "val_qwk_macro_over_prompts": float(np.mean(list(per.values()))),
                     "val_mae": float(np.abs(p - yv).mean()), "val_exact": float((p == yv).mean()),
                     "val_adjacent": float((np.abs(p - yv) <= 1).mean()),
                     "val_pearson": float(np.corrcoef(r["raw"], yv)[0, 1]),
                     "pred_std": float(p.std()), "gold_std": float(yv.std())}
    pd.DataFrame({"essay_id": val["essay_id"], "prompt_name": val["prompt_name"], "score": yv,
                  "b0a_raw": results["B0a"]["raw"], "b0a": results["B0a"]["pred"],
                  "b0b_raw": results["B0b"]["raw"], "b0b": results["B0b"]["pred"]}).to_csv(os.path.join(out_dir, "b0_val_predictions.csv"), index=False)
    with open(os.path.join(out_dir, "b0_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: ({a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a in ("alpha", "val_qwk", "val_qwk_ci95", "val_qwk_macro_over_prompts", "val_mae", "val_exact", "val_pearson")}
                         if isinstance(v, dict) else v) for k, v in out.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
