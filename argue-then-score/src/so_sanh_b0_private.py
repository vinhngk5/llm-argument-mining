"""So sánh có cặp B0b với T0/T1b/T2_grpo_quad trên Private Test (CPU, chỉ đọc kết quả đã có).
Chênh lệch = QWK(hệ LLM, trung bình qua seed) - QWK(B0b); bootstrap theo bài, B=1000, trên các bài hợp lệ chung.
Chạy: python src/so_sanh_b0_private.py   (cần scikit-learn, numpy, pandas)"""
import csv, json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import argue_score_lib as L  # noqa: E402
b0 = pd.read_csv(os.path.join(ROOT, "results", "baselines_b0", "b0_private_predictions.csv")).set_index("essay_id")
def pred(n, s):
    d = {}
    for line in open(os.path.join(ROOT, "results", "predictions_test", f"test_{n}_s{s}.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["score"] is not None: d[r["essay_id"]] = r["score"]
    return d
rng = np.random.default_rng(42); out = {}
for name in ("T0", "T1b", "T2_grpo_quad"):
    ps = [pred(name, s) for s in (42, 43, 44)]
    ids = [i for i in b0.index if all(i in p for p in ps)]
    y = b0.loc[ids, "score"].values.astype(int); b = b0.loc[ids, "b0b"].values.astype(int)
    P = [np.array([p[i] for i in ids]) for p in ps]
    f = lambda ix: np.mean([L.qwk(y[ix], p[ix]) for p in P]) - L.qwk(y[ix], b[ix])
    full = np.arange(len(ids)); d = f(full)
    bs = [f(rng.integers(0, len(ids), len(ids))) for _ in range(1000)]
    ci = np.percentile(bs, [2.5, 97.5]); p = min(1.0, 2 * min((np.array(bs) <= 0).mean(), (np.array(bs) >= 0).mean()))
    out[f"{name} - B0b"] = {"delta": round(float(d), 4), "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)], "p_raw": round(float(p), 3), "n": len(ids)}
    print(name, "- B0b", out[f"{name} - B0b"])
json.dump(out, open(os.path.join(ROOT, "results", "baselines_b0", "b0_private_so_sanh.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
