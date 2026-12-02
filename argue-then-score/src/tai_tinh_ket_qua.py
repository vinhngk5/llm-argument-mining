"""Tính lại QWK của T0/T1/T1b trên Public Validation từ dự đoán đã lưu (không cần GPU, không cần tải mô hình).

Chạy từ thư mục argue-then-score:
    python src/tai_tinh_ket_qua.py

Đầu vào : results/predictions_val/val_<mô hình>_s<seed>.jsonl  (dự đoán của mô hình)
          results/splits/splits_v1.csv                         (điểm thật của Public Validation)
Đầu ra  : bảng QWK từng seed, trung bình, độ lệch chuẩn; ghi thêm results/reports/bang_qwk_tai_tinh.json
So khớp : results/reports/report_07_multiseed.json (mục seed_summary)
"""
import csv
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import argue_score_lib as L  # noqa: E402

MODELS = [("T0", "T0_score_only", "score_only"), ("T1", "T1_full", "full"), ("T1b", "T1b_score_first", "score_first")]
SEEDS = (42, 43, 44)


def load_gold():
    gold = {}
    with open(os.path.join(ROOT, "results", "splits", "splits_v1.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] == "official_public_val":
                gold[r["essay_id"]] = int(r["score"])
    return gold


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    gold = load_gold()
    print(f"Public Validation: {len(gold)} bài")
    reported = json.load(open(os.path.join(ROOT, "results", "reports", "report_07_multiseed.json"), encoding="utf-8"))["seed_summary"]
    out = {}
    for short, fname, _ in MODELS:
        qs = []
        for s in SEEDS:
            pred, bad = {}, 0
            with open(os.path.join(ROOT, "results", "predictions_val", f"val_{fname}_s{s}.jsonl"), encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    if d["score"] is None:
                        bad += 1
                        continue
                    pred[d["essay_id"]] = d["score"]
            ids = [i for i in gold if i in pred]
            q = L.qwk([gold[i] for i in ids], [pred[i] for i in ids])
            qs.append(round(q, 4))
            print(f"  {short:3s} seed {s}: QWK = {q:.4f}  (n = {len(ids)}, không đọc được = {bad})")
        m, sd = round(st.mean(qs), 4), round(st.stdev(qs), 4)
        ok = abs(m - reported[short]["qwk_mean"]) < 1e-4
        print(f"  {short:3s} trung bình {m:.4f} ± {sd:.4f}   báo cáo notebook: {reported[short]['qwk_mean']:.4f}  {'KHỚP' if ok else 'LỆCH'}")
        out[short] = {"qwk_by_seed": qs, "qwk_mean": m, "qwk_sd": sd, "khop_voi_report_07": ok}
    with open(os.path.join(ROOT, "results", "reports", "bang_qwk_tai_tinh.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
