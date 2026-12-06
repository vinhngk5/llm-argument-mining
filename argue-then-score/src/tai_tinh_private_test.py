"""Tính lại QWK của lần chạy Private Test (notebook 11) từ dự đoán đã lưu, không cần GPU, không tải mô hình.

Chạy từ thư mục argue-then-score:
    python src/tai_tinh_private_test.py

Đầu vào : results/predictions_test/test_<hệ>_s<seed>.jsonl   (dự đoán của mô hình trên Private Test)
          results/splits/splits_v1.csv                       (điểm thật của Private Test, phân vùng official_private_test)
So khớp : results/reports/report_11_private_test.json         (QWK từng seed, trung bình, độ lệch chuẩn, số bài hợp lệ)
          results/reports/private_test_lock.json             (mã băm cấu hình và danh sách hệ đã xong)

Script chỉ ĐỌC: không ghi gì và không chạy lại Private Test. QWK tính trên các bài có điểm hợp lệ của từng hệ
(giống notebook 11); bài lỗi (`failed_prompt_too_long`, `partial` không có điểm) được báo cáo riêng, không bị loại âm thầm.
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

# (tên hệ trong báo cáo, tiền tố tệp dự đoán, các seed)
SYSTEMS = [("T0", "T0", (42, 43, 44)), ("T1", "T1", (42, 43, 44)), ("T1b", "T1b", (42, 43, 44)),
           ("T1b_cont", "T1b_cont", (42,)), ("T2_grpo_quad", "T2_grpo_quad", (42, 43, 44))]
TOL = 1e-4


def load_gold():
    gold = {}
    with open(os.path.join(ROOT, "results", "splits", "splits_v1.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["partition"] == "official_private_test":
                gold[r["essay_id"]] = int(r["score"])
    return gold


def load_pred(name, seed):
    pred, n_dong = {}, 0
    with open(os.path.join(ROOT, "results", "predictions_test", f"test_{name}_s{seed}.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            n_dong += 1
            if d["score"] is not None:
                pred[d["essay_id"]] = d["score"]
    return pred, n_dong


def main():
    gold = load_gold()
    rep = json.load(open(os.path.join(ROOT, "results", "reports", "report_11_private_test.json"), encoding="utf-8"))
    lock = json.load(open(os.path.join(ROOT, "results", "reports", "private_test_lock.json"), encoding="utf-8"))
    print(f"Private Test: {len(gold)} bài có điểm thật; báo cáo ghi n_test = {rep['n_test']}; "
          f"mã băm cấu hình {lock['config_hash']} (báo cáo: {rep['config_hash']}); khóa đã hoàn tất: {lock['completed']}")
    ok_all = len(gold) == rep["n_test"] and lock["config_hash"] == rep["config_hash"] and lock["completed"]
    out = {}
    for name, prefix, seeds in SYSTEMS:
        qs = []
        for seed in seeds:
            pred, n_dong = load_pred(prefix, seed)
            ids = [i for i in gold if i in pred]
            q = round(L.qwk([gold[i] for i in ids], [pred[i] for i in ids]), 4)
            r = rep["systems"][name]["seeds"][str(seed)]
            khop = abs(q - r["qwk"]) < TOL and len(ids) == r["n_valid"] and n_dong == len(gold)
            ok_all &= khop
            print(f"  {name:13s} seed {seed}  QWK = {q:.4f} (hợp lệ {len(ids)}/{n_dong})   báo cáo: {r['qwk']:.4f} (hợp lệ {r['n_valid']})  "
                  f"{'KHỚP' if khop else 'LỆCH'}")
            qs.append(q)
        mean = round(sum(qs) / len(qs), 4)
        sd = round(st.stdev(qs), 4) if len(qs) > 1 else None
        r = rep["systems"][name]
        khop = abs(mean - r["qwk_mean"]) < TOL and (sd is None or abs(sd - r["qwk_sd"]) < TOL)
        ok_all &= khop
        print(f"  {name:13s} trung bình {mean:.4f} ± {sd if sd is not None else '-'}   báo cáo: {r['qwk_mean']:.4f} ± {r['qwk_sd']}  "
              f"{'KHỚP' if khop else 'LỆCH'}")
        out[name] = {"qwk_tung_seed": qs, "qwk_mean": mean, "qwk_sd": sd, "khop": bool(khop)}
    print("\nTỔNG KẾT:", "mọi số liệu khớp báo cáo notebook 11" if ok_all else "CÓ SỐ LIỆU LỆCH, cần kiểm tra")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
