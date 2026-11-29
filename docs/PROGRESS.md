# Báo cáo Tiến độ Dự án (`2026-11-29`)

> **Chính sách Báo cáo**: Báo cáo này CHỈ ghi nhận hiện trạng repository đã xác minh trực tiếp, quan sát từ các file và đầu ra lệnh đã thực thi. Các hạng mục chưa triển khai được đánh dấu rõ `NOT STARTED`; các khả năng runtime chưa kiểm thử được gắn nhãn `UNVERIFIED`.

---

## 1. Tóm tắt Điều hành

- **Giai đoạn Hiện tại**: **Hoàn tất Giai đoạn 4A (`T4.1a`, `T4.1b`, `T4.2a` + CLI `evaluate.py` & `argument_audit.py`)** — Đã hoàn tất Giai đoạn 2–3 (commit `45468d5` trên `main`), chạy thật ML baselines trên CPU, kiểm chứng chéo `evaluate.py compare`; **đang dừng trước Giai đoạn 4B (Pilot SLM thật `T4.3a`)** vì chưa khởi chạy server SLM thực tế.
- **Quyết định Kiến trúc (`ADR-001`–`ADR-007`)**: Toàn bộ `7/7` ADR ở trạng thái `ACCEPTED` (`T0.3`).
- **Kết quả Kiểm tra Tĩnh & Unit/Integration Tests (`2026-11-29`)**:
  - `uv run ruff check .` → `All checks passed!` (exit `0`)
  - `uv run ruff format --check .` → `74 files already formatted` (exit `0`)
  - `uv run mypy` (`strict = true` trên `src`) → `Success: no issues found in 25 source files` (exit `0`)
  - `uv run pytest -q` → `61 passed` (exit `0`, không cần mạng/server)

---

## 2. Các Hạng mục Đã Hoàn thành & Xác minh (`VERIFIED`)

1. **Nền Giai đoạn 1–3 (`45468d5` trên `main`)**: Môi trường `uv` (Python `3.13.5`), `core/{config,llm_client}.py`, `notebooks/01_eda_asap2.ipynb`, `rubric.json` & `source_texts.json` (`verified_by_human: true`), `loader.py`, `splits.py`, `argument_mining/*`, `scoring/*`.
2. **Bộ Chỉ số, Công bằng & Thống kê (`T4.1a`, `T4.1b` — `AC-11`, `AC-12`, `AC-15`, `ADR-005`)**:
   - `src/llm_aes/evaluation/metrics.py`: `compute_qwk` (khớp `sklearn.metrics.cohen_kappa_score(..., weights="quadratic")`), `Pearson r`, `Spearman ρ`, Exact/Adjacent Accuracy, MAE/RMSE/MSE, Macro-F1, F1 từng lớp, ma trận `6×6`, hiệu chuẩn, chẩn đoán thiên vị độ dài (`r(ŷ - y, computed_word_count)`), `valid_only` vs `common_valid_intersection` (tuyệt đối không điền bù median cho `null`), `FairnessReport` (`"NA"` & cảnh báo `n < 50`).
   - `src/llm_aes/evaluation/stats.py`: vector hóa `_fast_qwk`/`_fast_macro_f1`, bootstrap ghép cặp phân tầng 95% (`B = 2,000`, `seed = 42`), kiểm định hoán vị `ΔQWK`, Wilcoxon signed-rank trên `|e|` và hiệu chỉnh Holm–Bonferroni.
3. **Khung CLI Đánh giá & Kiểm toán Argument Mining (`src/llm_aes/evaluation/{evaluate,argument_audit}.py`)**:
   - `evaluate.py`: khóa cách ly `PrivateTestQuarantineError` (`validate_partition_access`), `evaluate_run`, `compare_runs`, `run_pilot_scoring`, hỗ trợ cả `E1`–`E5` lẫn baseline `B0a`/`B0b-*`.
   - `argument_audit.py`: `audit_e5_predictions` (kết nối `argument_mining/verifier.py`, công khai `n_failed`/`scoring_success_rate`/`failure_rate`), `generate_human_audit_sample` (`status="PENDING_PILOT"`, không bịa nhãn), `krippendorff_alpha` & `compute_inter_annotator_agreement`.
4. **Kết quả Thực tế ML Baselines Trên CPU (`T4.2a` — `AC-09`, `outputs/runs/baselines_summary.json`)**:
   - Huấn luyện CV 5-fold `StratifiedGroupKFold(base_essay_id)` trên toàn bộ `Official Train` (`17,307` bài; `IN*` = `13,302` bài), đánh giá trên `Official Public Validation` (`2,257`) và `Official Private Test` (`5,164`):

   | Mô hình | OOF(All) QWK (Tuned) | OOF(`IN*`) QWK (Tuned) | Public QWK (Tuned / RoundClip) | Public MAE (Tuned / RoundClip) | Private QWK (Tuned / RoundClip) | Private MAE (Tuned / RoundClip) |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | **`B0a`** | `0.6839` | `0.7000` | `0.7193` / `0.6769` | `0.5330` / `0.4484` | `0.7341` / `0.6845` | `0.5180` / `0.4446` |
   | **`B0b-Ridge`** | `0.8027` | `0.8035` | `0.7815` / `0.7625` | `0.4444` / `0.3988` | `0.7967` / `0.7796` | `0.4131` / `0.3755` |
   | **`B0b-Ordinal`** | `0.8068` | `0.8082` | `0.7926` / `0.7763` | `0.4183` / `0.3806` | `0.8039` / `0.7896` | `0.3960` / `0.3631` |
   | **`B0b-LGBM`** | `0.8111` | `0.8143` | **`0.7966`** / `0.7794` | `0.4103` / `0.3753` | **`0.8114`** / `0.7980` | `0.3832` / `0.3486` |

   - Kiểm chứng đối chứng ghép cặp trên `Official Public Validation` (`n = 2,257`, `outputs/runs/baselines_public_comparison.json`):
     - `B0b-Ridge` vs `B0a`: `ΔQWK = +0.0622` (`p_adj = 0.0015`, có ý nghĩa thống kê)
     - `B0b-Ordinal` vs `B0b-Ridge`: `ΔQWK = +0.0111` (`p_adj = 0.0340`, có ý nghĩa thống kê)
     - `B0b-LGBM` vs `B0b-Ordinal`: `ΔQWK = +0.0040` (`p_adj = 0.4653`, không khác biệt có ý nghĩa thống kê)
   - Độ nhạy loại trừ `2` cặp `_cleaned` xuyên tập (`2,256` Public / `5,163` Private) và refit sạch (`17,303` Train): `|ΔQWK|` đều `<= 0.0049` (nhỏ, không làm thay đổi thứ hạng mô hình).

---

## 3. Các Hạng mục Một phần / Chưa Xác minh (`UNVERIFIED` / `NOT STARTED`)

- **Ping Kết nối SLM Cục bộ Thực tế (`T1.2b` runtime, `T1.2d` live ping — `UNVERIFIED`)**: Chưa có server SLM (`Ollama` / `llama.cpp` / `vLLM`) chạy trên máy; chặn `T4.3a` cho tới khi khởi chạy server.
- **Pilot SLM & Thực nghiệm `E1`–`E5` (`T4.3a`–`T4.3c`), `T4.4a` (`PENDING PILOT`), `T4.4b`–`T4.4c` (`notebooks/02_*.ipynb`), Giai đoạn 5 (`api/`, `ui/app.py`, `README.md`)**: **`NOT STARTED`**.
- **Git Commit kết quả Giai đoạn 4A**: Chưa chạy `git commit` chờ chủ dự án rà soát.
