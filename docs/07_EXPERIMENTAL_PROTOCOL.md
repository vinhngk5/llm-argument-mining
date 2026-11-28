# 07 — Giao thức Thực nghiệm & Thiết kế Đánh giá

> **Trạng thái Tài liệu**: Giao thức Thực nghiệm Đề xuất (Đồng bộ Thiết kế Ngày 2026-11-28, chờ phê duyệt chính thức `ADR-001`–`ADR-007`)  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [04_DATA_SPLIT_PROTOCOL.md](04_DATA_SPLIT_PROTOCOL.md) | [05_RUBRIC_SPECIFICATION.md](05_RUBRIC_SPECIFICATION.md) | [06_RESEARCH_PROTOCOL.md](06_RESEARCH_PROTOCOL.md) | [09_HARDWARE_AND_RUNTIME.md](09_HARDWARE_AND_RUNTIME.md) | [ADR-001](decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md) | [ADR-004](decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md) | [ADR-005](decisions/ADR-005-structured-output-and-fallback-parsing.md)

---

## 1. Các Mô hình Cơ sở Học máy Truyền thống (`B0a`, `B0b`)

Các mô hình cơ sở truyền thống (Traditional ML Baselines) được huấn luyện trực tiếp trên **Official Train (`17,307` bài)** (không xóa bản ghi, kiểm chứng chéo nội bộ bằng 5-fold `StratifiedGroupKFold` trên `base_essay_id`), đánh giá phát triển trên **Official Public Validation (`2,257`)** và đánh giá cuối cùng trên **Official Private Test (`5,164`)**.

| Mã | Họ Mô hình | Đặc trưng Đầu vào | Phân vùng Huấn luyện & Đánh giá | Hậu xử lý |
| :--- | :--- | :--- | :--- | :--- |
| **B0a** | **Baseline Kiểm chứng Chỉ Độ dài** (Hồi quy Ridge) | `computed_word_count` (+ `log1p(computed_word_count)`) | Huấn luyện trên `Official Train` (`17,307`; báo cáo CV nội bộ cả 7 prompt và 5 prompt `IN*`); đánh giá trên `Public Validation` (`2,257`) và `Private Test` (`5,164`). | Cắt ngưỡng `[1, 6]` và làm tròn tới số nguyên gần nhất (kèm tùy chọn tối ưu ngưỡng QWK Nelder–Mead chỉ khớp trên OOF CV nội bộ). |
| **B0b-Ridge** | **TF-IDF + Độ dài (Tuyến tính)** | N-gram từ (`1, 2`), char-wb n-gram (`3, 5`), `computed_word_count`, `paragraph_count` (`\n\n`), chỉ báo one-hot đề bài. | Giống `B0a`. Siêu tham số (`alpha`, `max_features`) chỉ tinh chỉnh trên QWK OOF CV của Official Train. | Giống `B0a`. |
| **B0b-LGBM** | **TF-IDF + Độ dài (GBDT)** | SVD/TF-IDF + `computed_word_count`, độ đa dạng từ vựng (TTR), số câu/đoạn văn, biến phân loại đề bài. | Giống `B0a`. Early stopping chỉ dùng fold kiểm chứng nội bộ trong Official Train. | Giống `B0a`. |

> **Quy tắc Bắt buộc**: Tuyệt đối không dùng `essay_word_count` thô, `set`, `pubpriv`, hay bất kỳ cột nhân khẩu học nào. Báo cáo thêm bảng độ nhạy nếu loại `2` dòng trùng xuyên tập khỏi tập đánh giá mà không thay đổi kết quả chính trên phân vùng chính thức.

---

## 2. Thang Thực nghiệm Tăng dần Tuyến tính `E1`–`E5` (`ADR-004`)

| Điều kiện | Đầu vào Prompt Bao gồm | Cấu trúc Suy luận / Đầu ra Yêu cầu | Biến được Cô lập so với Điều kiện Trước |
| :--- | :--- | :--- | :--- |
| **E1** | `assignment_for_prompt` + `prompt_essay_text` + `Holistic Rating Form` (`1`–`6`) | `holistic_score` (`1`–`6` nguyên) + giải thích ngắn gọn | Zero-shot + Rubric cơ sở (không có văn bản nguồn hoặc bài mẫu) |
| **E2** | `E1` + `source_text` đã xác minh của đề bài | Cùng schema như `E1` | **+ Source-aware (`E1 + Văn bản nguồn`)** |
| **E3** | `E2` + `3` Anchor Essays `{2, 4, 6}` (Cowboy `5`) chọn tái lập từ `Official Train` | Cùng schema như `E1`/`E2` | **+ Few-shot Anchor Essays (`E2 + Bài mẫu chuẩn`)** |
| **E4** | `E3` (anchors trình bày dạng *Reference Calibration Examples*) | `analytic_feedback` định tính trên **5 khía cạnh chính thức** (`point_of_view_and_critical_thinking`, `source_evidence_and_reasoning`, `organization_and_coherence`, `language_facility_and_style`, `grammar_usage_and_mechanics`; **không yêu cầu hidden Chain-of-Thought**, **không tạo numeric subscores**) → `holistic_score` | **+ Structured Analytic Evaluation 5 khía cạnh (`E3 + Phân tích Rubric có cấu trúc`)** |
| **E5** *(Đề xuất)* | `E4` + Chỉ dẫn trích xuất lập luận từ `argument_mining/prompts.py` | `argument_analysis` (**Claim**: `central_claim`, `supporting_claims`; **Evidence**: `source_evidence`; **Reasoning**: `reasoning_links`; **Counterargument**: `counterclaims_and_rebuttal`) → `analytic_feedback` (5 khía cạnh, không numeric subscores) → `holistic_score` | **+ Structured Argument Mining (`E4 + Khai phá Cấu trúc Lập luận tường minh`)** |

> **Quy tắc Bảo toàn Rubric & Tách Module (`ADR-004`)**: Tách riêng `src/llm_aes/argument_mining/` và `src/llm_aes/scoring/`. `E4` và `E5` **TUYỆT ĐỐI KHÔNG tự tạo numeric subscores (`1`–`6`)** vì ASAP 2.0 không có nhãn ground-truth tương ứng; `holistic_score` (`1`–`6` nguyên) là đầu ra điểm số duy nhất.

### 2.1 Chiến lược Lựa chọn Model 3 Giai đoạn (`ADR-001` — Chưa Chốt Model Chính thức)
1. **Giai đoạn Phát triển**: Dùng SLM cục bộ (`Ollama` mặc định hoặc `llama.cpp` GGUF) kiểm tra toàn bộ pipeline `argument_mining/`, `scoring/` (`E1`–`E5`), `parser.py` và API.
2. **Giai đoạn Pilot (Bắt buộc dùng SLM local trên `Official Public Validation` — `2,257` bài trước)**: Chưa chốt model chính thức ở Giai đoạn 0; thử nghiệm các kích thước và mức lượng tử hóa SLM/LLM trên `Official Public Validation` và **lựa chọn model dựa trên 6 tiêu chí khách quan**: **`QWK`**, **`MAE`**, **`JSON validity`**, **`scoring_success_rate`**, **`latency`**, và **tài nguyên phần cứng (`RAM/VRAM / memory usage`)** (cùng mức đáp ứng cửa sổ ngữ cảnh `E3`–`E5`).
3. **Giai đoạn Thực nghiệm Chính thức**: Chỉ chốt model cụ thể sau kết quả benchmark Pilot trên `Official Public Validation`, đóng băng prompt/cấu hình rồi chạy khóa trên **`Official Private Test` (`5,164` bài)** (`5,164 × 5 = 25,820` lượt gọi). **TUYỆT ĐỐI KHÔNG sử dụng `Official Private Test` để chọn model.**

---

## 3. Các Kiểm soát Thực nghiệm

1. **Giải mã Tất định**: `temperature = 0.0`, `top_p = 1.0`, `seed = 42` (nếu backend hỗ trợ).
2. **Tập Dữ liệu Đồng nhất**: Đánh giá phát triển trên `Official Public Validation` (`2,257`), đánh giá khóa cuối cùng trên `Official Private Test` (`5,164`) — không tự tạo lại split và không xóa bản ghi.
3. **Quy trình Parse Failure & Không Bỏ sót Thầm lặng (`ADR-005`)**:
   - Parse JSON theo Pydantic v2; nếu lỗi định dạng, **retry tối đa `2` lần** (`max_retries = 2`, `temperature = 0.0`).
   - Nếu sau `2` lần retry vẫn thất bại: đặt **`holistic_score = null`**, giữ **`parse_status = "failed"`**, và **ghi chi tiết lỗi vào `outputs/runs/<run_id>/failures.jsonl`**.
   - **KHÔNG sử dụng median score của Official Train** (hay bất kỳ giá trị thay thế nào khác) cho các ca parse thất bại; **KHÔNG tự ý loại bỏ các trường hợp thất bại khỏi báo cáo**.
   - Bắt buộc báo cáo **`scoring_success_rate`** và **`failure_rate`**; khi tính metrics (`QWK`, `MAE`, v.v.), **công khai số lượng bài bị thất bại (`n_failed`)** và **sử dụng quy tắc so sánh nhất quán giữa các model** (báo cáo trên tập hợp lệ đã chấm thành công `valid_only` kèm `n_valid / N` và `scoring_success_rate`, đồng thời bổ sung đối chứng ghép cặp trên **tập giao hợp lệ chung `common_valid_intersection`** giữa các mô hình/điều kiện).
4. **Băm Prompt & Hồ sơ Mô hình**: Ghi SHA-256 của prompt template, `rubric.json`, `source_texts.json`, `anchors.json`, cộng `llm_provider`, `model_id`, `quantization`, `context_length`, `inference_config` trong `manifest.json`.
5. **Không Rò rỉ Nhân khẩu học**: Loại bỏ toàn bộ cột nhân khẩu học, `set` và `pubpriv` khỏi payload suy luận.

---

## 4. Bộ Chỉ số Đánh giá

### 4.1 Chỉ số Chấm điểm Chính & Phụ trợ (`src/llm_aes/evaluation/metrics.py`)

| Chỉ số | Vai trò | Phạm vi Báo cáo |
| :--- | :--- | :--- |
| **Quadratic Weighted Kappa (QWK)** | **Chỉ số Chính** | Tách riêng cho `Official Public Validation` (`2,257`) và `Official Private Test` (`5,164`): tổng thể, từng đề bài (`5`), trung bình macro theo đề bài. |
| **Pearson `r` & Spearman `ρ`** | Tương quan tuyến tính & thứ hạng | Tổng thể & từng đề bài. |
| **Exact & Adjacent Accuracy** | Trùng khớp tuyệt đối & sai số `<= 1` | Tổng thể & từng đề bài. |
| **MAE & RMSE** | Độ lớn sai số | Tổng thể & từng đề bài. |
| **Macro-F1 & F1 Từng lớp (`1`–`6`)** | Theo dõi lớp thiểu số (`1`, `5`, `6`) | Tổng thể & ma trận nhầm lẫn (`6×6`). |
| **Chẩn đoán Thiên vị Độ dài** | `r(ŷ, computed_word_count)` & phần dư `r(ŷ - y, computed_word_count)` | So sánh `B0a`/`B0b` với `E1`–`E5`. |

### 4.2 Công bằng Nhân khẩu học & Hiệu năng Hệ thống
- **Công bằng**: Đánh giá trên `ell_status`, `economically_disadvantaged`, `student_disability_status`, `gender`, `race_ethnicity`, `grade_level` qua Subgroup QWK, Adjacent Accuracy, Mean Signed Error (`mean(ŷ - y)`), MAE, SMD; báo cáo minh bạch tầng `"NA"` và cảnh báo nhóm `n < 50` (`American Indian/Alaskan Native`: `n=11` ở Public, `n=20` ở Private).
- **Hiệu năng Hệ thống**: Mean & p95 `latency` (`s/bài`), `memory usage` (RAM/VRAM), thông lượng (`bài/phút`, `tokens/s`), tỷ lệ `JSON validity` lần đầu, số lượt retry, **`scoring_success_rate`**, và **`failure_rate`**.

---

## 5. Đánh giá Thống kê (`src/llm_aes/evaluation/stats.py`)

- **Khoảng Tin cậy Bootstrap ghép cặp phân tầng 95%** (`B = 2,000`, tối thiểu `1,000`, `seed = 42`) trên QWK, Macro-F1 và MAE.
- **Kiểm định Giả thuyết Ghép cặp** (`E1 vs B0b`, `E2 vs E1`, `E3 vs E2`, `E4 vs E3`, `E5 vs E4`): Paired bootstrap/permutation test cho `ΔQWK`, Wilcoxon signed-rank trên `|e|`, hiệu chỉnh đa kiểm định **Holm–Bonferroni** ($\alpha = 0.05$).

---

## 6. Đánh giá Argument Analysis (`E5` — `PROPOSED`)

- **Tầng A (Tự động qua `argument_mining/verifier.py` & `evaluation/argument_audit.py`)**: Độ đầy đủ cấu trúc (`Claim`, `Evidence`, `Reasoning`, `Counterargument` tính trên tập bài `parse_status == "ok"`, công khai rõ `n_failed` và `scoring_success_rate`), tỷ lệ trích dẫn học sinh khớp `full_text` (`>= 95%`), tỷ lệ đối chiếu `source_evidence` với `source_texts.json`, và phép thử phản thực tế (xóa bằng chứng / đệm nhiễu câu lạc đề trên tiểu mẫu Public Validation).
- **Tầng B (Người thẩm định thứ hai — `T4.4a`: `PENDING PILOT`, Không chặn Giai đoạn 1–3)**: Xây dựng quy trình đánh giá độc lập chất lượng Argument Mining bởi **người thẩm định thứ hai** trên một tập bài mẫu phân tầng (`100`–`150` bài), báo cáo tỷ lệ đồng thuận và Cohen's $\kappa$ / Krippendorff's $\alpha$. Quy trình này được đánh dấu `PENDING PILOT` và **KHÔNG phải điều kiện chặn đối với Giai đoạn 1–3**.

---

## 7. Hợp đồng Lưu trữ Lần chạy (`outputs/runs/<run_id>/`)

Mỗi lần chạy tạo thư mục bất biến gồm:
- `manifest.json`: `run_id`, timestamp UTC, `git_commit`, `dirty_tree`, `condition`, `partition` (`official_public_val` / `official_private_test`), `llm_provider`, `model_id`, `quantization`, `context_length`, `inference_config` (`temperature`, `top_p`, `max_tokens`, `max_retries=2`, `seed`, `concurrency`), mã SHA-256 của prompt/rubric/source_texts/anchors.
- `predictions.jsonl`: `essay_id`, `base_essay_id`, `prompt_name`, `human_score`, `predicted_score` (`holistic_score`: `int | null`, đặt `null` nếu `parse_status == "failed"`), `parse_status` (`"ok"` | `"failed"`), `finish_reason`, `raw_output`, `parsed_payload`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `retries`.
- `failures.jsonl`: Ghi nhận mọi bài luận giữ `parse_status = "failed"` và `holistic_score = null` sau tối đa `2` lần retry, gồm `essay_id`, `prompt_name`, `condition`, `retries`, `finish_reason`, `error_type`, `error_message`, `raw_output`, `timestamp_utc`.
- `metrics.json`: Toàn bộ chỉ số chất lượng (`QWK`, `MAE`, v.v. trên `valid_only` kèm đối chứng `common_valid_intersection`), `n_total`, `n_valid`, `n_failed`, `scoring_success_rate`, `failure_rate`, `json_validity_rate`, công bằng và hiệu năng.
