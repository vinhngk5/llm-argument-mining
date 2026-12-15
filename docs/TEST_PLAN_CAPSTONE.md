# Quy trình Kiểm thử & Đánh giá cho Báo cáo Đồ án Chuyên ngành (ArguScore Hybrid & LLM)

Tài liệu này cung cấp khung quy trình kiểm thử **2 trụ cột** (Thực nghiệm Khoa học AI + Kiểm thử Hệ thống Phần mềm) bám sát cấu trúc chuẩn **5 chương** của Báo cáo Đồ án Chuyên ngành.

---

## 1. Bản đồ Nội dung 5 Chương Báo cáo Đồ án Chuyên ngành

1. **Chương 1 — Tổng quan Đề tài**:
   - Đặt vấn đề: Chấm điểm bài luận tự động (AES) gắn với phân tích cấu trúc lập luận (Argument Mining) giúp giải thích minh bạch thay vì chấm hộp đen.
   - Hạn chế của cách tiếp cận thuần LLM cho mọi bước (tốn token, chậm, dễ sai biên span/câu ở mô hình nhỏ) và lý do đề xuất **Kiến trúc Hybrid (Pretrained Encoder + Hậu xử lý BIO → LLM Rubric Scorer & Coach)**.
2. **Chương 2 — Cơ sở Lý thuyết & Nghiên cứu Liên quan**:
   - Token Classification (BIO-15) & Giải mã Viterbi có ràng buộc chuyển trạng thái.
   - LLM Instruction-following, Guided JSON Decoding (vLLM) & Rubric-Anchored Prompting.
   - Bộ dữ liệu chuẩn: **ASAP 2.0** (17.307 Train / 2.257 Public Val / 5.164 Private Test) và **PERSUADE 2.0** (7 vai trò lập luận + 3 mức hiệu quả).
   - Các độ đo: **QWK** (Quadratic Weighted Kappa), **95% Stratified Bootstrap CI**, **Paired Bootstrap p-value**, **MAE**, **Macro-F1**, và **ELL Fairness Gap**.
3. **Chương 3 — Phân tích Dữ liệu & Thiết kế Hệ thống**:
   - Kiểm toán dữ liệu (`data_audit.json`): nêu rõ mất cân bằng nặng ở `Counterclaim` (9.534) và `Rebuttal` (7.217) so với `Claim` (82.582) và `Evidence` (75.585) → cơ sở khoa học cho **Rare-class Boosting** & **Viterbi BIO**.
   - Thiết kế kiến trúc Hybrid tách biệt Web App nhẹ (CPU) với GPU Inference (vLLM trên Colab/GPU server), loại bỏ hoàn toàn cơ chế chấm giả (`heuristic-mock`), trả `HTTP 503` minh bạch khi chưa kết nối mô hình.
4. **Chương 4 — Thực nghiệm, Kiểm thử & Đánh giá** *(chi tiết tại Mục 2 và Mục 3 bên dưới)*.
5. **Chương 5 — Kết luận & Hướng Phát triển**.

---

## 2. Trụ cột A — Quy trình Kiểm thử Khoa học (AI Evaluation & Ablation)

### 2.1. Chuẩn bị Tập Kiểm thử Không Rò rỉ Dữ liệu
Chạy lệnh sau để sinh 2 tập kiểm thử cố định seed (`seed=42`, phân tầng theo đề bài):
```bash
PYTHONPATH=src .venv/bin/python -m llm_aes.eval.prepare_eval_sets --aes-size 300 --struct-size 300
# Hoặc chạy đủ 2.257 bài Public Validation trên Colab GPU:
PYTHONPATH=src .venv/bin/python -m llm_aes.eval.prepare_eval_sets --full-val
```

### 2.2. Ma trận Thực nghiệm Đối chứng (4 Cấu hình)

| Hệ thống | Mô tả | Lệnh chạy benchmark |
|---|---|---|
| **M0 (Baseline)** | Pure-LLM 1-Step Compact JSON | `--system M0 --pipeline pure_llm_1step` |
| **M1 (Pure-LLM 2-Step)** | LLM tự gán nhãn Bước 1 → LLM chấm Rubric Bước 2 | `--system M1 --pipeline pure_llm_2step` |
| **M2 (Hybrid Raw)** | HF Pretrained Encoder (không hậu xử lý) → LLM Bước 2 | `--system M2 --pipeline hybrid --hf-miner <MODEL> --no-postprocess` |
| **M3 (Hybrid Đề xuất)** | HF Pretrained Encoder + **Viterbi + Rare-class Boost + Span Filter + Sentence Alignment** → LLM Bước 2 | `--system M3 --pipeline hybrid --hf-miner <MODEL>` |

### 2.3. Các Bảng & Phân tích Cần Đưa vào Chương 4.1
1. **Bảng 4.1 — So sánh Hiệu năng Chấm điểm AES (`eval_aes`)**: QWK [95% CI], ΔQWK & Paired Bootstrap p-value, MAE, Exact Acc, Adjacent Acc (±1), JSON Compliance Rate, Latency p50/p95 (ms).
2. **Bảng 4.2 — Ablation Study Hậu xử lý Argument Mining (`eval_struct`)**: So sánh Per-class F1 (đặc biệt `Counterclaim`, `Rebuttal`) và Macro-F1 giữa M2 (Raw Argmax) và M3 (+Viterbi + Rare-class Boost + Filter/Merge + Alignment).
3. **Bảng 4.3 — Đánh giá Công bằng theo Nhóm Ngôn ngữ (Fairness ELL vs Non-ELL)**: Báo cáo `mean_bias`, `QWK`, `MAE`, và `bias_gap_ell_minus_non_ell`.
4. **Mục 4.1.4 — Phân tích Lỗi Định tính (Error Analysis)**: Trích xuất tự động từ `outputs/reports/error_analysis_<SYSTEM>.md` (top ca sai `|pred - gold| >= 2`) để phân loại nguyên nhân (thiếu hiểu biết ngữ cảnh nguồn, bài viết quá ngắn/dài, lỗi chính tả dày đặc).

---

## 3. Trụ cột B — Quy trình Kiểm thử Hệ thống Phần mềm (Chương 4.2)

### 3.1. Kiểm thử Tự động (Static Analysis + Unit + API Integration)
```bash
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -v
```
- **Unit Tests**: Kiểm chứng thuật toán `viterbi_decode_bio`, `apply_rare_class_boost`, `filter_and_merge_spans`, `align_spans_to_sentences`, Pydantic JSON Schemas, và các hàm độ đo (`QWK`, `Bootstrap CI`, `Macro-F1`, `ELL Fairness`).
- **API & Resilience Tests**: Xác minh `/api/score` trả **HTTP 503** khi chưa cấu hình LLM hoặc khi vLLM ngắt kết nối (tuyệt đối không chấm giả); kiểm chứng `/api/settings` (ẩn API key) và `/api/settings/test`.

### 3.2. Ma trận Kịch bản Kiểm thử Chấp nhận Người dùng (UAT — Web ArguScore)

| ID | Chức năng | Kịch bản kiểm thử | Kết quả mong đợi |
|---|---|---|---|
| **UAT-01** | Khởi động Web App chưa cấu hình LLM | Mở `http://127.0.0.1:8765` | Header hiển thị Live Status Pill màu cam `LLM Not Configured` |
| **UAT-02** | Chặn chấm giả (No-Mock 503) | Dán bài luận hợp lệ → bấm **Submit** khi chưa cấu hình | Hiển thị cảnh báo `503` rõ ràng kèm nút **⚙ Open LLM Settings** |
| **UAT-03** | Kiểm tra kết nối vLLM | Mở **⚙ LLM Settings** → nhập URL vLLM → bấm **Test Connection** | Trả về trạng thái kết nối, độ trễ (ms) và gợi ý danh sách Model ID |
| **UAT-04** | Chuyển chế độ Hybrid & bật/tắt Post-proc | Chọn `Hybrid`, nhập `HF Miner Model ID`, bật/tắt checkbox Post-processing → **Save & Apply** | Header đổi sang pill xanh `Ready · hybrid` |
| **UAT-05** | Chấm bài luận chuẩn (Hybrid / Pure-LLM 2-Step) | Nộp bài luận mẫu 450 từ | Bước 1 hiện bản đồ câu + badge nguồn + độ trễ (ms); Bước 2 hiện điểm 1–6 + badge `LLM Rubric` + 4 thanh rubric + góp ý trích dẫn số câu |
| **UAT-06** | Kiểm tra bài viết quá ngắn | Nộp bài < 20 từ hoặc < 2 câu | Hiển thị thông báo yêu cầu tối thiểu 20 từ / 2 câu, không gọi LLM |
| **UAT-07** | Giới hạn độ dài bảo vệ server | Gửi bài > 20.000 ký tự qua API | Trả về `HTTP 413 Payload Too Large` |
| **UAT-08** | Chuyển chế độ tô màu (Argument / Language) | Bấm toggle `Argument` ↔ `Language` trên bài viết | Hiển thị đúng màu vai trò lập luận và gạch chân lỗi chính tả/ngữ pháp |
| **UAT-09** | Thi thử (Mock Exam) | Mở tab `Mock Exam` → bấm bắt đầu | Sinh 3 đề bài khác nhau và đồng hồ đếm ngược 60 phút |
| **UAT-10** | Theo dõi tiến độ (My Progress) | Chấm xong bài → chuyển tab `My Progress` | Lưu lịch sử điểm vào trình duyệt và cập nhật biểu đồ/skill tree |
| **UAT-11** | Diễn đàn thảo luận (Discussion) | Đăng bài mới ở tab `Discussion` | Lưu vào `discussion.json` và hiển thị đầu danh sách |
| **UAT-12** | Xử lý mất kết nối vLLM giữa chừng | Tắt vLLM tunnel → bấm **Submit** | Trả về lỗi `503` thân thiện kèm nút mở Settings, không treo server |
