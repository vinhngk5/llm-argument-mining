# Báo cáo Tổng hợp Đồng bộ Thiết kế, Bảo toàn Dataset ASAP 2.0 & Kiến trúc Local-first

> **Ngày cập nhật**: `2026-11-28`  
> **Trạng thái**: Hoàn tất cập nhật hệ thống tài liệu theo phương án thiết kế đã chọn; toàn bộ `ADR-001`–`ADR-007` vẫn giữ nguyên trạng thái **`PROPOSED`** chờ kiểm tra bản cập nhật cuối cùng và xác nhận chính thức từ chủ dự án.  
> **Giới hạn đã tuân thủ**: Không chỉnh sửa dữ liệu gốc (`data/ASAP_2.0-main/`), không viết mã nguồn ứng dụng, không sửa `pyproject.toml`/`uv.lock`/`.gitignore`/`.env*`/`docker-compose.yml`, không đánh dấu hoàn thành thêm task, không commit/push Git.

---

## 1. Danh sách Toàn bộ Tài liệu Đã Cập nhật & Tạo mới (`28` File)

### Tài liệu Gốc & Quy tắc Workspace (`6` file cập nhật)
1. [AGENTS.md](../../AGENTS.md)
2. [TASKS.md](../../TASKS.md)
3. [.agents/rules/research_rules.md](../../.agents/rules/research_rules.md)
4. [.agents/rules/data_integrity.md](../../.agents/rules/data_integrity.md)
5. [.agents/rules/python_standards.md](../../.agents/rules/python_standards.md)
6. [.agents/rules/experiment_rules.md](../../.agents/rules/experiment_rules.md)

### Bộ Hồ sơ Quyết định Kiến trúc (`docs/decisions/` — `7` file cập nhật + `1` file tạo mới)
7. [docs/decisions/README.md](../decisions/README.md)
8. [ADR-001](../decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md) *(Cập nhật toàn diện theo Local-first Inference Architecture)*
9. [ADR-002](../decisions/ADR-002-image-pdf-source-text-ocr-strategy.md) *(Chốt PyMuPDF + Tesseract OCR + xác minh 100% + lưu 2 JSON vào Git)*
10. [ADR-003](../decisions/ADR-003-leakage-free-splitting-and-duplicate-handling.md) *(Chốt Bảo toàn 3 phân vùng chính thức + Anchor `{2, 4, 6}`, Cowboy `5`)*
11. [ADR-004](../decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md) *(Chốt tuyến tính `E3 → E4 → E5` + tách `argument_mining/` và `scoring/`)*
12. [ADR-005](../decisions/ADR-005-structured-output-and-fallback-parsing.md) *(Đồng bộ đường dẫn `src/llm_aes/`)*
13. [ADR-006](../decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md) *(Chốt Streamlit + `httpx2`)*
14. **[Tạo mới] [ADR-007](../decisions/ADR-007-python-package-layout-src-llm-aes.md)** *(Chốt cấu trúc gói `src/llm_aes/` tránh xung đột `./data/`)*

### Tài liệu Nghiên cứu, Dữ liệu, Kiến trúc, Kế hoạch & Chất lượng (`13` file cập nhật)
15. [docs/00_PROJECT_BRIEF.md](../00_PROJECT_BRIEF.md)
16. [docs/02_DATASET_AUDIT.md](../02_DATASET_AUDIT.md) *(Bổ sung số liệu xác minh tách riêng `Official Public Validation` & `Official Private Test`)*
17. [docs/03_DATA_DICTIONARY.md](../03_DATA_DICTIONARY.md)
18. [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md)
19. [docs/05_RUBRIC_SPECIFICATION.md](../05_RUBRIC_SPECIFICATION.md) *(Kiểm tra đối chiếu: Phần A nguyên văn tiếng Anh & bản dịch tiếng Việt giữ nguyên vẹn 100%; Phần B tương thích)*
20. [docs/06_RESEARCH_PROTOCOL.md](../06_RESEARCH_PROTOCOL.md)
21. [docs/07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md)
22. [docs/08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md)
23. [docs/09_HARDWARE_AND_RUNTIME.md](../09_HARDWARE_AND_RUNTIME.md)
24. [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md)
25. [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md)
26. [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md)
27. [docs/PROGRESS.md](../PROGRESS.md)

### Báo cáo Tổng hợp (`1` file tạo mới)
28. **[Tạo mới] `docs/reports/design_alignment_report.md`** (tài liệu này).

*(Lưu ý: Hai báo cáo lịch sử trước đó là `documentation_translation_report.md` và `documentation_consistency_review.md` được giữ nguyên như nhật ký lịch sử của các vòng kiểm toán trước).*

---

## 2. Những Quyết định Đã Áp dụng Đồng bộ

1. **Nguyên tắc Bảo toàn Dataset ASAP 2.0**:
   - Giữ nguyên 100% CSV, PDF, DOCX gốc; không xóa bản ghi (kể cả `2` dòng `_cleaned` trùng xuyên tập hay cặp `AAAOPP13416000020506`), không sửa `score`, metadata hay nội dung bài viết học sinh.
   - Áp dụng đúng 3 phân vùng chính thức (`set`, `pubpriv`): **Official Train (`17,307`)** (baseline ML + chọn Anchor Essays), **Official Public Validation (`2,257`)** (phát triển, pilot SLM, điều chỉnh phương pháp), **Official Private Test (`5,164`)** (khóa cứng cho đánh giá cuối cùng).
   - Bảo toàn văn bản bài viết: dùng `computed_word_count` ở runtime, chỉ `rstrip` khoảng trắng đệm thừa cuối bài khi đưa vào prompt LLM, và tra cứu `assignment` cho `28` dòng `"NA"` trong bộ nhớ.
2. **ADR-001 — Kiến trúc Suy luận Local-first**:
   - Thứ tự backend: **`Ollama`** (mặc định phát triển SLM local) → **`llama.cpp`** (chạy GGUF tối ưu CPU/RAM) → **`vLLM`** (mở rộng GPU server) → **OpenAI-compatible remote API** (benchmark/đối chiếu).
   - Chuẩn biến cấu hình client: `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`; chuyển đổi backend bằng `.env` không sửa code; không hardcode tên model; không tự tải model lớn; không yêu cầu GPU khi chạy CPU; hỗ trợ mocked tests độc lập; ghi đủ `llm_provider`, `model_id`, `quantization`, `context_length`, `inference_config` trong `manifest.json`.
   - Chiến lược 3 giai đoạn: Phát triển (SLM local) → Pilot (đo `latency`, `memory usage`, `JSON validity`, `QWK` trên Official Public Validation) → Thực nghiệm chính thức (chốt model dựa trên benchmark Pilot, không mặc định model lớn hơn luôn tốt hơn).
3. **ADR-002 — PyMuPDF + Tesseract OCR + Lưu Git Có kiểm soát**:
   - Dùng `PyMuPDF` cho PDF thường (`FL1`, `FL2`) + kết xuất 14 trang PDF ảnh (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`), dùng `Tesseract OCR` để trích xuất nháp, **bắt buộc con người xác minh 100%** trước khi đặt `verified_by_human: true`.
   - Đưa `data/processed/source_texts.json` và `data/processed/rubric.json` vào Git qua ngoại lệ `.gitignore`; không đưa CSV gốc và PDF vào Git.
4. **ADR-003 — Anchor Essays `{2, 4, 6}` Tái lập**:
   - Chọn `3` anchor/đề bài theo bộ điểm `{2, 4, 6}` duy nhất từ **Official Train** (`seed = 42`, xuất danh sách ID cố định tại `data/processed/splits/anchors.json`), riêng `"A Cowboy Who Rode the Waves"` dùng điểm **`5`** thay điểm `6`. Loại các ID bất thường khỏi tập ứng viên anchor nhưng không xóa khỏi dataset.
5. **ADR-004 — Thiết kế Tuyến tính `E3 → E4 → E5` & Tách Module**:
   - Giữ tuyến tính `E1 → E2 → E3 → E4 → E5` với `5` khía cạnh rubric chính thức ở `E4`–`E5` và tách riêng **`src/llm_aes/argument_mining/`** với **`src/llm_aes/scoring/`** (cùng `evaluation/`), phân biệt rạch ròi 4 tầng chức năng (Extraction, Source Verification, Analytic Feedback, Holistic Scoring) và không giả định nhãn vàng Argument Mining trong dataset.
6. **ADR-007 (ISSUE 6) — Cấu trúc Gói `src/llm_aes/`**:
   - Chuẩn hóa toàn bộ mã nguồn về `src/llm_aes/` + `[build-system]` ở Phase 1 để loại bỏ xung đột `./data/` ↔ `src/data/`.
7. **ADR-006 — Streamlit & Theo dõi Thực nghiệm**:
   - Chốt **Streamlit** (`ui/app.py`) trong nhóm dependency tùy chọn `ui`, dùng `httpx2` có sẵn (bỏ yêu cầu `httpx` thừa), giữ theo dõi dựa trên file (`outputs/runs/<run_id>/`).

---

## 3. Các Mâu thuẫn Kỹ thuật Đã Giải quyết Hoàn toàn

1. **Mâu thuẫn Bảo toàn Dataset vs Tự cắt tập & Xóa dòng (`ISSUE 3`, `ISSUE 4`)**: Đã loại bỏ hoàn toàn việc xóa `7` dòng khỏi Official Train và tự cắt `dev_sample`/`train_ml_fit`; thống nhất 3 phân vùng chính thức (`17,307 / 2,257 / 5,164`) và đường dẫn `data/processed/splits/anchors.json`.
2. **Đảo ngược phụ thuộc `config.py` (`ISSUE 1`)**: Đưa `src/llm_aes/core/config.py` lên Giai đoạn 1 (`T1.2c`) trước `llm_client.py` (`T1.2d`); bổ sung `T1.2b` phụ thuộc `T1.1d`.
3. **Mâu thuẫn sơ đồ Gate 1 & OCR (`ISSUE 2`)**: Xóa `+ OCR Done` khỏi Gate 1 trong `docs/10_IMPLEMENTATION_PLAN.md`, đưa OCR về đúng Giai đoạn 2 (`Gate 2`), và tách `rubric.json` (`T2.1a`) chạy độc lập với OCR (`T2.1b`).
4. **Sai lệch `httpx` vs `httpx2` & Xung đột `./data/` (`ISSUE 6`)**: Xóa `httpx` thừa khỏi `ADR-006`, thống nhất dùng `httpx2` có sẵn, và chuyển toàn bộ đường dẫn tài liệu sang `src/llm_aes/`.
5. **Ánh xạ `AC-*` & Thiếu biến `.env` (`ISSUE 7`)**: Sửa toàn bộ ánh xạ `AC-*` sai trong `TASKS.md` (`T0.3`, `T1.3c`, `T2.2a`, `T2.2c`), đồng bộ danh sách biến client (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`) trong `docs/09`, `TASKS.md`, `ADR-001`, và làm rõ `AC-02` đi kèm khung `src/llm_aes/` + `tests/test_smoke.py`.

---

## 4. Các Vấn đề Còn Tồn đọng (Không Tự ý Suy diễn/Quyết định Thay Con người)

1. **Điểm Cần Kiểm tra Tương thích trong `ADR-004` (`E4` Source-aware vs Analytic CoT)**:
   - Chỉ thị thiết kế có câu *"E4 bổ sung Source-aware vào E3; E5 bổ sung Structured Argument Mining vào E4"*.
   - Tuy nhiên, theo bảng `E1`–`E5` gốc trong `docs/07_EXPERIMENTAL_PROTOCOL.md`, **`E2` và `E3` vốn đã bao gồm `Source-aware` (văn bản nguồn)**, còn **`E4` bổ sung `Rubric-Guided Analytic CoT` (5 khía cạnh) vào `E3`**. Tài liệu hiện giữ nguyên thứ tự nhất quán `E1 (Zero-shot) → E2 (+Source-aware) → E3 (+Anchors) → E4 (+Analytic CoT) → E5 (+Structured Argument Mining)` kèm hộp `[!WARNING]` trong `ADR-004` và `docs/07` để bạn xác nhận lại câu chữ chính thức.
2. **Chi tiết Kỹ thuật Mở trong `ADR-005`**:
   - Chưa chốt công thức cố định điền giá trị dự phòng cho các dòng `parse_status == "failed"` trong tính toán độ nhạy (ví dụ: dùng *trung vị theo từng đề bài trên Official Train* hay mức điểm mặc định `3`) vì không nằm trong các lựa chọn bạn vừa chỉ định.
3. **Chất lượng Ảnh `52–55 ppi` khi Chạy Tesseract OCR (`ADR-002`)**:
   - Đã xác minh trang 2–3 của `IN1`, `IN2`, `IN3` có độ phân giải thấp (`550×422` / `550×312` px) và `tesseract` chưa cài trên máy. Cần lưu ý ở Phase 2 khi kết xuất/upscale bằng `PyMuPDF` và xác minh thủ công thật kỹ 6 trang này.
4. **Cấu hình `docker-compose.yml` & `.env.example` Chưa Đổi (Chờ Giai đoạn 1)**:
   - Theo đúng phạm vi chưa viết/sửa config, `docker-compose.yml` hiện vẫn chưa có profile `Ollama` và `.env.example` chưa chứa `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` (đã ghi thành tác vụ `T1.2a`–`T1.2c` của Phase 1).
5. **Tên Model Cụ thể & Người Thẩm định Thứ hai (`T4.4a`)**:
   - Tên model chính thức chỉ chốt sau Pilot trên `Official Public Validation` (đúng nguyên tắc không mặc định trước benchmark); người thẩm định thứ hai cho kiểm toán `100`–`150` bài `T4.4a` vẫn đang mở (`UNVERIFIED`).

---

## 5. Danh mục Nội dung Cần Chủ dự án Kiểm tra & Xác nhận Chính thức

Trước khi chuyển `ADR-001`–`ADR-007` từ **`PROPOSED`** sang **`ACCEPTED`** và khởi động Giai đoạn 1:
1. **Xác nhận `ADR-004`**: Xác nhận lộ trình giữ nguyên **`E1 (Zero-shot) → E2 (+Source-aware) → E3 (+Anchors) → E4 (+Analytic CoT 5 khía cạnh) → E5 (+Structured Argument Mining)`** (hay muốn chuyển `Source-aware` từ `E2`/`E3` sang bắt đầu ở `E4`).
2. **Xác nhận `ADR-005`**: Chấp thuận dùng **trung vị điểm theo từng đề bài trên Official Train** làm giá trị độ nhạy cho các dòng `parse_status == "failed"`, và loại `partial_fallback` khỏi mẫu số cấu trúc `AC-13`.
3. **Phê duyệt chính thức toàn bộ 7 ADR (`ADR-001` đến `ADR-007`)** sau khi rà soát các tài liệu vừa cập nhật (đặc biệt `TASKS.md`, `AGENTS.md`, `ADR-001`, `ADR-002`, `ADR-003`, `ADR-004`, `ADR-006`, `ADR-007`, `docs/04`, `docs/07`, `docs/08`, `docs/09`, `docs/10`, `docs/11`).
