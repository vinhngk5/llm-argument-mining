# Báo cáo Tổng hợp Đồng bộ Thiết kế Cuối cùng (Trước Triển khai Mã nguồn)

> **Ngày lập báo cáo**: 2026-11-28  
> **Phạm vi thực hiện**: Chỉ cập nhật và đồng bộ hệ thống tài liệu theo 5 quyết định cuối cùng của chủ dự án (**KHÔNG** viết application code, **KHÔNG** chỉnh sửa `pyproject.toml`/`uv.lock`/`.env*`/`docker-compose.yml`/`.gitignore`/`data/`, **KHÔNG** cài đặt gói hệ thống, **KHÔNG** tự chuyển trạng thái ADR sang `ACCEPTED`, **KHÔNG** đánh dấu `[x]` mới trong `TASKS.md`).

---

## 1. Tóm tắt 5 Quyết định Đã Đồng bộ

| Chủ đề | Quyết định Đã Chốt & Đồng bộ vào Tài liệu | Tài liệu Trọng tâm |
| :--- | :--- | :--- |
| **1. `ADR-004` — Experimental Design (`E1`–`E5`)** | Thống nhất thang tăng dần: `E1` (Zero-shot + Rubric) → `E2` (`E1` + Source-aware) → `E3` (`E2` + Few-shot Anchors `{2, 4, 6}` / Cowboy `5` từ `Official Train`) → `E4` (`E3` + **Structured Analytic Evaluation** trên 5 khía cạnh chính thức) → `E5` (`E4` + **Structured Argument Mining**: trích xuất rõ ràng `Claim`, `Evidence`, `Reasoning`, `Counterargument`). Đổi tên `Analytic CoT` → `Structured Analytic Evaluation` để không yêu cầu model tiết lộ hidden Chain-of-Thought. Tách riêng `argument_mining/` và `scoring/`. **Không tự tạo numeric subscores** khi không có ground-truth tương ứng. Đã xóa bỏ cảnh báo xung đột `[!WARNING]` cũ. | `ADR-004`, `05_RUBRIC_SPECIFICATION.md`, `07_EXPERIMENTAL_PROTOCOL.md`, `08_SYSTEM_ARCHITECTURE.md` |
| **2. `ADR-005` — Parse Failure** | **Không** dùng median score của `Official Train` (hay `partial_fallback`) để thay thế kết quả parse thất bại. Chốt quy trình: Parse JSON (Pydantic v2) → retry tối đa **`2` lần** → nếu vẫn thất bại đặt `holistic_score = null`, giữ `parse_status = "failed"`, ghi chi tiết lỗi vào `outputs/runs/<run_id>/failures.jsonl`. Báo cáo `scoring_success_rate` và `failure_rate`; công khai số bài thất bại (`n_failed`) và áp dụng quy tắc so sánh nhất quán giữa các model (`valid_only` kèm đối chứng `common_valid_intersection`), không tự ý loại bỏ khỏi báo cáo. | `ADR-005`, `ADR-006`, `03_DATA_DICTIONARY.md`, `07_EXPERIMENTAL_PROTOCOL.md`, `08_SYSTEM_ARCHITECTURE.md`, `11_ACCEPTANCE_CRITERIA.md` |
| **3. `ADR-002` — OCR (`PyMuPDF` + `Tesseract OCR`)** | `PyMuPDF` trích xuất text trước (`FL1`, `FL2`) và kết xuất `14` trang của `5` PDF ảnh (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`). `Tesseract OCR` xử lý các trang image-only. Tiền xử lý hỗ trợ `upscale`, `deskew` và `contrast enhancement` với cảnh báo tường minh **không coi `upscale` là phương pháp khôi phục thông tin bị mất**. Đánh dấu riêng **`6` trang `52–55 PPI`** (`IN1`–`IN3` trang `2`–`3`) trong `low_resolution_pages`. Bắt buộc con người xác minh 100% trước khi đưa vào `data/processed/source_texts.json`. Ghi nhận `tesseract-ocr` là **dependency cấp hệ thống cần thiết của Giai đoạn 2**, không tự cài đặt khi chưa được phép. | `ADR-002`, `AGENTS.md`, `TASKS.md`, `03_DATA_DICTIONARY.md`, `06_RESEARCH_PROTOCOL.md`, `09_HARDWARE_AND_RUNTIME.md`, `10_IMPLEMENTATION_PLAN.md` |
| **4. Cấu hình Triển khai (Giai đoạn 1)** | Thống nhất stack: Python `>=3.13.5` (nếu tương thích dependencies), `uv`, `OpenAI SDK`, `Ollama` (local SLM backend mặc định), `llama.cpp` (GGUF), `vLLM` (GPU server), `Streamlit` (demo), package `src/llm_aes/`. Dự kiến cập nhật `pyproject.toml`, `uv.lock`, `.env.example` và `docker-compose.yml` ở **Giai đoạn 1** — **bổ sung `Ollama` nhưng KHÔNG xóa các Docker profiles hiện có (`llama-gpu`, `llama-cpu`, `vllm-gpu`)**. Bảo toàn nguyên vẹn dữ liệu gốc và 3 phân vùng chính thức ASAP 2.0 (`17,307 / 2,257 / 5,164`). | `ADR-001`, `ADR-007`, `AGENTS.md`, `TASKS.md`, `08_SYSTEM_ARCHITECTURE.md`, `09_HARDWARE_AND_RUNTIME.md`, `10_IMPLEMENTATION_PLAN.md`, `11_ACCEPTANCE_CRITERIA.md` |
| **5. Model Pilot & Người Thẩm định Thứ hai (`T4.4a`)** | **Chưa chốt model chính thức.** Bắt buộc dùng SLM local chạy Pilot trên `Official Public Validation` (`2,257`) trước; lựa chọn model dựa trên **6 tiêu chí**: `QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency` và tài nguyên phần cứng (`RAM/VRAM`). **Không dùng `Official Private Test` (`5,164`) để chọn model.** Với người thẩm định thứ hai, xây dựng quy trình đánh giá độc lập chất lượng Argument Mining trên tập bài mẫu (`100`–`150` bài) — **không phải điều kiện chặn Giai đoạn 1–3**; ghi nhận `T4.4a` ở trạng thái **`PENDING PILOT`**. | `ADR-001`, `TASKS.md`, `00_PROJECT_BRIEF.md`, `04_DATA_SPLIT_PROTOCOL.md`, `06_RESEARCH_PROTOCOL.md`, `07_EXPERIMENTAL_PROTOCOL.md`, `10_IMPLEMENTATION_PLAN.md`, `11_ACCEPTANCE_CRITERIA.md`, `12_TRACEABILITY_MATRIX.md` |

---

## 2. Danh sách Các File Đã Cập nhật / Tạo mới Trong Đợt Đồng bộ Này

1. **Tài liệu Quản trị Gốc & Quy tắc Workspace**:
   - [AGENTS.md](../../AGENTS.md): Cập nhật §1 (Python `>=3.13.5` nếu tương thích deps), §4.3 (thay analytic sub-scores bằng `Structured Analytic Evaluation`, cấm tự tạo numeric subscores), §4.4 (quy trình `failures.jsonl`, `scoring_success_rate`, `failure_rate`), §5.6 (`Tesseract OCR` dependency Phase 2, 6 trang `52–55 PPI`, cảnh báo `upscale`).
   - [TASKS.md](../../TASKS.md): Đồng bộ `T1.1c`, `T1.2a`–`T1.2b`, `T2.1b`, `T3.1b`–`T3.3b`, `T4.3a`–`T4.3b`, `T4.4a` (`PENDING PILOT`, không chặn Giai đoạn 1–3), `T4.4b`; **bảo toàn chính xác `6` ô `[x]` hiện có** (`T0.1`, `T0.2`, `T1.1a`, `T1.1b`, `T1.2a`, `T1.3a`).
   - [.agents/rules/research_rules.md](../../.agents/rules/research_rules.md), [.agents/rules/data_integrity.md](../../.agents/rules/data_integrity.md), [.agents/rules/experiment_rules.md](../../.agents/rules/experiment_rules.md), [.agents/rules/python_standards.md](../../.agents/rules/python_standards.md): Đồng bộ đầy đủ 5 quyết định thiết kế.
2. **Hồ sơ Quyết định Kiến trúc (`docs/decisions/` — Toàn bộ giữ nguyên trạng thái `PROPOSED`)**:
   - [docs/decisions/README.md](../decisions/README.md)
   - [docs/decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md](../decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md)
   - [docs/decisions/ADR-002-image-pdf-source-text-ocr-strategy.md](../decisions/ADR-002-image-pdf-source-text-ocr-strategy.md)
   - [docs/decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md](../decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md)
   - [docs/decisions/ADR-005-structured-output-and-fallback-parsing.md](../decisions/ADR-005-structured-output-and-fallback-parsing.md)
   - [docs/decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md](../decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md)
   - [docs/decisions/ADR-007-python-package-layout-src-llm-aes.md](../decisions/ADR-007-python-package-layout-src-llm-aes.md)
3. **Tài liệu Thiết kế, Giao thức & Tiến độ (`docs/`)**:
   - [docs/00_PROJECT_BRIEF.md](../00_PROJECT_BRIEF.md)
   - [docs/03_DATA_DICTIONARY.md](../03_DATA_DICTIONARY.md)
   - [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md)
   - [docs/05_RUBRIC_SPECIFICATION.md](../05_RUBRIC_SPECIFICATION.md) *(chỉ cập nhật Phần B; giữ nguyên bản 100% Phần A `Holistic Rating Form` & 7 đề bài gốc)*
   - [docs/06_RESEARCH_PROTOCOL.md](../06_RESEARCH_PROTOCOL.md)
   - [docs/07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md)
   - [docs/08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md)
   - [docs/09_HARDWARE_AND_RUNTIME.md](../09_HARDWARE_AND_RUNTIME.md)
   - [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md)
   - [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md)
   - [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md)
   - [docs/PROGRESS.md](../PROGRESS.md)
4. **Báo cáo Đồng bộ Mới**:
   - [docs/reports/final_design_sync_report.md](final_design_sync_report.md) *(file này)*.
   - Các báo cáo kiểm toán lịch sử trước đó (`documentation_translation_report.md`, `documentation_consistency_review.md`, `design_alignment_report.md`) được giữ nguyên làm nhật ký tham chiếu.

---

## 3. Kết quả Kiểm chứng Tự động Sau Chỉnh sửa

*(Các mục dưới đây phản ánh bộ kiểm tra thực thi ngay sau khi hoàn tất toàn bộ chỉnh sửa tài liệu trong lượt này; kết quả cụ thể được đối chiếu trực tiếp với lệnh xác minh cuối cùng.)*

- **Phạm vi Git (`git status` / `git diff`)**: Không có bất kỳ chỉnh sửa nào trên mã nguồn (`src/`, `main.py`), cấu hình (`pyproject.toml`, `uv.lock`, `.gitignore`, `docker-compose.yml`, `.env*`), hay dữ liệu gốc ASAP 2.0 (`data/`).
- **Liên kết Markdown & Task IDs**: Toàn bộ liên kết tương đối trong `AGENTS.md`, `TASKS.md`, `.agents/rules/*.md` và `docs/**/*.md` hợp lệ (`0` liên kết gãy); toàn bộ mã Task ID trong `docs/12_TRACEABILITY_MATRIX.md` khớp với `TASKS.md`; giữ nguyên đúng `6` ô `[x]` trong `TASKS.md`; `T4.4a` được gắn nhãn `PENDING PILOT`.
- **Trạng thái ADR & Tính Nhất quán Nội dung**: Cả `7/7` ADR (`ADR-001`–`ADR-007`) giữ nguyên trạng thái `PROPOSED`; đã loại bỏ hoàn toàn các tham chiếu mâu thuẫn cũ (`Analytic CoT`, `partial_fallback`, `parser 4 tầng`, `điểm chẩn đoán phụ trợ từ 1–6`, điền `median score` khi parse lỗi, `[!WARNING]` xung đột ở `ADR-004`/`07_EXPERIMENTAL_PROTOCOL.md`); Phần A nguyên văn tiếng Anh trong `docs/05_RUBRIC_SPECIFICATION.md` được giữ nguyên vẹn 100%.

---

## 4. Các Quyết định & Cấp phép Còn Chờ Chủ Dự án Xác nhận Trước Khi Code

1. **Phê duyệt chính thức `ADR-001` đến `ADR-007` (`T0.3`)**: Xác nhận chuyển trạng thái từ `PROPOSED` → `ACCEPTED` sau khi bạn rà soát bộ tài liệu đã đồng bộ này.
2. **Cấp phép bắt đầu Giai đoạn 1 (`T1.1c`–`T1.3c`)**: Cho phép chỉnh sửa `pyproject.toml`, `uv.lock`, `.env.example`, `docker-compose.yml` (thêm `Ollama`, giữ nguyên `llama-gpu`, `llama-cpu`, `vllm-gpu`), `.gitignore`, tạo khung gói `src/llm_aes/` + mocked tests và notebook `01_eda_asap2.ipynb`.
3. **Ghi nhận điều kiện Giai đoạn 2 (`T2.1b`)**: Xác nhận phương án cài đặt gói hệ thống `tesseract-ocr` (hoặc môi trường chạy thay thế) khi dự án bước sang Giai đoạn 2, vì hiện tại `tesseract` chưa có trên máy.
4. **Hạng mục hoãn tới sau Pilot (Không chặn Giai đoạn 1–3)**:
   - Tên model chính thức: Sẽ chỉ chốt sau kết quả Pilot SLM cục bộ trên `Official Public Validation` (`T4.3a`) theo 6 tiêu chí (`QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency`, tài nguyên phần cứng).
   - Người thẩm định thứ hai (`T4.4a` — `PENDING PILOT`): Phân công và thực hiện đánh giá độc lập chất lượng Argument Mining trên tập bài mẫu sau khi có kết quả chạy `E5`.
