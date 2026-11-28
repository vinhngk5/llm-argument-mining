# 10 — Kế hoạch Triển khai Theo Pha & Các Cổng Kiểm soát

> **Trạng thái Tài liệu**: Lộ trình Triển khai Đề xuất (Đồng bộ Bảo toàn Dataset, Local-first, `src/llm_aes/` & `E3 → E4 → E5`)  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [TASKS.md](../TASKS.md) | [08_SYSTEM_ARCHITECTURE.md](08_SYSTEM_ARCHITECTURE.md) | [09_HARDWARE_AND_RUNTIME.md](09_HARDWARE_AND_RUNTIME.md) | [11_ACCEPTANCE_CRITERIA.md](11_ACCEPTANCE_CRITERIA.md) | [12_TRACEABILITY_MATRIX.md](12_TRACEABILITY_MATRIX.md)

---

## 1. Các Giai đoạn Thực thi & Cổng Phụ thuộc

```text
Phase 0 (Kiểm toán & Tài liệu) ─[Gate 0: Duyệt ADR-001..007]─► Phase 1 (Gói src/llm_aes, Local-first SLM, EDA)
   ─[Gate 1: Static Gates + Mocked LLM Client + Local SLM Ping + EDA]─► Phase 2 (OCR, Xác minh 100%, Anchor Official Train)
   ─[Gate 2: verified_by_human + Anchor & Partition Invariants]─► Phase 3 (argument_mining/ & scoring/ E1-E5)
   ─[Gate 3: Dev & Pilot Checks trên Official Public Validation]─► Phase 4 (Baselines, Chốt Model, Official Private Test, Stats, Fairness)
   ─► Phase 5 (FastAPI, Streamlit Demo, Báo cáo & Bảo vệ)
```

### Giai đoạn 0: Kiểm toán Repository & Quản trị Tài liệu *(Giai đoạn Hiện tại)*
- **Phạm vi**: Kiểm tra dữ liệu thô/PDF/rubric/phần cứng, thiết lập `AGENTS.md`, `TASKS.md`, `docs/`, `docs/decisions/`, `.agents/rules/`, báo cáo kiểm định.
- **Điều kiện Thoát Gate 0**: Chủ dự án kiểm tra bản cập nhật cuối cùng và phê duyệt chính thức `ADR-001` đến `ADR-007` (`T0.3`).

### Giai đoạn 1: Hạ tầng `src/llm_aes/`, Local-first Client & Khám phá Dữ liệu (`T1.1`–`T1.3`)
- **Công việc**: Cập nhật `pyproject.toml` (Python `>=3.13.5` nếu tương thích dependencies, `[build-system]` cho `src/llm_aes/`, thư viện Phase 1–4 gồm `OpenAI SDK`, `mypy` stubs/overrides, optional group `ui` cho `streamlit`, không thêm `httpx` thừa) và `uv.lock`; cập nhật `.gitignore` (ignore `models/`, `outputs/`, `runs/`, mở ngoại lệ `source_texts.json`/`rubric.json`); cập nhật `.env.example` và `docker-compose.yml` (**bổ sung `Ollama` làm local SLM backend mặc định nhưng KHÔNG xóa các Docker profiles hiện có `llama-gpu`, `llama-cpu`, `vllm-gpu`**); triển khai **`src/llm_aes/core/config.py`** trước **`llm_client.py`**; viết mocked tests độc lập với LLM server; hoàn thiện `notebooks/01_eda_asap2.ipynb` trên 3 phân vùng chính thức (`17,307 / 2,257 / 5,164`). *(Lưu ý: `tesseract-ocr` là dependency hệ thống của Giai đoạn 2, không tự cài đặt khi chưa được phép)*.
- **Điều kiện Thoát Gate 1**: `ruff`/`mypy --strict`/`pytest` (bao gồm mocked LLM tests) thoát mã `0`; kết nối thử nghiệm thành công tới Local-first SLM (`Ollama`/`llama.cpp`); EDA tái lập đúng thống kê `17,307 / 2,257 / 5,164`.

### Giai đoạn 2: Trích xuất PyMuPDF + Tesseract OCR, Xác minh 100% & Anchor Essays (`T2.1`–`T2.2`)
- **Công việc**: Trích xuất `asap_scoring_rubric.docx` → `data/processed/rubric.json` (độc lập với OCR); dùng `PyMuPDF` trích text trước (`FL1`/`FL2`) và kết xuất `14` trang `IN*`, chạy `Tesseract OCR` (`tesseract-ocr` là dependency hệ thống cần thiết của Phase 2, chỉ cài khi được phép) với tiền xử lý `upscale`, `deskew`, `contrast enhancement` (**không coi `upscale` là phương pháp khôi phục thông tin bị mất**), **đánh dấu riêng `6` trang `52–55 PPI`** (`IN1`–`IN3` trang 2–3); **con người xác minh 100%** trước khi đưa vào `data/processed/source_texts.json` (`verified_by_human: true`) và đưa cả 2 file JSON vào Git; triển khai `src/llm_aes/data/loader.py` (bảo toàn 100% dữ liệu gốc) và `splits.py` chọn `anchors.json` (`{2, 4, 6}`, Cowboy `5`, `seed=42`) duy nhất từ `Official Train`.
- **Điều kiện Thoát Gate 2**: `verified_by_human == true` trên cả 5 nguồn `IN*` (`AC-04`); `tests/test_splits.py` xác nhận giữ nguyên số lượng gốc `17,307 / 2,257 / 5,164` và không có `base_essay_id` nào trong `anchors.json` trùng với Public Validation hoặc Private Test (`AC-05`).

### Giai đoạn 3: Kiến trúc Tách lớp `argument_mining/` & `scoring/` (`T3.1`–`T3.3`)
- **Công việc**: Xây dựng `src/llm_aes/argument_mining/` (`schemas.py`, `prompts.py`, `extractor.py`, `verifier.py`) và `src/llm_aes/scoring/` (`schemas.py` không tạo numeric subscores, `prompts.py` cho chuỗi tăng dần `E1 → E2 → E3 → E4 [Structured Analytic Evaluation 5 khía cạnh] → E5 [Structured Argument Mining: Claim, Evidence, Reasoning, Counterargument]`, `parser.py` parse JSON + retry tối đa `2` lần rồi gán `holistic_score = null`, `parse_status = "failed"`, ghi `failures.jsonl` theo `ADR-005`, `scorer.py` bất đồng bộ kèm JSONL checkpoint/resume và `manifest.json` ghi đủ metadata backend/model/quantization/ctx).
- **Điều kiện Thoát Gate 3**: Unit test & mocked integration test đạt (`AC-07`, `AC-08`); kiểm thử pipeline `E1`–`E5` bằng SLM local trên tiểu mẫu `Official Public Validation` chạy thông suốt.

### Giai đoạn 4: Pilot SLM, Chốt Model, Đánh giá Private Test Khóa & Công bằng (`T4.1`–`T4.4`)
- **Công việc**: Triển khai `baselines.py` (`B0a`, `B0b` trên `Official Train`), `metrics.py`, `stats.py`, `argument_audit.py`; dùng SLM local chạy **Pilot trên `Official Public Validation` (`2,257`)** trước và chọn model chính dựa trên **`QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency` và tài nguyên phần cứng** (**KHÔNG dùng `Official Private Test` để chọn model**); đóng băng prompt/cấu hình, rồi chạy khóa `E1`–`E5` trên **`Official Private Test` (`5,164` bài)** (bằng `vLLM` GPU hoặc backend tốt nhất), công khai `n_failed`, `scoring_success_rate`, `failure_rate` và áp dụng quy tắc so sánh nhất quán (không dùng median score thay thế); thực hiện kiểm toán lập luận tự động + quy trình đánh giá độc lập với người thẩm định thứ hai (`T4.4a`: **`PENDING PILOT`**, không chặn Giai đoạn 1–3) và `notebooks/02_error_and_fairness_analysis.ipynb`.
- **Điều kiện Thoát Gate 4**: `AC-09` đến `AC-15` đạt đầy đủ với `manifest.json` hoàn chỉnh, `failures.jsonl` minh bạch và không âm thầm bỏ sót dòng lỗi nào.

### Giai đoạn 5: FastAPI, Giao diện Streamlit & Hồ sơ Bảo vệ (`T5.1`–`T5.3`)
- **Công việc**: Xây dựng `src/llm_aes/api/` (`/health`, `/prompts`, `/grade`) + tests dùng `TestClient`/`httpx2`; xây dựng `ui/app.py` bằng **Streamlit**; hoàn thiện `README.md`, báo cáo đồ án/luận văn và slide/kịch bản demo.
- **Điều kiện Thoát Gate 5**: `AC-16`, `AC-17`, `AC-18` đạt; toàn bộ bộ test vượt qua.

---

## 2. Đường găng & Sổ đăng ký Rủi ro

| Rủi ro | Khả năng | Mức độ Tác động | Biện pháp Giảm thiểu |
| :--- | :---: | :---: | :--- |
| **Lỗi Tesseract OCR trên `6` trang `52–55 PPI` của `IN1`–`IN3`** | Cao | Cao | Kết xuất ảnh bằng `PyMuPDF`, tiền xử lý `upscale`/`deskew`/`contrast enhancement` (không coi `upscale` là khôi phục thông tin bị mất), **đánh dấu riêng `6` trang `52–55 PPI`** và **xác minh thủ công 100%** từng dòng đối chiếu ảnh PNG trước khi đóng Gate 2 (`ADR-002`). |
| **Tràn cửa sổ ngữ cảnh `8,192` token ở `E3`–`E5` trên bài luận dài** | Cao | Trung bình | Đo đạc thực tế trên Pilot; dùng `--max-model-len >= 16384` trên `vLLM`/server và tiền kiểm tra token budget ở `prompts.py` (chỉ `rstrip` khoảng trắng đuôi, không cắt chữ học sinh). |
| **SLM cục bộ có tỷ lệ lỗi JSON cao ở cấu trúc `E5`** | Trung bình | Trung bình | Dùng `response_format` + JSON parse + retry tối đa `2` lần (`ADR-005`), đặt `holistic_score = null`, ghi `failures.jsonl`, đo `JSON validity` và `scoring_success_rate` ngay ở Pilot để chọn model đạt ngưỡng trước khi đánh giá Private Test. |
| **Thiếu gói hệ thống `tesseract-ocr` trên máy cục bộ trước Giai đoạn 2** | Trung bình | Trung bình | Ghi nhận rõ `tesseract-ocr` là dependency hệ thống của Phase 2 (không tự cài khi chưa được phép), chuẩn bị lệnh/môi trường được chủ dự án phê duyệt trước khi mở `T2.1b`. |
| **Chạm nhầm `Official Private Test` khi phát triển hoặc chọn model** | Thấp | Nghiêm trọng | Tách biệt rõ `pubpriv == "public"` cho Pilot/chọn model và chỉ mở `pubpriv == "private"` sau khi đóng băng prompt/model. |
