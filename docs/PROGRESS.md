# Báo cáo Tiến độ Dự án (`2026-11-28`)

> **Chính sách Báo cáo**: Báo cáo này CHỈ ghi nhận hiện trạng repository đã xác minh trực tiếp, quan sát từ các file và đầu ra lệnh đã thực thi. Các hạng mục chưa triển khai được đánh dấu rõ `NOT STARTED`; các khả năng runtime chưa kiểm thử được gắn nhãn `UNVERIFIED`.

---

## 1. Tóm tắt Điều hành

- **Giai đoạn Hiện tại**: **Hoàn tất Gate 0 (`T0.3`) & Triển khai Giai đoạn 1 (`T1.1c`–`T1.3c`) — Đang dừng tại Gate 1 chờ review & xác nhận trước khi sang Giai đoạn 2**
- **Quyết định Kiến trúc (`ADR-001`–`ADR-007`)**: Toàn bộ `7/7` ADR đã được chủ dự án phê duyệt chính thức ngày `2026-11-28` (`ACCEPTED`).
- **Kết quả Kiểm tra Tĩnh & Unit Tests (`2026-11-28`)**:
  - `uv run ruff check .` → `All checks passed!` (mã `0`)
  - `uv run ruff format --check .` → `46 files already formatted` (mã `0`)
  - `uv run mypy` (`strict = true` trên `src`) → `Success: no issues found in 9 source files` (mã `0`)
  - `uv run pytest` → `15 passed in 1.84s` (mã `0`, gồm smoke tests namespace `llm_aes.data`, config tests và mocked LLM client tests độc lập server)
  - `docker compose config --quiet` & `--profile ollama config --quiet` → hợp lệ (mã `0`)

---

## 2. Các Hạng mục Đã Hoàn thành & Xác minh (`VERIFIED`)

1. **Khởi tạo Git & Môi trường Python (`T1.1a`–`T1.1d` code/config)**:
   - Đã phê duyệt `ADR-001`–`ADR-007` → `ACCEPTED` (`T0.3`).
   - Đã cập nhật `pyproject.toml` (`requires-python = ">=3.13.5"`, `[build-system]` `hatchling` cho `src/llm_aes/`, thư viện Phase 1–4, `mypy` strict overrides, optional `ui = ["streamlit>=1.45.0"]`, **không thêm `httpx` thừa**) và đồng bộ `uv.lock` + `.venv` (`78` gói mới; kiểm chứng `"httpx"` không nằm trong `uv.lock`).
   - Đã cập nhật `.gitignore` bỏ qua `data/*` (trừ `data/processed/source_texts.json` và `data/processed/rubric.json`), `models/`, `outputs/`, `runs/`, `.env`, `.venv`; kiểm chứng 9/9 đường dẫn bằng `git check-ignore -v`.
   - Đã tạo khung gói `src/llm_aes/` (`__init__.py`, `py.typed`, `core/`, `data/`, `argument_mining/`, `scoring/`, `evaluation/`, `api/`) + `tests/test_smoke.py`; kiểm chứng `llm_aes.data.__file__` trỏ đúng vào `src/llm_aes/data/__init__.py` (không xung đột `./data/`).
2. **Cấu hình Local-first & LLM Client Độc lập Backend (`T1.2b` config, `T1.2c`, `T1.2d` mocked)**:
   - Đã cập nhật `docker-compose.yml` bổ sung profile `ollama` làm mặc định SLM cục bộ, **giữ nguyên 3 profile `llama-gpu`, `llama-cpu`, `vllm-gpu`**; đã cập nhật `.env.example` với `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_TEMPERATURE=0.0`, `LLM_TOP_P=1.0`, `LLM_MAX_RETRIES=2`.
   - Đã triển khai `src/llm_aes/core/config.py` (`LLMSettings`, `SecretStr`, `extra="ignore"`, `to_manifest_metadata()`) và `src/llm_aes/core/llm_client.py` (`LLMClient` dùng `openai.AsyncOpenAI` + `httpx2`, `health_check()`, `complete()`), vượt qua toàn bộ unit tests trong `tests/test_config.py` và `tests/test_llm_client.py`.
3. **Notebook EDA Tái lập (`T1.3b`, `T1.3c` — `AC-03`)**:
   - Đã tạo và thực thi sạch từ đầu đến cuối `notebooks/01_eda_asap2.ipynb` qua `nbclient` (`7` code cell chạy thành công không lỗi): xác nhận `17,307 / 2,257 / 5,164` (`24,728` dòng), phân bố điểm, `289` dòng lệch `>50` từ, `100%` ánh xạ 1-1 `prompt_name × grade_level`, `6` `base_essay_id` trùng `_cleaned`, `28` `"NA"`, kiểm toán `7` PDF bằng `PyMuPDF`, và phân tích nhân khẩu học phục vụ Fairness (không sửa/xóa dữ liệu gốc).

---

## 3. Các Hạng mục Một phần / Chưa Xác minh (`UNVERIFIED`)

- **Ping Kết nối SLM Cục bộ Thực tế (`T1.2b` runtime, `T1.2d` live ping — `UNVERIFIED`)**: `ollama` chưa được cài đặt trên máy và cả `localhost:11434` lẫn `localhost:8000` đều không có tiến trình lắng nghe tại thời điểm kiểm tra. Do đó kiểm thử mocked qua `httpx2.MockTransport` đã đạt 100%, còn kết nối khứ hồi tới server SLM chạy thực tế giữ trạng thái `UNVERIFIED`.
- **Commit Nền Ban đầu (`T1.1d`)**: Chưa chạy `git commit` theo đúng ràng buộc chờ chủ dự án xem lại kết quả Gate 1.
- **Dependency Hệ thống Giai đoạn 2 (`tesseract-ocr`)**: Ghi nhận là dependency của Giai đoạn 2 (`T2.1b`), chưa cài đặt khi chưa được phép.

---

## 4. Các Thành phần Chưa Bắt đầu (`NOT STARTED` — Giai đoạn 2–5)

- `src/llm_aes/data/` (`extract_resources.py`, `loader.py`, `splits.py`) và `data/processed/` (`source_texts.json`, `rubric.json`, `splits/anchors.json`) — **NOT STARTED (Giai đoạn 2)**
- `src/llm_aes/argument_mining/` và `src/llm_aes/scoring/` — **NOT STARTED (Giai đoạn 3)**
- `src/llm_aes/evaluation/` (`baselines.py`, `metrics.py`, `stats.py`, `argument_audit.py`, `evaluate.py`), `notebooks/02_error_and_fairness_analysis.ipynb`, `outputs/runs/` — **NOT STARTED (Giai đoạn 4)**
- `src/llm_aes/api/` và `ui/app.py` (`Streamlit`) — **NOT STARTED (Giai đoạn 5)**

---

## 5. Điểm Chờ Xác nhận Tại Gate 1 Trước Khi Sang Giai đoạn 2

1. **Kiểm tra & Duyệt kết quả Giai đoạn 1**: Xem xét thay đổi trong `pyproject.toml`, `uv.lock`, `.gitignore`, `docker-compose.yml`, `.env.example`, `src/llm_aes/core/`, `tests/`, và `notebooks/01_eda_asap2.ipynb` trước khi cho phép `git commit`.
2. **Xác nhận về kiểm chứng SLM cục bộ (tùy chọn)**: Hiện máy chưa cài `ollama` và chưa khởi chạy server LLM local (`UNVERIFIED`); bạn có thể cho phép giữ trạng thái mocked-verified ở Gate 1 hoặc cung cấp/khởi chạy endpoint Ollama/`llama.cpp` trước khi tiếp tục.
3. **Cấp phép bước sang Giai đoạn 2 (`T2.1`–`T2.2`) & phương án `tesseract-ocr`**: Xác nhận cho phép cài gói hệ thống `tesseract-ocr` (hoặc môi trường chạy OCR) để thực hiện `T2.1a`–`T2.1c` (`PyMuPDF` + `Tesseract OCR` + xác minh thủ công 100% 14 trang `IN*`) và `T2.2a`–`T2.2b` (`loader.py`, `splits.py`).

---

## 6. Giai đoạn Tiếp theo Được Khuyến nghị

1. Chủ dự án rà soát kết quả Gate 1 và cấp phép commit + mở khóa Giai đoạn 2 (kèm phương án `tesseract-ocr`).
2. Triển khai **Giai đoạn 2 (`T2.1`–`T2.2`)**: trích xuất `data/processed/rubric.json`, chạy `PyMuPDF` + `Tesseract OCR` (đánh dấu riêng `6` trang `52–55 PPI`, xác minh thủ công 100%) tạo `data/processed/source_texts.json` lưu Git, và triển khai `loader.py` + `splits.py` tạo `anchors.json` tái lập từ `Official Train`.
