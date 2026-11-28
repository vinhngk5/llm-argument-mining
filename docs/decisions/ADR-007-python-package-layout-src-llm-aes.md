# ADR-007: Cấu trúc Gói Python Chuẩn `src/llm_aes/` & Chống Xung đột Namespace `./data/`

- **Status**: `ACCEPTED` (Phê duyệt chính thức ngày 2026-11-28)
- **Date**: `2026-11-28`

## Bối cảnh (`Context`)

- Kiểm chứng trực tiếp trong repository cho thấy thư mục `./data/` (chứa bộ dữ liệu thô `ASAP_2.0-main/`) tồn tại ngay tại thư mục gốc.
- `pyproject.toml` hiện chưa khai báo `[build-system]`, và cấu hình `pythonpath = ["src"]` chỉ áp dụng trong `pytest`. Khi chạy `.venv/bin/python` ở thư mục gốc (`sys.path[0] == ""`), lệnh `import data` lập tức nạp thư mục `./data/` làm implicit namespace package thay vì code dưới `src/data/`.
- Ngoài ra, thiết kế cập nhật yêu cầu tách rạch ròi module `argument_mining/` và `scoring/` (cùng `evaluation/`).

## Quyết định Đề xuất (`Decision`)

1. Tổ chức toàn bộ mã nguồn ứng dụng dưới **một package namespace duy nhất `src/llm_aes/`**:
   - `src/llm_aes/core/` (`config.py`, `llm_client.py`)
   - `src/llm_aes/data/` (`extract_resources.py`, `loader.py`, `splits.py`)
   - `src/llm_aes/argument_mining/` (`schemas.py`, `prompts.py`, `extractor.py`, `verifier.py`)
   - `src/llm_aes/scoring/` (`schemas.py`, `prompts.py`, `parser.py`, `scorer.py`)
   - `src/llm_aes/evaluation/` (`baselines.py`, `metrics.py`, `stats.py`, `argument_audit.py`, `evaluate.py`)
   - `src/llm_aes/api/` (`app.py`, `dependencies.py`)
2. Khai báo `[build-system]` chuẩn PEP 517/621 (ví dụ `hatchling` hoặc `uv_build`) trong `pyproject.toml` ở Giai đoạn 1 (`T1.1c`) với Python `>=3.13.5` (nếu tương thích với các dependencies) quản lý qua `uv`, để `uv sync` cài đặt gói `llm_aes` ở chế độ editable một cách nhất quán cho `pytest`, `mypy`, `uvicorn`, `streamlit` và Jupyter notebooks.

## Các Phương án Thay thế Đã xem xét (`Alternatives Considered`)

1. **Giữ `src/data/` phẳng và yêu cầu đặt `PYTHONPATH=src`**: Bị loại bỏ — rất dễ gây lỗi `ModuleNotFoundError` hoặc import nhầm `./data/` khi chạy Jupyter notebook hoặc `uvicorn` từ gốc repository.

## Lý lẽ (`Rationale`)

Do `src/` hiện đang rỗng hoàn toàn, việc chuẩn hóa ngay sang `src/llm_aes/` có chi phí chuyển đổi bằng 0 nhưng triệt tiêu vĩnh viễn xung đột namespace `./data/` và tuân thủ chuẩn đóng gói Python hiện đại.

## Hệ quả (`Consequences`)

- **Tích cực**: Mọi lệnh import luôn tường minh (`from llm_aes.data.loader import ...`), hoạt động đồng nhất ở CLI, notebooks, `pytest`, `mypy --strict`, `uvicorn` và `streamlit`.
- **Tiêu cực**: Cần cập nhật `pyproject.toml` thêm `[build-system]` ở Giai đoạn 1 (`T1.1c`).

## Tài liệu Tham chiếu (`References`)

- [08_SYSTEM_ARCHITECTURE.md §2 & §5](../08_SYSTEM_ARCHITECTURE.md)
- [10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md)
- `pyproject.toml`
