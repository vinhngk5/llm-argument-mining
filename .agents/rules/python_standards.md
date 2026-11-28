---
trigger: glob
globs: "*.py, **/*.py, pyproject.toml"
description: "Chuẩn lập trình và kiểm soát chất lượng Python 3.13+, uv, src/llm_aes/, ruff, mypy --strict, pydantic v2 và pytest cho repository này."
---

# Chuẩn Lập trình & Chất lượng Mã nguồn Python

1. **Chuỗi công cụ & Cấu trúc Gói**: Mục tiêu Python `>=3.13.5` (`.python-version`, áp dụng nếu tương thích với các dependencies) thông qua `uv` và `.venv/`. Tổ chức mã nguồn trong package `src/llm_aes/` (tránh xung đột với `./data/`). Mọi thư viện runtime và dev PHẢI quản lý tập trung trong `pyproject.toml` và `uv.lock` (dùng `httpx2` sẵn có, không thêm `httpx` dư thừa).
2. **Định dạng & Kiểm tra Tĩnh (`ruff`)**: Độ dài dòng `88`, dấu nháy kép, bộ quy tắc `E, F, I, UP, B, SIM` (bỏ qua `E501`). BẮT BUỘC chạy `uv run ruff check .` và `uv run ruff format --check .` trước khi kết thúc tác vụ lập trình.
3. **Kiểm tra Kiểu Tĩnh Nghiêm ngặt (`mypy`)**: `mypy` chạy với `strict = true` trên `src/` (`python_version = "3.13"`). PHẢI khai báo đầy đủ type annotation cho mọi hàm, phương thức và Pydantic model trong `src/llm_aes/`.
4. **Kiểm thử (`pytest`)**: Đặt file kiểm thử tại `tests/test_*.py`. Mọi module mới trong `src/llm_aes/` BẮT BUỘC có unit test; mọi lời gọi LLM ra bên ngoài PHẢI có mocked tests độc lập với LLM server.
5. **Bảo mật, Cấu hình Backend & Bí mật**: Nạp cấu hình qua Pydantic settings từ `.env` (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`); không hardcode tên model; không tự động tải model lớn; không yêu cầu GPU khi chạy CPU; TUYỆT ĐỐI KHÔNG commit `.env` hay in bí mật ra log.
