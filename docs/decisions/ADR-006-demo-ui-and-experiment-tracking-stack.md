# ADR-006: Theo dõi Thực nghiệm Dựa trên File & Giao diện Demo/Nghiên cứu Streamlit

- **Status**: `ACCEPTED` (Phê duyệt chính thức ngày 2026-11-28)
- **Date**: `2026-11-28`

## Bối cảnh (`Context`)

- `TASKS.md` yêu cầu theo dõi thực nghiệm tái lập được qua các baseline và điều kiện SLM/LLM (`outputs/runs/`) cùng một giao diện web phục vụ demo và phân tích nghiên cứu (`ui/app.py`).
- Kiểm chứng trực tiếp `uv.lock` và `.venv` xác nhận `openai==3.59.0` và `fastapi.testclient.TestClient` đã sử dụng sẵn **`httpx2==2.16.2`**, không cần cài đặt thêm `httpx`.
- Để không làm nặng môi trường phát triển lõi (Giai đoạn 1–4), thư viện giao diện cần được tách thành nhóm phụ thuộc tùy chọn.

## Quyết định Đề xuất (`Decision`)

1. **Theo dõi Thực nghiệm (Experiment Tracking)**: Dùng **Git commit + thư mục lần chạy bất biến dựa trên file** (`outputs/runs/<run_id>/` chứa `manifest.json`, `predictions.jsonl`, `failures.jsonl`, `metrics.json`) thay vì máy chủ cơ sở dữ liệu ngoài (`mlflow`/`wandb`).
2. **Giao diện Demo & Nghiên cứu**: Chọn **Streamlit** (`ui/app.py`) gọi tới FastAPI backend (`src/llm_aes/api/app.py`) thông qua `httpx2` có sẵn (không thêm `httpx` dư thừa).
3. **Đóng gói Phụ thuộc**: Đặt `streamlit` trong `[project.optional-dependencies]` (`ui = ["streamlit..."]`) của `pyproject.toml`.

## Các Phương án Thay thế Đã xem xét (`Alternatives Considered`)

1. **Gradio**: Bị loại bỏ — chủ dự án đã chọn **Streamlit** để kiểm soát bố cục đa cột (đọc văn bản nguồn, trực quan hóa các thành phần Argument Mining và so sánh điểm rubric 5 khía cạnh).
2. **MLflow / Weights & Biases**: Bị loại bỏ — tăng gánh nặng hạ tầng trên máy cục bộ `7.7 GiB` RAM.

## Lý lẽ (`Rationale`)

Streamlit kết hợp FastAPI và theo dõi bằng JSON/JSONL thuần giúp hệ thống gọn nhẹ trên máy cục bộ `Local-first`, dễ kiểm soát phiên bản và đáp ứng cả mục tiêu demo lẫn tra cứu phân tích nghiên cứu.

## Hệ quả (`Consequences`)

- **Tích cực**: Không phát sinh daemon/CSDL phụ trợ; `uv.lock` không chứa thư viện HTTP trùng lặp; UI tách biệt sạch khỏi lõi `src/llm_aes/`.
- **Tiêu cực / Quy tắc Bảo vệ**: Tính năng tải bài mẫu từ `Official Private Test` trên giao diện Streamlit CHỈ được sử dụng sau khi kết thúc đánh giá cuối cùng ở Giai đoạn 4.

## Tài liệu Tham chiếu (`References`)

- [07_EXPERIMENTAL_PROTOCOL.md §7](../07_EXPERIMENTAL_PROTOCOL.md)
- [08_SYSTEM_ARCHITECTURE.md §2 & §4.5](../08_SYSTEM_ARCHITECTURE.md)
- `TASKS.md` (`T5.2a`)
