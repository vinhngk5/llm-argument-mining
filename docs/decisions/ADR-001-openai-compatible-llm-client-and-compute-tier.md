# ADR-001: Kiến trúc Suy luận Local-first & Giao diện LLM Client Độc lập Backend

- **Status**: `ACCEPTED` (Phê duyệt chính thức ngày 2026-11-28)
- **Date**: `2026-11-28`

## Bối cảnh (`Context`)

- `pyproject.toml` khóa `openai>=3.59.0` và `docker-compose.yml` hiện có 3 profile (`llama-gpu`, `llama-cpu`, `vllm-gpu`).
- Phần cứng máy phát triển cục bộ đã xác minh (`Intel Core i7-5500U`, `2` nhân / `4` luồng, `7.7 GiB` RAM, `NVIDIA GeForce 840M` `2,048 MiB` VRAM, Compute Capability `5.0`) không đủ chạy `vllm-gpu` hoặc mô hình `7B`+ GPU cục bộ.
- Để không phụ thuộc vào hạ tầng GPU từ xa ngay trong giai đoạn lập trình và thử nghiệm kỹ thuật, dự án cần một chiến lược **Local-first** dùng các Mô hình Ngôn ngữ Nhỏ (SLM) chạy cục bộ làm bàn đạp phát triển và pilot, đồng thời vẫn mở rộng mượt mà sang `llama.cpp`, `vLLM` trên GPU server, hoặc OpenAI-compatible remote API cho benchmark và thực nghiệm chính thức — mà **không hardcode tên model**, **không tự động tải model lớn**, và **không mặc định model lớn hơn luôn tốt hơn** hay SLM cục bộ chắc chắn đủ chất lượng trước khi có kết quả benchmark.

## Quyết định Đề xuất (`Decision`)

1. **Định hướng Local-first Inference Architecture & Thứ tự Backend**:
   - **`Ollama`**: Backend mặc định để phát triển và thử nghiệm các SLM chạy local (hỗ trợ API tương thích OpenAI qua endpoint local).
   - **`llama.cpp`**: Backend dự phòng và tối ưu tài nguyên CPU/RAM khi chạy trực tiếp các file trọng số **GGUF** (không yêu cầu GPU nếu chạy CPU inference).
   - **`vLLM`**: Backend mở rộng hiệu năng cao khi có GPU server đủ năng lực.
   - **OpenAI-compatible Remote API**: Giữ khả năng kết nối tới API từ xa qua **OpenAI SDK** để benchmark và đối chiếu khi cần thiết.
   - **Cấu hình Triển khai Chuẩn hóa (Cập nhật ở Giai đoạn 1)**: Python `>=3.13.5` (nếu tương thích với các dependencies), `uv`, `OpenAI SDK`, `Ollama`, `llama.cpp`, `vLLM`, `Streamlit` demo, và package `src/llm_aes/`. Trong Giai đoạn 1, cập nhật `pyproject.toml`, `uv.lock`, `.env.example` và `docker-compose.yml` theo cấu hình đã thống nhất — **bổ sung `Ollama` nhưng TUYỆT ĐỐI KHÔNG xóa các Docker profiles hiện có (`llama-gpu`, `llama-cpu`, `vllm-gpu`)** vì chúng vẫn hữu ích.
2. **Yêu cầu Kiến trúc Client & Cấu hình (`src/llm_aes/core/config.py`, `llm_client.py`)**:
   - Xây dựng LLM client **độc lập hoàn toàn với nhà cung cấp và inference backend** dựa trên OpenAI SDK.
   - Sử dụng các biến cấu hình chuẩn: `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` (cùng `LLM_TEMPERATURE`, `LLM_TOP_P`, `LLM_MAX_TOKENS`, `LLM_MAX_MODEL_LEN`, `LLM_CONCURRENCY`, `LLM_SEED`, `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`).
   - Cho phép chuyển đổi backend/model/quantization chỉ bằng file `.env` hoặc environment variables, **không sửa source code**.
   - **Không hardcode tên model**; **không tự động tải model lớn**; **không yêu cầu GPU** khi chạy CPU inference.
   - Hỗ trợ **mocked unit/integration tests độc lập với LLM server** trong `pytest`.
   - Mọi hồ sơ lần chạy (`outputs/runs/<run_id>/manifest.json`) BẮT BUỘC ghi đầy đủ: `llm_provider`, `model_id`, `quantization`, `context_length` và `inference_config`.
3. **Chiến lược Sử dụng Model 3 Giai đoạn (Chưa chốt Model Chính thức)**:
   - **Giai đoạn Phát triển**: Ưu tiên SLM local (`Ollama` mặc định / `llama.cpp`) để kiểm tra Argument Mining, Structured Output, Scoring Pipeline và FastAPI.
   - **Giai đoạn Pilot (Bắt buộc trên `Official Public Validation` — `2,257` bài)**: Dùng SLM local để chạy Pilot trên `Official Public Validation` trước; đánh giá và **lựa chọn model dựa trên 6 tiêu chí khách quan**: **`QWK`**, **`MAE`**, **`JSON validity`**, **`scoring_success_rate`**, **`latency`**, và **tài nguyên phần cứng (`memory usage` / RAM / VRAM)**.
   - **Giai đoạn Thực nghiệm Chính thức**: **Chưa chốt model chính thức ở Giai đoạn 0**; chỉ chốt model sau kết quả Pilot trên `Official Public Validation` rồi chạy khóa trên **`Official Private Test` (`5,164` bài)**. **TUYỆT ĐỐI KHÔNG sử dụng `Official Private Test` để chọn model.**

## Các Phương án Thay thế Đã xem xét (`Alternatives Considered`)

1. **Phụ thuộc cứng GPU server từ xa ngay từ Giai đoạn 1**: Bị loại bỏ — làm chậm vòng lặp phát triển/kiểm thử Argument Mining & Structured Output cục bộ.
2. **Suy luận CPU cục bộ cố định cho toàn bộ thực nghiệm cuối cùng**: Bị loại bỏ — không tận dụng được `vLLM` GPU server hoặc remote API khi pilot cho thấy SLM CPU chưa đạt chất lượng hoặc tốc độ cần thiết.

## Lý lẽ (`Rationale`)

Kiến trúc Local-first kết hợp lớp trừu tượng đa backend qua OpenAI-compatible protocol giúp tách rời quá trình phát triển phần mềm trên laptop `7.7 GiB` RAM khỏi hạ tầng chạy thực nghiệm quy mô lớn, đồng thời bảo đảm lựa chọn mô hình dựa trên bằng chứng benchmark thực nghiệm thay vì giả định chủ quan.

## Hệ quả (`Consequences`)

- **Tích cực**: Chạy phát triển, mocked tests và thử nghiệm SLM ngay trên máy cục bộ; chuyển đổi giữa `Ollama` ↔ `llama.cpp` ↔ `vLLM` ↔ Remote API chỉ bằng `.env`.
- **Tiêu cực / Hành động Tiếp theo**: Khi triển khai Giai đoạn 1 (`T1.1c`, `T1.2b`–`T1.2d`), cần cập nhật `pyproject.toml`, `uv.lock`, `.env.example` (thêm `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`) và `docker-compose.yml` (bổ sung `Ollama` mà không xóa `llama-gpu`, `llama-cpu`, `vllm-gpu`), đặt `config.py` trước `llm_client.py` (`T1.2c` → `T1.2d`).

## Tài liệu Tham chiếu (`References`)

- [08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md)
- [09_HARDWARE_AND_RUNTIME.md](../09_HARDWARE_AND_RUNTIME.md)
- [07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md)
- `docker-compose.yml`, `.env.example`, `pyproject.toml`
