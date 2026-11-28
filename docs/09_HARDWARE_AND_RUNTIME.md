# 09 — Kiểm toán Phần cứng, Kiến trúc Local-first & Ràng buộc Runtime

> **Trạng thái Tài liệu**: Kiểm toán Máy chủ Đã xác minh + Chiến lược Local-first Inference Architecture (`ADR-001`)  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md) | [08_SYSTEM_ARCHITECTURE.md](08_SYSTEM_ARCHITECTURE.md) | [ADR-001](decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md)

---

## 1. Thông số Máy chủ Phát triển Cục bộ Đã Xác minh (`2026-11-28`)

| Tài nguyên | Quan sát Đã xác minh | Hệ quả đối với Local-first SLM/LLM |
| :--- | :--- | :--- |
| **CPU** | `Intel(R) Core(TM) i7-5500U CPU @ 2.40GHz` (`x86_64`, `1` socket, `2` nhân vật lý, `4` luồng logic) | Đủ cho tiền xử lý dữ liệu, Tesseract OCR, ML baseline, FastAPI/Streamlit, mocked `pytest` và chạy SLM nhỏ qua `Ollama` / `llama.cpp` CPU (`threads=2..4`). |
| **RAM Hệ thống** | Tổng `7.7 GiB` (khả dụng `~2.4 GiB` tại thời điểm kiểm toán), `4.0 GiB` swap | Giới hạn suy luận SLM cục bộ ở các model nhỏ/lượng tử hóa GGUF Q4 (`~1B–3B` hoặc tối đa vừa RAM trống); không chạy `7B+` trực tiếp khi chưa có thêm RAM/GPU. |
| **GPU** | `NVIDIA GeForce 840M`, **`2,048 MiB` (2 GiB) VRAM**, kiến trúc Maxwell, **Compute Capability `5.0`**, Driver `580.178.04` | Không đủ cho `vLLM` (yêu cầu `>= CC 7.0`, `>=16 GiB` VRAM) hay các mô hình `7B+` trên GPU; các phép chạy CPU inference **không được phép yêu cầu GPU**. |
| **Dung lượng Ổ đĩa** | Hệ thống tệp `231 GiB`, **còn trống `92 GiB`** | Đủ cho dữ liệu, các artifact chạy và trọng số SLM cục bộ khi người dùng tải chủ động. |
| **Container Runtime** | Đã cài `Docker 29.10.0`, `Docker Compose v5.8.0` | Trạng thái Docker daemon & NVIDIA Container Toolkit hiện **`UNVERIFIED`**. |
| **Công cụ OCR/PDF** | Đã cài `pdftotext`, `pdfinfo`, `pdfimages`, `pdftoppm`, `gs`, `unzip`; **CHƯA cài `tesseract`** | Ghi nhận `tesseract-ocr` là **dependency cấp hệ thống cần thiết của Giai đoạn 2 (`T2.1b`)**; **không tự cài đặt package cấp hệ thống khi chưa được phép** (`ADR-002`). |

---

## 2. Kiến trúc Suy luận Local-first & Các Backend Được Hỗ trợ (`ADR-001`)

Hệ thống cho phép chuyển đổi backend bằng `.env` hoặc biến môi trường **mà không sửa source code**:

| Thứ tự / Vai trò | Backend (`LLM_PROVIDER`) | Mục đích & Điều kiện Vận hành |
| :--- | :--- | :--- |
| **1. Mặc định Phát triển** | **`ollama`** (`Ollama`) | Backend mặc định để phát triển và thử nghiệm các SLM chạy local (`Argument Mining`, `Structured Output`, `Scoring Pipeline`, FastAPI). |
| **2. Dự phòng & Tối ưu CPU/RAM** | **`llama_cpp`** (`llama.cpp`) | Dùng trực tiếp model **GGUF** trong `./models/` (tối ưu số luồng `LLAMA_THREADS=2..4` khớp CPU cục bộ, không yêu cầu GPU khi chạy CPU inference). |
| **3. Mở rộng GPU** | **`vllm`** (`vLLM`) | Backend mở rộng thông lượng cao (`vllm-gpu` trong `docker-compose.yml`, `--max-model-len >= 16384`) khi triển khai trên GPU server đủ năng lực. |
| **4. Đối chiếu / Benchmark Ngoài** | **`openai_compatible`** (Remote API) | Giữ khả năng kết nối tới OpenAI-compatible remote API để benchmark, pilot đối chiếu và thực nghiệm chính thức khi cần thiết. |

### Kế hoạch Cập nhật `docker-compose.yml` & Stack Triển khai (Giai đoạn 1)
- Cấu hình thống nhất cho Giai đoạn 1 (`pyproject.toml`, `uv.lock`, `.env.example`, `docker-compose.yml`): **Python `>=3.13.5`** (nếu tương thích với các dependencies), **`uv`**, **`OpenAI SDK`**, **`Ollama`** (local SLM backend mặc định), **`llama.cpp`** (GGUF), **`vLLM`** (GPU server), **`Streamlit`** (demo), và gói **`src/llm_aes/`**.
- `docker-compose.yml` hiện định nghĩa 3 profile (`llama-gpu`, `llama-cpu`, cần hạ `LLAMA_THREADS` về `2..4` khi chạy trên laptop `4` luồng, và `vllm-gpu` cho GPU server). Trong Giai đoạn 1 (`T1.2b`), **bổ sung `Ollama` vào `docker-compose.yml` nhưng TUYỆT ĐỐI KHÔNG xóa các Docker profiles hiện có (`llama-gpu`, `llama-cpu`, `vllm-gpu`)** vì chúng vẫn hữu ích.
- Toàn bộ backend giao tiếp cùng chuẩn OpenAI-compatible HTTP `/v1` qua OpenAI SDK trong `src/llm_aes/core/llm_client.py`.

---

## 3. Chiến lược Lựa chọn Model Theo Giai đoạn & Ngân sách Ngữ cảnh

1. **Giai đoạn Phát triển**: Ưu tiên SLM local (`Ollama` mặc định / `llama.cpp`) kiểm tra tính đúng đắn của schema, parser và pipeline. **Chưa chốt model chính thức**, **không tự động tải model lớn** và **không hardcode tên model**.
2. **Giai đoạn Pilot (Bắt buộc dùng SLM local trên `Official Public Validation` — `2,257` bài trước)**: Đo đạc khách quan các cấu hình/lượng tử hóa SLM dựa trên **6 tiêu chí**: **`QWK`**, **`MAE`**, **`JSON validity`**, **`scoring_success_rate`**, **`latency`**, và **tài nguyên phần cứng (`RAM/VRAM / memory usage`)** — đồng thời kiểm tra thực tế xem ngưỡng token của `E3 → E4 → E5` (ước tính tối đa `~7,200–9,450+` tokens trên bài dài kèm `source_text` + `3` anchors) có vượt `8,192` trên từng backend hay cần `--max-model-len >= 16384`.
3. **Giai đoạn Thực nghiệm Chính thức**: Chốt model và backend dựa trên kết quả benchmark Pilot trên `Official Public Validation` để chạy khóa trên **`Official Private Test` (`5,164` bài)**. **TUYỆT ĐỐI KHÔNG sử dụng `Official Private Test` để chọn model.**

---

## 4. Hợp đồng Biến Môi trường (`.env` / `.env.example`)

Bên cạnh các biến máy chủ Docker Compose hiện có (`LLM_PORT`, `MODELS_DIR`, `LLAMA_*`, `VLLM_*`, `HF_CACHE_DIR`, `HF_TOKEN`), Giai đoạn 1 (`T1.2c`) PHẢI bổ sung nhóm biến cấu hình client chuẩn vào `.env.example`:
- `LLM_PROVIDER` (`ollama` | `llama_cpp` | `vllm` | `openai_compatible`)
- `LLM_BASE_URL` (ví dụ `http://localhost:11434/v1` cho Ollama hoặc `http://localhost:8000/v1` cho llama.cpp/vLLM)
- `LLM_MODEL` (tên/ID model đang dùng, không hardcode trong mã nguồn)
- `LLM_API_KEY` (chuỗi rỗng hoặc placeholder cho local backend; bí mật cho remote API)
- Tham số suy luận mặc định: `LLM_TEMPERATURE=0.0`, `LLM_TOP_P=1.0`, `LLM_MAX_TOKENS`, `LLM_MAX_MODEL_LEN`, `LLM_CONCURRENCY`, `LLM_SEED=42`, `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES=2`.

---

## 5. Bảo mật Bí mật & Chính sách `.gitignore` Chọn lọc (`ADR-002`)

- Tuyệt đối không commit `.env`, API keys, `HF_TOKEN`, dữ liệu gốc `data/ASAP_2.0-main/`, PDF gốc, `models/`, hay `outputs/`.
- **Cập nhật `.gitignore` ở `T1.1d`**: Thêm `models/`, `outputs/`, `runs/` vào danh sách bỏ qua, đồng thời mở ngoại lệ chọn lọc cho 2 file tri thức đã xác minh thủ công dưới `data/processed/` (`!data/processed/`, `!data/processed/source_texts.json`, `!data/processed/rubric.json` trong khi vẫn chặn phần còn lại của `data/`).
