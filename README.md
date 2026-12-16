# ArguScore — LLM-First Essay Scoring & Argument Mining (`feat/llm-aes`)

Nhánh phát triển sạch tập trung hoàn toàn vào các phương pháp **LLM** cho sản phẩm **ArguScore** (giao diện web port từ nhánh `duong/argue-then-score`), hỗ trợ kết nối trực tiếp mô hình Open-weight (`Qwen2.5` / `Qwen3` + tùy chọn LoRA) qua **vLLM trên GPU Server / Google Colab Tunnel**.

## Tính năng Chính
- **Multi-step Structured LLM Scoring (`structured_2step`)**:
  - **Bước 1 (Argument & Effectiveness Mining)**: LLM gán nhãn từng câu vào 7 vai trò PERSUADE (`Lead`, `Position`, `Claim`, `Counterclaim`, `Rebuttal`, `Evidence`, `Concluding Statement`, `None`) **kèm mức hiệu quả** (`Effective` / `Adequate` / `Ineffective`) bằng Guided JSON Decoding.
  - **Bước 2 (Rubric-Anchored Scoring & Coaching)**: Dựa trên bài luận gốc, bản đồ lập luận Bước 1 và rubric chuẩn [rubric.json](data/processed/rubric.json), LLM chấm trực tiếp **4 thanh Rubric** (`Content`, `Organization`, `Language`, `Argument`), điểm tổng thể `1`–`6`, giải thích và góp ý trích dẫn đúng số câu trong bài.
- **Minh bạch nguồn kết quả**: Hiển thị rõ badge `LLM Rubric` vs `Rule-based Estimate` vs `Demo Heuristic`.
- **Cài đặt vLLM ngay trên UI**: Nút **⚙ LLM Settings** trên thanh điều hướng cho phép nhập Base URL (từ Colab tunnel hoặc GPU server), kiểm tra kết nối (**Test Connection**), chọn model và lưu áp dụng ngay không cần khởi động lại server.

## Cấu trúc Thư mục

```text
├── data/processed/
│   ├── rubric.json                   # Rubric ASAP 2.0 (thang 1–6)
│   └── source_texts.json             # Văn bản nguồn các đề bài ASAP 2.0
├── notebooks/
│   └── colab_ollama_server.ipynb     # Dựng Ollama + HTTPS Tunnel trên Colab GPU trong 1–3 phút
├── scripts/
│   └── start_vllm_server.sh          # Khởi chạy vLLM trên GPU server riêng
├── src/llm_aes/
│   ├── core/
│   │   ├── config.py                 # Cấu hình môi trường & runtime settings
│   │   ├── protocol.py               # Prompt 2-bước & 1-bước + parser
│   │   ├── schemas.py                # Pydantic & JSON Schema cho Guided Decoding
│   │   └── resources.py              # Tải rubric.json và source_texts.json
│   ├── engines/
│   │   ├── base.py                   # Abstract LLMScoringEngine + engine factory
│   │   ├── openai_compat.py          # Engine vLLM / OpenAI-compatible (2-step & 1-step)
│   │   ├── local_llm.py              # Engine local Qwen2.5 + LoRA (ArguScore T1b)
│   │   └── mock_engine.py            # Engine giả lập nhanh cho phát triển UI
│   ├── analysis/
│   │   ├── service.py                # Pipeline phân tích tổng hợp cho Web UI
│   │   └── text_checks.py            # Tách câu & kiểm tra lỗi bề mặt
│   └── web/
│       ├── app.py                    # FastAPI server (/api/score, /api/settings, ...)
│       ├── examples/                 # Bài luận mẫu kiểm thử
│       └── static/index.html         # Giao diện web ArguScore
└── tests/                            # Unit & API integration tests
```

## Khởi chạy & Kết nối vLLM

### 1. Khởi chạy Web App ArguScore (trên máy local không cần GPU mạnh)
```bash
PYTHONPATH=src .venv/bin/uvicorn llm_aes.web.app:app --host 127.0.0.1 --port 8765
```
Mở trình duyệt tại `http://127.0.0.1:8765`. Mặc định chạy chế độ `heuristic-mock` để thử UI ngay lập tức.

### 2. Kết nối Open-weight LLM qua Colab GPU / GPU Server (vLLM)
1. **Trên Google Colab**: Mở [notebooks/colab_ollama_server.ipynb](notebooks/colab_ollama_server.ipynb) (chọn `T4 GPU` hoặc `L4 GPU`) và chạy lần lượt các cell để nhận URL `https://xxxx.trycloudflare.com/v1`.
   - Hoặc **trên GPU server riêng**: chạy `MODEL_ID="Qwen/Qwen2.5-7B-Instruct" ./scripts/start_vllm_server.sh`.
2. **Trên giao diện ArguScore**: Bấm **⚙ LLM Settings** trên góc phải → chọn Engine `vLLM / OpenAI-compatible Server` → dán Base URL → bấm **Test Connection** để lấy danh sách Model ID → bấm **Save & Apply**.

## Kiểm chứng Code

```bash
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -v
```
