# ArguScore — LLM-First Essay Scoring & Argument Mining (`feat/llm-aes`)

Nhánh phát triển sạch tập trung hoàn toàn vào các phương pháp **LLM** cho bài toán chấm điểm bài luận và phân tích cấu trúc lập luận, sử dụng giao diện web **ArguScore** từ nhánh `duong/argue-then-score`.

## Cấu trúc Thư mục

```text
├── data/processed/
│   ├── rubric.json              # Rubric ASAP 2.0 (thang 1–6)
│   └── source_texts.json        # Văn bản nguồn của các đề bài ASAP 2.0
├── src/llm_aes/
│   ├── core/
│   │   ├── config.py            # Cấu hình engine & LLM qua biến môi trường
│   │   ├── protocol.py          # Prompt & bộ phân tích JSON Argue-then-Score
│   │   └── resources.py         # Tải rubric.json và source_texts.json
│   ├── engines/
│   │   ├── base.py              # Abstract LLMScoringEngine + engine factory
│   │   ├── mock_engine.py       # Engine giả lập nhanh cho phát triển UI
│   │   ├── openai_compat.py     # Engine gọi API OpenAI-compatible (vLLM/Ollama/OpenAI/Gemini)
│   │   └── local_llm.py         # Engine local Qwen2.5 + LoRA (ArguScore T1b)
│   ├── analysis/
│   │   ├── service.py           # Pipeline phân tích tổng hợp cho Web UI
│   │   └── text_checks.py       # Tách câu & kiểm tra lỗi chính tả/ngữ pháp cơ bản
│   └── web/
│       ├── app.py               # FastAPI server
│       ├── examples/            # Bài luận mẫu kiểm thử
│       └── static/index.html    # Giao diện web ArguScore
└── tests/                       # Unit tests cho protocol, engines, và Web API
```

## Khởi chạy Nhanh

### 1. Chế độ Demo UI (không cần GPU hay API key)

```bash
PYTHONPATH=src .venv/bin/uvicorn llm_aes.web.app:app --host 127.0.0.1 --port 8765
```

Mở trình duyệt tại `http://127.0.0.1:8765`.

### 2. Chế độ LLM API (OpenAI-compatible: vLLM, Ollama, OpenAI, Gemini...)

```bash
export LLM_ENGINE=openai
export LLM_BASE_URL="http://localhost:8000/v1"
export LLM_API_KEY="your-key"
export LLM_MODEL="Qwen/Qwen2.5-7B-Instruct"
export LLM_MODE="score_first" # hoặc "full" | "score_only"

PYTHONPATH=src .venv/bin/uvicorn llm_aes.web.app:app --host 127.0.0.1 --port 8765
```

### 3. Chế độ Local Qwen2.5 + LoRA (ArguScore T1b)

Đặt file `adapter_config.json` và `adapter_model.safetensors` vào thư mục `./adapter` (hoặc đặt biến `ARGUE_ADAPTER`), cài nhóm phụ thuộc `local-llm`, rồi chạy server như trên.

## Kiểm chứng Code

```bash
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -v
```
