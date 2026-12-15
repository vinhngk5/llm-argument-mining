# AGENTS.md — Hướng dẫn Phát triển Nhánh LLM AES (`feat/llm-aes`)

Ngôn ngữ giao tiếp mặc định: **Tiếng Việt** (giữ nguyên thuật ngữ chuyên ngành, định danh mã nguồn và văn bản bài luận/rubric tiếng Anh).

## 1. Phạm vi Nhánh `feat/llm-aes`
Đây là **nhánh phát triển sạch tập trung hoàn toàn vào các phương pháp sử dụng LLM** cho bài toán chấm điểm bài luận kết hợp phân tích cấu trúc lập luận (Automated Essay Scoring & Argument Mining), sử dụng giao diện web **ArguScore** (port từ nhánh `duong/argue-then-score:argue-then-score/web/`).

- Toàn bộ các phương pháp truyền thống/encoder cũ (`DeBERTa` SpanMiner, `LightGBM`, `Ordinal`, `Ridge`, `TreeSHAP`, `src/aes_am/`, `artifacts/`) đã được loại bỏ khỏi nhánh này và vẫn được lưu giữ trên các nhánh lịch sử (`demo-app`, `fresh-start`, `main`).
- Tài nguyên dữ liệu chuẩn ASAP 2.0 vẫn được giữ lại tại `data/processed/rubric.json` và `data/processed/source_texts.json` để phục vụ prompt engineering / source-based LLM scoring.

## 2. Kiến trúc Mô-đun
- `src/llm_aes/core/`: Cấu hình môi trường (`config.py`), giao thức prompt/parser (`protocol.py`), và bộ tải rubric/văn bản nguồn (`resources.py`).
- `src/llm_aes/engines/`: Interface `LLMScoringEngine` (`base.py`) cùng các engine:
  - `mock_engine.py`: Heuristic mock nhanh cho phát triển UI không cần GPU/API key.
  - `openai_compat.py`: Kết nối mọi endpoint OpenAI-compatible (`/v1/chat/completions`: vLLM, Ollama, OpenAI, Gemini...).
  - `local_llm.py`: Chạy local HuggingFace CausalLM + LoRA adapter (ArguScore Qwen2.5-3B T1b).
- `src/llm_aes/analysis/`: Pipeline phân tích bài viết (`service.py`, `text_checks.py`) tương thích 100% hợp đồng JSON của giao diện ArguScore.
- `src/llm_aes/web/`: FastAPI backend (`app.py`) và giao diện ArguScore (`static/index.html`).

## 3. Nguyên tắc Phát triển
1. **Trung thực khoa học**: Phân biệt rõ điểm tổng thể `1`–`6` do LLM dự đoán với các thanh rubric suy diễn theo luật và chế độ `heuristic-mock` (chỉ để thử UI).
2. **Bảo toàn văn bản bài viết**: Không tự ý chỉnh sửa lỗi chính tả/ngữ pháp bài luận học sinh trước khi đưa vào LLM; không đưa thuộc tính nhân khẩu học vào đầu vào mô hình.
3. **Kiểm chứng sau chỉnh sửa**: Chạy `.venv/bin/ruff check src tests`, `.venv/bin/mypy src` và `.venv/bin/pytest -v` sau khi sửa code Python.
