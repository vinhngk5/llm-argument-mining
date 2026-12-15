# AGENTS.md — Hướng dẫn Phát triển Nhánh Hybrid & LLM AES (`feat/llm-aes`)

Ngôn ngữ giao tiếp mặc định: **Tiếng Việt** (giữ nguyên thuật ngữ chuyên ngành, định danh mã nguồn và văn bản bài luận/rubric tiếng Anh).

## 1. Phạm vi Nhánh `feat/llm-aes`
Đây là **nhánh phát triển sạch tập trung vào kiến trúc Hybrid (Pretrained HF Encoder + Hậu xử lý BIO → LLM Rubric Scorer) và Pure-LLM đối chứng** cho bài toán chấm điểm bài luận kết hợp phân tích cấu trúc lập luận, sử dụng giao diện web **ArguScore**.

- **Không có cơ chế chấm giả (`heuristic-mock`)**: Khi chưa cấu hình vLLM/LLM server, `/api/score` trả `HTTP 503` minh bạch hướng dẫn cấu hình.
- Toàn bộ phương pháp bảng/cây cũ (`LightGBM`, `Ordinal`, `Ridge`, `TreeSHAP`, `src/aes_am/`, `artifacts/`) đã được loại bỏ khỏi nhánh này.
- Tài nguyên chuẩn ASAP 2.0 được giữ tại `data/processed/rubric.json` và `data/processed/source_texts.json`.

## 2. Kiến trúc Mô-đun
- `src/llm_aes/core/`: Cấu hình runtime (`config.py`), giao thức prompt 1-bước & 2-bước (`protocol.py`), Pydantic JSON Schemas (`schemas.py`), bộ tải rubric/source (`resources.py`).
- `src/llm_aes/miners/`: `HFTokenArgumentMiner` (`hf_token_miner.py`) cắm nóng model pretrained BIO-15 từ HuggingFace + lớp hậu xử lý (`postprocess.py`: Viterbi BIO, Rare-class boost, Span filter/merge, Sentence alignment).
- `src/llm_aes/engines/`: Interface `LLMScoringEngine` (`base.py`), `OpenAICompatEngine` (`openai_compat.py` hỗ trợ `hybrid`, `pure_llm_2step`, `pure_llm_1step`), và `LocalLoRAEngine` (`local_llm.py`).
- `src/llm_aes/analysis/`: Pipeline phân tích bài viết (`service.py`, `text_checks.py`).
- `src/llm_aes/eval/`: Bộ công cụ thực nghiệm & kiểm thử khoa học (`prepare_eval_sets.py`, `metrics.py`, `run_benchmark.py`).
- `src/llm_aes/web/`: FastAPI backend (`app.py`) và giao diện ArguScore (`static/index.html`).

## 3. Nguyên tắc Phát triển
1. **Trung thực khoa học**: Tuyệt đối không chấm giả; phân biệt rõ `step1_source` và `rubric_source` (`llm` vs `rule_based`).
2. **Bảo toàn văn bản bài viết**: Không tự ý chỉnh sửa lỗi chính tả/ngữ pháp bài luận học sinh trước khi đưa vào mô hình; không đưa thuộc tính nhân khẩu học vào đầu vào.
3. **Kiểm chứng sau chỉnh sửa**: Chạy `.venv/bin/ruff check src tests`, `.venv/bin/mypy src` và `.venv/bin/pytest -v` sau khi sửa code Python.
