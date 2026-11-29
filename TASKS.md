# Danh sách Công việc Triển khai Dự án: Chấm điểm Bài luận Tự động (AES) trên ASAP 2.0 bằng SLM/LLM & Argument Mining

> **Nhật ký Bảo tồn & Hiệu chỉnh (2026-11-28):**
> Tài liệu này bảo toàn toàn bộ mục tiêu, phạm vi và cấu trúc 5 giai đoạn của bản kế hoạch ban đầu, đồng thời đồng bộ hoàn toàn với **Nguyên tắc Bảo toàn Dataset ASAP 2.0** (3 phân vùng chính thức: `Official Train` `17,307`, `Official Public Validation` `2,257`, `Official Private Test` `5,164`; không xóa/sửa dữ liệu gốc), chiến lược **Local-first Inference Architecture** (`Ollama` → `llama.cpp` → `vLLM` → OpenAI-compatible remote API), cấu trúc gói **`src/llm_aes/`** tách riêng `argument_mining/` và `scoring/`, `PyMuPDF + Tesseract OCR`, và giao diện `Streamlit`.
> - **Quy tắc**: Chỉ đánh dấu `[x]` cho các tác vụ đã hoàn tất triển khai VÀ đạt kiểm chứng thực tế.

---

## Giai đoạn 0: Nền tảng Tài liệu & Quản trị Nghiên cứu (Phase 0)

- [x] **T0.1** Kiểm tra toàn bộ repository, môi trường, phần cứng, các file CSV dữ liệu, các file PDF văn bản nguồn và rubric chính thức.
  - **Bằng chứng**: Đã kiểm toán `17,307` dòng Official Train + `2,257` dòng Official Public Validation + `5,164` dòng Official Private Test (tổng `24,728`), `7` file PDF, `asap_scoring_rubric.docx`, `pyproject.toml`, `uv.lock`, `docker-compose.yml`, cấu hình phần cứng cục bộ.
- [x] **T0.2** Thiết lập tài liệu quản trị gốc (`AGENTS.md`), nâng cấp `TASKS.md`, hệ thống tài liệu nghiên cứu/dữ liệu/kiến trúc/chất lượng (`docs/`), các ADR (`docs/decisions/`) và quy tắc workspace cho Antigravity (`.agents/rules/`).
  - **Tiêu chí nghiệm thu**: `AC-01` ([docs/11_ACCEPTANCE_CRITERIA.md](docs/11_ACCEPTANCE_CRITERIA.md)).
- [x] **T0.3** Thu thập ý kiến rà soát và phê duyệt chính thức từ con người cho toàn bộ các ADR (`ADR-001` đến `ADR-007`).
  - **Bằng chứng**: Chủ dự án đã phê duyệt chính thức toàn bộ `ADR-001`–`ADR-007` ngày `2026-11-28`; đã cập nhật trạng thái `ACCEPTED` trong `docs/decisions/README.md` và từng file ADR.
  - **Tiêu chí nghiệm thu**: `AC-01`.

---

## Giai đoạn 1: Khởi tạo Hạ tầng Local-first & Khám phá Dữ liệu

- [x] **T1.1 Thiết lập Môi trường Phát triển & Cấu trúc Gói `src/llm_aes/`:**
  - [x] **T1.1a** Khởi tạo repository Git và cấu hình `.gitignore` (bỏ qua `data/`, `.env`, `.venv`, `__pycache__`, v.v.).
  - [x] **T1.1b** Tạo môi trường ảo Python `>=3.13.5` bằng `uv` (`pyproject.toml`, `uv.lock`) với các thư viện lõi (`fastapi>=0.165.0`, `openai>=3.59.0`, `pydantic>=2.14.4`) và bộ công cụ phát triển (`ruff`, `mypy`, `pytest`, `pytest-cov`).
  - [x] **T1.1c** Cập nhật `pyproject.toml` (Python `>=3.13.5`, `[build-system]` `hatchling` cho `src/llm_aes/`, `mypy` overrides/stubs) và cài đặt các thư viện Phase 1–4 (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `scipy`, `pymupdf`, `pytesseract`, `python-docx`, `tqdm`, `matplotlib`, `seaborn`, `ipykernel`, `pydantic-settings`, `uvicorn`, `pytest-asyncio`, `tiktoken`, `nbclient`, `nbformat`; nhóm tùy chọn `ui` gồm `streamlit`; không thêm `httpx` thừa vì đã có `httpx2`) và đồng bộ `uv.lock` (`78` gói cài thêm, `name = "httpx"` không xuất hiện trong `uv.lock`).
    - **Tiêu chí nghiệm thu**: `AC-02`.
  - [x] **T1.1d** Cập nhật `.gitignore` để bỏ qua `data/*` (chặn `data/ASAP_2.0-main/`, `data/processed/*` trừ `source_texts.json` và `rubric.json`), `models/`, `outputs/`, `runs/`, tạo khung gói `src/llm_aes/` + `tests/test_smoke.py` và commit nền ban đầu sạch sẽ.
    - **Bằng chứng**: Đã xác minh commit `4afadf3` trên `main` (`origin/main`) trong `git log -1`; `git check-ignore -v` đạt đối với `data/processed/rubric.json`, `data/processed/source_texts.json` (được Git theo dõi) và `data/ASAP_2.0-main/...`, `splits/`, `ocr_review/` (bị ignore).
    - **Tiêu chí nghiệm thu**: `AC-02`.

- [ ] **T1.2 Thiết lập Hệ thống Phục vụ Local-first LLM & Kiểm thử Kết nối:**
  - [x] **T1.2a** Cấu hình `docker-compose.yml` với 3 profile (`llama-gpu`, `llama-cpu`, `vllm-gpu`) cùng `.env` và `.env.example` cung cấp API tương thích OpenAI tại `http://localhost:8000/v1`.
  - [ ] **T1.2b** Cập nhật `docker-compose.yml` bổ sung `Ollama` (giữ nguyên `llama-gpu`, `llama-cpu`, `vllm-gpu`) và thiết lập backend Local-first (`ADR-001`): cấu hình `Ollama` cho SLM local làm mặc định phát triển; hỗ trợ `llama.cpp` GGUF (`./models/` nếu tải thủ công, không tự tải model lớn, không yêu cầu GPU khi chạy CPU), `vLLM` cho GPU server mở rộng và kết nối OpenAI-compatible remote API qua cấu hình.
    - **Trạng thái đã xác minh**: `docker-compose.yml` đã bổ sung profile `ollama`, giữ nguyên `llama-gpu`/`llama-cpu`/`vllm-gpu`, đạt `docker compose config --quiet` & `--profile ollama config --quiet`; phần chạy thực tế dịch vụ SLM cục bộ hiện **`UNVERIFIED`** (`ollama` chưa cài trên máy và chưa khởi chạy container).
    - **Tiêu chí nghiệm thu**: `AC-06`.
  - [x] **T1.2c** Triển khai `src/llm_aes/core/config.py` (cấu hình Pydantic Settings đọc `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, tham số suy luận tất định `temperature=0.0`, `top_p=1.0`, `max_retries=2` từ `.env`, không hardcode model, không lộ bí mật) và cập nhật `.env.example`.
    - **Bằng chứng**: Đạt toàn bộ unit tests trong `tests/test_config.py`, `uv run mypy` (`strict = true`), `uv run ruff check .`.
    - **Tiêu chí nghiệm thu**: `AC-02`, `AC-06`.
  - [ ] **T1.2d** Triển khai `src/llm_aes/core/llm_client.py` (lớp giao diện độc lập nhà cung cấp/backend cho `Ollama`, `llama.cpp`, `vLLM`, OpenAI-compatible API + `health_check`), vượt qua mocked unit tests độc lập với LLM server và kiểm chứng kết nối khứ hồi với SLM local.
    - **Trạng thái đã xác minh**: `src/llm_aes/core/llm_client.py` đã triển khai đầy đủ và vượt qua 100% mocked tests (`tests/test_llm_client.py` dùng `httpx2.MockTransport`) + `mypy --strict`; bước **ping kết nối khứ hồi thực tế tới SLM local hiện `UNVERIFIED`** (`localhost:11434` và `localhost:8000` không lắng nghe tại thời điểm kiểm tra).
    - **Tiêu chí nghiệm thu**: `AC-02`, `AC-06`.

- [x] **T1.3 Khám phá Dữ liệu ASAP 2.0 (`notebooks/01_eda_asap2.ipynb`):**
  - [x] **T1.3a** Chuẩn bị và đặt dữ liệu ASAP 2.0 thô tại `data/ASAP_2.0-main/` (`ASAP_2_Final_github_train.csv`: `17,307` dòng / `7` prompt; `ASAP_2_Final_github_test.csv`: `7,421` dòng gồm `2,257` `public` + `5,164` `private` / `5` prompt; `ASAP2_source-texts/`: `7` file PDF; `asap_scoring_rubric.docx`).
  - [x] **T1.3b** Triển khai và chạy sạch notebook tái lập `notebooks/01_eda_asap2.ipynb` trực quan hóa phân bố điểm qua 3 phân vùng chính thức (`Official Train`, `Official Public Validation`, `Official Private Test`), so sánh `computed_word_count` với `essay_word_count` thô (`289` dòng lệch `>50` từ, `28` `"NA"`), sự trùng chập `prompt_name × grade_level` (1-1), kiểm toán `7` PDF nguồn bằng `PyMuPDF`, và ghi nhận bất thường (`6` `base_essay_id` trùng `_cleaned`, `28` dòng `"NA"`) mà không sửa/xóa dữ liệu gốc.
    - **Bằng chứng**: Thực thi sạch từ đầu đến cuối qua `nbclient` (`7` code cell chạy thành công, lưu đầy đủ bảng và biểu đồ vào `notebooks/01_eda_asap2.ipynb`) + đạt `ruff check` & `ruff format --check`.
    - **Tiêu chí nghiệm thu**: `AC-03`.
  - [x] **T1.3c** Ghi nhận phân bố nhân khẩu học (`ell_status`, `economically_disadvantaged`, `student_disability_status`, `race_ethnicity`, `gender`, `grade_level`), quy luật thiếu dữ liệu `NA`, cờ nhóm nhỏ (`n < 50`) và chênh lệch điểm trung bình giữa các nhóm để chuẩn bị cho Phân tích công bằng.
    - **Bằng chứng**: Bảng tổng hợp đa phân vùng và biểu đồ đối chiếu nhân khẩu học trong mục 6 của `notebooks/01_eda_asap2.ipynb` thực thi sạch không lỗi.
    - **Tiêu chí nghiệm thu**: `AC-03`.

---

## Giai đoạn 2: Trích xuất Ngữ liệu Nguồn, Xác minh OCR & Chuẩn bị Phân vùng Chính thức

- [x] **T2.1 Trích xuất Văn bản Nguồn & Rubric (`src/llm_aes/data/extract_resources.py`):**
  - [x] **T2.1a** Trích xuất và chuẩn hóa nguyên văn `Holistic Rating Form` (`1`–`6`) từ `data/ASAP_2.0-main/asap_scoring_rubric.docx` ra `data/processed/rubric.json` (độc lập, không cần chờ OCR).
    - **Bằng chứng**: Đã xuất `data/processed/rubric.json` qua `src/llm_aes/data/extract_resources.py`, ghép chuẩn đoạn `SCORE OF 1` (`"disjointed or incoherent essay;"`), giữ nguyên văn 100% DOCX gốc (`"generally using"`, `"exhibits adequate;"`, `"displays;"`), kèm `official_five_facets` và SHA-256; đạt unit test trong `tests/test_extract_resources.py`.
    - **Tiêu chí nghiệm thu**: `AC-04`.
  - [x] **T2.1b** Dùng `pymupdf` trích xuất text trước từ 2 PDF có lớp văn bản (`FL1`: `3` nguồn, `FL2`: `4` nguồn, sạch UI chrome) và kết xuất `14` PNG + chạy `Tesseract OCR` (`tesseract 5.3.4`, `eng`, `--psm 3`) trên `14` trang của `5` PDF chỉ ảnh (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`) theo `ADR-002`: tiền xử lý `upscale`, `deskew`, `contrast enhancement` (nhấn mạnh **không coi `upscale` là khôi phục thông tin bị mất**), đánh dấu riêng **`6` trang `52–55 PPI`** (`IN1`–`IN3` trang `2`–`3`) trong `low_resolution_pages: [2, 3]`, xuất bản nháp `data/processed/source_texts.json` với `verified_by_human: false` cùng `data/processed/ocr_review/review_guide.md` và cơ chế chặn fail-closed `UnverifiedSourceTextError`.
    - **Bằng chứng**: Chạy sạch CLI `uv run python -m llm_aes.data.extract_resources` (không `RuntimeWarning`), tạo đủ `14` ảnh PNG + `review_guide.md`, đạt mocked & schema tests trong `tests/test_extract_resources.py`.
    - **Tiêu chí nghiệm thu**: `AC-04`.
  - [x] **T2.1c** Con người xác minh 100% nội dung các đoạn nguồn `IN*` đối chiếu trực tiếp với `14` ảnh PNG trong `data/processed/ocr_review/pages/` (đặc biệt `6` trang `52–55 PPI` tại `IN1`–`IN3` trang `2`–`3`) dựa trên `data/processed/ocr_review/review_guide.md`, sửa lỗi OCR nếu có, đặt `verified_by_human: true` kèm `verified_at_utc` và SHA-256 trong `data/processed/source_texts.json`.
    - **Bằng chứng**: Chủ dự án đã rà soát và phê duyệt bảng đối chiếu 14 trang `IN*` (`FL1`/`FL2` sạch UI chrome); đã cập nhật `verified_by_human: true`, `verified_at_utc: "2026-11-29T02:33:12Z"`, `extraction_method` (`pymupdf_render_tesseract_ocr_human_verified` / `pymupdf_text_human_verified`) và SHA-256 qua `recompute_prompt_integrity`; `load_source_texts(require_verified=True)` và `tests/test_extract_resources.py` đạt 100%.
    - **Phụ thuộc**: `T2.1a`, `T2.1b`.
    - **Tiêu chí nghiệm thu**: `AC-04`.

- [x] **T2.2 Đọc Dữ liệu Bảo toàn & Tuyển chọn Anchor Tái lập (`src/llm_aes/data/loader.py`, `src/llm_aes/data/splits.py`):**
  - [x] **T2.2a** Triển khai `loader.py` đọc 3 phân vùng chính thức (`Official Train`: `17,307`, `Official Public Validation`: `2,257`, `Official Private Test`: `5,164`) giữ nguyên 100% dữ liệu gốc, chỉ `rstrip(" \t\u00a0")` khoảng trắng đuôi trong `prompt_essay_text`, tính `computed_word_count` & `paragraph_count` ở runtime, tra cứu `assignment_for_prompt` cho `28` dòng `"NA"` trong bộ nhớ, và chặn tuyệt đối cột nhân khẩu học/`set`/`pubpriv` qua `EssayModelInput`.
    - **Bằng chứng**: Đạt toàn bộ tests trong `tests/test_loader.py` và `mypy --strict`.
    - **Tiêu chí nghiệm thu**: `AC-05`.
  - [x] **T2.2b** Triển khai `splits.py` chọn **Anchor Essays** từ **Official Train** (`seed=42`) theo bộ điểm `{2, 4, 6}` (riêng `"A Cowboy Who Rode the Waves"` dùng điểm `5` thay điểm `6` với `fallback_used: true`), loại `6` `base_essay_id` va chạm `_cleaned` (bao gồm `AAAOPP13416000020506`) và `18` dòng Train `assignment == "NA"` khỏi tập ứng viên chọn anchor, xuất `data/processed/splits/anchors.json` (`21` bài), `partition_manifest.json` (`anchor_overlap_with_public_or_private == 0`) và `public_pilot_ids.json` (`250` bài phân tầng trong `Official Public Validation`).
    - **Bằng chứng**: Chạy sạch CLI `uv run python -m llm_aes.data.splits` và vượt qua cả `6` bất biến trong `tests/test_splits.py`.
    - **Tiêu chí nghiệm thu**: `AC-05`.

---

## Giai đoạn 3: Kiến trúc Tách lớp `argument_mining/` & `scoring/`

- [x] **T3.1 Định nghĩa Schema cho Argument Mining & AES (`src/llm_aes/argument_mining/schemas.py`, `src/llm_aes/scoring/schemas.py`):**
  - [x] **T3.1a** Định nghĩa Pydantic v2 schemas cho `argument_mining/` (`CentralClaim`, `SupportingClaim`, `SourceEvidenceItem`, `ReasoningLink`, `CounterclaimAssessment`, `ArgumentAnalysis` — gắn nhãn rõ `PROPOSED`, không giả định nhãn vàng trong dataset).
    - **Bằng chứng**: Triển khai `src/llm_aes/argument_mining/schemas.py` (`extra="forbid"`, nhãn `PROPOSED`); đạt `tests/test_schemas.py` và `uv run mypy` (`strict = true`).
    - **Phụ thuộc**: `T0.3` (`ADR-004`, `ADR-005`), `T1.1d`.
    - **Tiêu chí nghiệm thu**: `AC-07`.
  - [x] **T3.1b** Định nghĩa Pydantic v2 schemas cho `scoring/` tương ứng `E1`–`E5`: `ScoreOnlyOutput` (`E1`–`E3`), `StructuredAnalyticOutput` (`E4`: **Structured Analytic Evaluation** định tính trên 5 khía cạnh chính thức, không yêu cầu hidden Chain-of-Thought, **không tạo numeric subscores** + `holistic_score`), và `ArgumentMiningGradingOutput` (`E5`: trích xuất tường minh `Claim`, `Evidence`, `Reasoning`, `Counterargument` qua `ArgumentAnalysis` + Structured Analytic Evaluation 5 khía cạnh + `holistic_score` nguyên `1..6`).
    - **Bằng chứng**: Triển khai `src/llm_aes/scoring/schemas.py` (chặn chuỗi số điểm trần và trường dư); đạt `tests/test_schemas.py` đối chiếu 1-1 với `rubric.json` và `uv run mypy`.
    - **Phụ thuộc**: `T2.1a`, `T3.1a`.
    - **Tiêu chí nghiệm thu**: `AC-07`.

- [x] **T3.2 Bộ Prompt, Trích xuất & Xác minh Nguồn (`argument_mining/` & `scoring/prompts.py`):**
  - [x] **T3.2a** Triển khai `src/llm_aes/argument_mining/prompts.py`, `extractor.py` (hỗ trợ trích xuất lập luận độc lập cho phép thử 2 bước / kiểm thử) và `verifier.py` (đối chiếu tự động trích dẫn bài viết với văn bản học sinh và đối chiếu bằng chứng nguồn với `source_texts.json`).
    - **Bằng chứng**: Đạt toàn bộ mocked extractor & grounding verification tests trong `tests/test_argument_verifier.py` (gồm chính xác, mờ/smart-quote, trích dẫn bịa đặt và chặn `verified_by_human=False`).
    - **Phụ thuộc**: `T1.2d`, `T2.1c`, `T3.1a`.
    - **Tiêu chí nghiệm thu**: `AC-07`, `AC-13`.
  - [x] **T3.2b** Triển khai `src/llm_aes/scoring/prompts.py` cho chuỗi tăng dần tuyến tính **`E1 (Zero-shot+Rubric) → E2 (+Source-aware) → E3 (+Few-shot Anchors) → E4 (+Structured Analytic Evaluation 5 khía cạnh) → E5 (+Structured Argument Mining)`** (`E5` tích hợp chỉ dẫn trích xuất Claim, Evidence, Reasoning, Counterargument từ `argument_mining/prompts.py`), kèm kiểm tra ngưỡng token ngữ cảnh và băm SHA-256 prompt.
    - **Bằng chứng**: Triển khai `build_scoring_prompt`, `resolve_anchor_examples`, `estimate_tokens` (tự fallback offline khi `tiktoken` không có cache/mạng); đạt `tests/test_prompts.py` (cô lập `E1`–`E5`, chặn rò rỉ nhân khẩu học, anchor trùng, nguồn chưa xác minh và `ContextBudgetExceededError`).
    - **Phụ thuộc**: `T2.1c`, `T2.2b`, `T3.1b`, `T3.2a`.
    - **Tiêu chí nghiệm thu**: `AC-07`, `AC-10`.

- [x] **T3.3 Bộ Chấm điểm Bất đồng bộ, Xử lý Parse Failure & Checkpoint (`src/llm_aes/scoring/parser.py`, `scorer.py`):**
  - [x] **T3.3a** Triển khai `parser.py` và bộ chấm điểm bất đồng bộ `scorer.py` (`asyncio` + `Semaphore`) đa backend (`Ollama`, `llama.cpp`, `vLLM`, OpenAI-compatible API) theo đúng `ADR-005`: Parse JSON (Pydantic v2), **retry tối đa `2` lần**; nếu vẫn thất bại đặt `holistic_score = null`, giữ `parse_status = "failed"`, ghi chi tiết lỗi vào **`outputs/runs/<run_id>/failures.jsonl`** (TUYỆT ĐỐI KHÔNG thay bằng median score Official Train).
    - **Bằng chứng**: Đạt toàn bộ tests trong `tests/test_parser.py` và `tests/test_scorer.py` (mocked `httpx2.MockTransport`, retry tối đa `2` lần, thất bại đặt `holistic_score=None`, không regex đoán điểm hay median fallback).
    - **Phụ thuộc**: `T1.2d`, `T3.2b`.
    - **Tiêu chí nghiệm thu**: `AC-07`, `AC-08`.
  - [x] **T3.3b** Triển khai log độ trễ/token/bộ nhớ, ghi nhận `failures.jsonl`, tính `scoring_success_rate` và `failure_rate`, checkpoint JSONL nguyên tử theo `(run_id, essay_id)` để resume chính xác, và `manifest.json` ghi đủ `llm_provider`, `model_id`, `quantization`, `context_length`, `inference_config` (`ADR-001`).
    - **Bằng chứng**: Đạt integration test trong `tests/test_scorer.py` (giới hạn `Semaphore`, phục hồi dòng cuối bị cắt dở và resume không trùng `essay_id`, ghi `manifest.json` + `failures.jsonl`).
    - **Phụ thuộc**: `T3.3a`.
    - **Tiêu chí nghiệm thu**: `AC-08`, `AC-18`.

---

## Giai đoạn 4: Pilot SLM, Thực nghiệm Định lượng & Phân tích Công bằng

- [x] **T4.1 Bộ Chỉ số & Kiểm định Thống kê (`src/llm_aes/evaluation/metrics.py`, `stats.py`):**
  - [x] **T4.1a** Triển khai chỉ số chính **QWK** (tổng thể, từng đề bài, trung bình macro theo đề bài, tách riêng `Official Public Validation` và `Official Private Test`) cùng **Pearson `r`**, **Spearman `ρ`**, **Exact Accuracy**, **Adjacent Accuracy (`|ŷ - y| <= 1`)**, **MAE**, **RMSE**, **Macro-F1**, F1 từng lớp, hiệu chuẩn và thiên vị độ dài.
    - **Bằng chứng**: Đã triển khai `src/llm_aes/evaluation/metrics.py` (khớp chính xác `sklearn.metrics.cohen_kappa_score(..., weights="quadratic")`, tách `valid_only` vs `common_valid_intersection`, công khai `n_failed`/`scoring_success_rate`/`failure_rate` theo `ADR-005`, kèm `FairnessReport` giữ nguyên tầng `"NA"` và cảnh báo `n < 50`); đạt `tests/test_metrics.py` và `mypy --strict`.
    - **Tiêu chí nghiệm thu**: `AC-11`, `AC-15`.
  - [x] **T4.1b** Triển khai khoảng tin cậy Bootstrap ghép cặp 95% (`B >= 1,000`), kiểm định hoán vị/bootstrap `ΔQWK`, Wilcoxon signed-rank trên `|e|` và hiệu chỉnh Holm–Bonferroni.
    - **Bằng chứng**: Đã triển khai `src/llm_aes/evaluation/stats.py` (vector hóa `_fast_qwk`/`_fast_macro_f1`, bootstrap ghép cặp phân tầng theo `prompt_name` với `B = 2,000`, `seed = 42`, kiểm định hoán vị `ΔQWK`, Wilcoxon signed-rank và `holm_bonferroni_adjust`); đạt `tests/test_stats.py` và chạy thực tế qua `evaluate.py compare` trên 4 baseline Public Validation.
    - **Tiêu chí nghiệm thu**: `AC-12`.

- [x] **T4.2 Mô hình Cơ sở ML Truyền thống (`src/llm_aes/evaluation/baselines.py`):**
  - [x] **T4.2a** Huấn luyện `B0a` (chỉ `computed_word_count`) và `B0b` (`TF-IDF + computed_word_count` với **Ridge** và **LightGBM**) trên **Official Train (`17,307`)** (kiểm chứng chéo GroupKFold 5-fold theo `base_essay_id` + báo cáo cả chế độ 7 prompt và 5 prompt), đánh giá trên `Official Public Validation` (`2,257`) và cuối cùng trên `Official Private Test` (`5,164`), kèm phân tích độ nhạy với `2` dòng trùng xuyên tập & `20506`.
    - **Bằng chứng**: Đã triển khai `src/llm_aes/evaluation/baselines.py` (`b0a`, `b0b_ridge`, `b0b_lgbm`, `b0b_ordinal` + tối ưu 5 ngưỡng QWK trên OOF CV Official Train; đạt `tests/test_baselines.py`) và chạy thật trên CPU tạo `outputs/runs/baselines_summary.json` + 8 thư mục `outputs/runs/baseline_*` (`B0a` Public `0.7193` / Private `0.7341`, `B0b-Ridge` `0.7815` / `0.7967`, `B0b-Ordinal` `0.7926` / `0.8039`, `B0b-LGBM` `0.7966` / `0.8114`).
    - **Tiêu chí nghiệm thu**: `AC-09`.

- [ ] **T4.3 Pilot SLM & Thực nghiệm Khóa `E1`–`E5` (`src/llm_aes/evaluation/evaluate.py`):**
  - [ ] **T4.3a** **Giai đoạn Phát triển & Pilot SLM trên Official Public Validation (`2,257`)**: dùng SLM local (`Ollama` / `llama.cpp`) chạy Pilot trên `Official Public Validation` trước; đánh giá và **lựa chọn model chính dựa trên 6 tiêu chí**: **`QWK`**, **`MAE`**, **`JSON validity`**, **`scoring_success_rate`**, **`latency`**, và **tài nguyên phần cứng (`RAM/VRAM`)**; đóng băng prompt trước khi đánh giá Private Test (**KHÔNG dùng Private Test để chọn model**).
    - **Phụ thuộc**: `T3.3b`, `T4.1a`.
    - **Tiêu chí nghiệm thu**: `AC-10`, `AC-14`.
  - [ ] **T4.3b** **Thực nghiệm Chính thức Khóa trên Official Private Test (`5,164`)**: chạy mô hình đã chọn qua `E1`–`E5` trên toàn bộ `5,164` bài luận Private Test (trên `vLLM` GPU hoặc backend đạt benchmark tốt nhất), công khai `n_failed`, `scoring_success_rate`, `failure_rate` và áp dụng quy tắc so sánh nhất quán (`ADR-005`), xuất đầy đủ `manifest.json` và `failures.jsonl`.
    - **Phụ thuộc**: `T4.3a`.
    - **Tiêu chí nghiệm thu**: `AC-10`, `AC-11`, `AC-12`, `AC-18`.
  - [ ] **T4.3c** (Mở rộng `RQ5`) So sánh chi tiết các kích thước/lượng tử hóa SLM và LLM mở rộng (nếu khả năng triển khai thực tế cho phép) trên `Official Public Validation` (và `Private Test` đối với mô hình ứng viên chính thức).
    - **Phụ thuộc**: `T4.3a`.
    - **Tiêu chí nghiệm thu**: `AC-10`.

- [ ] **T4.4 Kiểm toán Argument Mining, Phân tích Lỗi & Công bằng (`notebooks/02_error_and_fairness_analysis.ipynb`):**
  - [ ] **T4.4a** **`[PENDING PILOT]`** Chạy `src/llm_aes/evaluation/argument_audit.py` kiểm tra tự động (đầy đủ cấu trúc trên tập bài `parse_status == "ok"` kèm công khai `n_failed`, trích dẫn bài viết, đối chiếu nguồn qua `argument_mining/verifier.py`, nhiễu phản thực tế) và xây dựng quy trình đánh giá độc lập chất lượng Argument Mining bởi **người thẩm định thứ hai** trên tập bài mẫu phân tầng (`100`–`150` bài, báo cáo IAA κ/α). *(Lưu ý: `T4.4a` có trạng thái `PENDING PILOT`, **KHÔNG phải điều kiện chặn Giai đoạn 1–3**)*.
    - **Phụ thuộc**: `T4.3b`.
    - **Tiêu chí nghiệm thu**: `AC-13`.
  - [ ] **T4.4b** Vẽ ma trận nhầm lẫn, QWK theo `prompt_name`, chẩn đoán phần dư độ dài (`r(ŷ - y, computed_word_count)`), và thống kê hiệu năng hệ thống (độ trễ trung bình/p95, memory usage, tokens/s, tỷ lệ `JSON validity`, `scoring_success_rate`, `failure_rate`, số lượt retry).
    - **Phụ thuộc**: `T4.2a`, `T4.3b`.
    - **Tiêu chí nghiệm thu**: `AC-14`.
  - [ ] **T4.4c** Phân tích Công bằng / Thiên vị Nhân khẩu học trên `ell_status`, `economically_disadvantaged`, `student_disability_status`, `gender`, `race_ethnicity` và `grade_level` (QWK theo nhóm, Mean Signed Error, MAE, Adjacent Accuracy, ghi nhận `NA` và cảnh báo cỡ mẫu nhỏ `n < 50`), xuất bảng/biểu đồ.
    - **Phụ thuộc**: `T4.4b`.
    - **Tiêu chí nghiệm thu**: `AC-15`.

---

## Giai đoạn 5: API FastAPI, Giao diện Demo Streamlit & Hoàn thiện Đồ án

- [ ] **T5.1 Backend REST API (`src/llm_aes/api/`):**
  - [ ] **T5.1a** Xây dựng FastAPI cung cấp `GET /health`, `GET /prompts`, và `POST /grade` (trả về `holistic_score`, `analytic_feedback`, `argument_analysis`, độ trễ và metadata mô hình/backend) kèm kiểm tra Pydantic và unit/integration test (`httpx2` / `TestClient`).
    - **Phụ thuộc**: `T3.3b`, `T2.1c`.
    - **Tiêu chí nghiệm thu**: `AC-16`.

- [ ] **T5.2 Giao diện Demo & Nghiên cứu Streamlit (`ui/app.py`):**
  - [ ] **T5.2a** Xây dựng giao diện web **Streamlit** (`ADR-006`) kết nối FastAPI API cho phép chọn đề bài ASAP 2.0, xem văn bản nguồn đã xác minh, nhập bài mới hoặc nạp bài mẫu từ phân vùng chính thức (chỉ sau khi hoàn tất Giai đoạn 4) để đối chiếu dự đoán với `human_score`, và trực quan hóa các thành phần lập luận cùng phản hồi rubric 5 khía cạnh.
    - **Phụ thuộc**: `T0.3` (`ADR-006`), `T5.1a`.
    - **Tiêu chí nghiệm thu**: `AC-17`.

- [ ] **T5.3 Đóng gói, Tài liệu Hóa & Hồ sơ Bảo vệ:**
  - [ ] **T5.3a** Viết `README.md` chi tiết (kiến trúc Local-first, cài đặt qua `uv`, cấu hình `Ollama` / `llama.cpp` / `vLLM`, pipeline dữ liệu, chạy pilot/đánh giá và khởi chạy API + Streamlit).
    - **Phụ thuộc**: `T4.4c`, `T5.2a`.
    - **Tiêu chí nghiệm thu**: `AC-18`.
  - [ ] **T5.3b** Hoàn thiện báo cáo đồ án/luận văn (nhấn mạnh Source-based AES trên ASAP 2.0, bảo toàn phân vùng chính thức, kiến trúc Local-first SLM & Argument Mining, kết quả QWK/thống kê và phân tích Fairness).
    - **Phụ thuộc**: `T4.4c`.
    - **Tiêu chí nghiệm thu**: `AC-18`.
  - [ ] **T5.3c** Chuẩn bị slide thuyết trình và kịch bản demo trực tiếp (ca điểm cao/thấp, ca sao chép nguồn không lập luận giải thích, và phần giải thích cấu trúc lập luận của SLM/LLM).
    - **Phụ thuộc**: `T5.2a`, `T5.3b`.
    - **Tiêu chí nghiệm thu**: `AC-18`.
