# 08 — Kiến trúc Hệ thống (Hiện trạng vs. Kiến trúc Local-first & Tách Module `src/llm_aes/`)

> **Trạng thái Tài liệu**: Hiện trạng Đã xác minh + Kiến trúc Mục tiêu Đề xuất (`ADR-001`, `ADR-004`, `ADR-006`, `ADR-007`)  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [03_DATA_DICTIONARY.md](03_DATA_DICTIONARY.md) | [07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md) | [09_HARDWARE_AND_RUNTIME.md](09_HARDWARE_AND_RUNTIME.md) | [10_IMPLEMENTATION_PLAN.md](10_IMPLEMENTATION_PLAN.md) | [ADR-001](decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md) | [ADR-004](decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md) | [ADR-006](decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md) | [ADR-007](decisions/ADR-007-python-package-layout-src-llm-aes.md)

---

## 1. Kiến trúc Hiện có Đã Xác minh (As-Is, `2026-11-28`)

Repository hiện tại **chưa có module ứng dụng nào được triển khai**:
- **Điểm vào mẫu**: `main.py` (`6` dòng: chỉ in `"Hello from llm-argument-mining!"`).
- **Thư mục rỗng**: `src/`, `notebooks/`.
- **Thư mục chưa tồn tại**: `tests/`, `ui/`, `models/`, `outputs/`, `experiments/`.
- **Thư viện đã cài đặt (`pyproject.toml` / `uv.lock`)**: Python `3.13.5`, `fastapi==0.165.0`, `openai==3.59.0` (kèm `httpx2==2.16.2`), `pydantic==2.14.4`, `mypy==2.4.1`, `pytest==9.2.0`, `pytest-cov==7.1.0`, `ruff==0.17.6`.
- **Hạ tầng phục vụ trên ổ đĩa (`docker-compose.yml`, `.env.example`)**: Định nghĩa 3 profile (`llama-gpu`, `llama-cpu`, `vllm-gpu`), chưa có profile `Ollama` và chưa có các biến client `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`. Trong Giai đoạn 1 sẽ bổ sung `Ollama` vào `docker-compose.yml` **nhưng không xóa 3 profile hiện có**.

> Toàn bộ nội dung từ Mục 2 đến Mục 5 dưới đây là kiến trúc mục tiêu **`PROPOSED` (Đề xuất)**.

---

## 2. Cấu trúc Gói Chuẩn `src/llm_aes/` Đề xuất (`ADR-007`)

Sử dụng package namespace duy nhất `src/llm_aes/` kết hợp `[build-system]` trong `pyproject.toml` để triệt tiêu xung đột namespace với thư mục `./data/` ở gốc repository, đồng thời tách rõ `argument_mining/`, `scoring/` và `evaluation/`:

```text
llm-argument-mining/
├── AGENTS.md / TASKS.md / pyproject.toml / docker-compose.yml
├── docs/                                # Tài liệu quản trị, kiểm toán, giao thức, ADR & báo cáo
├── data/ASAP_2.0-main/                  # Dữ liệu gốc chỉ đọc (gitignored, bảo toàn 100%)
├── data/processed/
│   ├── source_texts.json                # Lưu trong Git (ngoại lệ .gitignore; verified_by_human=true)
│   ├── rubric.json                      # Lưu trong Git (ngoại lệ .gitignore)
│   └── splits/                          # anchors.json, public_pilot_ids.json, partition_manifest.json
├── outputs/runs/<run_id>/               # manifest.json, predictions.jsonl, failures.jsonl, metrics.json (gitignored)
├── src/
│   └── llm_aes/
│       ├── __init__.py
│       ├── core/
│       │   ├── config.py                # Đọc LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY từ .env
│       │   └── llm_client.py            # Giao diện độc lập backend (Ollama, llama.cpp, vLLM, Remote API)
│       ├── data/
│       │   ├── extract_resources.py     # PyMuPDF (text trước) + Tesseract OCR (14 trang IN*, upscale/deskew/contrast, cờ 6 trang 52-55 PPI) + DOCX rubric
│       │   ├── loader.py                # Đọc nguyên vẹn 3 phân vùng chính thức, computed_word_count
│       │   └── splits.py                # Chọn Anchor Essays {2,4,6} (Cowboy 5) từ Official Train (seed=42)
│       ├── argument_mining/             # MODULE ĐỘC LẬP: Tầng 1 & Tầng 2 (PROPOSED, không có gold labels)
│       │   ├── schemas.py               # Claim, Evidence, Reasoning, Counterargument (ArgumentAnalysis)
│       │   ├── prompts.py               # Chỉ dẫn trích xuất lập luận (dùng trong E5 & thử nghiệm 2-stage)
│       │   ├── extractor.py             # Bộ trích xuất lập luận độc lập (hỗ trợ E5-2stage & kiểm thử)
│       │   └── verifier.py              # Kiểm chứng trích dẫn bài viết & đối chiếu source_texts.json
│       ├── scoring/                     # MODULE ĐỘC LẬP: Tầng 3 & Tầng 4
│       │   ├── schemas.py               # ScoreOnlyOutput (E1-E3), StructuredAnalyticOutput (E4, không numeric subscores), ArgumentMiningGradingOutput (E5)
│       │   ├── prompts.py               # Lắp ghép E1-E5, kiểm tra context budget, băm SHA-256
│       │   ├── parser.py                # Parse JSON (Pydantic v2) + retry tối đa 2 lần; lỗi -> holistic_score=null, failures.jsonl (ADR-005)
│       │   └── scorer.py                # Asyncio Semaphore batch engine + checkpoint/resume JSONL + failures.jsonl + manifest
│       ├── evaluation/                  # MODULE ĐỘC LẬP: Đánh giá & Kiểm toán
│       │   ├── baselines.py             # B0a (computed_word_count), B0b-Ridge, B0b-LGBM
│       │   ├── metrics.py               # QWK/MAE (công khai n_failed, scoring_success_rate, so sánh nhất quán), r/rho, Acc, Macro-F1, Fairness
│       │   ├── stats.py                 # Bootstrap ghép cặp 95%, permutation ΔQWK, Wilcoxon, Holm-Bonferroni
│       │   ├── argument_audit.py        # Đánh giá tự động (verifier.py) & tổng hợp IAA người thẩm định thứ hai (T4.4a PENDING PILOT)
│       │   └── evaluate.py              # CLI tính metrics.json từ predictions.jsonl & failures.jsonl
│       └── api/
│           ├── app.py                   # FastAPI (/health, /prompts, /grade)
│           └── dependencies.py          # Resource cache (rubric, source_texts, anchors, llm_client)
├── ui/
│   └── app.py                           # Giao diện Demo & Nghiên cứu Streamlit (ADR-006)
├── notebooks/
│   ├── 01_eda_asap2.ipynb               # Khám phá dữ liệu trên 3 phân vùng chính thức
│   └── 02_error_and_fairness_analysis.ipynb
└── tests/                               # Unit tests, mocked LLM tests, split invariants, parser, API
```

---

## 3. Luồng Dữ liệu & Kiến trúc Local-first Đa Backend (`PROPOSED`)

```mermaid
flowchart LR
    RAW["ASAP 2.0 Gốc (17,307 Train / 2,257 Public / 5,164 Private / 7 PDF / DOCX)"] --> EXT["llm_aes.data.extract_resources (PyMuPDF + Tesseract + Xác minh 100%)"]
    EXT --> RES["data/processed/ (rubric.json, source_texts.json - Tracked Git)"]
    RAW --> LOAD["llm_aes.data.loader + splits (Không xóa/sửa bản ghi)"]
    LOAD --> ANCH["anchors.json ({2,4,6}, Cowboy 5 từ Official Train)"]
    LOAD --> BASE["llm_aes.evaluation.baselines (B0a, B0b)"]
    RES --> AM["llm_aes.argument_mining (Tầng 1 Extraction & Tầng 2 Verifier)"]
    RES --> PROMPTS["llm_aes.scoring.prompts (Tuyến tính E1..E5)"]
    ANCH --> PROMPTS
    AM --> PROMPTS
    PROMPTS --> SCORER["llm_aes.scoring.scorer (Asyncio Semaphore + JSONL Checkpoint)"]
    CFG["llm_aes.core.config (LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY)"] --> CLIENT["llm_aes.core.llm_client (Độc lập Backend)"]
    SCORER <--> CLIENT
    CLIENT <--> BACK["Ollama (SLM Local) | llama.cpp (GGUF) | vLLM (GPU) | Remote API"]
    SCORER --> PARSER["llm_aes.scoring.parser (Parse JSON + Retry <= 2)"]
    PARSER --> RUNS["outputs/runs/<run_id>/ (manifest.json, predictions.jsonl, failures.jsonl)"]
    BASE --> RUNS
    RUNS --> EVAL["llm_aes.evaluation (metrics + stats + argument_audit)"]
    EVAL --> REPORT["metrics.json + notebooks/02_error_and_fairness_analysis.ipynb"]
    RES --> API["llm_aes.api.app (FastAPI)"]
    PROMPTS --> API
    SCORER --> API
    API --> UI["ui/app.py (Streamlit qua httpx2)"]
```

---

## 4. Trách nhiệm Thành phần Lõi & Tách 4 Tầng Chức năng (`PROPOSED`)

### 4.1 LLM Client Độc lập Backend (`src/llm_aes/core/config.py`, `llm_client.py`)
- Đọc cấu hình từ `.env`: `LLM_PROVIDER` (`ollama`, `llama_cpp`, `vllm`, `openai_compatible`), `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`.
- Không hardcode tên model, không tự động tải model lớn, không yêu cầu GPU khi chạy CPU (`Ollama` hoặc `llama.cpp`).
- Chuyển đổi backend hoặc model/quantization chỉ bằng thay đổi `.env` / environment variables mà không sửa mã nguồn.
- Cho phép chèn transport giả lập (`MockTransport` / fake client) để toàn bộ `pytest` chạy **độc lập hoàn toàn với LLM server**.

### 4.2 Tách biệt 4 Tầng Nghiệp vụ (`argument_mining/` & `scoring/`)
1. **Argument Extraction** (`argument_mining/schemas.py`, `prompts.py`, `extractor.py`): Trích xuất rõ ràng **`Claim`** (`central_claim`, `supporting_claims`), **`Evidence`** (`source_evidence`), **`Reasoning`** (`reasoning_links`), và **`Counterargument`** (`counterclaims_and_rebuttal`). Đây là cấu trúc phân tích `PROPOSED`, hoàn toàn không có nhãn vàng trong ASAP 2.0.
2. **Source Evidence Verification** (`argument_mining/verifier.py`): Kiểm tra hậu kiểm tự động mức độ khớp trích dẫn học sinh với `full_text` và khớp bằng chứng nguồn với `source_texts.json`.
3. **Structured Analytic Evaluation** (`scoring/schemas.py`): Phân tích rubric định tính có cấu trúc theo **5 khía cạnh chính thức** của `Holistic Rating Form` (`PROPOSED`, không yêu cầu model tiết lộ hidden Chain-of-Thought, và **TUYỆT ĐỐI KHÔNG tự tạo numeric subscores** khi không có nhãn ground-truth tương ứng).
4. **Holistic Scoring & Xử lý Parse Failure** (`scoring/scorer.py`, `parser.py`): Sinh `holistic_score` nguyên `1`–`6` tuân theo `Holistic Rating Form`. Theo `ADR-005`: parse JSON + retry tối đa `2` lần; nếu vẫn thất bại đặt `holistic_score = null`, giữ `parse_status = "failed"`, ghi `failures.jsonl` (không thay bằng median score của Official Train, không âm thầm loại bỏ khỏi báo cáo).

### 4.3 FastAPI Backend & Giao diện Streamlit (`src/llm_aes/api/`, `ui/app.py`)
- **`GET /health`**, **`GET /prompts`**, **`POST /grade`** với Pydantic validation và kiểm thử bằng `TestClient` (`httpx2`).
- **`ui/app.py` (Streamlit)**: Gọi FastAPI qua `httpx2`, hỗ trợ chọn đề bài, đọc văn bản nguồn đã xác minh, chấm bài viết mới và đối chiếu kết quả `ArgumentAnalysis` + 5 khía cạnh rubric (tính năng nạp bài mẫu Private Test chỉ kích hoạt sau Giai đoạn 4).

---

## 5. Đánh giá Tương thích Thư viện (`pyproject.toml` & `uv.lock`)

- **`httpx` vs `httpx2`**: `uv.lock` xác nhận `openai==3.59.0` dùng **`httpx2==2.16.2`** (`httpcore2==2.16.2`) và `fastapi.testclient.TestClient` kế thừa `httpx2.Client` hoạt động sẵn không cần cài `httpx`.
- **Các gói cần bổ sung ở Giai đoạn 1 (`T1.1c`)**: Cập nhật `pyproject.toml` (Python `>=3.13.5` nếu tương thích dependencies, `[build-system]` cho `src/llm_aes/`) và `uv.lock` với `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `scipy`, `pymupdf`, `pytesseract`, `python-docx`, `pydantic-settings`, `uvicorn`, `tqdm`, `matplotlib`, `seaborn`, `ipykernel`, `tiktoken`, dev deps (`pytest-asyncio`, `pandas-stubs`, `types-tqdm`), và optional group `ui = ["streamlit..."]` *(ghi chú: `tesseract-ocr` là dependency hệ thống của Giai đoạn 2, không tự cài đặt khi chưa được phép)*.
