# Báo cáo Tiến độ Dự án (`2026-11-29`)

> **Chính sách Báo cáo**: Báo cáo này CHỈ ghi nhận hiện trạng repository đã xác minh trực tiếp, quan sát từ các file và đầu ra lệnh đã thực thi. Các hạng mục chưa triển khai được đánh dấu rõ `NOT STARTED`; các khả năng runtime chưa kiểm thử được gắn nhãn `UNVERIFIED`.

---

## 1. Tóm tắt Điều hành

- **Giai đoạn Hiện tại**: **Đang dừng tại Gate 3 (`2026-11-29`)** — Đã đóng Gate 2 (`T2.1c`) và hoàn tất toàn bộ Giai đoạn 3 (`T3.1`–`T3.3`: `argument_mining/` + `scoring/`); chưa sang Giai đoạn 4 và chưa `git commit`/`git push`.
- **Quyết định Kiến trúc (`ADR-001`–`ADR-007`)**: Toàn bộ `7/7` ADR ở trạng thái `ACCEPTED` (`T0.3`).
- **Kết quả Kiểm tra Tĩnh & Unit/Integration Tests (`2026-11-29`)**:
  - `uv run ruff check .` → `All checks passed!` (mã `0`)
  - `uv run ruff format --check .` → `65 files already formatted` (mã `0`)
  - `uv run mypy` (`strict = true` trên `src`) → `Success: no issues found in 20 source files` (mã `0`)
  - `uv run pytest` → `40 passed in 15.61s` (mã `0`, gồm smoke, config, mocked LLM client, extract_resources/rubric/OCR-gate, loader, splits, schemas, prompts, argument_verifier, parser, và mocked scorer integration tests)
  - `git check-ignore -v` → cho phép theo dõi `data/processed/rubric.json` và `data/processed/source_texts.json`; chặn `data/ASAP_2.0-main/...`, `data/processed/splits/*`, `data/processed/ocr_review/*`.

---

## 2. Các Hạng mục Đã Hoàn thành & Xác minh (`VERIFIED`)

1. **Chốt sổ Giai đoạn 1 (`T1.1d`, commit `4afadf3`)**:
   - Đã xác minh commit `4afadf3` trên `main` (`origin/main`) trong `git log -1`.
2. **Đóng Gate 2 — Trích xuất Rubric & Xác minh 100% Văn bản Nguồn (`T2.1a`–`T2.1c` — `AC-04`, `ADR-002`)**:
   - Đã xác minh `data/processed/rubric.json` (nguyên văn `Holistic Rating Form` `1`–`6`, ghép chuẩn `SCORE OF 1`, `official_five_facets`, SHA-256).
   - Sau khi chủ dự án hoàn tất rà soát bảng đối chiếu `14` ảnh PNG (`IN1`–`IN3`, `IN5`, `IN6`, gồm `6` trang `52–55 PPI` tại `IN1`–`IN3` trang `2`–`3`) và `FL1`/`FL2`, đã bật **`verified_by_human: true`**, `verified_at_utc: "2026-11-29T02:33:12Z"`, cập nhật `extraction_method` (`pymupdf_render_tesseract_ocr_human_verified` / `pymupdf_text_human_verified`) và tính lại `sha256` cho cả `7` đề bài trong `data/processed/source_texts.json`.
   - Đã kiểm chứng `load_source_texts(require_verified=True)` tải thông suốt cả `7` đề bài, trong khi bản sao `verified_by_human=False` vẫn bị chặn fail-closed với `UnverifiedSourceTextError` (`tests/test_extract_resources.py`).
3. **Đọc Dữ liệu Bảo toàn & Tuyển chọn Anchor Tái lập (`T2.2a`, `T2.2b` — `AC-05`, `ADR-003`)**:
   - `src/llm_aes/data/loader.py`: đọc nguyên vẹn `17,307 / 2,257 / 5,164` (`24,728` dòng), chỉ `rstrip(" \t\u00a0")` đuôi, chặn toàn bộ cột nhân khẩu học/`set`/`pubpriv` qua `EssayModelInput`.
   - `src/llm_aes/data/splits.py`: xuất `anchors.json` (`21` bài `{2, 4, 6}`, Cowboy `{2, 4, 5}` với `fallback_used: true`), `partition_manifest.json` (`overlap = 0`), và `public_pilot_ids.json` (`250` bài phân tầng trong `Official Public Validation`).
4. **Module `src/llm_aes/argument_mining/` (`T3.1a`, `T3.2a` — `AC-07`, `AC-13`, `ADR-004`)**:
   - `schemas.py`: định nghĩa `CentralClaim`, `SupportingClaim`, `SourceEvidenceItem`, `ReasoningLink`, `CounterclaimAssessment`, `ArgumentAnalysis` (gắn nhãn rõ `PROPOSED`, `extra="forbid"`, không giả định nhãn vàng).
   - `prompts.py` & `extractor.py`: chỉ dẫn trích xuất tường minh `Claim`, `Evidence`, `Reasoning`, `Counterargument` tái sử dụng được cho cả `E5` lẫn `AsyncArgumentExtractor` bất đồng bộ (`retry <= 2`).
   - `verifier.py`: đối chiếu tự động `essay_quote` với `prompt_essay_text` (exact & fuzzy normalization) và đối chiếu `source_evidence` / `source_reference` với `source_texts.json` đã xác minh (`tests/test_argument_verifier.py`).
5. **Module `src/llm_aes/scoring/` (`T3.1b`, `T3.2b`, `T3.3a`, `T3.3b` — `AC-07`, `AC-08`, `ADR-004`, `ADR-005`)**:
   - `schemas.py`: `ScoreOnlyOutput` (`E1`–`E3`), `StructuredAnalyticOutput` (`E4`: **Structured Analytic Evaluation** định tính 5 khía cạnh khớp 1-1 `rubric.json`, chặn numeric subscores, không đòi hidden Chain-of-Thought), và `ArgumentMiningGradingOutput` (`E5`: `ArgumentAnalysis` + 5 khía cạnh + `holistic_score`).
   - `prompts.py`: chuỗi tăng dần **`E1 → E2 → E3 → E4 → E5`**, chặn `E2`–`E5` khi `verified_by_human != True`, chỉ nhận `EssayModelInput`, kiểm tra ngân sách token ngữ cảnh (`tiktoken` kèm heuristic fallback deterministic khi offline) và băm SHA-256 (`tests/test_prompts.py`).
   - `parser.py` & `scorer.py`: parse Pydantic v2 nghiêm ngặt (không regex đoán điểm), `AsyncEssayScorer` (`asyncio.Semaphore`, giải mã tất định `temperature=0.0, top_p=1.0`, **retry tối đa `2` lần**); lỗi dai dẳng đặt `holistic_score=null`, `parse_status="failed"`, ghi **`failures.jsonl`** (tuyệt đối không thay bằng median Official Train), tự phục hồi & resume JSONL không trùng lặp theo `essay_id`, xuất `manifest.json` đầy đủ (`tests/test_parser.py`, `tests/test_scorer.py`).

---

## 3. Các Hạng mục Một phần / Chưa Xác minh (`UNVERIFIED` / Chờ Commit)

- **Ping Kết nối SLM Cục bộ Thực tế (`T1.2b` runtime, `T1.2d` live ping — `UNVERIFIED`)**: `LLMClient` đã vượt qua mocked tests, nhưng kết nối tới SLM thực tế (`Ollama` / `llama.cpp` / `vLLM`) cần kiểm chứng trước khi bắt đầu Pilot SLM ở Giai đoạn 4 (`T4.3a`).
- **Git Commit kết quả Giai đoạn 2–3**: Chưa chạy `git commit` chờ chủ dự án rà soát tại Gate 3.

---

## 4. Các Thành phần Chưa Bắt đầu (`NOT STARTED` — Giai đoạn 4–5)

- `src/llm_aes/evaluation/`, `notebooks/02_error_and_fairness_analysis.ipynb`, `outputs/runs/` — **NOT STARTED (Giai đoạn 4)**
- `src/llm_aes/api/` và `ui/app.py` (`Streamlit`) — **NOT STARTED (Giai đoạn 5)**

---

## 5. Điểm Chờ Xác nhận Tại Gate 3 Trước Khi Sang Giai đoạn 4

1. **Rà soát Bộ Mã nguồn & Kiểm thử Giai đoạn 2–3**: Kiểm tra `data/processed/source_texts.json` (`verified_by_human: true`), `src/llm_aes/argument_mining/`, `src/llm_aes/scoring/` và kết quả 4 cổng chất lượng (`ruff`, `ruff format`, `mypy`, `pytest` `40 passed`).
2. **Quyết định `git commit` nền Giai đoạn 2–3** và kết nối SLM cục bộ để mở khóa **Giai đoạn 4 (`T4.1`–`T4.4`)**.
