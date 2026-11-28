# Báo cáo Chuyển đổi Toàn bộ Tài liệu Dự án sang Tiếng Việt

> **Ngày thực hiện**: 2026-11-28  
> **Phạm vi**: Chuyển đổi ngôn ngữ và chuẩn hóa hệ thống tài liệu dự án `llm-argument-mining` (ASAP 2.0 LLM-based Automated Essay Scoring & Argument Mining).  
> **Ràng buộc đã tuân thủ**: Không chỉnh sửa mã nguồn, `pyproject.toml`, `uv.lock`, `.gitignore`, `.env*`, `docker-compose.yml`, dữ liệu CSV/PDF/DOCX gốc; không phê duyệt thay ADR; không đánh dấu hoàn thành thêm task; không commit/push Git.

---

## 1. Tổng hợp Số liệu Kiểm kê

| Hạng mục | Số lượng | Chi tiết |
| :--- | :---: | :--- |
| **Tổng số file Markdown đã kiểm tra trong repository** | **`29`** | Gồm `3` file gốc (`AGENTS.md`, `TASKS.md`, `README.md`), `13` file trong `docs/`, `7` file trong `docs/decisions/`, `4` file trong `.agents/rules/`, `1` file dataset gốc (`data/ASAP_2.0-main/README.md`), `1` file cache tự sinh (`.pytest_cache/README.md`). |
| **Số file đã dịch hoàn chỉnh sang tiếng Việt** | **`26`** | `AGENTS.md`, `TASKS.md`, `13` file `docs/*.md`, `7` file `docs/decisions/*.md`, `4` file `.agents/rules/*.md`. *(Lưu ý: `AGENTS.md` đồng thời được bổ sung quy tắc ngôn ngữ mặc định tiếng Việt theo Mục 7).* |
| **Số file chỉ cần hiệu chỉnh riêng lẻ** | **`0`** | Tất cả `26` file mục tiêu trước đó đều viết bằng tiếng Anh nên đã được dịch đầy đủ trực tiếp tại chỗ (không tạo bản sao trùng lặp). |
| **Số file không dịch / giữ nguyên bản** | **`3`** | Xem bảng giải thích ở Mục 2 bên dưới. |
| **Số báo cáo tạo mới** | **`1`** | `docs/reports/documentation_translation_report.md` (tài liệu này). |

---

## 2. Danh mục Kiểm kê Chi tiết Toàn bộ `29` File Markdown

| STT | Đường dẫn File | Phân loại Ban đầu | Hành động Đã thực hiện | Ghi chú |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `AGENTS.md` | Tiếng Anh | **Đã dịch + bổ sung quy tắc ngôn ngữ** | Bổ sung Mục 2 quy định tiếng Việt là ngôn ngữ mặc định cho tài liệu dự án; giữ nguyên không có YAML frontmatter (`< 24,000` bytes). |
| 2 | `TASKS.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên đúng `6` mục `[x]` (`T0.1`, `T0.2`, `T1.1a`, `T1.1b`, `T1.2a`, `T1.3a`), giữ nguyên toàn bộ `[ ]`, phụ thuộc và `AC-*`. |
| 3 | `docs/00_PROJECT_BRIEF.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên `RQ1`–`RQ5`, `RO1`–`RO6` và toàn bộ số liệu xác minh. |
| 4 | `docs/02_DATASET_AUDIT.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên toàn bộ số liệu thống kê, `essay_id`, `prompt_name`, tên cột. |
| 5 | `docs/03_DATA_DICTIONARY.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên 15 tên cột CSV, giá trị categorical gốc và JSON keys. |
| 6 | `docs/04_DATA_SPLIT_PROTOCOL.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên công thức `base_essay_id`, ID mẫu và assertions. |
| 7 | `docs/05_RUBRIC_SPECIFICATION.md` | Tiếng Anh (chứa nguyên văn rubric & đề bài) | **Đã dịch + Bảo toàn nguyên bản** | Giữ nguyên 100% nguyên văn tiếng Anh của `Holistic Rating Form` (`SCORE OF 6`–`1`) và `7` đề bài `assignment`, bổ sung bản dịch tiếng Việt tham khảo rõ ràng bên dưới. |
| 8 | `docs/06_RESEARCH_PROTOCOL.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên nhãn `VERIFIED`/`PROPOSED`/`UNVERIFIED` và `TV-01`–`TV-09`. |
| 9 | `docs/07_EXPERIMENTAL_PROTOCOL.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên `B0a`, `B0b`, `E1`–`E5`, chỉ số đánh giá và đường dẫn artifact. |
| 10 | `docs/08_SYSTEM_ARCHITECTURE.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên cấu trúc cây thư mục, tên module/class/hàm và sơ đồ Mermaid hợp lệ. |
| 11 | `docs/09_HARDWARE_AND_RUNTIME.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên thông số phần cứng, Docker profiles và biến môi trường. |
| 12 | `docs/10_IMPLEMENTATION_PLAN.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên cấu trúc pha, cổng kiểm soát và bảng rủi ro. |
| 13 | `docs/11_ACCEPTANCE_CRITERIA.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên 18 tiêu chí `AC-01`–`AC-18` và mức độ bắt buộc. |
| 14 | `docs/12_TRACEABILITY_MATRIX.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên `REQ-01`–`REQ-18`, trạng thái thực tế (`IN PROGRESS`, `PARTIAL`, `NOT STARTED`). |
| 15 | `docs/PROGRESS.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên hiện trạng ngày `2026-11-28` và danh sách điểm nghẽn. |
| 16 | `docs/decisions/README.md` | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên tên trạng thái `PROPOSED`, `ACCEPTED`, `SUPERSEDED`, `DEPRECATED`. |
| 17–22 | `docs/decisions/ADR-001` đến `ADR-006` (`6` file) | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên trạng thái **`PROPOSED`** trên toàn bộ 6 file ADR. |
| 23–26 | `.agents/rules/*.md` (`4` file: `research_rules.md`, `data_integrity.md`, `python_standards.md`, `experiment_rules.md`) | Tiếng Anh | **Đã dịch đầy đủ** | Giữ nguyên YAML keys (`trigger`, `globs`, `description`), giá trị `trigger` (`always_on`, `model_decision`, `glob`), giữ nguyên `globs` và mức độ bắt buộc. |
| 27 | `README.md` | Chỉ có 1 dòng tiêu đề `# llm-argument-mining` | **Không cần dịch** | Chỉ chứa tên repository; việc viết `README.md` đầy đủ thuộc tác vụ `T5.3a` (Giai đoạn 5). |
| 28 | `data/ASAP_2.0-main/README.md` | Tiếng Anh (tài liệu gốc dataset) | **Giữ nguyên bản (Không dịch)** | Tài liệu gốc đi kèm kho dữ liệu ASAP 2.0 — bất biến theo quy tắc bảo toàn dữ liệu nguồn. |
| 29 | `.pytest_cache/README.md` | Tiếng Anh (file cache tự sinh) | **Không cần dịch** | File README tự động sinh bởi công cụ `pytest` trong thư mục cache `.pytest_cache/` (đã nằm trong `.gitignore`). |

*(Ngoài ra đã kiểm tra `.github/`, `notebooks/`, `src/`: `.github/` không tồn tại, `notebooks/` và `src/` hiện là thư mục rỗng không chứa file Markdown hay `.ipynb` nào).*

---

## 3. Bảng Thuật ngữ Đã Chuẩn hóa Thống nhất

| Thuật ngữ Tiếng Anh | Bản chuẩn hóa Tiếng Việt trong Hệ thống Tài liệu |
| :--- | :--- |
| Automated Essay Scoring (AES) | Chấm điểm bài luận tự động (Automated Essay Scoring — AES) |
| Source-based AES | Chấm điểm bài luận tự động dựa trên văn bản nguồn (Source-based AES) |
| Argument Mining | Khai phá cấu trúc lập luận (Argument Mining) |
| Claim / Central Claim / Supporting Claims | Luận điểm (Claim) / Luận điểm chính (`central_claim`) / Luận điểm hỗ trợ (`supporting_claims`) |
| Evidence / Source Evidence | Bằng chứng (Evidence) / Bằng chứng từ văn bản nguồn (`source_evidence`) |
| Reasoning / Reasoning Links | Lập luận giải thích (Reasoning) / Liên kết lập luận (`reasoning_links`) |
| Counterargument / Counterclaim & Rebuttal | Luận điểm phản biện (Counterargument / Counterclaim) và bác bỏ phản biện (Rebuttal) |
| Holistic Scoring / Holistic Rating Form | Chấm điểm tổng thể (Holistic Scoring) / Biểu mẫu chấm điểm tổng thể (`Holistic Rating Form`) |
| Analytic Feedback | Phản hồi phân tích (`analytic_feedback`) |
| Data Leakage | Rò rỉ dữ liệu (Data Leakage) |
| Test Quarantine / Holdout Test | Cách ly tập kiểm thử (Test Quarantine) / Tập kiểm thử giữ lại (`test_holdout`) |
| Zero-shot Prompting / Few-shot Prompting | Prompting không ví dụ mẫu (Zero-shot Prompting) / Kỹ thuật prompting với một số ví dụ mẫu (Few-shot Prompting) |
| Anchor Essays | Bài luận mẫu chuẩn (Anchor Essays) |
| Chain-of-Thought (CoT) | Chuỗi suy luận (Chain-of-Thought — CoT) |
| Ablation Study / Ablation Ladder | Thực nghiệm loại bỏ thành phần (Ablation Study) / Thang thực nghiệm loại bỏ thành phần (Ablation Ladder) |
| Quadratic Weighted Kappa (QWK) | Hệ số Kappa có trọng số bậc hai (Quadratic Weighted Kappa — QWK) |
| Exact Accuracy / Adjacent Accuracy | Độ chính xác tuyệt đối (Exact Accuracy) / Độ chính xác liền kề (Adjacent Accuracy) |
| Mean Signed Error (MSE / Bias) | Sai số trung bình có dấu (Mean Signed Error) |
| Standardized Mean Difference (SMD) | Khác biệt trung bình chuẩn hóa (Standardized Mean Difference — SMD) |
| Fairness / Bias Analysis | Phân tích công bằng và thiên vị (Fairness / Bias Analysis) |
| Length Bias / Length Confounding | Thiên vị độ dài (Length Bias) / Nhiễu độ dài (Length Confounding) |
| Source Grounding | Đối chiếu văn bản nguồn (Source Grounding) |
| Structured Output | Đầu ra có cấu trúc (Structured Output) |
| Fallback Parser | Bộ phân tích dự phòng (Fallback Parser) |
| Checkpointing / Resume | Lưu điểm kiểm tra (Checkpointing) / Khôi phục chạy tiếp (Resume) |
| Run Manifest | Hồ sơ lần chạy (`manifest.json`) |
| Inter-Annotator Agreement (IAA) | Độ đồng thuận giữa người gán nhãn (Inter-Annotator Agreement — IAA) |
| Architecture Decision Record (ADR) | Hồ sơ quyết định kiến trúc (Architecture Decision Record — ADR) |
| Acceptance Criteria | Tiêu chí nghiệm thu (Acceptance Criteria) |
| Traceability Matrix | Ma trận truy xuất yêu cầu (Traceability Matrix) |

---

## 4. Các Nội dung Được Giữ nguyên bằng Tiếng Anh

1. **Nguyên bản Rubric & Đề bài Chính thức (`docs/05_RUBRIC_SPECIFICATION.md`)**:
   - Giữ nguyên văn 100% tiếng Anh biểu mẫu `Holistic Rating Form` (`SCORE OF 6` xuống `SCORE OF 1`, bao gồm cả lỗi định dạng/chính tả gốc như `"generally using"`, `"exhibits adequate;"`, `"displays;"`) dưới mục riêng **Nguyên bản tiếng Anh (Official Verbatim — Bất biến)** và bổ sung đầy đủ **Bản dịch tiếng Việt tham khảo**.
   - Giữ nguyên văn 100% tiếng Anh cả `7` chuỗi `assignment` chính thức trích từ CSV kèm bản dịch tiếng Việt tham khảo cho từng đề bài.
2. **Định danh Kỹ thuật & Cấu hình**:
   - Toàn bộ tên file, tên thư mục (`src/core/llm_client.py`, `data/ASAP_2.0-main/`, `outputs/runs/<run_id>/`, v.v.).
   - Toàn bộ `15` tên cột CSV (`essay_id`, `score`, `full_text`, `set`, `pubpriv`, `assignment`, `prompt_name`, `economically_disadvantaged`, `student_disability_status`, `ell_status`, `race_ethnicity`, `gender`, `grade_level`, `essay_word_count`, `task`) và giá trị categorical thực tế (`"Text dependent"`, `"Economically disadvantaged"`, `"NA"`, `"public"`, `"private"`, tên 7 đề bài).
   - Toàn bộ mã định danh bài luận mẫu (`AAAOPP13416000071020`, `AAAOPP13416000168299`, `AAAOPP13416000020506`, v.v.) và nhãn PII (`PROPER_NAME`, `STUDENT_NAME`, `OTHER_PII`, v.v.).
   - Toàn bộ JSON/YAML keys, Pydantic field names (`holistic_score`, `analytic_feedback`, `argument_analysis`, `central_claim`, `source_evidence`, v.v.), biến môi trường (`LLM_PORT`, `LLAMA_CTX_SIZE`, `VLLM_MODEL`, `HF_TOKEN`, v.v.), API endpoints (`GET /health`, `GET /prompts`, `POST /grade`), lệnh CLI/Git/Docker, và tên công nghệ (`FastAPI`, `Pydantic`, `OpenAI SDK`, `vLLM`, `llama.cpp`, `Docker Compose`, `uv`, `pytest`, `Ruff`, `mypy`, `LightGBM`, `Ridge`, `Streamlit`, `Gradio`).
   - Các nhãn tri thức (`VERIFIED`, `PROPOSED`, `UNVERIFIED`) và trạng thái chuẩn (`PROPOSED`, `ACCEPTED`, `IN PROGRESS`, `PARTIAL`, `NOT STARTED`) đi kèm chú giải tiếng Việt.

---

## 5. Các Vấn đề & Mâu thuẫn Kỹ thuật Chưa Giải quyết (Ghi nhận để Con người Quyết định)

Theo đúng nguyên tắc **không tự ý sửa mâu thuẫn nội dung kỹ thuật trong quá trình dịch**, các điểm sau đã được giữ nguyên trong bản dịch và tổng hợp tại đây để chủ dự án xem xét và phê duyệt:

1. **Mâu thuẫn Trình tự `src/core/config.py` (`T1.2c` vs `T3.1a`)**:
   - `TASKS.md` đặt `src/core/config.py` ở Giai đoạn 3 (`T3.1a`, phụ thuộc `T1.2c`), trong khi `docs/10_IMPLEMENTATION_PLAN.md` (Giai đoạn 1), `docs/PROGRESS.md` (Mục 6) và `AC-06` yêu cầu `src/core/config.py` ở Giai đoạn 1 cùng với `src/core/llm_client.py`.
2. **Mâu thuẫn Sơ đồ Gate 1 (`docs/10_IMPLEMENTATION_PLAN.md`)**:
   - Sơ đồ ASCII dòng 13 ghi `Gate 1: Live LLM Ping + OCR Done ─► Phase 2`, trong khi công việc OCR (`T2.1a`–`T2.1b`) nằm ở Giai đoạn 2 và mô tả Điều kiện Thoát Gate 1 ở dòng 25 không bao gồm OCR.
3. **Mâu thuẫn Phạm vi Loại trừ `AAAOPP13416000020506`**:
   - `ADR-003` và `docs/04_DATA_SPLIT_PROTOCOL.md` (§2 Bước 3) loại cả hai dòng của cặp mâu thuẫn nhãn khỏi `train_ml_fit`, `dev_sample` và `anchor_pool` (còn `17,300` bài), trong khi `AGENTS.md` (§5.2), `data_integrity.md`, `TASKS.md` (`T2.2b`), `AC-05` và `docs/04` (§4 mục 6) mới chỉ nêu rõ loại khỏi `dev/anchor pools`.
4. **Không nhất quán Đường dẫn & Kích thước `dev_sample`**:
   - `docs/03_DATA_DICTIONARY.md` (§3.3) ghi `data/processed/splits/dev_sample.csv`; `docs/04_DATA_SPLIT_PROTOCOL.md` (§3.2) ghi `data/processed/dev_sample.csv`; `TASKS.md` (`T2.2c`) ghi `350`–`500` bài thay vì cố định `400` + `100`.
5. **Mơ hồ Nền So sánh `E4`/`E5` & Tách kiến trúc Argument Mining (`ADR-004`)**:
   - `ADR-004` và `docs/07_EXPERIMENTAL_PROTOCOL.md` cho phép `E4`/`E5` chạy trên nền `E3` (*hoặc `E2` nếu giới hạn ngữ cảnh*), nhưng tập anchor chỉ có `score` tổng thể mà không có nhãn vàng CoT/Argument Mining; cần con người chốt nền `E2` hay `E3` và tách rõ module `argument_mining/` khỏi `scoring/`.
6. **Sai sót Kỹ thuật `httpx` trong `ADR-006` & Rủi ro Xung đột `src/data/` ↔ `./data/`**:
   - `ADR-006` ghi cần thêm `httpx` vào `pyproject.toml`, thực tế `fastapi 0.165.0` và `openai 3.59.0` đã dùng `httpx2 2.16.2` (`TestClient` hoạt động không cần cài `httpx`).
   - Cấu trúc đề xuất `src/data/` trong `docs/08_SYSTEM_ARCHITECTURE.md` có nguy cơ xung đột namespace với thư mục `./data/` ở gốc khi `pyproject.toml` chưa có `[build-system]` và dùng `pythonpath = ["src"]`.
7. **Ánh xạ `AC-*` Chưa khớp trong `TASKS.md` & Thiếu Chi tiết Tiền điều kiện Giai đoạn 1–2**:
   - `T0.3` trỏ tới `AC-02`, `T1.3c` trỏ tới `AC-15` (công bằng mô hình chưa có ở Giai đoạn 1), `T2.2a` trỏ tới `AC-03`, `T2.2c` trỏ tới `AC-18`; `.env.example` thiếu biến phía client (`LLM_BASE_URL`, `LLM_MODEL`, v.v.); `ADR-002` chưa chốt một công cụ OCR cụ thể (VLM hay Tesseract) và chưa quy định việc đưa `source_texts.json`/`rubric.json` đã xác minh vào Git hay không (vì `.gitignore` đang chặn toàn bộ `data/`).
8. **Trạng thái `ADR-001` đến `ADR-006`**: Toàn bộ 6 ADR vẫn đang ở trạng thái **`PROPOSED`**, chờ con người phê duyệt/hiệu chỉnh trước khi triển khai Giai đoạn 1–2.
