# AGENTS.md — Quy tắc Quản trị Bắt buộc cho Dự án ASAP 2.0 LLM-AES

## 1. Định danh Dự án

- **Dự án**: `llm-argument-mining` (v0.1.0, giấy phép MIT License, Bản quyền 2026 Nguyen Duc Vinh)
- **Mục tiêu**: Chấm điểm bài luận tự động dựa trên văn bản nguồn (Source-based Automated Essay Scoring — AES) kết hợp Khai phá cấu trúc lập luận (Argument Mining) có cấu trúc và Phân tích công bằng (Fairness Analysis) bằng Mô hình Ngôn ngữ Nhỏ/Lớn (SLM/LLM) trên bộ dữ liệu **ASAP 2.0** (thang điểm tổng thể `1`–`6`), theo kiến trúc **Local-first Inference** (Ollama mặc định → `llama.cpp` → `vLLM` → OpenAI-compatible remote API).
- **Môi trường & Chuỗi công cụ**: Python `>=3.13.5` (`.python-version`: `3.13.5`, áp dụng nếu tương thích với các dependencies), quản lý qua `uv`, cấu hình trong `pyproject.toml` với namespace gói `src/llm_aes/`.

## 2. Quy tắc Ngôn ngữ Mặc định

- **Quy tắc bắt buộc**: Tiếng Việt là ngôn ngữ mặc định cho toàn bộ tài liệu dự án được tạo mới hoặc cập nhật. Giữ nguyên các định danh kỹ thuật và thuật ngữ tiếng Anh cần thiết.
- Ở lần xuất hiện đầu tiên của một thuật ngữ chuyên ngành mới trong tài liệu, NÊN trình bày bản dịch tiếng Việt kèm thuật ngữ tiếng Anh trong ngoặc đơn; TUYỆT ĐỐI KHÔNG dịch tên file, tên thư mục, định danh mã nguồn, tên cột dữ liệu, giá trị categorical gốc, JSON/YAML keys, tên biến môi trường, lệnh CLI, endpoint API, hay tên thư viện/công cụ.

## 3. Hệ thống Tài liệu Nguồn Tin cậy (Source-of-Truth)

Mọi AI coding agent BẮT BUỘC phải tham chiếu các tài liệu chính thức liên quan trước khi đề xuất, chỉnh sửa hoặc báo cáo về mã nguồn, dữ liệu hoặc thực nghiệm:

| Lĩnh vực | Tài liệu Chính thức |
| :--- | :--- |
| Danh sách Công việc & Trạng thái | [TASKS.md](TASKS.md), [docs/PROGRESS.md](docs/PROGRESS.md) |
| Phạm vi Nghiên cứu & Câu hỏi Nghiên cứu (`RQ`) | [docs/00_PROJECT_BRIEF.md](docs/00_PROJECT_BRIEF.md), [docs/06_RESEARCH_PROTOCOL.md](docs/06_RESEARCH_PROTOCOL.md) |
| Rubric Chính thức & Đề bài | [docs/05_RUBRIC_SPECIFICATION.md](docs/05_RUBRIC_SPECIFICATION.md) |
| Kiểm toán Dữ liệu, Schema & Phân vùng Chính thức | [docs/02_DATASET_AUDIT.md](docs/02_DATASET_AUDIT.md), [docs/03_DATA_DICTIONARY.md](docs/03_DATA_DICTIONARY.md), [docs/04_DATA_SPLIT_PROTOCOL.md](docs/04_DATA_SPLIT_PROTOCOL.md) |
| Thiết kế Thực nghiệm & Chỉ số Đánh giá | [docs/07_EXPERIMENTAL_PROTOCOL.md](docs/07_EXPERIMENTAL_PROTOCOL.md) |
| Kiến trúc Hệ thống & Hạ tầng Chạy | [docs/08_SYSTEM_ARCHITECTURE.md](docs/08_SYSTEM_ARCHITECTURE.md), [docs/09_HARDWARE_AND_RUNTIME.md](docs/09_HARDWARE_AND_RUNTIME.md), [docs/10_IMPLEMENTATION_PLAN.md](docs/10_IMPLEMENTATION_PLAN.md) |
| Tiêu chí Nghiệm thu & Truy xuất Yêu cầu | [docs/11_ACCEPTANCE_CRITERIA.md](docs/11_ACCEPTANCE_CRITERIA.md), [docs/12_TRACEABILITY_MATRIX.md](docs/12_TRACEABILITY_MATRIX.md) |
| Hồ sơ Quyết định Kiến trúc (`ADR`) | [docs/decisions/README.md](docs/decisions/README.md) (`ADR-001` đến `ADR-007`) |
| Quy tắc Kích hoạt trong Workspace | `.agents/rules/research_rules.md`, `data_integrity.md`, `python_standards.md`, `experiment_rules.md` |

## 4. Quy tắc Liêm chính Nghiên cứu (Không được phép nhân nhượng)

1. **Không bịa đặt số liệu (Zero Fabrication)**: TUYỆT ĐỐI KHÔNG tự bịa thống kê dữ liệu, điểm số QWK/chỉ số đánh giá, tiêu chí rubric, đầu ra của mô hình hay trích dẫn tài liệu. Chỉ BẮT BUỘC báo cáo đúng nội dung file hoặc kết quả lệnh đã kiểm chứng trực tiếp.
2. **Gán nhãn Tri thức (Epistemic Labeling)**: PHẢI phân tách rõ các thông tin **`VERIFIED`** (Đã xác minh), **`PROPOSED`** (Phương pháp/thiết kế đề xuất) và **`UNVERIFIED`** (Chưa xác minh). Mọi nhận định chưa được kiểm chứng PHẢI gắn nhãn `UNVERIFIED`.
3. **Bảo toàn Nguyên bản Rubric Chính thức**: Biểu mẫu chấm điểm chính thức trong `data/ASAP_2.0-main/asap_scoring_rubric.docx` (`Holistic Rating Form`) là chuẩn mực gốc bất biến. Phân tích rubric có cấu trúc 5 khía cạnh (`Structured Analytic Evaluation`) hoặc trường khai phá cấu trúc lập luận (`Argument Mining`) đề xuất PHẢI được gắn nhãn rõ là phương pháp đề xuất; TUYỆT ĐỐI KHÔNG tự tạo điểm số thành phần (`numeric subscores`) khi không có ground-truth tương ứng.
4. **Thực nghiệm Có kiểm soát (Controlled Experimentation)**: Mọi lần chạy thực nghiệm (`B0a`, `B0b`, `E1`–`E5`) BẮT BUỘC cô lập đúng biến mục tiêu, sử dụng giải mã tất định (`temperature=0`, `top_p=1.0` nếu backend hỗ trợ), ghi lại hồ sơ lần chạy (`outputs/runs/<run_id>/manifest.json` kèm `llm_provider`, `model_id`, `quantization`, `context_length`, `inference_config`), giới hạn tối đa `2` lần retry khi parse JSON lỗi (nếu vẫn thất bại đặt `holistic_score = null`, giữ `parse_status = "failed"`, ghi `failures.jsonl`, KHÔNG thay bằng median score của Official Train), báo cáo `scoring_success_rate` cùng `failure_rate`, và TUYỆT ĐỐI KHÔNG âm thầm loại bỏ các dự đoán lỗi khỏi chỉ số đánh giá hay báo cáo.
5. **Tôn trọng Quy trình Phê duyệt**: TUYỆT ĐỐI KHÔNG coi các ADR đang ở trạng thái `PROPOSED` (`ADR-001`–`ADR-007`) là `ACCEPTED` khi chưa có phê duyệt rõ ràng từ con người.

## 5. Quy tắc Bảo toàn Dataset ASAP 2.0 & Phòng chống Rò rỉ (Không được phép nhân nhượng)

1. **Bảo toàn Dữ liệu Gốc (Zero Mutation)**: TUYỆT ĐỐI KHÔNG sửa đổi CSV, PDF, DOCX gốc trong `data/ASAP_2.0-main/`; KHÔNG tự ý sửa `score`, thêm/xóa bản ghi (giữ nguyên `17,307` Official Train, `2,257` Official Public Validation, `5,164` Official Private Test), KHÔNG tự ý thay đổi metadata hay tự tạo lại train/test split; giữ nguyên `set` và `pubpriv`.
2. **Sử dụng Đúng 3 Phân vùng Chính thức**:
   - **Official Train (`17,307` dòng, `set="train"`)**: Xây dựng baseline ML và lựa chọn Anchor Essays (`{2, 4, 6}`, riêng `"A Cowboy Who Rode the Waves"` dùng score `5`).
   - **Official Public Validation (`2,257` dòng, `set="test"`, `pubpriv="public"`)**: Phát triển, pilot SLM và điều chỉnh phương pháp.
   - **Official Private Test (`5,164` dòng, `set="test"`, `pubpriv="private"`)**: **Cách ly Tuyệt đối (Hard Quarantine)** — CHỈ dùng cho đánh giá cuối cùng; TUYỆT ĐỐI KHÔNG dùng để tối ưu prompt, chọn anchor hay tinh chỉnh siêu tham số.
3. **Bất thường Dữ liệu & Chọn Anchor Tái lập**: Mọi bất thường đã xác minh (`2` cặp trùng `_cleaned` xuyên tập, `4` cặp trùng trong train gồm ca mâu thuẫn nhãn `AAAOPP13416000020506`, `28` dòng `assignment="NA"`, `289` dòng `essay_word_count` lệch) chỉ được ghi nhận/báo cáo và đánh giá độ nhạy, KHÔNG xóa khỏi dataset. Tuy nhiên khi tuyển chọn **Anchor Essays** từ Official Train (có `seed` và danh sách ID tái lập), PHẢI loại các ID bất thường đó khỏi tập ứng viên tuyển chọn anchor để bảo toàn chất lượng ví dụ Few-shot. Xem [docs/04_DATA_SPLIT_PROTOCOL.md](docs/04_DATA_SPLIT_PROTOCOL.md).
4. **Thông tin Nhân khẩu học Chỉ dùng cho Đánh giá (Evaluation-Only)**: `economically_disadvantaged`, `student_disability_status`, `ell_status`, `race_ethnicity`, `gender` và `grade_level` (cùng `set` và `pubpriv`) TUYỆT ĐỐI KHÔNG ĐƯỢC đưa vào prompt của LLM hay đặc trưng của mô hình ML.
5. **Tính toàn vẹn Số từ & Bảo toàn Bài viết Học sinh**: Luôn dùng số từ tính từ văn bản bài luận (`computed_word_count`) thay vì cột `essay_word_count` thô; TUYỆT ĐỐI KHÔNG sửa lỗi chính tả, ngữ pháp, dấu câu hay làm thay đổi nội dung bài viết học sinh (khi truyền vào prompt, chỉ cắt bỏ khoảng trắng đệm thừa ở cuối bài bằng `rstrip` để tránh tràn ngữ cảnh).
6. **Cổng Kiểm soát PDF Dạng Ảnh (Image-Only PDF Gate)**: Năm trên bảy file PDF văn bản nguồn (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`, bao phủ `100%` bài luận Public Validation & Private Test) là file PDF chỉ chứa ảnh (gồm `6` trang `52–55 PPI` phải đánh dấu riêng). `PyMuPDF` trích xuất text trước và `Tesseract OCR` (dependency hệ thống của Giai đoạn 2, không tự cài đặt khi chưa được phép) xử lý các trang ảnh kèm tiền xử lý (`upscale`, `deskew`, `contrast enhancement` — không coi `upscale` là khôi phục thông tin bị mất). TUYỆT ĐỐI KHÔNG ĐƯỢC chạy `E2`–`E5` trước khi hoàn tất trích xuất và xác minh 100% bởi con người (`ADR-002`).

## 6. Chuẩn Mã nguồn & Kho lưu trữ

1. **Môi trường & Cấu trúc Gói**: Sử dụng `.venv/bin/python` hoặc `uv run` với Python `>=3.13.5`. Quản lý thư viện duy nhất qua `pyproject.toml` và `uv.lock`, tổ chức mã nguồn trong `src/llm_aes/`.
2. **Cổng Kiểm tra Chất lượng Tĩnh**: Toàn bộ mã nguồn trong `src/` và `tests/` PHẢI vượt qua:
   - `uv run ruff check .` và `uv run ruff format --check .`
   - `uv run mypy` (`strict = true` trên `src`)
   - `uv run pytest` (bao gồm mocked unit tests độc lập với LLM server)
3. **Hợp đồng Dữ liệu & Kiến trúc LLM**: Dùng Pydantic v2 cho cấu hình (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), đầu ra có cấu trúc và API payloads. Giữ LLM client độc lập với nhà cung cấp/backend (`Ollama`, `llama.cpp`, `vLLM`, OpenAI-compatible remote API); không hardcode tên model; không tự động tải model lớn; không yêu cầu GPU khi chạy CPU.
4. **Bảo mật Bí mật & Vệ sinh Artifact**: TUYỆT ĐỐI KHÔNG commit `.env`, API keys, `HF_TOKEN`, dữ liệu gốc `data/ASAP_2.0-main/`, PDF nguồn, trọng số `models/` hay các kết quả chạy lớn trong `outputs/`. Được phép đưa `data/processed/source_texts.json` và `data/processed/rubric.json` đã xác minh vào Git qua ngoại lệ `.gitignore` (`ADR-002`). TUYỆT ĐỐI KHÔNG in giá trị bí mật trong `.env` ra log hoặc phản hồi.
5. **Chính sách Bảo tồn Tài liệu**: TUYỆT ĐỐI KHÔNG xóa `TASKS.md` hoặc ghi đè tài liệu hiện có mà chưa đọc và hợp nhất các quyết định hợp lệ trước đó.

## 7. Hoàn thành Tác vụ & Đồng bộ Tài liệu

1. Một ô kiểm `[x]` trong `TASKS.md` CHỈ ĐƯỢC phép đánh dấu hoàn thành sau khi mã nguồn/tài liệu đã tồn tại VÀ các kiểm tra/test xác minh đạt yêu cầu với bằng chứng quan sát được.
2. Mọi thay đổi về kiến trúc, quy trình dữ liệu, prompt, schema hoặc thư viện phụ thuộc đều BẮT BUỘC cập nhật [docs/PROGRESS.md](docs/PROGRESS.md), [docs/12_TRACEABILITY_MATRIX.md](docs/12_TRACEABILITY_MATRIX.md), và bổ sung hoặc cập nhật ADR tương ứng trong `docs/decisions/`.
