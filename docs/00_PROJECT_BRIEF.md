# 00 — Tóm tắt Dự án: Chấm điểm Bài luận Tự động (AES) & Khai phá Cấu trúc Lập luận trên ASAP 2.0 bằng SLM/LLM

> **Trạng thái Tài liệu**: Định nghĩa Phạm vi Chính thức (Đồng bộ Thiết kế Ngày 2026-11-28)  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [TASKS.md](../TASKS.md) | [02_DATASET_AUDIT.md](02_DATASET_AUDIT.md) | [05_RUBRIC_SPECIFICATION.md](05_RUBRIC_SPECIFICATION.md) | [06_RESEARCH_PROTOCOL.md](06_RESEARCH_PROTOCOL.md) | [07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md) | [08_SYSTEM_ARCHITECTURE.md](08_SYSTEM_ARCHITECTURE.md)

---

## 1. Bài toán Nghiên cứu

Chấm điểm bài luận tự động dựa trên văn bản nguồn (Source-based Automated Essay Scoring — AES) cho bài viết nghị luận và giải thích đặt ra ba thách thức gắn chặt với nhau mà các mô hình hồi quy đặc trưng bề mặt truyền thống và các bộ chấm điểm nơ-ron hộp đen không giải quyết đồng thời được:

1. **Đối chiếu Văn bản Nguồn (Source Grounding)**: Toàn bộ `24,728` bài luận đã xác minh trong kho ngữ liệu **ASAP 2.0** (`task = "Text dependent"`) đều yêu cầu học sinh đọc một hoặc nhiều đoạn văn bản nguồn và tích hợp bằng chứng chính xác vào lập luận của mình. Việc chấm điểm mà không có văn bản nguồn không thể kiểm chứng tính trung thực sự kiện, độ chính xác trích dẫn hay tình trạng phụ thuộc quá mức vào một nguồn.
2. **Tính hợp lệ Cấu trúc (Construct Validity) so với Đường tắt Độ dài**: Trong tập dữ liệu ASAP 2.0, số từ của bài luận tương quan rất mạnh với điểm tổng thể của người chấm (**Pearson `r = 0.6900`** trên Official Train, **`r = 0.7402`** trên Official Public Validation, và **`r = 0.7561`** trên Official Private Test). Các mô hình thiếu phân tích cấu trúc lập luận tường minh có nguy cơ thưởng điểm cho sự dài dòng ("thiên vị độ dài" — Length Bias) hoặc các đoạn sao chép từ văn bản nguồn thay vì chất lượng lập luận giải thích.
3. **Tính giải thích, Hiệu chuẩn & Công bằng (Interpretability, Calibration & Fairness)**: Điểm số nguyên tổng thể (`1`–`6`) đơn thuần không cung cấp phản hồi chẩn đoán cho giảng viên và học sinh, trong khi sự chênh lệch theo nhóm nhân khẩu học quan sát thấy ở điểm người chấm và sai số mô hình giữa các nhóm trạng thái tiếng Anh (`ell_status`), hoàn cảnh kinh tế, khuyết tật, giới tính, chủng tộc/dân tộc và khối lớp đòi hỏi kiểm toán công bằng có hệ thống.

Dự án này áp dụng **kiến trúc suy luận Local-first (`Ollama` mặc định cho SLM cục bộ → `llama.cpp` GGUF → `vLLM` mở rộng GPU → OpenAI-compatible remote API)**, khảo sát xem các Mô hình Ngôn ngữ Nhỏ/Lớn (SLM/LLM) phục vụ đầu ra có cấu trúc (Structured Output) — khi được kết hợp với **văn bản nguồn đã xác minh**, **các bài luận mẫu chuẩn (`{2, 4, 6}`, riêng Cowboy dùng `5`) chọn tái lập từ Official Train**, **phân rã phân tích theo rubric 5 khía cạnh**, và **Khai phá cấu trúc lập luận (Argument Mining) tường minh** — có cải thiện mức độ đồng thuận chấm điểm (QWK), giảm phụ thuộc đường tắt độ dài và tạo ra phản hồi chẩn đoán trung thực, giải thích được so với các mô hình cơ sở Học máy (ML) truyền thống hay không.

---

## 2. Các Câu hỏi Nghiên cứu (`RQ`)

| Mã | Câu hỏi Nghiên cứu | So sánh Thực nghiệm Chính |
| :--- | :--- | :--- |
| **RQ1** | Các SLM/LLM theo chế độ Zero-shot và Few-shot đạt hiệu năng như thế nào trong bài toán Source-based AES trên ASAP 2.0 so với các mô hình cơ sở ML truyền thống dựa trên từ vựng/độ dài (`TF-IDF + computed_word_count` với Ridge/LightGBM)? | `B0a`, `B0b` so với `E1`, `E2`, `E3` |
| **RQ2** | Việc cung cấp văn bản nguồn đã xác minh (`E2`) và các bài mẫu chuẩn đã hiệu chuẩn (`E3`) có cải thiện đáng kể QWK và giảm lỗi bịa đặt/đối chiếu nguồn so với chấm điểm Zero-shot chỉ có rubric (`E1`) hay không? | `E1` → `E2` → `E3` |
| **RQ3** | Việc thực hiện **Structured Analytic Evaluation 5 khía cạnh (`E4`, không tạo numeric subscores và không yêu cầu hidden Chain-of-Thought)** và **Structured Argument Mining tường minh (`E5`: trích xuất `Claim`, `Evidence`, `Reasoning`, `Counterargument`)** theo chuỗi tăng dần tuyến tính `E3 → E4 → E5` có cải thiện độ chính xác chấm điểm tổng thể/QWK và hiệu chuẩn vượt trội hơn hay không, đồng thời các cấu trúc lập luận trích xuất có hợp lệ và trung thực hay không? | `E3` → `E4` → `E5` + Kiểm toán Lập luận |
| **RQ4** | Độ chính xác chấm điểm, hiệu chuẩn điểm số và thiên vị sai số thay đổi như thế nào trên **các mức điểm cực biên hiếm (`1`, `6`)**, **độ dài bài viết**, **đề bài/khối lớp**, và **các phân nhóm nhân khẩu học** (`ell_status`, `economically_disadvantaged`, `student_disability_status`, `gender`, `race_ethnicity`)? | Phân tích Phân nhóm & Phần dư (`E1`–`E5`, `B0b`) |
| **RQ5** | Đâu là **sự đánh đổi thực tế giữa `QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency` và tài nguyên phần cứng (`RAM/VRAM`)** giữa các kích thước SLM cục bộ (`Ollama`/`llama.cpp`), các mức lượng tử hóa và LLM mở rộng trên `vLLM`/API từ xa khi chạy Pilot trên `Official Public Validation`? | Pilot Benchmark đa kích thước/lượng tử hóa & Profiling |

---

## 3. Các Mục tiêu Nghiên cứu (`RO`)

- **RO1 (Bảo toàn Dataset ASAP 2.0 & Chuẩn bị Ngữ liệu Nguồn)**: Sử dụng nguyên vẹn 3 phân vùng chính thức (**Official Train `17,307`**, **Official Public Validation `2,257`**, **Official Private Test `5,164`**), không xóa/sửa dữ liệu gốc; hoàn thiện trích xuất `PyMuPDF` (trích text trước) + `Tesseract OCR` (dependency hệ thống của Giai đoạn 2 cho `14` trang ảnh, hỗ trợ `upscale`, `deskew`, `contrast enhancement` — không coi `upscale` là khôi phục thông tin bị mất, đánh dấu riêng `6` trang `52–55 PPI`) và xác minh 100% bởi con người cho `5/7` file PDF chỉ ảnh (`ADR-002`), lưu `source_texts.json` và `rubric.json` trong Git.
- **RO2 (Kiến trúc Module Tách lớp & Thang Thực nghiệm `E1`–`E5`)**: Tổ chức mã nguồn theo gói `src/llm_aes/` tách riêng `argument_mining/` và `scoring/`, thiết kế schema Pydantic v2 và chuỗi thực nghiệm tăng dần `E1 → E2 → E3 → E4 (Structured Analytic Evaluation 5 khía cạnh) → E5 (Structured Argument Mining)` bám sát nguyên văn `Holistic Rating Form` (không tạo numeric subscores).
- **RO3 (Kiến trúc Suy luận Local-first Độc lập Backend)**: Xây dựng LLM client độc lập với nhà cung cấp/backend (`Ollama` mặc định → `llama.cpp` → `vLLM` → OpenAI-compatible remote API) dùng OpenAI SDK, cấu hình qua `.env` (`LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), chạy bất đồng bộ có checkpoint JSONL/resume, `failures.jsonl` (`ADR-005`) và `manifest.json` đầy đủ, kèm mocked tests độc lập.
- **RO4 (Pilot Chọn Model & Đánh giá Thống kê Nghiêm ngặt)**: Pilot SLM local trên `Official Public Validation` (`2,257`) để chốt mô hình chính theo 6 tiêu chí (`QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency`, tài nguyên phần cứng — không dùng Private Test để chọn model), rồi đánh giá khóa `E1`–`E5` và `B0a`/`B0b` trên `Official Private Test` (`5,164`) với QWK, Bootstrap 95% và kiểm định Holm–Bonferroni.
- **RO5 (Kiểm toán Tính hợp lệ Lập luận & Công bằng Nhân khẩu học)**: Đánh giá đối chiếu nguồn tự động (`argument_mining/verifier.py`) + quy trình đánh giá độc lập với người thẩm định thứ hai trên tập bài mẫu `100`–`150` bài (`T4.4a`: `PENDING PILOT`, không chặn Giai đoạn 1–3) và định lượng thiên vị phân nhóm nhân khẩu học cũng như nhiễu độ dài.
- **RO6 (API FastAPI & Giao diện Demo/Nghiên cứu Streamlit)**: Đóng gói pipeline vào dịch vụ REST FastAPI và giao diện web **Streamlit** (`ui/app.py`).

---

## 4. Đóng góp Đề xuất (`PROPOSED`)

1. **Kiểm toán Thực nghiệm Bảo toàn Dataset ASAP 2.0**: Xác minh sai lệch `24,728` so với `24,278`, `2` cặp `_cleaned` trùng xuyên tập, `4` cặp trùng trong train (gồm `AAAOPP13416000020506`), `289` dòng `essay_word_count` sai lệch và tình trạng chỉ chứa ảnh của toàn bộ 5 file PDF tập validation/test mà vẫn giữ nguyên 100% phân vùng chính thức `17,307 / 2,257 / 5,164`.
2. **Kiến trúc Local-first SLM & Thực nghiệm Tuyến tính `E1`–`E5` Tách Module**: Tách biệt hoàn toàn `argument_mining/` và `scoring/`, cho phép kiểm thử SLM trên máy cục bộ trước khi chọn lọc mô hình cho thực nghiệm chính thức trên bằng chứng benchmark định lượng.
3. **Schema AES Diễn giải được & Bám sát Nguồn**: Đầu ra JSON có cấu trúc liên kết điểm tổng thể với 5 khía cạnh chính thức của rubric và các thành phần lập luận trích xuất mà không làm thay đổi văn bản gốc của học sinh.
4. **Đối chuẩn Công bằng & Thiên vị Độ dài**: So sánh có hệ thống sai số thiên vị theo nhóm nhân khẩu học và phần dư độ dài giữa hồi quy truyền thống TF-IDF/LightGBM với các bộ chấm điểm SLM/LLM có cấu trúc.

---

## 5. Phạm vi & Hạn chế Tường minh

### Trong Phạm vi
- Mô hình SLM/LLM suy luận qua giao diện độc lập backend (`Ollama`, `llama.cpp`, `vLLM`, OpenAI-compatible remote API).
- Các mô hình cơ sở học có giám sát truyền thống (`Ridge`, `LightGBM`) sử dụng TF-IDF và `computed_word_count`.
- Toàn bộ `24,728` bài luận ASAP 2.0 theo đúng 3 phân vùng chính thức `17,307 / 2,257 / 5,164` (`6th`, `8th`, `9th`, `10th` grade).
- Prompting, giải mã JSON có cấu trúc, suy luận theo lô có checkpoint, đánh giá thống kê/công bằng, dịch vụ FastAPI và giao diện Streamlit.

### Ngoài Phạm vi / Hạn chế Tường minh
- **Không Fine-tuning có giám sát (SFT) / RLHF** trong nghiên cứu chính.
- **Không có Nhãn Vàng cho Argument Mining**: ASAP 2.0 chỉ cung cấp một nhãn số nguyên `score` (`1`–`6`) cho mỗi bài luận — không có nhãn đoạn văn bản của con người cho luận điểm/bằng chứng/lập luận (`PROPOSED`; đánh giá qua kiểm tra đối chiếu nguồn tự động và tiểu mẫu kiểm toán bởi con người `100`–`150` bài).
- **Không Chuyển giao Đa khối lớp trong cùng Đề bài**: Mỗi đề bài ánh xạ 1-1 tới một `grade_level` duy nhất.
- **Không Có `FL1`/`FL2` trong Public Validation & Private Test**: Hai đề bài `Car-free cities` và `Does the electoral college work?` (`4,005` dòng) chỉ xuất hiện trong `Official Train`.
- **Giới hạn Phần cứng Cục bộ**: Máy trạm cục bộ (`GeForce 840M`, `2,048 MiB` VRAM, CC `5.0`, `7.7 GiB` RAM) phù hợp phát triển và thử nghiệm SLM cục bộ qua `Ollama`/`llama.cpp`; việc chốt mô hình cho thực nghiệm chính thức trên `5,164` bài Private Test phụ thuộc kết quả Pilot benchmark và hạ tầng khả dụng.

---

## 6. Tóm tắt Hiện trạng Repository Đã Xác minh (`2026-11-28`)

- **Mã nguồn đã triển khai**: `main.py` chỉ gồm đoạn mẫu `uv` 6 dòng. `src/` và `notebooks/` đang rỗng. `tests/` và `ui/` chưa tồn tại.
- **Hạ tầng hiện có**: `pyproject.toml` (`fastapi`, `openai`, `pydantic`, `ruff`, `mypy`, `pytest`), `uv.lock`, `.python-version` (`3.13.5`), `.venv/` (`Python 3.13.5`), `docker-compose.yml`, `.env.example`, và `data/ASAP_2.0-main/`.
- **Trạng thái**: Dự án đang ở **Giai đoạn 0 (Hoàn tất Kiểm toán & Đồng bộ Tài liệu)**; toàn bộ `ADR-001`–`ADR-007` giữ trạng thái `PROPOSED` chờ xác nhận cuối cùng trước khi bắt đầu Giai đoạn 1 ([docs/PROGRESS.md](PROGRESS.md)).
