# Báo cáo Kiểm định Tính nhất quán & Đề xuất Giải quyết Mâu thuẫn Tài liệu Trước Triển khai

> **Ngày kiểm định**: `2026-11-28`  
> **Vai trò thực hiện**: Senior Software Architect, NLP Research Engineer & Research Methodology Reviewer  
> **Trạng thái**: `PROPOSED` — Báo cáo phân tích & đề xuất chờ con người rà soát và phê duyệt  
> **Phạm vi Ràng buộc**: Chỉ kiểm định và lập báo cáo đề xuất; KHÔNG chỉnh sửa mã nguồn, `pyproject.toml`, `uv.lock`, `.gitignore`, `.env*`, dữ liệu gốc hay các tài liệu hiện có; KHÔNG tự ý chuyển trạng thái `ADR-001`–`ADR-006` sang `ACCEPTED`.  
> **Quy ước Nhãn Tri thức**: **`VERIFIED`** (Đã xác minh trực tiếp từ file/dữ liệu/lệnh), **`PROPOSED`** (Phương án thiết kế/giải quyết đề xuất), **`UNVERIFIED`** (Chưa thể xác minh từ hiện trạng cục bộ).

---

## 1. Bảng Tóm tắt 8 Vấn đề Kiểm định

| Issue | Severity | Proposed Resolution | Human Approval |
|---|---|---|---|
| **ISSUE 1: Vị trí triển khai `config.py`** | **High** | Đưa `src/core/config.py` lên Giai đoạn 1 (`T1.2c`) trước `llm_client.py` (`T1.2d`), bổ sung phụ thuộc `T1.1c` (`pydantic-settings`) + `.env.example`, và tách `T1.2b` phụ thuộc `T1.1d` (`.gitignore` bỏ qua `models/`). | Xác nhận cập nhật đồ thị phụ thuộc Giai đoạn 1–3 trong `TASKS.md` & `docs/10`. |
| **ISSUE 2: Gate 1 và OCR** | **High** | Xóa `+ OCR Done` khỏi Gate 1 trong sơ đồ `docs/10_IMPLEMENTATION_PLAN.md`; giữ OCR + xác minh thủ công 100% ở Giai đoạn 2 (`Gate 2`), và tách trích xuất `rubric.json` chạy độc lập với OCR. | Xác nhận điều kiện thoát Gate 1 (cho phép mocked unit test nếu GPU từ xa chưa nối lúc sang Phase 2) và Gate 2. |
| **ISSUE 3: `essay_id` `AAAOPP13416000020506`** | **High** | Loại bỏ **CẢ HAI** bản ghi (`...020506` điểm `3` và `...020506_cleaned` điểm `2`) khỏi toàn bộ `train_ml_fit`, `dev_sample` và `anchor_pool` (còn `17,300` bài train sạch), không sửa CSV gốc, đồng bộ trên mọi tài liệu và kiểm khẳng trong `tests/test_splits.py`. | Phê duyệt phương án loại khỏi cả `train_ml_fit` (theo `ADR-003`) và đồng bộ `AGENTS.md` / `TASKS.md` / `AC-05`. |
| **ISSUE 4: Chuẩn hóa `dev_sample` & `anchor_pool`** | **Medium** | Thống nhất thư mục đích `data/processed/splits/`, tách `dev_5prompt.csv` (`n=400`) + `dev_fl2prompt.csv` (`n=100`), `RANDOM_SEED=42`, rút `anchor_pool` trước để tách biệt tuyệt đối trên `base_essay_id`, và chốt bộ điểm anchor + quy tắc tie-break. | **Bắt buộc chọn**: Bộ điểm anchor `{2, 4, 5}` đồng nhất cả 7 đề bài hay `{2, 4, 6}` kèm dự phòng điểm `5` cho `"A Cowboy Who Rode the Waves"`. |
| **ISSUE 5: Nền `E4`/`E5` & Kiến trúc Argument Mining** | **Critical** | Áp dụng đồ thị ablation phân nhánh sạch (`E1 → E2 → E3` cho Nguồn & Anchor; `E2 → E4 → E5` cho Analytic CoT 5 khía cạnh & Argument Mining, tránh lỗi lệch schema anchor không có nhãn vàng CoT/AM) và tách rõ module `argument_mining/`, `scoring/`, `evaluation/`. | **Bắt buộc chọn**: Nền `E4`/`E5` nhánh `E2` (khuyến nghị) hay tuyến tính `E3` (`ctx >= 16,384`); xác nhận tách module `argument_mining/`. |
| **ISSUE 6: `httpx`, `httpx2` & Namespace `src/data/`** | **Critical** | Bỏ yêu cầu cài `httpx` thừa khỏi `ADR-006` (đã có `httpx2==2.16.2` từ `openai==3.59.0`, `TestClient` hoạt động sẵn); đổi sang gói cài đặt chuẩn `src/llm_aes/` + `[build-system]` trong `pyproject.toml` để triệt tiêu xung đột namespace `./data/` ↔ `src/data/`. | Phê duyệt cấu trúc package `src/llm_aes/` (hoặc lập `ADR-007`) và xác nhận không thêm `httpx` dư thừa. |
| **ISSUE 7: Acceptance Criteria, Prerequisites, `.env`, OCR & Git** | **High** | Sửa toàn bộ ánh xạ `AC-*` sai trong `TASKS.md`, bổ sung `pytest-asyncio`/tokenizer/`mypy` stubs/tách group `ui`, thêm biến client vào `.env.example`, chọn OCR Kết hợp (VLM + Tesseract diff + soát tay 100%) và ngoại lệ `.gitignore` cho `source_texts.json`/`rubric.json`. | **Bắt buộc chọn**: Công cụ OCR (`Hybrid VLM+Tesseract` vs `Tesseract` thuần), quy tắc track Git `source_texts.json`/`rubric.json`, và UI `Streamlit` vs `Gradio`. |
| **ISSUE 8: Trạng thái `ADR-001` đến `ADR-006`** | **Governance** | Giữ nguyên 100% trạng thái `PROPOSED` cho cả 6 ADR cho tới khi chủ dự án phê duyệt theo đúng thứ tự phụ thuộc 4 đợt trước khi mở khóa Giai đoạn 1 và Giai đoạn 2. | Chủ dự án rà soát và phê duyệt tường minh từng ADR (`ADR-001`–`ADR-006`). |

---

## 2. Phân tích Chi tiết 8 Vấn đề

---

### ISSUE 1: Vị trí Triển khai `src/core/config.py`

#### 1.1 Trích dẫn Tài liệu Liên quan (`VERIFIED`)
- [TASKS.md](../../TASKS.md) dòng `42–44` (`T1.2c`): *"Triển khai `src/core/llm_client.py` (lớp bọc `AsyncOpenAI` + kiểm tra trạng thái `health check`) ... **Phụ thuộc**: `T1.1b`, `T1.2b`. **Tiêu chí nghiệm thu**: `AC-02`, `AC-06`."*
- [TASKS.md](../../TASKS.md) dòng `86–88` (`T3.1a`): *"Triển khai lớp cấu hình Pydantic đọc từ `.env` (`base_url`, `api_key`, `model`, `temperature=0.0`, ...) **Phụ thuộc**: `T1.1c`, `T1.2c`. **Tiêu chí nghiệm thu**: `AC-06`, `AC-07`."*
- [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md) dòng `24` (Giai đoạn 1): *"xây dựng `src/core/config.py` + `src/core/llm_client.py`."*
- [docs/PROGRESS.md](../PROGRESS.md) dòng `66` (Mục 6): *"triển khai `src/core/config.py` + `src/core/llm_client.py` + kiểm thử kết nối."*
- [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md) dòng `24` (`AC-06`): *"`src/core/config.py` và `src/core/llm_client.py` nạp cấu hình an toàn từ `.env`..."*
- [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md) dòng `15` (`REQ-06`): gắn chung `src/core/config.py` và `src/core/llm_client.py` vào `AC-06` (`T1.2a`–`T1.2c`, `T3.1a`).

#### 1.2 Mâu thuẫn Chính xác (`VERIFIED`)
- **Đảo ngược phụ thuộc (`Circular/Inverted Dependency`)**: `TASKS.md` đặt `config.py` ở Giai đoạn 3 (`T3.1a`) và khai báo `T3.1a` phụ thuộc vào `T1.2c` (`llm_client.py`), trong khi `llm_client.py` ngay từ Giai đoạn 1 (`AC-06`) đã cần đọc `base_url`, `api_key`, `timeout` từ `config.py` (và `pydantic-settings` thuộc `T1.1c`).
- Ngoài ra, `T1.2b` (có thể tải mô hình GGUF vào `./models/`) chưa phụ thuộc vào `T1.1d` (thêm `models/` vào `.gitignore`).

#### 1.3 Phân tích Nguyên nhân
- Trong bản `TASKS.md` tiếng Việt ban đầu, `llm_client.py` được đặt ở Tuần 1 để thử kết nối nhanh, còn `config.py` được gộp vào Giai đoạn 3 cùng `schemas.py`. Khi nâng cấp lên tài liệu thiết kế (`docs/08`, `docs/10`, `AC-06`), kiến trúc tách lớp yêu cầu `llm_client.py` nhận cấu hình có kiểu chặt từ `config.py` ngay ở Giai đoạn 1, nhưng bảng `TASKS.md` vẫn giữ `T3.1a` ở Giai đoạn 3.

#### 1.4 Các Phương án Giải quyết (`PROPOSED`)
- **Phương án 1A (Ưu tiên)**: Đưa phần cấu hình lõi (`Settings` kết nối LLM & đường dẫn dự án trong `config.py`) về **Giai đoạn 1** trước `llm_client.py` (`T1.2c` → `config.py`, `T1.2d` → `llm_client.py`), còn `T3.1a` ở Giai đoạn 3 chỉ giữ phần tham số chấm điểm/chạy lô (`ScoringRunConfig` mở rộng, hoặc gộp hết vào `T1.2c` và đánh dấu chuyển giao rõ). Đồng thời thêm `T1.2b` phụ thuộc `T1.1d`.
- **Phương án 1B**: Giữ `T3.1a` ở Giai đoạn 3 và để `T1.2c` (`llm_client.py`) đọc trực tiếp `os.environ` thô, sau đó tái cấu trúc lại ở Giai đoạn 3.

#### 1.5 So sánh Ưu nhược điểm

| Tiêu chí | Phương án 1A (Đưa `config.py` lên Giai đoạn 1) | Phương án 1B (Đọc `os.environ` tạm ở Giai đoạn 1) |
| :--- | :--- | :--- |
| **Tính nhất quán tài liệu** | Khớp 100% với `docs/10`, `docs/PROGRESS.md`, `AC-06`. | Mâu thuẫn trực tiếp với `AC-06` và `docs/10`. |
| **Nợ kỹ thuật / Refactor** | Bằng 0; viết một lần, dùng xuyên suốt Phase 1–5. | Phải viết lại `llm_client.py` và unit test ở Phase 3. |
| **An toàn mypy `--strict` & `.env`** | Kiểm chứng ngay bằng Pydantic từ ngày đầu. | Dễ lỗi kiểu/thiếu biến môi trường ở Phase 1. |

#### 1.6 Phương án Ưu tiên Đề xuất (`PROPOSED`)
- **Chọn Phương án 1A**:
  1. `T1.1c` (cài `pydantic-settings`, các thư viện dữ liệu/ML, kiểm thử) → `T1.1d` (cập nhật `.gitignore` gồm `models/`, `outputs/`, `runs/`).
  2. `T1.2b` (chốt/cấp phát hạ tầng tính toán; phụ thuộc `T0.3` **và `T1.1d`**).
  3. `T1.2c` (**`config.py`**: nạp typed settings từ `.env` + cập nhật `.env.example`; phụ thuộc `T1.1c`).
  4. `T1.2d` (**`llm_client.py`**: `AsyncOpenAI` wrapper + mocked unit test đạt chuẩn CI + live ping khi có endpoint; phụ thuộc `T1.2c`, `T1.2b` cho bước live ping).
  5. `T3.1`: Đổi thành `T3.1a` (`schemas.py` cho `E1`–`E5`) và `T3.1b` (mở rộng tham số scoring/ablation trong `config.py` nếu cần).

#### 1.7 Tác động tới Kiến trúc và Nghiên cứu
- Xóa bỏ phụ thuộc vòng, giúp `llm_client.py` và FastAPI/scoring dùng chung một nguồn cấu hình `Settings` ngay từ Phase 1 mà không cần viết code tạm. Không ảnh hưởng thiết kế nghiên cứu.

#### 1.8 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [TASKS.md](../../TASKS.md) (`T1.2b`, `T1.2c`, `T3.1a`)
- [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md) (Mục Giai đoạn 1 & Giai đoạn 3)
- [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md) (`REQ-06`, `REQ-07`)

---

### ISSUE 2: Gate 1 và Vị trí Thực hiện OCR

#### 2.1 Trích dẫn Tài liệu Liên quan (`VERIFIED`)
- [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md) dòng `13` (Sơ đồ ASCII):
  `Phase 0 (Docs & Audit) ─[Gate 0: ADR Approval]─► Phase 1 (Deps, Compute, EDA)`
  `   ─[Gate 1: Live LLM Ping + OCR Done]─► Phase 2 (Data Pipeline & Splits)`
- [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md) dòng `25`: *"Điều kiện Thoát Gate 1: `ruff`/`mypy`/`pytest` đạt; `llm_client` chạy thực tế trả về phản hồi có cấu trúc hợp lệ từ endpoint đã chọn; EDA xác nhận các số liệu kiểm toán tập dữ liệu."* (Không có OCR).
- [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md) dòng `27–29`: *"Giai đoạn 2 ... Trích xuất PDF `FL1`/`FL2` + chạy OCR đã phê duyệt trên `IN1`, `IN2`, `IN3`, `IN5`, `IN6`; **xác minh 100% bởi con người** ... Điều kiện Thoát Gate 2: `verified_by_human == true` trên cả 5 nguồn `IN*`..."*
- [TASKS.md](../../TASKS.md) dòng `60–68`: đặt `T2.1a` (OCR), `T2.1b` (xác minh 100% thủ công), `T2.1c` (`rubric.json` + `source_texts.json`) trong **Giai đoạn 2**.

#### 2.2 Mâu thuẫn Chính xác (`VERIFIED`)
- Sơ đồ dòng `13` của `docs/10_IMPLEMENTATION_PLAN.md` đòi hỏi `+ OCR Done` tại **Gate 1** (trước khi bước vào Phase 2), mâu thuẫn trực tiếp với dòng `25` (Gate 1 không gồm OCR), dòng `27–29` (OCR là công việc của Phase 2 và là điều kiện thoát Gate 2), và `TASKS.md` (`T2.1a`–`T2.1b` thuộc Phase 2).
- Ngoài ra, Gate 1 hiện đặt `Live LLM Ping` làm điều kiện cứng để vào Phase 2 (Data Pipeline & Splits), trong khi toàn bộ Phase 2 (`loader.py`, `splits.py`, `rubric.json`, thậm chí OCR bằng Tesseract) có thể triển khai song song nếu remote GPU chưa cấp phát xong (trừ trường hợp dùng VLM qua endpoint LLM để OCR).

#### 2.3 Phân tích Nguyên nhân
- Khi tóm tắt lưu đồ ASCII ở đầu `docs/10_IMPLEMENTATION_PLAN.md`, điều kiện của Gate 2 (`OCR Done`) bị gõ nhầm vào nhãn Gate 1.

#### 2.4 Các Phương án Giải quyết (`PROPOSED`)
- **Phương án 2A (Ưu tiên)**: Sửa sơ đồ và định nghĩa cổng theo đúng bản chất nghiệp vụ:
  - **Đầu ra Phase 1 / Đầu vào Phase 2 (`Gate 1`)**: Cài xong dependency (`T1.1c`), cập nhật `.gitignore` (`T1.1d`), `config.py` + `llm_client.py` vượt qua `ruff`/`mypy --strict`/`pytest` (mocked tests), hoàn thành `01_eda_asap2.ipynb` (`AC-03`). *Điều kiện `Live LLM Ping` tách làm nhánh bắt buộc trước Phase 3 (`Gate 2b` hoặc Gate 1 có điều kiện nếu dùng VLM OCR).*
  - **Trong Phase 2 (`T2.1`–`T2.2`)**: Trích xuất `FL1`/`FL2`, chạy OCR trên 14 trang `IN*`, xác minh thủ công 100% bởi con người (`T2.1b`), trích xuất `rubric.json` song song (không cần chờ OCR), và tạo tập chia sạch (`T2.2`).
  - **Đầu ra Phase 2 / Đầu vào Phase 3 (`Gate 2`)**: `verified_by_human == true` cho 5 file `IN*` (`AC-04`) + toàn bộ `tests/test_splits.py` vượt qua (`AC-05`) + `Live LLM Ping` thành công (`AC-06`).
- **Phương án 2B**: Dời `T2.1a`–`T2.1b` ngược lên Phase 1 để giữ nhãn `Gate 1: + OCR Done`.

#### 2.5 So sánh Ưu nhược điểm

| Tiêu chí | Phương án 2A (Giữ OCR ở Phase 2, sửa sơ đồ Gate 1) | Phương án 2B (Đẩy OCR lên Phase 1) |
| :--- | :--- | :--- |
| **Khớp `TASKS.md` & ADR-002** | Khớp hoàn toàn (`T2.1` ở Phase 2, `ADR-002` ghi chặn Phase 2 & `E2`–`E5`). | Phá vỡ cấu trúc `TASKS.md` và `ADR-002`. |
| **Tiến độ song song** | Không chặn `loader.py`, `splits.py`, `rubric.json` nếu chờ GPU từ xa. | Phase 1 bị kẹt toàn bộ nếu chờ VLM hoặc rà soát thủ công 14 trang. |

#### 2.6 Phương án Ưu tiên Đề xuất (`PROPOSED`)
- **Chọn Phương án 2A**: Giữ OCR + xác minh thủ công ở Phase 2 (`Gate 2`), xóa `+ OCR Done` khỏi nhãn Gate 1, và đặt `Live LLM Ping` là điều kiện bắt buộc trước Phase 3 (hoặc trước `T2.1a` chỉ khi chọn VLM OCR).

#### 2.7 Tác động tới Kiến trúc và Nghiên cứu
- Cho phép đội ngũ kỹ thuật triển khai toàn bộ pipeline dữ liệu sạch, tách tập và baseline ML (`B0a`/`B0b`) ngay cả khi đang hoàn tất rà soát 14 trang OCR hoặc cấp phát GPU từ xa, vẫn bảo vệ tuyệt đối cổng chặn `E2`–`E5` khi chưa xác minh văn bản nguồn.

#### 2.8 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md) (Sơ đồ dòng `13`, Gate 1 dòng `25`, Gate 2 dòng `29`)
- [TASKS.md](../../TASKS.md) (Tách điều kiện phụ thuộc của `T2.1c` cho `rubric.json` không phụ thuộc `T2.1b`)

---

### ISSUE 3: Xử lý `essay_id` `AAAOPP13416000020506`

#### 3.1 Kiểm định Trực tiếp trên Dataset Gốc (`VERIFIED`)
Đã đọc trực tiếp toàn bộ hai file CSV trong `data/ASAP_2.0-main/` bằng script Python:
- **Trong `ASAP_2_Final_github_test.csv`**: **`0`** bản ghi khớp `AAAOPP13416000020506`.
- **Trong `ASAP_2_Final_github_train.csv`**: **`2`** bản ghi:

| Cột | Bản ghi A (`AAAOPP13416000020506`) | Bản ghi B (`AAAOPP13416000020506_cleaned`) | Trạng thái So sánh |
| :--- | :--- | :--- | :--- |
| `essay_id` | `'AAAOPP13416000020506'` | `'AAAOPP13416000020506_cleaned'` | Khác hậu tố `_cleaned` |
| `score` | **`'3'`** | **`'2'`** | **Mâu thuẫn nhãn người chấm (`3` vs `2`)** |
| `essay_word_count` | `'305'` | `'483'` | Khác nhau (cả hai đều lệch so với `310` từ thực vì có `482` dấu cách, đệm khoảng trắng cuối bài) |
| `full_text` | `1,718` ký tự (`310` từ whitespace) | `1,725` ký tự (`310` từ whitespace) | Độ tương đồng `0.995643`: chỉ khác đúng 1 chỗ tại index `452:456`: `'John'` → `'PROPER_NAME'` |
| `11` cột còn lại | `set='train'`, `pubpriv='0'`, `prompt_name='"A Cowboy Who Rode the Waves"'`, `grade_level='6'`, `gender='M'`, `race_ethnicity='Hispanic/Latino'`, `ell_status='No'`, `economically_disadvantaged='Economically disadvantaged'`, `student_disability_status='Not identified as having disability'`, `task='Text dependent'`, cùng `assignment` | Giống hệt Bản ghi A | Trùng khớp 100% |

- **Quan hệ giữa hai bản ghi (`VERIFIED`)**: Đây là **cùng một bài luận của cùng một học sinh** (`base_essay_id = AAAOPP13416000020506`), bản `_cleaned` chỉ ẩn danh tên riêng `'John'` thành `'PROPER_NAME'`. Nguyên nhân gốc vì sao nhãn `score` lại khác nhau (`3` so với `2`) trong bản phát hành ASAP 2.0 là **`UNVERIFIED`**.

#### 3.2 Trích dẫn Mâu thuẫn Trong Tài liệu (`VERIFIED`)
- **Nhóm tài liệu loại khỏi CẢ `train_ml_fit`, `dev_sample` và `anchor_pool`**:
  - [ADR-003](../decisions/ADR-003-leakage-free-splitting-and-duplicate-handling.md) dòng `17`: *"Cách ly cả hai dòng của cặp mâu thuẫn nhãn `AAAOPP13416000020506` khỏi `dev_sample`, `anchor_pool`, và `train_ml_fit`, ... → còn `17,300` bài luận train duy nhất sạch."*
  - [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md) dòng `36, 40`: loại cả hai dòng khỏi `train_ml_fit` mặc định → không gian train sạch `17,300`.
- **Nhóm tài liệu chỉ nêu loại khỏi `dev/anchor pools` (không nói tới `train_ml_fit`)**:
  - [AGENTS.md](../../AGENTS.md) dòng `41`: *"(cách ly cặp mâu thuẫn nhãn `AAAOPP13416000020506` khỏi tập dev/anchor)"*.
  - [.agents/rules/data_integrity.md](../../.agents/rules/data_integrity.md) dòng `11`: *"cách ly cặp mâu thuẫn nhãn `AAAOPP13416000020506` khỏi tập dev/anchor"*.
  - [TASKS.md](../../TASKS.md) dòng `74` (`T2.2b`): *"cách ly cặp mâu thuẫn nhãn `AAAOPP13416000020506` khỏi tập dev/anchor (`ADR-003`)"*.
  - [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md) dòng `20` (`AC-05`): *"cách ly cặp mâu thuẫn nhãn `AAAOPP13416000020506` khỏi tập dev/anchor"*.
  - [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md) dòng `86` (Check #6 tự mâu thuẫn với chính dòng `36` ở trên): chỉ assert vắng mặt trong `dev_sample` và `anchor_pool`.

#### 3.3 Phân tích Nguyên nhân
- Ban đầu có hai cách nhìn: một bên coi việc giữ hay bỏ khỏi `train_ml_fit` là tùy chọn nhẹ, nhưng trong `ADR-003` đã chốt tính con số `17,300 = 17,307 - 2 (cross-split) - 2 (20506) - 3 (within-train twins)` và `docs/04` §3 tính `13,295` bài thuộc 5 đề bài từ con số `17,300` đó. Các tài liệu tóm tắt (`AGENTS.md`, `TASKS.md`, `AC-05`, Check #6) chưa cập nhật theo đầy đủ phạm vi loại khỏi `train_ml_fit`.

#### 3.4 Các Phương án Giải quyết (`PROPOSED`)
- **Phương án 3A (Ưu tiên)**: Loại bỏ **CẢ HAI** bản ghi của `AAAOPP13416000020506` khỏi **toàn bộ** `train_ml_fit`, `dev_sample` và `anchor_pool` (tuyệt đối không sửa file CSV gốc; chỉ lọc khi nạp ở `splits.py` và ghi `excluded_ids` vào `split_manifest.json`). Toàn bộ các tài liệu thống nhất con số tập train sạch = `17,300` (`13,295` trên 5 đề bài `IN*` + `4,005` trên 2 đề bài `FL*`) và mở rộng Check #6 trong `tests/test_splits.py` kiểm tra vắng mặt ở cả 3 tập.
- **Phương án 3B**: Chỉ loại khỏi `dev_sample` & `anchor_pool`, còn giữ một bản ghi (ví dụ bản `_cleaned` điểm `2` hoặc bản gốc điểm `3`) trong `train_ml_fit`.

#### 3.5 So sánh Ưu nhược điểm

| Tiêu chí | Phương án 3A (Loại khỏi cả `train_ml_fit`, `dev`, `anchor`) | Phương án 3B (Giữ 1 bản trong `train_ml_fit`) |
| :--- | :--- | :--- |
| **Vệ sinh nhãn (Label Hygiene)** | Không phải đoán nhãn đúng giữa `3` và `2` (nguyên nhân `UNVERIFIED`). | Buộc phải chọn bừa điểm `2` hay `3` không có căn cứ. |
| **Khớp số đếm `ADR-003` & `docs/04`** | Khớp chính xác `17,300` (`13,295 + 4,005`) đã tính sẵn. | Phải tính lại toàn bộ `17,301` và `13,296` trong `ADR-003` & `docs/04`. |
| **Ảnh hưởng cỡ mẫu ML** | Mất `2 / 17,307` (`0.011%`) — tác động thống kê bằng 0. | Không đáng kể (`+1` dòng). |

#### 3.6 Phương án Ưu tiên Đề xuất (`PROPOSED`)
- **Chọn Phương án 3A**: Loại bỏ cả hai dòng `AAAOPP13416000020506` và `AAAOPP13416000020506_cleaned` khỏi toàn bộ `train_ml_fit`, `dev_sample`, và `anchor_pool` (`17,300` bài sạch), không đụng chạm CSV gốc.

#### 3.7 Tác động tới Kiến trúc và Nghiên cứu
- Xóa sạch nhiễu nhãn không rõ nguyên nhân, thống nhất các hằng số kiểm định trong `tests/test_splits.py` và giữ nguyên hoàn toàn tính toán trong `ADR-003`.

#### 3.8 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [AGENTS.md](../../AGENTS.md) (§5.2)
- [.agents/rules/data_integrity.md](../../.agents/rules/data_integrity.md) (mục 2)
- [TASKS.md](../../TASKS.md) (`T2.2b`)
- [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md) (§4 Check #6)
- [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md) (`AC-05`)

---

### ISSUE 4: Chuẩn hóa `dev_sample` và Quy tắc Chọn `anchor_pool`

#### 4.1 Trích dẫn Tài liệu Liên quan (`VERIFIED`)
- [docs/03_DATA_DICTIONARY.md](../03_DATA_DICTIONARY.md) dòng `82`: `data/processed/splits/` (`dev_sample.csv`, `anchors.json`, `train_ml_fit.csv`, `split_manifest.json`).
- [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md) dòng `59`: `dev_sample` (`data/processed/dev_sample.csv`), dòng `60`: `dev_5prompt` (`n = 400`), dòng `63`: `dev_fl2prompt` (`n = 100`), dòng `66`: `data/processed/train_ml_fit.csv`, dòng `55`: `mid = score 3 hoặc 4`, `high = score 5 hoặc 6`.
- [TASKS.md](../../TASKS.md) dòng `77` (`T2.2c`): *"tập `dev_sample` phân tầng tất định (`350`–`500` bài thuộc 5 prompt khớp tập test...)"*.
- [docs/07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md) dòng `36`: `3` bài mẫu (`score=2`, `score=3 hoặc 4`, `score=5 hoặc 6`).

#### 4.2 Mâu thuẫn & Khoảng trống Chính xác (`VERIFIED`)
1. **Xung đột đường dẫn**: `docs/03` đặt các file split trong `data/processed/splits/`, còn `docs/04` ghi trực tiếp ở `data/processed/`.
2. **Tên file vs tập phụ**: `docs/04` đặt hai tập con `dev_5prompt` (`400`) và `dev_fl2prompt` (`100`) dưới tiêu đề `dev_sample.csv`, trong khi `TASKS.md` ghi khoảng `350`–`500`.
3. **Thuật toán chọn anchor chưa tất định**: `score=3 hoặc 4` và `score=5 hoặc 6` chưa chốt rõ lấy điểm nào (lưu ý nếu lấy `{2, 4, 6}` ở 4 đề bài và `{2, 4, 5}` ở `"A Cowboy..."`, mô hình sẽ thấy trần điểm khác nhau theo từng đề bài), và chưa khóa thứ tự ưu tiên chọn bài khi nhiều bài gần trung vị độ dài.

#### 4.3 Phân tích Nguyên nhân
- Tài liệu tổng quan (`TASKS.md`) giữ khoảng ước lượng ban đầu `350`–`500`, còn tài liệu kỹ thuật chi tiết (`docs/03`, `docs/04`) phát sinh lệch một cấp thư mục (`splits/`) và chưa viết giả mã chi tiết cho bước chọn anchor / làm tròn số lượng từng ô phân tầng.

#### 4.4 Các Phương án Giải quyết (`PROPOSED`)
- **Đường dẫn & Tên file**: Thống nhất đặt toàn bộ trong `data/processed/splits/`:
  - `data/processed/splits/anchors.json`
  - `data/processed/splits/dev_5prompt.csv` (`n = 400`, tập dev chính; hoặc giữ alias `dev_sample.csv` = `dev_5prompt.csv`)
  - `data/processed/splits/dev_fl2prompt.csv` (`n = 100`, `50` bài/đề bài `FL*`)
  - `data/processed/splits/train_ml_fit.csv`
  - `data/processed/splits/split_manifest.json`
- **Phương pháp phân tầng & Seed**:
  - `RANDOM_SEED = 42`, sắp xếp dữ liệu nguồn theo thứ tự `essay_id` tăng dần trước khi lấy mẫu.
  - **Thứ tự rút bắt buộc**: (1) Loại bỏ theo `ISSUE 3` (`17,300` bài sạch) → (2) Rút `anchor_pool` trước → (3) Từ phần còn lại thuộc 5 đề bài `IN*`, phân bổ `400` bài vào `dev_5prompt.csv` theo tỷ lệ `prompt_name × score` kết hợp sàn tối thiểu `min(available, 3)` cho mỗi ô khác rỗng và làm tròn phần dư lớn nhất (largest remainder) sao cho tổng đúng bằng `400` → (4) Rút `100` bài cho `dev_fl2prompt.csv` (`50` từ `FL1`, `50` từ `FL2`, sàn `min(available, 3)`) → (5) Phần còn lại đưa vào `train_ml_fit.csv`.
  - **Không trùng lặp**: Assertion cứng trên `base_essay_id` bảo đảm `anchor_pool ∩ dev_5prompt ∩ dev_fl2prompt ∩ train_ml_fit == ∅`.
- **Hai phương án bộ điểm Anchor (`3` bài/đề bài)** để con người chọn:
  - **Phương án 4A**: `{2, 4, 5}` **đồng nhất cho cả 7 đề bài** (cả `"A Cowboy..."` đều có đủ bài điểm 5 — ít nhất `10` ứng viên ở train; tránh lệch trần điểm `5` vs `6`, dù LLM không nhìn thấy ví dụ điểm `6`).
  - **Phương án 4B**: `{2, 4, 6}` cho 6 đề bài còn lại, và dự phòng bắt buộc `{2, 4, 5}` cho `"A Cowboy Who Rode the Waves"` (theo đúng văn bản `ADR-003` hiện tại, giúp LLM thấy thang điểm cực đại `6` ở nơi có dữ liệu nhưng tạo bất đối xứng nhẹ với Cowboy).
  - Trong cả 4A/4B, tiêu chí chọn bài mẫu trong mỗi ô `(prompt_name, score)` là: (i) không nằm trong `28` dòng thiếu metadata và không có padding quá mức (`|len(full_text.split()) - clean_word_count|` nhỏ / không có PII đỏ quá dày), (ii) cực tiểu hóa `|clean_word_count - median_prompt_score|`, (iii) tie-break bằng `essay_id` tăng dần.

#### 4.5 So sánh Ưu nhược điểm Bộ Anchor (4A vs 4B)

| Tiêu chí | Phương án 4A (`{2, 4, 5}` đồng nhất) | Phương án 4B (`{2, 4, 6}` + dự phòng Cowboy `5`) |
| :--- | :--- | :--- |
| **Tính đối xứng giữa 7 đề bài** | 100% đồng nhất across prompts. | Cowboy thiếu điểm `6` so với 6 đề bài kia. |
| **Hiệu chuẩn điểm cực hiếm `6`** | LLM không có ví dụ điểm `6` (có thể giảm recall lớp `6`). | LLM thấy ví dụ thật của điểm `6` trên các đề bài có lớp `6`. |
| **Khớp văn bản `ADR-003` hiện tại** | Cần sửa nhẹ câu chữ dự phòng Cowboy thành chuẩn chung `{2,4,5}`. | Khớp 100% logic dự phòng đã viết trong `ADR-003`. |

#### 4.6 Phương án Ưu tiên Đề xuất (`PROPOSED`)
- Thống nhất đường dẫn `data/processed/splits/`, `dev_5prompt.csv` (`n=400`), `dev_fl2prompt.csv` (`n=100`), `RANDOM_SEED=42`, largest-remainder stratification với sàn `min(available, 3)`, và bộ anchor **Phương án 4B (`{2, 4, 6}` + dự phòng `5` cho Cowboy)** để giữ nguyên `ADR-003` và bảo toàn khả năng nhận diện lớp `6` hiếm (hoặc 4A nếu chủ dự án ưu tiên đối xứng tuyệt đối).

#### 4.7 Tác động tới Kiến trúc và Nghiên cứu
- Bảo đảm kết quả sinh tập chia từ `splits.py` tái lập 100% tới từng `essay_id` và khớp đường dẫn với `extract_resources.py`, `evaluate.py` và `AC-05`.

#### 4.8 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md) (§3.1–§3.3 thống nhất `data/processed/splits/`, ghi rõ largest-remainder + tie-breaker anchor)
- [docs/03_DATA_DICTIONARY.md](../03_DATA_DICTIONARY.md) (§3.3 cập nhật `dev_5prompt.csv`, `dev_fl2prompt.csv`)
- [TASKS.md](../../TASKS.md) (`T2.2c`)
- [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md) (`AC-05`)
- [docs/decisions/ADR-003-leakage-free-splitting-and-duplicate-handling.md](../decisions/ADR-003-leakage-free-splitting-and-duplicate-handling.md) (ghi rõ tuple điểm anchor đã chọn)

---

### ISSUE 5: Nền So sánh `E4`/`E5` & Kiến trúc Argument Mining (Vấn đề Nghiên cứu Trọng tâm)

#### 5.1 Trích dẫn Tài liệu Liên quan (`VERIFIED`)
- [docs/decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md](../decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md) dòng `13–19`:
  - `E1`: Zero-shot Holistic Rubric
  - `E2`: Source-Aware Zero-shot (`+ source_text`)
  - `E3`: Source-Aware + Few-Shot Anchors (`+ anchors`)
  - `E4`: `Source-Aware (+ Anchors) + Rubric-Guided Analytic CoT`
  - `E5`: `Đề xuất (+ argument_analysis tường minh thực hiện trước analytic_feedback & holistic_score)`
- [docs/decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md](../decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md) dòng `33`: *"Nếu `E4`/`E5` kèm 3 bài mẫu anchor chạm trần ngữ cảnh ... có thể chạy kèm hoặc thay bằng `E4-zs`/`E5-zs` ở chế độ Zero-shot trên nền `E2`."*
- [docs/07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md) dòng `32–33`: ghi `E4` dùng *"Cùng đầu vào như `E3` (hoặc `E2` nếu bị giới hạn ngữ cảnh)"* và `E5` dùng *"Cùng đầu vào như `E4`"*; dòng `87` kiểm định `E4 vs E3` và `E5 vs E4`; dòng `94`: thừa nhận ASAP 2.0 không có nhãn vàng lập luận.
- [docs/08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md) dòng `40–49`: hiện gộp `prompts.py`, `parser.py`, `scorer.py` trong `src/scoring/` và `argument_audit.py` trong `src/evaluation/`, chưa có gói `argument_mining/` riêng.

#### 5.2 Mâu thuẫn & Lỗ hổng Phương pháp luận Chính xác (`VERIFIED`)
1. **Nền `E4`/`E5` còn lửng lơ (`E2` vs `E3`)**: Cho phép chọn `E3` *"hoặc `E2`"* khiến ma trận thực nghiệm chưa cố định trước khi triển khai.
2. **Lệch Schema Bài mẫu Anchor (`Anchor Schema Mismatch` — `VERIFIED`)**: Trong ASAP 2.0, các bài luận từ `anchor_pool` chỉ có nhãn **`score` tổng thể (`1`–`6`)**, **KHÔNG có nhãn vàng `analytic_feedback` 5 khía cạnh và KHÔNG có nhãn vàng `argument_analysis`**. Nếu dùng `E3` (kèm 3 bài mẫu chỉ có `holistic_score`) làm nền cho `E4` và `E5`, sẽ nảy sinh xung đột:
   - Nếu đưa ví dụ dạng `ScoreOnly`, LLM nhận few-shot có định dạng đầu ra khác với schema đầu ra mục tiêu (`AnalyticCoTOutput` / `ArgumentMiningOutput`).
   - Nếu nhà nghiên cứu tự viết tay chuỗi CoT và Argument Mining cho 21 bài anchor (`7 đề bài × 3 mức`), điều đó đưa thêm biến nhiễu mới (chất lượng chú thích thủ công của tác giả) và tốn ngưỡng token lớn (`~7,200–9,450+` tokens, vượt `8,192`).
3. **Chưa tách biệt Kiến trúc Argument Mining và AES**: Trong `docs/08`, logic trích xuất lập luận nằm lẫn bên trong `src/scoring/` với một schema đơn lẻ, khó kiểm thử độc lập từng tầng (extraction vs source verification vs analytic evaluation vs holistic scoring).

#### 5.3 Phân tích Nguyên nhân
- Khi chuyển 3 kịch bản ban đầu trong `TASKS.md` (Zero-shot → Source+Few-shot → CoT+AM) thành 5 bước tuyến tính `E1→E2→E3→E4→E5`, tác giả muốn `E4` và `E5` kế thừa toàn bộ đầu vào của `E3` nhưng chưa xử lý hệ quả việc `anchor_pool` thiếu nhãn trung gian (`analytic_feedback` & `argument_analysis`).

#### 5.4 Đánh giá Thiết kế Ablation `E1`–`E5` & So sánh Hai Phương án Nền (`PROPOSED`)

##### Phương án 5A: Đồ thị Ablation Phân nhánh Sạch trên Nền `E2` cho `E4`/`E5` *(Khuyến nghị Ưu tiên)*
- Cấu trúc 5 điều kiện giữ nguyên vai trò nghiên cứu nhưng tách thành hai nhánh cô lập đơn biến hoàn toàn sạch sẽ:
  - **Nhánh Nền & Hiệu chuẩn (`RQ1`, `RQ2`)**:
    - `E1`: Zero-shot Holistic (`assignment + full_text + Holistic Rubric`)
    - `E2`: Source-Aware Zero-shot (`E1 + verified source_text`) → **cô lập biến Văn bản nguồn (`E2 vs E1`)**
    - `E3`: Source-Aware + Reference Few-Shot Anchors (`E2 + 3 score-labeled anchors`) → **cô lập biến Bài mẫu Anchor (`E3 vs E2`)**
  - **Nhánh Suy luận & Argument Mining (`RQ3`)**:
    - `E4`: Source-Aware Zero-shot + Rubric-Guided Analytic CoT (`E2 + 5-facet analytic_feedback`) → **cô lập biến Analytic CoT (`E4 vs E2`)**
    - `E5`: Source-Aware Zero-shot + Structured Argument Mining + Rubric-Guided Scoring (`E2 + argument_analysis → 5-facet analytic_feedback → holistic_score`) → **cô lập thuần túy biến Argument Mining (`E5 vs E4`)**
  - *(Tùy chọn mở rộng)*: Có thể chạy thêm `E5+RefAnchors` (đưa 3 bài mẫu vào mục *"Bài tham khảo điểm chuẩn"* thay vì cặp input-output JSON) trên `dev_sample` để kiểm tra xem kết hợp `Anchors + Argument Mining` có hiệu ứng cộng hưởng hay không.

##### Phương án 5B: Chuỗi Tuyến tính Cứng `E1 → E2 → E3 → E4 → E5` trên Nền `E3`
- Giữ tuyến tính 5 bước, trong đó `E4` và `E5` đều nhận 3 bài mẫu của `E3` dưới dạng **"Các bài luận tham chiếu đã chấm điểm (Reference Calibration Examples)"** trong phần ngữ cảnh đề bài (chỉ kèm `full_text` + `human_score`, **tuyệt đối không** bịa đặt CoT hay AM mẫu giả) để tránh lệch định dạng assistant turn. Đồng thời bắt buộc mọi server phải cấu hình `max_model_len >= 16384`.

#### 5.5 So sánh Ưu nhược điểm giữa Nền `E2` (5A) và Nền `E3` (5B)

| Tiêu chí | Phương án 5A: `E4`/`E5` trên Nền `E2` (Phân nhánh Sạch) | Phương án 5B: `E4`/`E5` trên Nền `E3` (Tuyến tính Kèm Reference Anchors) |
| :--- | :--- | :--- |
| **Cô lập biến `RQ3` (`E5 vs E4`)** | **Sạch 100%**: chỉ thêm `argument_analysis`, không lẫn hiệu ứng ngữ cảnh dài hay mâu thuẫn định dạng anchor. | Cô lập được `E5 vs E4`, nhưng mô hình có thể phân tâm giữa 3 bài mẫu không có AM với yêu cầu xuất AM cho bài mục tiêu. |
| **Rủi ro tràn ngữ cảnh (`8192` tokens)** | **An toàn hơn nhiều**: tiết kiệm `~1,500–2,000` tokens (~`5,500–7,400` tokens tối đa). | **Bắt buộc `>= 16,384` tokens** (ước tính `~7,200–9,450+` tokens). |
| **Mâu thuẫn Anchor Schema** | **Không tồn tại** (không cần giả lập CoT/AM cho anchor). | Cần giải thích khéo trong prompt rằng anchor là "tham chiếu chấm điểm", không phải mẫu định dạng JSON. |
| **Hiệu năng QWK tuyệt đối của `E5`** | Thiếu hiệu chuẩn phân bố điểm từ 3 bài mẫu anchor (nếu anchor tăng QWK mạnh ở `E3`, `E5` trên nền `E2` có thể cần so với cả `E3` và `E2`). | Nếu anchor + AM cộng hưởng tốt, `E5` tận dụng được cả hai tín hiệu. |
| **Chi phí Suy luận (`37,105` calls)** | Thấp hơn đáng kể (~25–30% ít input tokens hơn ở `E4`, `E5`). | Cao nhất vì toàn bộ `E3`, `E4`, `E5` đều mang 3 bài mẫu. |

> **Phân tích Tổng hợp**: Nếu mục tiêu học thuật ưu tiên **khả năng quy kết nhân quả sạch (clean attribution)** và **không mâu thuẫn schema** trên `RQ1`–`RQ3`, **Phương án 5A (`E4`/`E5` trên nền `E2`, kèm thử nghiệm `E5+RefAnchors` trên `dev_sample` hoặc `test` nếu `E3` vượt trội `E2`)** là thiết kế khoa học chặt chẽ nhất. Nếu chủ dự án muốn giữ đúng bậc thang tuyến tính để `E5` mang đầy đủ cả Nguồn + Anchor + CoT + AM trong cấu hình chính, **Phương án 5B** chỉ hợp lệ khi khóa cách trình bày anchor dạng *Reference Calibration Examples* và nâng cứng `max_model_len >= 16384`.

#### 5.6 Đề xuất Tổ chức 3 Module (`argument_mining/`, `scoring/`, `evaluation/`) & Phân tách 4 Tầng Chức năng (`PROPOSED`)

Để bảo đảm tách biệt trách nhiệm phần mềm (Separation of Concerns) mà **không biến các thành phần Argument Mining thành ground truth có sẵn trong dữ liệu**:

```text
src/llm_aes/
├── argument_mining/          # TẦNG 1 & 2 (PROPOSED — Không có nhãn vàng trong ASAP 2.0)
│   ├── schemas.py            # ArgumentAnalysis, ClaimItem, SourceEvidenceItem, ReasoningLink, CounterclaimStatus
│   ├── prompts.py            # Chỉ dẫn trích xuất lập luận (độc lập hoặc tiền tố cho E5)
│   ├── extractor.py          # Bộ trích xuất (dùng riêng cho E5-2stage hoặc kiểm thử đơn vị)
│   └── verifier.py           # Đối chiếu tự động (Source Evidence Verification): khớp mờ/ngữ đoạn
│                             # giữa trích dẫn học sinh <-> clean_text và source_evidence <-> source_texts.json
├── scoring/                  # TẦNG 3 & 4
│   ├── schemas.py            # ScoreOnlyOutput (E1-E3), AnalyticFeedback5Facets (Tầng 3),
│   │                         # AnalyticCoTOutput (E4), ArgumentMiningGradingOutput (E5 = compose AM + Analytic + Holistic)
│   ├── prompts.py            # Bộ lắp ghép prompt E1-E5, token-budget guard, SHA-256 prompt hashing
│   ├── parser.py             # Chuỗi 4 tầng Pydantic + fallback sửa lỗi (ADR-005)
│   └── scorer.py             # Asyncio Semaphore batch engine, JSONL checkpoint/resume, manifest.json
└── evaluation/               # ĐÁNH GIÁ & KIỂM TOÁN ĐỘC LẬP
    ├── baselines.py          # B0a (clean_word_count), B0b-Ridge, B0b-LGBM
    ├── metrics.py            # QWK, r/rho, Exact/Adjacent Acc, MAE/RMSE, Macro-F1, Fairness, Length Bias
    ├── stats.py              # Paired Bootstrap CIs, Permutation ΔQWK, Wilcoxon, Holm-Bonferroni
    ├── argument_audit.py     # Tầng A tự động (gọi argument_mining.verifier + phản thực tế) & Tầng B (IAA con người)
    └── evaluate.py           # CLI tổng hợp metrics.json từ predictions.jsonl
```

**Phân biệt Rõ 4 Tầng Chức năng & Luồng Dữ liệu**:
1. **Tầng 1 — Trích xuất Lập luận (`Argument Extraction`)**: Nhận `(assignment, clean_text, source_text)`, xuất `ArgumentAnalysis` (`central_claim`, `supporting_claims`, `source_evidence`, `reasoning_links`, `counterclaims_and_rebuttal`). Đây là **trích xuất cấu trúc đề xuất (`PROPOSED`)**, không có nhãn vàng từ ASAP 2.0.
2. **Tầng 2 — Xác minh Bằng chứng Nguồn (`Source Evidence Verification`)**: Hàm tất định trong `argument_mining/verifier.py` đối chiếu hậu kiểm các đoạn trích học sinh với `clean_text` (kiểm tra chống bịa trích dẫn bài viết) và đối chiếu các mục `source_evidence` với `source_texts.json` (gắn cờ hỗ trợ/bóp méo/không có căn cứ).
3. **Tầng 3 — Phản hồi Phân tích (`Analytic Feedback`)**: Đánh giá theo **5 khía cạnh chính thức** trích từ `Holistic Rating Form` (`PROPOSED` làm cấu trúc chẩn đoán hỗ trợ giải thích; không có sub-score thật trong ASAP 2.0). Trong `E5`, bước này đọc cả bài luận và `ArgumentAnalysis` sinh ở bước trước.
4. **Tầng 4 — Chấm điểm Tổng thể (`Holistic Scoring`)**: Sinh số nguyên `holistic_score ∈ {1..6}` tuân theo logic chính thức của `Holistic Rating Form` (nhấn mạnh mức `1`–`3` kích hoạt bởi *"ONE OR MORE"* điểm yếu chứ không lấy trung bình cộng cơ học các điểm thành phần). Điểm này là **đầu ra duy nhất** đối chiếu trực tiếp với nhãn vàng `score` của ASAP 2.0.

*(Ghi chú luồng dữ liệu: Trong suy luận chuẩn `E5` single-pass, `ArgumentMiningGradingOutput` kết hợp tuần tự trường `argument_analysis` → `analytic_feedback` → `holistic_score` trong một JSON schema để tối ưu chi phí `7,421` lượt gọi, trong khi `argument_mining/extractor.py` cho phép chạy phép thử tách 2 bước `E5-2stage` trên `dev_sample` nhằm kiểm chứng tính trung thực nhân quả của việc tách lập luận).*

#### 5.7 Tác động tới Kiến trúc và Nghiên cứu
- Giải quyết dứt điểm điểm yếu phản biện học thuật lớn nhất của đề án (lệch schema anchor + lẫn biến `CoT` vs `AM`), đồng thời tạo ranh giới code sạch giữa trích xuất lập luận (`argument_mining/`), chấm điểm (`scoring/`) và đánh giá (`evaluation/`).

#### 5.8 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [docs/decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md](../decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md)
- [docs/07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md) (§2, §5, §6)
- [docs/08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md) (§2, §3, §4)
- [docs/06_RESEARCH_PROTOCOL.md](../06_RESEARCH_PROTOCOL.md) (§2 `RQ2`/`RQ3`)
- [TASKS.md](../../TASKS.md) (`T3.1`–`T3.3`, `T4.3`–`T4.4`)

---

### ISSUE 6: Kiểm định `httpx`, `httpx2` và Nguy cơ Xung đột Namespace `src/data/` ↔ `./data/`

#### 6.1 Bằng chứng Xác minh Trực tiếp từ `pyproject.toml`, `uv.lock` & `.venv` (`VERIFIED`)

1. **Metadata Dependency Thực tế**:
   - `fastapi==0.165.0` (core deps): `annotated-doc`, `anyio`, `opentelemetry-api`, `pydantic`, `starlette`, `typing-extensions`, `typing-inspection`. (`httpx` và `httpx2` chỉ xuất hiện trong optional extras `standard`, `standard-no-fastapi-cloud-cli`, `all` — không cài mặc định).
   - `starlette==1.10.0` (core deps): chỉ phụ thuộc `anyio` (`httpx2`/`httpx` chỉ ở extra `full`). Tuy nhiên lớp `fastapi.testclient.TestClient` (`starlette.testclient.TestClient`) kế thừa trực tiếp **`httpx2.Client`** và đã chạy thành công `HTTP 200` trong `.venv` mà **không hề có `httpx`**.
   - `openai==3.59.0` (core deps): `anyio`, **`httpx2`** (`<3,>=2.12.0`), `jiter`, `pydantic`, `sniffio`, `typing-extensions`.
   - `uv.lock`: chứa `httpx2==2.16.2` và `httpcore2==2.16.2`. **`httpx` và `httpcore` hoàn toàn KHÔNG tồn tại trong `uv.lock`**.
2. **Xung đột Namespace `./data/` ↔ `src/data/`**:
   - Đã chạy `.venv/bin/python` từ thư mục gốc repository: `sys.path[0] == ''`, và `import data` lập tức nạp **`<module 'data' (namespace) from ['.../llm-argument-mining/data']>`** (chính là thư mục chứa CSV `ASAP_2.0-main/`!).
   - `pyproject.toml` hiện chỉ có 3 khóa cấp cao: `['project', 'dependency-groups', 'tool']` — **không có `[build-system]`**, và `pythonpath = ["src"]` chỉ có hiệu lực bên trong `pytest`, hoàn toàn vô hiệu khi chạy `python`, `jupyter` notebook, `uvicorn`, hay `streamlit`.

#### 6.2 Mâu thuẫn Chính xác (`VERIFIED`)
- [ADR-006](../decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md) dòng `28` ghi: *"Cần bổ sung `streamlit` (hoặc `gradio`) + `httpx` vào `pyproject.toml`"*, trong khi `httpx2==2.16.2` đã được `openai` kéo vào sẵn và `TestClient` sử dụng trực tiếp `httpx2`.
- [docs/08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md) §2 đề xuất gói phẳng `src/data/` (`extract_resources.py`, `loader.py`, `splits.py`) trong khi `./data/` tồn tại ngay tại gốc repository và project chưa có package namespace cài đặt được (`[build-system]`).

#### 6.3 Phân tích Nguyên nhân
- `ADR-006` viết theo giả định cũ (FastAPI/OpenAI truyền thống dùng `httpx`) mà chưa kiểm chứng rằng `openai>=3.59.0` và `fastapi>=0.165.0` phiên bản mới đã chuyển sang `httpx2`.
- Cấu trúc `src/core/`, `src/data/` sao chép mẫu thông thường nhưng chưa tính tới thư mục `./data/` đang hiện diện ở gốc repo kết hợp cấu hình `uv` chưa có `[build-system]`.

#### 6.4 Các Phương án Giải quyết (`PROPOSED`)
- **Về `httpx` vs `httpx2`**:
  - **Phương án 6A (Ưu tiên)**: Bỏ `httpx` khỏi danh sách cần cài trong `ADR-006`; dùng `httpx2` (đã có từ `openai`) hoặc `fastapi.testclient.TestClient` cho unit test và UI client gọi REST API. Chỉ cài `httpx` nếu một thư viện ngoài được chọn sau này bắt buộc nhập `import httpx`.
- **Về Cấu trúc Package Python**:
  - **Phương án 6B (Ưu tiên — PEP 517/621 `src`-layout chuẩn)**: Tổ chức toàn bộ mã nguồn dưới **một package namespace duy nhất `src/llm_aes/`** (`src/llm_aes/core/`, `src/llm_aes/data/`, `src/llm_aes/argument_mining/`, `src/llm_aes/scoring/`, `src/llm_aes/evaluation/`, `src/llm_aes/api/`), đồng thời khai báo `[build-system]` (`hatchling` hoặc `uv_build`) trong `pyproject.toml` khi bắt đầu Giai đoạn 1. Mọi nơi (notebook, `uvicorn`, `streamlit`, `pytest`) chỉ dùng `from llm_aes.data.loader import ...` — tuyệt đối không bao giờ chạm `./data/`.
  - **Phương án 6C**: Giữ `src/data/` phẳng và yêu cầu mọi lệnh luôn phải đặt `PYTHONPATH=src`.

#### 6.5 So sánh Ưu nhược điểm Cấu trúc Package

| Tiêu chí | Phương án 6B (`src/llm_aes/` + `[build-system]`) | Phương án 6C (Giữ `src/data/` + `PYTHONPATH=src`) |
| :--- | :--- | :--- |
| **Xung đột với `./data/`** | Triệt tiêu 100% (`import llm_aes.data` không thể đụng `./data/`). | Rất dễ lỗi `ModuleNotFoundError` trong Jupyter notebook, `uvicorn`, `streamlit` nếu quên `PYTHONPATH`. |
| **Tương thích `uv` & `mypy --strict`** | Chuẩn mực đóng gói Python hiện đại (`uv sync` tự cài editable `.`). | Mong manh, phụ thuộc thư mục làm việc hiện tại (`CWD`). |
| **Chi phí chỉnh sửa hiện tại** | Bằng 0 về code vì `src/` hiện đang hoàn toàn rỗng — chỉ cần sửa tên đường dẫn trong tài liệu! | Không có lợi ích vì chưa viết file `.py` nào. |

#### 6.6 Phương án Ưu tiên Đề xuất (`PROPOSED`)
- **Chọn Phương án 6A + 6B**: Không thêm `httpx` thừa; sử dụng `src/llm_aes/` làm namespace gói duy nhất (bổ sung thông tin này qua một ADR mới `ADR-007` hoặc cập nhật trực tiếp `docs/08`, `TASKS.md`, `pyproject.toml` ở đầu Phase 1).

#### 6.7 Tác động tới Kiến trúc và Nghiên cứu
- Loại bỏ hoàn toàn bẫy `import data` khi chạy notebook EDA (`notebooks/01_eda_asap2.ipynb`), chạy API `uvicorn llm_aes.api.app:app`, và kiểm thử `mypy`/`pytest`, đồng thời giữ `uv.lock` gọn nhẹ không cài trùng thư viện HTTP.

#### 6.8 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [docs/decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md](../decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md) (sửa ghi chú `httpx` → `httpx2`)
- [docs/08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md) (cập nhật cây thư mục `src/llm_aes/` & lưu ý `[build-system]`)
- [TASKS.md](../../TASKS.md), [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md), [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md), [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md) (cập nhật đường dẫn `src/llm_aes/...`)
- *(Khuyến nghị)* Tạo `docs/decisions/ADR-007` ghi nhận chuẩn đóng gói `src/llm_aes/`.

---

### ISSUE 7: Acceptance Criteria, Prerequisites, `.env.example`, OCR & Quản lý Git `source_texts.json`/`rubric.json`

#### 7.1 Trích dẫn & Kiểm định Sai lệch Hiện có (`VERIFIED`)
1. **Ánh xạ `AC-*` và Tiền điều kiện sai trong [TASKS.md](../../TASKS.md)**:
   - `T0.3` (L019, duyệt ADR bởi con người) gắn `AC-02` (môi trường `uv`/`ruff`/`mypy`/`pytest`), vốn là tiêu chí kỹ thuật của Phase 1.
   - `T1.3c` (L053, thống kê phân bố nhân khẩu học EDA) gắn `AC-15` (công bằng mô hình trên dự đoán `ŷ - y`, chưa tồn tại ở Phase 1).
   - `T2.2a` (L073, `loader.py`) gắn `AC-03` (EDA notebook).
   - `T2.2c` (L079, `splits.py`) gắn `AC-18` (đóng gói cuối kỳ, `README.md`, luận văn, slide).
   - `T2.1c` (L067) bắt `rubric.json` phải chờ `T2.1b` (xác minh OCR 14 trang `IN*`), dù `asap_scoring_rubric.docx` độc lập hoàn toàn với PDF.
   - `AC-02` ([docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md) L014) đòi hỏi `mypy` & `pytest` thoát mã `0`, nhưng hiện tại `mypy` thoát mã `2` (*không có file `.py` trong `src`*) và `pytest` thoát mã `5` (*không tìm thấy test*).
   - `T1.1c` thiếu **`pytest-asyncio`** (để test `AsyncOpenAI` & scorer), thư viện đếm token (**`tiktoken`** hoặc bộ ước lượng token) cho context-budget guard của `AC-07`, **`mypy` stubs/overrides** (`pandas-stubs`, `types-tqdm`, `ignore_missing_imports` cho `fitz`/`docx`/`lightgbm`/`sklearn`/`scipy`), và việc tách nhóm `[project.optional-dependencies] ui` (Streamlit/Gradio) để không làm phình Phase 1.
2. **Khoảng trống `.env.example`**:
   - File `.env.example` thực tế chỉ có `11` biến máy chủ Docker Compose (`LLM_PORT`, `MODELS_DIR`, `LLAMA_MODEL`, `LLAMA_CTX_SIZE`, `LLAMA_N_GPU_LAYERS`, `LLAMA_THREADS`, `VLLM_MODEL`, `VLLM_MAX_MODEL_LEN`, `VLLM_GPU_MEMORY_UTILIZATION`, `HF_CACHE_DIR`, `HF_TOKEN`).
   - Hoàn toàn **thiếu** biến cấu hình phía Python client cho `src/llm_aes/core/config.py`: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_MAX_MODEL_LEN`, `LLM_TEMPERATURE`, `LLM_TOP_P`, `LLM_MAX_TOKENS`, `LLM_CONCURRENCY`, `LLM_SEED`, `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`.
3. **Đánh giá 3 Phương án OCR cho `5` PDF chỉ ảnh (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`)**:
   - Dữ liệu đã xác minh từ `pdfimages -list`: tổng cộng **`14` trang ảnh** (`IN1`: 4 trang, `IN2`: 4 trang, `IN3`: 4 trang, `IN5`: 1 trang, `IN6`: 1 trang). Đặc biệt trang 2 và trang 3 của `IN1`, `IN2`, `IN3` có kích thước ảnh rất thấp (**`550×422` px ở `55 ppi` và `550×312` px ở `52 ppi`**), trong khi trang 1 & trang 4 đạt `216–264 ppi` / `111 ppi`; `IN5` (`234 ppi`) và `IN6` (`308 ppi`) nét hơn.
   - Hiện trạng công cụ: `pdftoppm` và `gs` đã cài; `tesseract` chưa cài; `Qwen2.5-7B-Instruct` mặc định trong `.env.example` là LLM chỉ nhận văn bản (không phải VLM).
4. **Quản lý `source_texts.json` và `rubric.json` trong Git xét `.gitignore`**:
   - Dòng 1 của `.gitignore` là `data/`, do đó `data/processed/source_texts.json` (chứa công sức xác minh thủ công 14 trang OCR của con người!) và `data/processed/rubric.json` sẽ **không được Git theo dõi**, dễ mất khi dọn thư mục hoặc checkout máy khác. Theo `data/ASAP_2.0-main/README.md`, bộ dữ liệu ASAP 2.0 phát hành dưới giấy phép **Attribution 4.0 International (CC BY 4.0)**.

#### 7.2 Phân tích & So sánh Các Phương án Giải quyết (`PROPOSED`)

##### A. So sánh Phương án OCR (14 trang `IN*`)

| Tiêu chí | Phương án 1: Tesseract thuần (`tesseract-ocr` + `pytesseract`) | Phương án 2: VLM thuần (API/Model đa phương thức ngoài) | Phương án 3: Kết hợp (VLM + Tesseract diff + Soát tay 100%) *(Ưu tiên)* |
| :--- | :--- | :--- | :--- |
| **Chạy local** | Chạy hoàn toàn cục bộ sau khi `apt install tesseract-ocr`. | Không chạy được trên GPU `2 GiB` cục bộ; cần API VLM hoặc GPU từ xa. | Tesseract cục bộ làm đối chứng; VLM gọi 1 lần cho 14 ảnh PNG. |
| **Chi phí** | `$0` (miễn phí, offline). | Rất nhỏ (`14` trang ảnh gọi một lần duy nhất: vài cent hoặc miễn phí theo quota API). | Rất nhỏ (`14` ảnh), có fallback offline nếu API không sẵn sàng. |
| **Độ chính xác** | **Rủi ro lỗi cao ở trang 2–3 (`52–55 ppi`, `550×312` px)**, dễ nhầm số liệu, chú thích, 2 cột. | Rất cao trong giữ bố cục, đoạn văn, tên riêng, số liệu dù ảnh độ phân giải thấp. | **Cao nhất**: tự động `difflib` giữa 2 bản trích xuất đánh dấu ngay mọi từ nghi ngờ cho người soát. |
| **Xác minh thủ công** | Phải tự đọc từng chữ cả 14 trang vì nhiều lỗi vặt. | Nhẹ hơn nhiều nhưng vẫn **bắt buộc** rà soát 100% đối chiếu PNG. | **Tập trung tối đa** vào các điểm khác biệt giữa VLM và Tesseract + đọc kiểm 100%. |

##### B. So sánh Phương án Quản lý Git cho `source_texts.json` & `rubric.json`

| Phương án | Cách thực hiện | Ưu điểm | Nhược điểm |
| :--- | :--- | :--- | :--- |
| **Git-1 (Ưu tiên): Ngoại lệ chọn lọc trong `.gitignore`** | Giữ nguyên đường dẫn `data/processed/...`, thêm ngoại lệ `!data/processed/`, `!data/processed/source_texts.json`, `!data/processed/rubric.json`, `!data/processed/splits/split_manifest.json` (và `anchors.json` nếu muốn; giữ `*.csv` lớn bị ignore). | Không cần đổi đường dẫn trong bất kỳ tài liệu nào; bảo toàn công sức xác minh OCR bằng Git version control (tuân thủ CC BY 4.0 kèm ghi nguồn). | Cần viết đúng cú pháp `.gitignore` (`!data/processed/` trước khi ignore con) và xác nhận chủ dự án đồng ý commit văn bản nguồn trích từ PDF. |
| **Git-2: Tách sang thư mục tracked `resources/asap2/`** | Lưu `source_texts.json`, `rubric.json` ở `resources/asap2/` ngoài `data/`. | Tách rạch ròi `data/` (bị ignore hoàn toàn) với tri thức chuẩn (`tracked`). | Phải sửa đường dẫn ở hầu hết các tài liệu (`TASKS.md`, `03`, `08`, `11`, `12`, `.agents/rules`). |
| **Git-3: Giữ ngoài Git (bị ignore hoàn toàn)** | Giữ `data/` ignore như cũ, chỉ lưu SHA-256 trong `manifest.json`. | Zero thay đổi `.gitignore`. | Rủi ro mất bản sửa thủ công 14 trang OCR; khó tái lập trên máy GPU từ xa. |

#### 7.3 Phương án Ưu tiên Đề xuất (`PROPOSED`)
1. **Sửa ánh xạ `TASKS.md` & `AC-*`**: `T0.3` chỉ dùng `AC-01`; `T1.3c` dùng `AC-03` (thống kê nhân khẩu học EDA, không dùng `AC-15`); `T2.2a` dùng `AC-05`; `T2.2c` dùng `AC-05`; tách `rubric.json` thành `T2.1a` chạy song song không chờ OCR; thêm `T1.1d` làm tiền điều kiện của `T1.2b`; làm rõ `AC-02` áp dụng đầy đủ kể từ khi tạo khung gói `src/llm_aes/` + `tests/test_smoke.py`.
2. **Hoàn thiện danh sách thư viện `T1.1c` & `.env.example`**: Bổ sung `pytest-asyncio`, `tiktoken` (hoặc token counter nhẹ), `pandas-stubs`/`types-tqdm` + cấu hình `mypy` overrides, tách UI (`streamlit` hoặc `gradio`) sang optional group `[project.optional-dependencies] ui`, và bổ sung đầy đủ các biến client `LLM_*` vào `.env.example`.
3. **OCR**: Đề xuất **Phương án 3 (Kết hợp VLM + Tesseract diff + xác minh thủ công 100%)** (hoặc Tesseract + soát tay 100% nếu ràng buộc offline tuyệt đối).
4. **Git**: Đề xuất **Git-1 (ngoại lệ chọn lọc `.gitignore`)** để lưu an toàn `source_texts.json`, `rubric.json`, `split_manifest.json` đã xác minh mà không xáo trộn đường dẫn tài liệu.

#### 7.4 Tác động tới Kiến trúc và Nghiên cứu
- Ngăn chặn lỗi `mypy --strict` / `pytest` ngay khi mở đầu Giai đoạn 1, bảo đảm không bao giờ mất kết quả xác minh OCR thủ công khi chuyển sang máy chủ GPU từ xa, và cung cấp cấu hình `.env.example` hoàn chỉnh cho cả server lẫn client.

#### 7.5 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [TASKS.md](../../TASKS.md) (`T0.3`, `T1.1c`, `T1.2b`, `T1.3c`, `T2.1`, `T2.2a`, `T2.2c`)
- [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md) (`AC-02`, `AC-04`, `AC-05`, `AC-06`)
- [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md) (`REQ-01`–`REQ-06`)
- [docs/decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md](../decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md) & [ADR-002](../decisions/ADR-002-image-pdf-source-text-ocr-strategy.md)
- [docs/09_HARDWARE_AND_RUNTIME.md](../09_HARDWARE_AND_RUNTIME.md) (§5 cập nhật quy tắc `.gitignore` & biến client `.env.example`).

---

### ISSUE 8: Quản trị Trạng thái `ADR-001` đến `ADR-006`

#### 8.1 Trích dẫn & Hiện trạng Đã Xác minh (`VERIFIED`)
- Đã đọc trực tiếp toàn bộ `7` file trong `docs/decisions/`: [README.md](../decisions/README.md), [ADR-001](../decisions/ADR-001-openai-compatible-llm-client-and-compute-tier.md), [ADR-002](../decisions/ADR-002-image-pdf-source-text-ocr-strategy.md), [ADR-003](../decisions/ADR-003-leakage-free-splitting-and-duplicate-handling.md), [ADR-004](../decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md), [ADR-005](../decisions/ADR-005-structured-output-and-fallback-parsing.md), [ADR-006](../decisions/ADR-006-demo-ui-and-experiment-tracking-stack.md).
- Toàn bộ 6 ADR hiện đều giữ nguyên chính xác **`- **Status**: PROPOSED`**.
- [AGENTS.md](../../AGENTS.md) §4.5 và [.agents/rules/research_rules.md](../../.agents/rules/research_rules.md) §4 nghiêm cấm tuyệt đối việc coi ADR đang `PROPOSED` là `ACCEPTED` khi chưa có phê duyệt tường minh từ con người.

#### 8.2 Mâu thuẫn / Rủi ro Chính xác (`VERIFIED`)
- Không có sai phạm trạng thái hiện tại, nhưng **6/6 ADR đang đồng thời là điểm nghẽn mở Gate 0**, và **5/6 ADR** (`ADR-001`, `ADR-002`, `ADR-003`, `ADR-004`, `ADR-006`) đang chứa các điểm cần hiệu chỉnh kỹ thuật/phương pháp luận đã nêu ở `ISSUE 1`–`ISSUE 7` (cộng thêm một ADR kiến trúc đóng gói `ADR-007` còn thiếu về `src/llm_aes/`).

#### 8.3 Phân tích Nguyên nhân
- Các ADR được khởi tạo ở Phase 0 dưới dạng đề xuất để kiểm toán chéo trước khi con người phê duyệt chốt kiến trúc.

#### 8.4 Phương án Giải quyết & Quy trình Chuyển Trạng thái (`PROPOSED`)
- **Phương án 8A (Ưu tiên)**:
  1. Giữ nguyên tất cả `ADR-001`–`ADR-006` ở trạng thái **`PROPOSED`** trong suốt giai đoạn kiểm định này.
  2. Chủ dự án rà soát và lựa chọn các quyết định mở ở Mục 4 bên dưới.
  3. Chỉ sau khi chủ dự án xác nhận bằng văn bản/hội thoại, agent mới thực hiện một đợt đồng bộ duy nhất: (i) cập nhật nội dung sửa đổi vào `ADR-001`–`ADR-006` (+ thêm `ADR-007` cho `src/llm_aes/`), (ii) đổi trạng thái các ADR được duyệt từ `PROPOSED` → **`ACCEPTED`** (kèm ngày phê duyệt), (iii) sửa nhất quán `TASKS.md`, `AGENTS.md`, `docs/03`–`12`, `.agents/rules/`, và (iv) đánh dấu `[x]` cho `T0.3` sau khi đối soát không còn mâu thuẫn.

#### 8.5 So sánh Ưu nhược điểm

| Tiêu chí | Phương án 8A (Sửa mâu thuẫn trước/cùng lúc chuyển `ACCEPTED`) | Chuyển `ACCEPTED` ngay trước khi sửa mâu thuẫn |
| :--- | :--- | :--- |
| **Tính toàn vẹn quản trị** | Đảm bảo mọi ADR `ACCEPTED` là đúng đắn, khả thi, không tự mâu thuẫn. | Khóa cứng các sai sót (`httpx`, nền `E2`/`E3` mơ hồ, `src/data/`). |

#### 8.6 Phương án Ưu tiên Đề xuất (`PROPOSED`)
- **Chọn Phương án 8A**: Giữ `PROPOSED` hiện tại, phê duyệt theo 4 đợt phụ thuộc ở Mục 5, rồi đồng bộ tài liệu trước khi khởi động Phase 1.

#### 8.7 Tác động tới Kiến trúc và Nghiên cứu
- Bảo đảm tuân thủ 100% kỷ luật liêm chính nghiên cứu và ngăn chặn việc triển khai mã nguồn trên các giả định chưa được chốt.

#### 8.8 Danh sách Tài liệu Cần sửa (Sau Phê duyệt)
- [docs/decisions/README.md](../decisions/README.md) & `ADR-001`–`ADR-006` (+ đề xuất `ADR-007`)
- [TASKS.md](../../TASKS.md) (`T0.3`)
- [docs/PROGRESS.md](../PROGRESS.md) & [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md) (`REQ-01`).

---

## 3. Đồ thị Phụ thuộc Giữa Các Quyết định (`ISSUE 1`–`8` & `ADR-001`–`007`)

```mermaid
flowchart TD
    I8["ISSUE 8: Quy trình duyệt ADR (Gate 0)"] --> A7["Đề xuất ADR-007 / ISSUE 6: Gói src/llm_aes/ + bỏ httpx"]
    I8 --> A1["ADR-001 / ISSUE 1 & 7: Hạ tầng GPU từ xa + config.py Giai đoạn 1 + .env client"]
    I8 --> A2["ADR-002 / ISSUE 2 & 7: Chọn OCR (Hybrid/Tesseract) + Git source_texts.json"]
    I8 --> A3["ADR-003 / ISSUE 3 & 4: Loại 20506 toàn tập + splits/ + Bộ điểm Anchor"]
    A1 --> A4["ADR-004 / ISSUE 5: Nền E4/E5 (E2 vs E3) + Tách argument_mining/"]
    A2 --> A4
    A3 --> A4
    A1 --> A5["ADR-005 / ISSUE 5: Schema JSON + Fallback + Không bỏ sót failed"]
    A4 --> A5
    A7 --> A6["ADR-006 / ISSUE 6 & 7: File tracking + Streamlit vs Gradio"]
    A5 --> A6
```

---

## 4. Tổng hợp Quyết định Cần Con người Phê duyệt & Lựa chọn

### Nhóm A — Các Quyết định Chiến lược / Phương pháp Cần Bạn Chọn Trực tiếp
1. **Hạ tầng Tính toán & Mô hình Mục tiêu (`ADR-001`, `ISSUE 1` & `7`)**: Xác nhận nguồn GPU từ xa (`>=24 GiB` VRAM / API tương thích OpenAI) và mô hình mục tiêu cho `E1`–`E5` + `RQ5` (cũng như có cần tải một mô hình `<=3B` Q4 để smoke test cục bộ trên `llama-cpu` hay dùng mock test trong CI).
2. **Công cụ OCR 14 trang `IN*` & Lưu trữ Git (`ADR-002`, `ISSUE 2` & `7`)**: Chọn **OCR Kết hợp (VLM + Tesseract diff + soát tay 100%)** hay **Tesseract cục bộ + soát tay 100%** (offline hoàn toàn); đồng thời xác nhận dùng **ngoại lệ chọn lọc `.gitignore`** để lưu `data/processed/source_texts.json` & `rubric.json` trong Git.
3. **Bộ điểm Anchor & Loại trừ `20506` (`ADR-003`, `ISSUE 3` & `4`)**:
   - Xác nhận loại bỏ **CẢ HAI** bản ghi `AAAOPP13416000020506` khỏi cả `train_ml_fit`, `dev_sample` và `anchor_pool` (`17,300` bài train sạch).
   - Chọn bộ điểm Anchor: **Phương án 4B (`{2, 4, 6}` + dự phòng điểm `5` cho Cowboy)** hay **Phương án 4A (`{2, 4, 5}` đồng nhất cả 7 đề bài)**.
4. **Đồ thị Thực nghiệm `E4`/`E5` & Tách Module (`ADR-004`, `ISSUE 5`)**: Chọn **Phương án 5A (`E4`/`E5` nhánh trên nền `E2` — khuyến nghị)** hay **Phương án 5B (tuyến tính trên nền `E3` kèm reference anchors & `ctx >= 16,384`)**, và phê duyệt tách 3 module `argument_mining/`, `scoring/`, `evaluation/`.
5. **Giao diện Demo (`ADR-006`, `ISSUE 6`)**: Chốt **Streamlit** (khuyến nghị) hay **Gradio**.

### Nhóm B — Các Hiệu chỉnh Kỹ thuật Đã Rõ ràng (Chờ Xác nhận Đồng bộ)
- Áp dụng namespace `src/llm_aes/` + `[build-system]` khi tạo `src/` ở Giai đoạn 1 (`ISSUE 6`, đề xuất lập `ADR-007`).
- Chuyển `config.py` lên Giai đoạn 1 (`T1.2c`), giữ `T1.2b` phụ thuộc `T1.1d`, xóa `+ OCR Done` khỏi Gate 1, tách `rubric.json` khỏi OCR, sửa ánh xạ `AC-*` trong `TASKS.md`, thống nhất `data/processed/splits/` (`dev_5prompt.csv = 400`, `dev_fl2prompt.csv = 100`, `SEED = 42`), giữ nguyên `¨`/`´` trong văn bản học sinh, sửa ghi chú `httpx` → `httpx2` trong `ADR-006`, và khóa quy tắc nhạy `parse_status == "failed"` bằng trung vị tập train theo đề bài trong `ADR-005`.

---

## 5. Thứ tự Phê duyệt ADR Hợp lý (4 Đợt)

1. **Đợt 1 (Nền tảng Gói & Hạ tầng)**:
   - **Đề xuất `ADR-007` (Namespace `src/llm_aes/`)** + **`ADR-001` (Hạ tầng Tính toán, biến `.env` client & trình tự `config.py`)** → Mở khóa cấu trúc `pyproject.toml`, `T1.1c`–`T1.1d` và `T1.2b`–`T1.2d`.
2. **Đợt 2 (Dữ liệu Nguồn & Chia tập — Độc lập nhau, có thể duyệt song song)**:
   - **`ADR-002` (OCR 14 trang `IN*`, xác minh 100% thủ công & Git tracking)** → Mở khóa `T2.1`.
   - **`ADR-003` (Loại `20506` toàn tập, `splits/` & bộ điểm Anchor)** → Mở khóa `T2.2`.
3. **Đợt 3 (Thiết kế Nghiên cứu & Chuẩn Đầu ra — Phụ thuộc Đợt 1 & 2)**:
   - **`ADR-004` (Đồ thị `E1`–`E5`, nền `E2` vs `E3`, tách `argument_mining/`)** → Mở khóa `T3.1`–`T3.2`.
   - **`ADR-005` (`response_format`, fallback 4 tầng, không bỏ sót & loại `partial_fallback` khỏi `AC-13`)** → Mở khóa `T3.3`.
4. **Đợt 4 (Theo dõi Thực nghiệm & Demo UI — Chốt cùng Gate 0 hoặc trước Phase 5)**:
   - **`ADR-006` (File-based tracking, `httpx2`, Streamlit/Gradio & nhóm deps `ui`)** → Mở khóa `T1.1c` (optional group) và `T5.2a`.

---

## 6. Danh sách Tổng hợp Tài liệu Phải Cập nhật Sau Khi Con người Phê duyệt

| Tài liệu | Các Issue Tác động | Nội dung Cập nhật Dự kiến |
| :--- | :--- | :--- |
| [AGENTS.md](../../AGENTS.md) | `ISSUE 3, 6, 8` | Thống nhất phạm vi loại `20506` khỏi cả `train_ml_fit`; cập nhật đường dẫn `src/llm_aes/` nếu áp dụng; giữ/cập nhật quy chiếu ADR. |
| [.agents/rules/data_integrity.md](../../.agents/rules/data_integrity.md) | `ISSUE 3, 4` | Đồng bộ loại `20506` toàn tập train/dev/anchor; đồng bộ đường dẫn `data/processed/splits/`. |
| [.agents/rules/experiment_rules.md](../../.agents/rules/experiment_rules.md) | `ISSUE 5` | Cập nhật mô tả quan hệ `E1`–`E5` khớp phương án 5A hoặc 5B đã duyệt. |
| [TASKS.md](../../TASKS.md) | `ISSUE 1–8` | Đưa `config.py` lên `T1.2c`; thêm `T1.2b`→`T1.1d`; tách `rubric.json` khỏi OCR; sửa `AC-*` trên `T0.3`, `T1.3c`, `T2.2a`, `T2.2c`; tách `argument_mining/` ở Giai đoạn 3; cập nhật `src/llm_aes/` & `T0.3`. |
| [docs/03_DATA_DICTIONARY.md](../03_DATA_DICTIONARY.md) | `ISSUE 4, 6` | Cập nhật `dev_5prompt.csv`, `dev_fl2prompt.csv` trong `splits/`; ghi rõ bảo toàn ký tự `¨`/`´`. |
| [docs/04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md) | `ISSUE 3, 4` | Thống nhất `data/processed/splits/`, cập nhật Check #6 cho `train_ml_fit`, bổ sung largest-remainder + quy tắc tie-break anchor. |
| [docs/06_RESEARCH_PROTOCOL.md](../06_RESEARCH_PROTOCOL.md) | `ISSUE 5` | Cập nhật giả thuyết `RQ2`/`RQ3` khớp nền `E2` hoặc `E3` của `E4`/`E5`. |
| [docs/07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md) | `ISSUE 5` | Khóa cấu hình bảng `E1`–`E5`, cặp kiểm định thống kê (`E4 vs E2` hoặc `E4 vs E3`), và tích hợp `argument_mining/verifier.py`. |
| [docs/08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md) | `ISSUE 5, 6` | Tái cấu trúc sơ đồ/cây thư mục thành `src/llm_aes/` với 3 module tách biệt `argument_mining/`, `scoring/`, `evaluation/` + `[build-system]`. |
| [docs/09_HARDWARE_AND_RUNTIME.md](../09_HARDWARE_AND_RUNTIME.md) | `ISSUE 1, 7` | Bổ sung bảng biến client `.env` và quy tắc ngoại lệ `.gitignore`. |
| [docs/10_IMPLEMENTATION_PLAN.md](../10_IMPLEMENTATION_PLAN.md) | `ISSUE 1, 2, 6` | Sửa sơ đồ Gate 1 (bỏ `+ OCR Done`), đồng bộ Gate 1/Gate 2 và `config.py` ở Phase 1. |
| [docs/11_ACCEPTANCE_CRITERIA.md](../11_ACCEPTANCE_CRITERIA.md) | `ISSUE 3, 4, 5, 7` | Làm rõ `AC-02` (với khung `src/llm_aes/`), `AC-04` (ghép đoạn Score 1 & lọc chrome FL), `AC-05` (`400`/`100`/`17,300`), `AC-06`, `AC-13` (loại `partial_fallback`). |
| [docs/12_TRACEABILITY_MATRIX.md](../12_TRACEABILITY_MATRIX.md) | `ISSUE 1, 5, 6, 7` | Cập nhật đường dẫn `src/llm_aes/...` và ánh xạ `REQ-01`–`REQ-18`. |
| [docs/PROGRESS.md](../PROGRESS.md) | `ISSUE 7, 8` | Cập nhật trạng thái sau khi chốt `ADR-001`–`ADR-007` và bổ sung ghi nhận kiểm định tài liệu. |
| `docs/decisions/README.md` & `ADR-001`–`ADR-006` (+ `ADR-007`) | `ISSUE 1–8` | Hiệu chỉnh nội dung ADR theo lựa chọn của chủ dự án và chỉ chuyển trạng thái sang `ACCEPTED` sau khi được phê duyệt tường minh. |
