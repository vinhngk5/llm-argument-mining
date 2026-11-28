# ADR-005: Bắt buộc Đầu ra Có cấu trúc JSON & Quy trình Xử lý Parse Failure Minh bạch

- **Status**: `ACCEPTED` (Phê duyệt chính thức ngày 2026-11-28)
- **Date**: `2026-11-28`

## Bối cảnh (`Context`)

- Các điều kiện `E1`–`E5` đòi hỏi đầu ra JSON có cấu trúc đọc bằng máy tất định (`holistic_score` số nguyên `1..6`, `analytic_feedback` 5 khía cạnh ở `E4`–`E5`, và `argument_analysis` ở `E5`) trên `2,257` bài `Official Public Validation` và `5,164` bài `Official Private Test` cho mỗi điều kiện.
- Các SLM/LLM lượng tử hóa chạy qua `Ollama`, `llama.cpp` hoặc `vLLM` đôi khi bọc JSON trong Markdown fence, sai schema hoặc bị cắt cụt đầu ra.
- Việc dùng median score để điền bù hay âm thầm loại bỏ các dòng lỗi khỏi báo cáo sẽ làm sai lệch đánh giá độ tin cậy thực sự của mô hình.

## Quyết định Đề xuất (`Decision`)

1. **Cưỡng chế Đầu ra Có cấu trúc JSON (Structured Output)**:
   - Dùng Pydantic v2 schemas (`src/llm_aes/argument_mining/schemas.py`, `src/llm_aes/scoring/schemas.py`) kết hợp `response_format` (`json_schema` / guided decoding khi `Ollama`/`llama.cpp`/`vLLM` hỗ trợ, dự phòng `json_object` + mô tả schema trong prompt) qua `chat.completions.create(...)` để luôn thu lại được `raw_output` và `finish_reason`.
2. **Quy trình Parse & Retry Đã Chốt (`src/llm_aes/scoring/parser.py`, `scorer.py`)**:
   - **Bước 1 — Parse JSON**: Chạy `Model.model_validate_json()` (hỗ trợ tước Markdown code fence / trích xuất JSON object hợp lệ để validate theo Pydantic v2; **không** dùng regex đoán điểm số tự do để thay thế cấu trúc JSON lỗi).
   - **Bước 2 — Retry tối đa `2` lần (`max_retries = 2`)**: Thử gọi lại mô hình một cách tất định (`temperature = 0.0`, giữ log số `retries` thực tế).
   - **Bước 3 — Khi vẫn thất bại sau `2` lần retry**:
     - Đặt **`holistic_score = null`** (tức `predicted_score = null` trong `predictions.jsonl`).
     - Giữ **`parse_status = "failed"`**.
     - **Ghi chi tiết lỗi vào `outputs/runs/<run_id>/failures.jsonl`** (gồm `essay_id`, `prompt_name`, `condition`, `retries`, `finish_reason`, `error_type`, `error_message`, `raw_output`, `timestamp_utc`).
3. **Cấm Điền bù Median Score & Quy tắc Báo cáo/So sánh Nhất quán**:
   - **TUYỆT ĐỐI KHÔNG sử dụng median score của `Official Train`** (hoặc bất kỳ giá trị suy đoán/imputation nào) để thay thế kết quả parse thất bại.
   - **TUYỆT ĐỐI KHÔNG tự ý loại bỏ hay che giấu các trường hợp thất bại khỏi báo cáo**.
   - Bắt buộc báo cáo tường minh **`scoring_success_rate`** (`n_valid / N`) và **`failure_rate`** (`n_failed / N`) cùng **`JSON validity`** cho mọi lần chạy Pilot và thực nghiệm chính thức.
   - Khi tính metrics (`QWK`, `MAE`, v.v.), **công khai số lượng bài bị thất bại (`n_failed`)** và **áp dụng quy tắc so sánh nhất quán giữa các model**: tính các chỉ số độ chính xác trên tập hợp lệ đã chấm thành công (`valid_only` kèm hiển thị `n_valid / N` và `scoring_success_rate`), đồng thời bổ sung so sánh ghép cặp công bằng trên **tập giao hợp lệ chung (`common_valid_intersection`)** giữa các mô hình/điều kiện được đối chiếu.

## Các Phương án Thay thế Đã xem xét (`Alternatives Considered`)

1. **Thay thế kết quả thất bại bằng median score của Official Train (hoặc trích xuất regex tự do)**: Bị loại bỏ — làm nhiễu kết quả chấm điểm của SLM bằng hằng số nhân tạo và che khuất độ ổn định JSON thực tế.
2. **Âm thầm loại bỏ các bài luận không parse được khỏi bảng báo cáo**: Bị loại bỏ — tạo ra thiên vị sống sót (survivorship bias).

## Lý lẽ (`Rationale`)

Giữ `holistic_score = null`, `parse_status = "failed"` và ghi nhận vào `failures.jsonl` sau tối đa `2` lần retry bảo đảm tính liêm chính khoa học tuyệt đối: tách bạch rạch ròi khả năng tuân thủ cấu trúc (`scoring_success_rate` / `failure_rate`) với chất lượng chấm điểm (`QWK` / `MAE`), giúp lựa chọn mô hình ở giai đoạn Pilot một cách công bằng và trung thực.

## Hệ quả (`Consequences`)

- **Tích cực**: Dấu vết kiểm toán đầy đủ ở cả `predictions.jsonl` và `failures.jsonl`; không cần quy ước nội suy giả tạo; đơn giản hóa và tăng độ tin cậy unit test cho `parser.py`.
- **Tiêu cực**: Cần cấu hình capability flags theo `LLM_PROVIDER` trong `src/llm_aes/core/llm_client.py` vì mức hỗ trợ `json_schema` khác nhau giữa `Ollama`, `llama.cpp`, `vLLM` và remote API; các chỉ số `evaluate.py` và `stats.py` phải xử lý đúng giá trị `null` khi tính cả `valid_only` lẫn `common_valid_intersection`.

## Tài liệu Tham chiếu (`References`)

- [07_EXPERIMENTAL_PROTOCOL.md §3 & §7](../07_EXPERIMENTAL_PROTOCOL.md)
- [08_SYSTEM_ARCHITECTURE.md §4.3](../08_SYSTEM_ARCHITECTURE.md)
