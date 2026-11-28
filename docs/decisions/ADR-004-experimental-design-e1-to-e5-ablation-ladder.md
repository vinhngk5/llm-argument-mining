# ADR-004: Thiết kế Tuyến tính `E1 → E5`, Structured Analytic Evaluation 5 Khía cạnh & Tách Module `argument_mining/`

- **Status**: `ACCEPTED` (Phê duyệt chính thức ngày 2026-11-28)
- **Date**: `2026-11-28`

## Bối cảnh (`Context`)

1. Bản kế hoạch ban đầu nhảy từ Kịch bản 2 (`Source-aware + Few-shot`) sang Kịch bản 3 (`CoT + Argument Mining`), gây trộn biến giữa phân tích theo rubric và khai phá cấu trúc lập luận; đồng thời thuật ngữ *"Analytic CoT"* dễ gây hiểu nhầm rằng mô hình cần tiết lộ hidden Chain-of-Thought.
2. File `asap_scoring_rubric.docx` (`Holistic Rating Form`) định nghĩa **5 mệnh đề tiêu chí lặp lại**, và ASAP 2.0 chỉ cung cấp nhãn `score` tổng thể (`1`–`6`), hoàn toàn **không có nhãn ground-truth** cho điểm thành phần (numeric subscores) hay cho Argument Mining.
3. Về kiến trúc phần mềm, việc đặt chung logic Argument Mining và AES trong một module duy nhất gây khó kiểm thử độc lập và khó đánh giá đối chiếu bằng chứng nguồn (`AC-13`).

## Quyết định Đề xuất (`Decision`)

1. **Thiết kế Tuyến tính Tăng dần Từng thành phần `E1 → E2 → E3 → E4 → E5`**:
   - **`E1`**: Zero-shot + Rubric (`assignment_for_prompt` + bài luận + `Holistic Rating Form` `1`–`6`).
   - **`E2`**: `E1` + Source-aware (`+ source_text` đã xác minh).
   - **`E3`**: `E2` + Few-shot Anchor Essays (`3` bài mẫu `{2, 4, 6}` / Cowboy `5` từ `Official Train`, trình bày dưới dạng *Reference Calibration Examples* kèm `human_score`).
   - **`E4`**: `E3` + **Structured Analytic Evaluation** trên **5 khía cạnh chính thức đã được xác định trong tài liệu** (`point_of_view_and_critical_thinking`, `source_evidence_and_reasoning`, `organization_and_coherence`, `language_facility_and_style`, `grammar_usage_and_mechanics`) trước khi kết luận `holistic_score`. Đổi tên từ `Analytic CoT` sang **`Structured Analytic Evaluation`** để **không yêu cầu model tiết lộ hidden Chain-of-Thought**; `E4` cung cấp phân tích rubric định tính có cấu trúc (chưa có Argument Mining).
   - **`E5`**: `E4` + **Structured Argument Mining**, bổ sung việc trích xuất rõ ràng **`Claim`** (`central_claim`, `supporting_claims`), **`Evidence`** (`source_evidence`), **`Reasoning`** (`reasoning_links`) và **`Counterargument`** (`counterclaims_and_rebuttal`) trước bước `Structured Analytic Evaluation` 5 khía cạnh và `holistic_score`.
2. **Tách riêng Kiến trúc Module (`src/llm_aes/argument_mining/` và `src/llm_aes/scoring/`)**:
   - `argument_mining/`: chứa schemas, prompts trích xuất lập luận (`Claim`, `Evidence`, `Reasoning`, `Counterargument`), `extractor.py`, và `verifier.py` (đối chiếu trích dẫn bài viết với `full_text` và đối chiếu `source_evidence` với `source_texts.json`).
   - `scoring/`: chứa schemas chấm điểm `E1`–`E5` (tái sử dụng `ArgumentAnalysis` ở `E5`), `prompts.py`, `parser.py`, và `scorer.py`.
3. **Không Tự tạo Numeric Subscores & Thừa nhận Thiếu Ground-Truth**:
   - **TUYỆT ĐỐI KHÔNG tự tạo numeric subscores (`1`–`6`) khi không có ground-truth tương ứng trong ASAP 2.0.** Các trường của `Structured Analytic Evaluation` (`analytic_feedback` 5 khía cạnh) chỉ lưu nhận xét/phân tích rubric có cấu trúc bằng văn bản; `holistic_score` (`1`–`6` nguyên) là đầu ra điểm số duy nhất.
   - Gắn nhãn `PROPOSED` cho mọi trường `argument_analysis` và `analytic_feedback`; không trình bày như nhãn chuẩn gốc của ASAP 2.0.

## Các Phương án Thay thế Đã xem xét (`Alternatives Considered`)

1. **Tách nhánh `E4`/`E5` về nền `E2` (bỏ anchors khỏi `E4`/`E5`)**: Bị loại bỏ — chủ dự án đã chọn thiết kế tăng dần tuyến tính **`E1 → E2 → E3 → E4 → E5`** để giữ chuỗi hiệu chuẩn liên tục.
2. **Gọi tên `Analytic CoT` kèm numeric subscores `1`–`6`**: Bị loại bỏ — tránh yêu cầu hidden Chain-of-Thought và tránh tạo điểm số thành phần thiếu ground-truth kiểm chứng.
3. **Gộp `argument_mining/` bên trong `scoring/`**: Bị loại bỏ — vi phạm tính mô-đun và gây khó cho kiểm thử độc lập từng tầng chức năng.

## Lý lẽ (`Rationale`)

Lộ trình tăng dần `E1 → E2 → E3 → E4 → E5` với **`Structured Analytic Evaluation`** (không đòi hidden CoT, không bịa numeric subscores) và **`Structured Argument Mining`** cô lập sạch giá trị gia tăng của văn bản nguồn, bài mẫu anchor, phân tích rubric 5 khía cạnh và trích xuất lập luận (`Claim`, `Evidence`, `Reasoning`, `Counterargument`), đồng thời tách riêng `argument_mining/` và `scoring/` để kiểm thử độc lập.

## Hệ quả (`Consequences`)

- **Tích cực**: Cô lập rõ giá trị gia tăng của từng tầng (`E4 vs E3`, `E5 vs E4`); kiến trúc code tách bạch 4 tầng chức năng rõ ràng.
- **Tiêu cực / Điểm cần theo dõi ở Pilot**: Vì `E4` và `E5` mang thêm `3` bài mẫu anchor + `source_text` + bài luận mục tiêu + cấu trúc JSON, tổng token có thể vượt `8,192` trên các bài luận dài (`~7,200–9,450+` tokens). Giai đoạn Pilot trên `Official Public Validation` phải kiểm tra kỹ giới hạn ngữ cảnh của từng SLM/backend (`--max-model-len >= 16384` trên GPU server hoặc kiểm soát chặt token budget ở `prompts.py`).

## Tài liệu Tham chiếu (`References`)

- [05_RUBRIC_SPECIFICATION.md](../05_RUBRIC_SPECIFICATION.md)
- [06_RESEARCH_PROTOCOL.md](../06_RESEARCH_PROTOCOL.md)
- [07_EXPERIMENTAL_PROTOCOL.md](../07_EXPERIMENTAL_PROTOCOL.md)
- [08_SYSTEM_ARCHITECTURE.md](../08_SYSTEM_ARCHITECTURE.md)
