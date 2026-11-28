# ADR-002: Trích xuất Văn bản Nguồn (PyMuPDF + Tesseract OCR), Xác minh Thủ công & Quản lý Git

- **Status**: `ACCEPTED` (Phê duyệt chính thức ngày 2026-11-28)
- **Date**: `2026-11-28`

## Bối cảnh (`Context`)

- Kiểm tra trực tiếp `data/ASAP_2.0-main/ASAP2_source-texts/` cho thấy `2/7` PDF (`FL1`, `FL2` — chỉ có trong Official Train) có lớp văn bản trích xuất được, còn **`5/7` PDF (`IN1`, `IN2`, `IN3`, `IN5`, `IN6` — tổng `14` trang, bao phủ `100%` bài luận Official Public Validation và Official Private Test)** là PDF chỉ chứa ảnh.
- Đặc biệt `6` trang giữa của `IN1`, `IN2`, `IN3` (trang `2`–`3`) có độ phân giải gốc khá thấp (`52–55 ppi`, `550×422` px và `550×312` px).
- Hệ thống hiện chưa cài đặt `tesseract`, và dòng 1 của `.gitignore` (`data/`) đang chặn toàn bộ thư mục `data/`, khiến các file JSON tri thức đã xác minh thủ công có nguy cơ bị mất khỏi lịch sử Git.

## Quyết định Đề xuất (`Decision`)

1. **Công cụ Trích xuất & Tiền xử lý PDF**:
   - **`PyMuPDF` (`fitz`) trích xuất text trước**: Trích xuất văn bản sạch từ các PDF có lớp văn bản (`FL1`, `FL2`) và kết xuất `14` trang của `5` PDF ảnh (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`) ra ảnh đầu vào.
   - **`Tesseract OCR` xử lý các trang image-only**: Dùng `pytesseract` + gói hệ thống `tesseract-ocr` chạy ngoại tuyến cục bộ để nhận dạng văn bản nháp cho `14` trang ảnh `IN*`.
   - **Tiền xử lý ảnh (`Preprocessing`)**: Hỗ trợ **`upscale`**, **`deskew`** và **`contrast enhancement`**. **LƯU Ý BẮT BUỘC: Không coi `upscale` là phương pháp khôi phục thông tin bị mất** — việc phóng đại/tăng độ tương phản chỉ hỗ trợ bộ nhận dạng ký tự, không tái tạo được nét chữ gốc bị suy giảm.
   - **Đánh dấu riêng `6` trang độ phân giải thấp `52–55 PPI`**: Ghi nhận tường minh `IN1` trang `2`–`3`, `IN2` trang `2`–`3` và `IN3` trang `2`–`3` (`550×422` px / `55 ppi` và `550×312` px / `52 ppi`) trong metadata `low_resolution_pages` của `source_texts.json` để kiểm tra trọng tâm.
   - Tách việc trích xuất `asap_scoring_rubric.docx` ra `data/processed/rubric.json` độc lập, không phụ thuộc tiến độ OCR.
2. **Cổng Xác minh Thủ công 100% (Bắt buộc)**:
   - Con người BẮT BUỘC rà soát, đối chiếu 100% từng đoạn văn bản `IN*` với ảnh trang PDF kết xuất, sửa mọi lỗi nhận dạng OCR (đặc biệt trên `6` trang `52–55 PPI` được đánh dấu riêng) trước khi đưa nội dung vào nguồn dữ liệu đã xác minh (`data/processed/source_texts.json` với `verified_by_human: true` và mã SHA-256).
   - Các điều kiện `E2`–`E5` bị chặn thực thi nếu `verified_by_human` khác `true`.
3. **Chính sách Quản lý Git & Dependency Hệ thống**:
   - **Đưa `data/processed/source_texts.json` và `data/processed/rubric.json` đã xác minh vào Git** bằng ngoại lệ chọn lọc trong `.gitignore` (ASAP 2.0 phát hành dưới giấy phép CC BY 4.0).
   - **TUYỆT ĐỐI KHÔNG đưa dữ liệu CSV gốc, các file PDF nguồn hay DOCX thô trong `data/ASAP_2.0-main/` vào Git**.
   - **Dependency cấp hệ thống Giai đoạn 2 (`Phase 2`)**: Vì `tesseract` hiện chưa cài trên máy cục bộ, ghi nhận `tesseract-ocr` là **dependency cần thiết của Giai đoạn 2**; **KHÔNG tự ý cài đặt package cấp hệ thống khi chưa được phép**.

## Các Phương án Thay thế Đã xem xét (`Alternatives Considered`)

1. **Dùng VLM API ngoài để OCR**: Bị tạm gác — phụ thuộc kết nối/chi phí API ngoài trong khi người dùng chọn quy trình `PyMuPDF + Tesseract` chạy ngoại tuyến, kiểm soát được 100% trên máy cục bộ.
2. **Giữ `source_texts.json` và `rubric.json` ngoài Git (bị `.gitignore` bỏ qua)**: Bị loại bỏ — dễ thất thoát công sức xác minh thủ công 14 trang và khó tái lập khi chuyển sang máy chủ GPU khác.

## Lý lẽ (`Rationale`)

`PyMuPDF + Tesseract OCR` là giải pháp hoàn toàn ngoại tuyến, chi phí `$0`, dễ tái lập; kết hợp với bước xác minh thủ công bắt buộc 100% cho `14` trang và đưa kết quả đã kiểm chứng vào Git sẽ giải quyết triệt để rủi ro sai sót của trang ảnh độ phân giải thấp và bảo toàn khả năng tái lập.

## Hệ quả (`Consequences`)

- **Tích cực**: Chạy độc lập không phụ thuộc API ngoài; dữ liệu `source_texts.json` và `rubric.json` có phiên bản hóa trong Git mà vẫn giữ nguyên đường dẫn `data/processed/`.
- **Tiêu cực / Hành động Tiếp theo**: Thêm các thư viện Python `pymupdf` và `pytesseract` vào `pyproject.toml` ở Giai đoạn 1 (`T1.1c`) và mở ngoại lệ chọn lọc trong `.gitignore` ở `T1.1d`; ghi nhận gói hệ thống `tesseract-ocr` là dependency cần thiết của **Giai đoạn 2 (`T2.1b`)** và chỉ cài đặt sau khi được chủ dự án cho phép; người thực hiện phải đánh dấu riêng và kiểm tra kỹ `6` trang `52–55 PPI` của `IN1`–`IN3` trong `T2.1c` (không coi `upscale` là phương pháp khôi phục thông tin bị mất).

## Tài liệu Tham chiếu (`References`)

- [02_DATASET_AUDIT.md §4](../02_DATASET_AUDIT.md)
- [03_DATA_DICTIONARY.md §3.1–§3.2](../03_DATA_DICTIONARY.md)
- [06_RESEARCH_PROTOCOL.md (`TV-06`)](../06_RESEARCH_PROTOCOL.md)
