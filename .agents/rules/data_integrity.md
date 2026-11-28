---
trigger: model_decision
description: "Áp dụng bất cứ khi nào đọc, chuẩn bị, trích xuất văn bản nguồn hoặc rubric, chọn bài mẫu anchor, hay đánh giá mô hình trên dữ liệu ASAP 2.0 và metadata nhân khẩu học (data leakage, demographic, Official Train, Public Validation, Private Test)."
---

# Quy tắc Bảo toàn Dataset ASAP 2.0 & Chống Rò rỉ

BẮT BUỘC tuân thủ [docs/02_DATASET_AUDIT.md](../../docs/02_DATASET_AUDIT.md), [docs/03_DATA_DICTIONARY.md](../../docs/03_DATA_DICTIONARY.md) và [docs/04_DATA_SPLIT_PROTOCOL.md](../../docs/04_DATA_SPLIT_PROTOCOL.md):

1. **Bảo toàn Dữ liệu Gốc & Phân vùng Chính thức**: TUYỆT ĐỐI KHÔNG sửa CSV/PDF/DOCX gốc, không tự ý sửa `score`/metadata, không tự ý xóa bản ghi (giữ nguyên `17,307` Official Train, `2,257` Official Public Validation, `5,164` Official Private Test), và không tự tạo lại train/test split; giữ nguyên `set` và `pubpriv`.
2. **Cách ly Tuyệt đối Private Test & Quy định Anchor**:
   - Dùng **Official Train** (`17,307`) để huấn luyện baseline ML và tuyển chọn Anchor Essays (`{2, 4, 6}`, riêng `"A Cowboy Who Rode the Waves"` dùng `5`), có `seed` và danh sách ID tái lập; KHÔNG lấy anchor từ `Public Validation` hay `Private Test`, và loại các ID bất thường (`_cleaned` xuyên tập, `AAAOPP13416000020506`, `"NA"`) khỏi tập ứng viên tuyển chọn anchor (không xóa khỏi dataset).
   - Dùng **Official Public Validation** (`2,257`) để phát triển, pilot SLM và điều chỉnh phương pháp.
   - TUYỆT ĐỐI KHÔNG sử dụng **Official Private Test** (`5,164`) cho tinh chỉnh prompt, chọn anchor hay tinh chỉnh siêu tham số.
3. **Thông tin Nhân khẩu học Chỉ dùng cho Đánh giá (Evaluation-Only)**: TUYỆT ĐỐI KHÔNG đưa `economically_disadvantaged`, `student_disability_status`, `ell_status`, `race_ethnicity`, `gender`, `grade_level`, `set` hay `pubpriv` vào prompt của LLM hoặc đặc trưng đầu vào của mô hình ML.
4. **Số từ & Bảo toàn Nội dung Bài viết**: TUYỆT ĐỐI KHÔNG dùng cột `essay_word_count` thô bị sai lệch; luôn dùng `computed_word_count` tính từ văn bản bài viết. TUYỆT ĐỐI KHÔNG sửa lỗi chính tả, ngữ pháp, dấu câu hay làm thay đổi nội dung bài viết học sinh.
5. **Cổng Xác minh Văn bản Nguồn (Source Text Gate)**: `5/7` file PDF nguồn (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`) là file ảnh (gồm `6` trang `52–55 PPI` phải đánh dấu riêng). Dùng `PyMuPDF` trích xuất text trước và `Tesseract OCR` (dependency hệ thống của Giai đoạn 2, không tự cài đặt khi chưa được phép) xử lý các trang ảnh kèm tiền xử lý (`upscale`, `deskew`, `contrast enhancement` — không coi `upscale` là khôi phục thông tin bị mất). BẮT BUỘC từ chối chạy `E2`–`E5` nếu `data/processed/source_texts.json` chưa đánh dấu `verified_by_human: true`.
