# ADR-003: Bảo toàn Phân vùng Chính thức ASAP 2.0 & Tuyển chọn Anchor `{2, 4, 6}` Tái lập

- **Status**: `ACCEPTED` (Phê duyệt chính thức ngày 2026-11-28)
- **Date**: `2026-11-28`

## Bối cảnh (`Context`)

1. Bộ dữ liệu ASAP 2.0 đã được nhà phát hành phân chia sẵn thành 3 phân vùng chính thức (`set` và `pubpriv`): **Official Train** (`17,307` bài, `7` đề bài), **Official Public Validation** (`2,257` bài, `5` đề bài `IN*`), và **Official Private Test** (`5,164` bài, `5` đề bài `IN*`).
2. Kiểm toán dữ liệu phát hiện các bất thường tự nhiên trong bản phát hành gốc: `2` cặp `_cleaned` trùng xuyên tập (`AAAOPP13416000071020_cleaned` ở Train vs Public; `AAAOPP13416000168299_cleaned` ở Train vs Private), `4` cặp trùng trong Train gồm cặp mâu thuẫn nhãn `AAAOPP13416000020506` (`score=3` vs `_cleaned score=2`), `28` dòng `"NA"` trên một số cột metadata, và `289` dòng có `essay_word_count` thô sai lệch.
3. Đề bài `"A Cowboy Who Rode the Waves"` có `0` bài luận đạt `score = 6` trong cả Official Train (`1,648` bài) lẫn Test (`527` bài), nhưng có `10` bài đạt `score = 5` trong Official Train.

## Quyết định Đề xuất (`Decision`)

1. **Bảo toàn Tuyệt đối Dữ liệu Gốc & 3 Phân vùng Chính thức**:
   - **KHÔNG** tự ý xóa bản ghi, không sửa `score` hay metadata, không tự tạo lại train/test split, và không làm thay đổi nội dung bài viết học sinh; giữ nguyên `set` và `pubpriv`:
     - **Official Train (`17,307`)**: Dùng để huấn luyện baseline ML (`B0a`, `B0b`) và tuyển chọn Anchor Essays.
     - **Official Public Validation (`2,257`)**: Dùng để phát triển, pilot SLM và điều chỉnh phương pháp.
     - **Official Private Test (`5,164`)**: Đánh giá cuối cùng (cách ly tuyệt đối, không dùng để tối ưu prompt hay chọn tham số).
   - Mọi bất thường (`_cleaned` xuyên tập, `AAAOPP13416000020506`, `"NA"`, `essay_word_count`) được **giữ nguyên trong dataset, ghi nhận đầy đủ trong báo cáo** và thực hiện phân tích độ nhạy (bổ sung kết quả khi loại trừ `2` cặp xuyên tập) thay vì xóa dữ liệu.
2. **Quy tắc Tuyển chọn Anchor Essays (`data/processed/splits/anchors.json`)**:
   - Anchor Essays PHẢI được lựa chọn duy nhất từ **Official Train** (`seed = 42`, xuất danh sách `essay_id` tái lập); TUYỆT ĐỐI KHÔNG lấy bài từ `Official Public Validation` hay `Official Private Test`.
   - Bộ điểm Anchor chuẩn: **`{2, 4, 6}`** (3 bài/đề bài). Riêng đề bài **`"A Cowboy Who Rode the Waves"`** sử dụng **score `5`** thay thế cho score `6` vì Official Train không có bài score `6` (`fallback_used: true`).
   - Dù không xóa các bản ghi bất thường khỏi dataset, bộ lọc tuyển chọn ứng viên anchor BẮT BUỘC **loại trừ khỏi tập ứng viên anchor** các ID bất thường (`_cleaned` trùng xuyên tập, cặp mâu thuẫn nhãn `AAAOPP13416000020506`, và `18` dòng thiếu `assignment` ở Train), sau đó chọn bài gần trung vị `computed_word_count` của từng `(prompt_name, score)` (tie-break theo `essay_id` tăng dần).

## Các Phương án Thay thế Đã xem xét (`Alternatives Considered`)

1. **Xóa `7` bản ghi bất thường khỏi Official Train (`17,307` → `17,300`) và tự cắt `dev_sample` từ Train**: Bị loại bỏ — vi phạm **Nguyên tắc Bảo toàn Dataset ASAP 2.0**, làm sai lệch phân vùng chuẩn do nhà phát hành công bố.
2. **Dùng bộ anchor `{2, 4, 5}` cho cả 7 đề bài**: Bị loại bỏ — không tận dụng được ví dụ thực tế của bậc điểm `6` trên 6 đề bài còn lại.

## Lý lẽ (`Rationale`)

Giữ nguyên 100% `17,307 / 2,257 / 5,164` bảo đảm tính so sánh chuẩn mực tuyệt đối với mọi công trình sử dụng ASAP 2.0, trong khi quy tắc lọc ứng viên anchor và bộ điểm `{2, 4, 6}` (Cowboy dùng `5`) bảo đảm ví dụ Few-shot sạch, tái lập và không bị rò rỉ xuyên tập.

## Hệ quả (`Consequences`)

- **Tích cực**: Tương thích 100% với phân vùng gốc `set` / `pubpriv`; không phát sinh sai số do cắt dữ liệu; quy trình anchor hoàn toàn tái lập qua `seed=42` và `anchors.json`.
- **Tiêu cực / Lưu ý**: Do giữ nguyên `2` bản sao `_cleaned` xuyên tập và ca `20506` trong dataset, báo cáo đánh giá cần ghi chú rõ và chạy thêm thống kê độ nhạy; với `28` dòng `assignment="NA"`, lớp nạp runtime chỉ tra cứu `assignment` chuẩn theo `prompt_name` trong bộ nhớ khi dựng prompt mà không ghi đè CSV gốc.

## Tài liệu Tham chiếu (`References`)

- [02_DATASET_AUDIT.md](../02_DATASET_AUDIT.md)
- [03_DATA_DICTIONARY.md](../03_DATA_DICTIONARY.md)
- [04_DATA_SPLIT_PROTOCOL.md](../04_DATA_SPLIT_PROTOCOL.md)
