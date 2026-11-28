# 04 — Giao thức Bảo toàn Phân vùng Chính thức ASAP 2.0 & Tuyển chọn Anchor Essays

> **Trạng thái Tài liệu**: Giao thức Đề xuất Tuân thủ Nguyên tắc Bảo toàn Dataset ASAP 2.0 (Chờ xác nhận cuối cùng cho ADR-003)  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [02_DATASET_AUDIT.md](02_DATASET_AUDIT.md) | [03_DATA_DICTIONARY.md](03_DATA_DICTIONARY.md) | [06_RESEARCH_PROTOCOL.md](06_RESEARCH_PROTOCOL.md) | [07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md) | [ADR-003](decisions/ADR-003-leakage-free-splitting-and-duplicate-handling.md)

---

## 1. Nguyên tắc Bảo toàn Phân vùng Chính thức ASAP 2.0

Bộ dữ liệu ASAP 2.0 đã được nhà phát hành phân chia thành 3 phân vùng chính thức thông qua hai trường `set` và `pubpriv`. Dự án **TUYỆT ĐỐI KHÔNG tự tạo lại train/test split, KHÔNG xóa bản ghi và KHÔNG sửa đổi nhãn/metadata gốc**:

| Phân vùng Chính thức | Nguồn & Bộ lọc Chính thức | Số lượng Bất biến | Vai trò Trong Nghiên cứu |
| :--- | :--- | :---: | :--- |
| **Official Train** | `ASAP_2_Final_github_train.csv` (`set="train"`, `pubpriv="0"`) | **`17,307`** (`7` đề bài) | Huấn luyện baseline ML (`B0a`, `B0b`) & lựa chọn **Anchor Essays** cho Few-shot Prompting (`E3`–`E5`). |
| **Official Public Validation** | `ASAP_2_Final_github_test.csv` (`set="test"`, `pubpriv="public"`) | **`2,257`** (`5` đề bài `IN*`) | Phát triển, chạy Pilot SLM (lựa chọn model theo `QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency`, tài nguyên phần cứng) và điều chỉnh phương pháp. |
| **Official Private Test** | `ASAP_2_Final_github_test.csv` (`set="test"`, `pubpriv="private"`) | **`5,164`** (`5` đề bài `IN*`) | **Đánh giá khóa cuối cùng** — TUYỆT ĐỐI KHÔNG dùng để tối ưu prompt, chọn anchor, chọn model hay tinh chỉnh siêu tham số. |

---

## 2. Xử lý các Bất thường Đã phát hiện (Không Xóa/Sửa Dữ liệu Gốc)

Trong quá trình kiểm toán ([02_DATASET_AUDIT.md](02_DATASET_AUDIT.md)), các bất thường sau đã được xác minh:
1. **`2` cặp `_cleaned` trùng xuyên tập**: `AAAOPP13416000071020_cleaned` (Train vs Public) và `AAAOPP13416000168299_cleaned` (Train vs Private).
2. **`4` cặp trùng lặp trong Train**: gồm `3` cặp đồng nhất nhãn và `1` cặp mâu thuẫn nhãn (`AAAOPP13416000020506` score `3` vs `_cleaned` score `2`).
3. **`28` dòng `"NA"`** ở cột `assignment`, `essay_word_count`, `gender`, `race_ethnicity`, `ell_status`, `economically_disadvantaged`, `student_disability_status` (`18` Train, `4` Public, `6` Private).
4. **`289` dòng `essay_word_count` bị sai lệch** do đệm khoảng trắng ở cuối bài.

**Quy tắc Áp dụng**:
- **Giữ nguyên 100% các bản ghi này trong `Official Train` (`17,307`), `Official Public Validation` (`2,257`) và `Official Private Test` (`5,164`)**; ghi nhận đầy đủ trong báo cáo.
- **Đánh giá Độ nhạy (Sensitivity Analysis)**: Khi báo cáo kết quả cho baseline ML (`B0a`, `B0b`) hoặc tập tổng hợp, công bố kết quả chính trên toàn bộ phân vùng chính thức (`2,257` Public / `5,164` Private), kèm bảng phụ chú đánh giá độ nhạy nếu loại riêng 2 cặp trùng xuyên tập để minh bạch khoa học.
- **Dựng Đặc trưng/Prompt Trong Bộ nhớ**: Dùng `computed_word_count` (thay vì `essay_word_count`), tra cứu `assignment_for_prompt` theo `prompt_name` cho `28` dòng `"NA"`, và chỉ cắt khoảng trắng đệm cuối chuỗi (`rstrip`) khi gửi prompt vào LLM (không sửa nội dung chữ viết hay lỗi của học sinh).

---

## 3. Quy trình Tuyển chọn Anchor Essays (`data/processed/splits/anchors.json`)

Anchor Essays phục vụ `E3`–`E5` PHẢI tuân thủ quy tắc nghiêm ngặt:
1. **Nguồn Duy nhất**: CHỈ được lựa chọn từ **Official Train (`17,307` bài)**. TUYỆT ĐỐI KHÔNG lấy bài từ `Official Public Validation` hay `Official Private Test`.
2. **Tính Tái lập**: Sử dụng **`RANDOM_SEED = 42`**, sắp xếp theo `essay_id` tăng dần trước khi lọc và lưu danh sách ID cố định tại `data/processed/splits/anchors.json`.
3. **Bộ Điểm Chuẩn & Dự phòng Cowboy (`ADR-003`)**:
   - Chọn **`3` bài mẫu cho mỗi đề bài** tương ứng với bộ điểm **`{2, 4, 6}`**.
   - Riêng đề bài **`"A Cowboy Who Rode the Waves"`** (do Official Train có `0` bài đạt điểm `6`): bắt buộc sử dụng **`score = 5`** thay thế cho điểm `6` (bộ điểm **`{2, 4, 5}`**, ghi `fallback_used: true` trong `anchors.json`).
4. **Lọc Ứng viên Sạch (Không xóa khỏi Dataset)**: Khi chọn ứng viên từ Official Train để làm ví dụ Few-shot, loại khỏi danh sách ứng viên tuyển chọn:
   - Toàn bộ `6` cặp `base_essay_id` có va chạm `_cleaned` (bao gồm `2` bản sao trùng xuyên tập và cặp mâu thuẫn nhãn `AAAOPP13416000020506`).
   - `18` dòng Train có `assignment == "NA"`.
   - Các bài có độ dài ngoài khoảng `[p25, p75]` của ô `(prompt_name, score)` (để tránh bài ngoại lai quá ngắn hoặc quá dài gây tràn ngữ cảnh).
5. **Quy tắc Chọn & Tie-Break Tất định**: Trong mỗi ô `(prompt_name, score)` đủ điều kiện, chọn bài có `|computed_word_count - median_prompt_score|` nhỏ nhất; nếu bằng nhau, chọn `essay_id` nhỏ nhất theo thứ tự từ điển (tie-break tất định).

---

## 4. Sử dụng Official Public Validation & Official Private Test trong Thực nghiệm

- **Official Public Validation (`2,257` bài)**:
  - Dùng cho thử nghiệm kỹ thuật, chạy Pilot SLM cục bộ (`QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency`, tài nguyên phần cứng) để lựa chọn mô hình, và kiểm chứng prompt/schema.
  - Có thể sinh một danh sách ID tiểu mẫu phân tầng tái lập (`public_pilot_ids.json`, `seed=42`) **nằm hoàn toàn trong `2,257` bài Public Validation** cho các vòng lặp smoke/pilot nhanh trên SLM cục bộ, trước khi chạy toàn bộ `2,257` bài Public Validation.
- **Official Private Test (`5,164` bài)**:
  - Khóa hoàn toàn trong suốt quá trình phát triển và pilot.
  - Chỉ chạy một lần cho từng điều kiện sau khi prompt, schema, anchor IDs và lựa chọn mô hình từ Pilot đã được đóng băng.
- **Cross-Validation Nội bộ trên Official Train (chỉ cho `B0a`, `B0b`)**:
  - Sử dụng **5-fold StratifiedGroupKFold** gom nhóm theo `base_essay_id` và phân tầng theo `prompt_name × score` trên `17,307` bài Official Train để tinh chỉnh siêu tham số ML (tránh trùng lặp nội bộ làm lạc quan hóa OOF CV), sau đó đánh giá trên `2,257` Public Validation và `5,164` Private Test.

---

## 5. Kiểm tra Xác minh Tự động (`tests/test_splits.py`)

Bộ kiểm thử tự động BẮT BUỘC xác minh:
1. Số lượng bản ghi đọc vào khớp chính xác: `Official Train == 17,307`, `Official Public Validation == 2,257`, `Official Private Test == 5,164`.
2. Toàn bộ `essay_id` trong `anchors.json` đều thuộc `Official Train` (`set == "train"`).
3. `set(anchors.base_essay_id) & set(public_val.base_essay_id) == empty` và `set(anchors.base_essay_id) & set(private_test.base_essay_id) == empty`.
4. Không có ID nào thuộc nhóm bất thường (`_cleaned` va chạm, `20506`, `18` dòng `NA`) xuất hiện trong `anchors.json`.
5. Bộ điểm trong `anchors.json` khớp `{2, 4, 6}` cho 6 đề bài và `{2, 4, 5}` (`fallback_used == true`) cho `"A Cowboy Who Rode the Waves"`.
6. Nếu có `public_pilot_ids.json`, 100% ID trong đó phải thuộc `Official Public Validation` (`pubpriv == "public"`).
