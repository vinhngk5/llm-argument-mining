# 03 — Từ điển Dữ liệu & Schema Artifact Đã xử lý

> **Trạng thái Tài liệu**: Schema Thô Đã xác minh + Hợp đồng Đọc Bảo toàn & Artifact Đề xuất  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [02_DATASET_AUDIT.md](02_DATASET_AUDIT.md) | [04_DATA_SPLIT_PROTOCOL.md](04_DATA_SPLIT_PROTOCOL.md) | [05_RUBRIC_SPECIFICATION.md](05_RUBRIC_SPECIFICATION.md) | [07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md)

---

## 1. Schema CSV Thô (`ASAP_2_Final_github_train.csv`, `ASAP_2_Final_github_test.csv`) — `VERIFIED`

Cả hai file CSV đều có chung chính xác `15` cột theo thứ tự giống hệt nhau, mã hóa UTF-8 không BOM, sử dụng chuỗi ký tự `"NA"` làm giá trị đại diện cho dữ liệu bị thiếu (`0` chuỗi rỗng). **Dữ liệu CSV gốc được bảo toàn nguyên vẹn 100%.**

| STT | Tên cột | Kiểu CSV Thô | Kiểu Sau phân tích | Giá trị Hợp lệ / Quan sát được | Số lượng Thiếu (`Train / Public+Private`) | Bất thường Đã biết & Vai trò Cho phép |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | `essay_id` | `str` | `str` | Hex `7` ký tự, chữ số+`_cleaned` `15` ký tự, `AAA*` `20` ký tự, `AAA*_cleaned` `28` ký tự | `0` / `0` | **Chỉ là mã định danh**. `135` mã kết thúc bằng `_cleaned`; `6` cặp va chạm `base_essay_id`. Tuyệt đối không dùng làm đặc trưng. |
| 2 | `score` | `str` (`"1"`–`"6"`) | `int` (`1..6`) | Số nguyên `{1, 2, 3, 4, 5, 6}` | `0` / `0` | **Nhãn mục tiêu gốc (bất biến)**. Mất cân bằng nặng (`6` chiếm `<1%`). |
| 3 | `full_text` | `str` | `str` | Bài luận học sinh (`150`–`1,656` từ ws; tối đa `20,459` ký tự) | `0` / `0` | **Đầu vào mô hình chính (bất biến)**. Chứa `\xa0`, byte C1 CP1252, `¨`/`´`, khoảng trắng đệm cuối bài, nhãn PII (`PROPER_NAME`, v.v.), ngắt đoạn `\n\n`. |
| 4 | `set` | `str` | `Literal["train", "test"]` | `"train"` (`17,307`), `"test"` (`7,421`) | `0` / `0` | **Khóa phân vùng chính thức**. Cấm đưa vào prompt/đặc trưng. |
| 5 | `pubpriv` | `str` | `str` | Train: `"0"` (`17,307`); Public Val: `"public"` (`2,257`); Private Test: `"private"` (`5,164`) | `0` / `0` | **Khóa phân vùng chính thức (`Public Validation` vs `Private Test`)**. Cấm đưa vào prompt/đặc trưng. |
| 6 | `assignment` | `str` | `str \| None` | 7 hướng dẫn đề bài chuẩn + `"NA"` | `18` / `10` (`4` pub, `6` priv) | **Đầu vào mô hình**. Giữ nguyên `"NA"` trong CSV; tra cứu `assignment_for_prompt` theo `prompt_name` trong bộ nhớ khi dựng prompt cho `28` dòng `"NA"`. |
| 7 | `prompt_name` | `str` | `str` | 7 đề bài ở Official Train; 5 đề bài ở Public Val & Private Test | `0` / `0` | **Khóa đề bài & biến phân nhóm**. Dùng để nối với `source_texts.json`. |
| 8 | `economically_disadvantaged` | `str` | `str \| None` | `"Economically disadvantaged"`, `"Not economically disadvantaged"`, `"NA"` | `4,019` / `10` | **CHỈ DÙNG ĐỂ ĐÁNH GIÁ (Công bằng)**. Cấm đưa vào prompt/đặc trưng. |
| 9 | `student_disability_status` | `str` | `str \| None` | `"Not identified as having disability"`, `"Identified as having disability"`, `"NA"` | `4,019` / `10` | **CHỈ DÙNG ĐỂ ĐÁNH GIÁ (Công bằng)**. Cấm đưa vào prompt/đặc trưng. |
| 10 | `ell_status` | `str` | `str \| None` | `"No"`, `"Yes"`, `"NA"` | `240` / `230` | **CHỈ DÙNG ĐỂ ĐÁNH GIÁ (Công bằng)**. Cấm đưa vào prompt/đặc trưng. |
| 11 | `race_ethnicity` | `str` | `str \| None` | 6 nhóm (`White`, `Hispanic/Latino`, `Black/African American`, `Two or more races/Other`, `Asian/Pacific Islander`, `American Indian/Alaskan Native`) + `"NA"` | `19` / `13` | **CHỈ DÙNG ĐỂ ĐÁNH GIÁ (Công bằng)**. Cấm đưa vào prompt/đặc trưng. |
| 12 | `gender` | `str` | `str \| None` | `"F"`, `"M"`, `"NA"` | `18` / `10` | **CHỈ DÙNG ĐỂ ĐÁNH GIÁ (Công bằng)**. Cấm đưa vào prompt/đặc trưng. |
| 13 | `grade_level` | `str` | `int` (`6, 8, 9, 10`) | `{6, 8, 9, 10}` ở Train; `{6, 8, 10}` ở Public Val & Private Test | `0` / `0` | **CHỈ DÙNG ĐỂ ĐÁNH GIÁ**. Trùng chập hoàn toàn (1-1) với `prompt_name`. |
| 14 | `essay_word_count` | `str` | `int \| None` | `148`–`8,944` (train), `150`–`1,213` (test), `"NA"` (`28`) | `18` / `10` | **KHÔNG DÙNG CỘT NÀY TRONG MÔ HÌNH**. Bị sai lệch do đệm khoảng trắng cuối bài trên `289` dòng (`>50` từ chênh lệch). Luôn dùng `computed_word_count`. |
| 15 | `task` | `str` | `str` | `"Text dependent"` (`24,728` / `100%`) | `0` / `0` | **Chỉ là metadata** (hằng số trên toàn bộ tập dữ liệu). |

---

## 2. Trường Suy xuất trong Bộ nhớ & Quy tắc Bảo toàn Nội dung Bài viết (`PROPOSED`)

Khi `src/llm_aes/data/loader.py` nạp bản ghi ở runtime (KHÔNG sửa hoặc ghi đè CSV gốc):
1. **`partition`**: Xác định từ `(set, pubpriv)`: `"official_train"`, `"official_public_val"`, hoặc `"official_private_test"`.
2. **`base_essay_id`**: `essay_id.removesuffix("_cleaned")` (chỉ dùng để phát hiện trùng lặp khi chọn `anchor_pool`, viết kiểm thử và phân tích độ nhạy).
3. **`prompt_essay_text` (Bảo toàn nội dung bài viết)**:
   - Bảo toàn nguyên vẹn nội dung chữ viết, chính tả, ngữ pháp, dấu câu, xuống dòng (`\n\n`), ký tự bàn phím quốc tế (`¨`, `´`), và nhãn ẩn danh PII (`PROPER_NAME`, v.v.) trong `full_text`.
   - Khi truyền vào ngữ cảnh LLM, chỉ cắt bỏ khoảng trắng/NBSP thừa ở phần đuôi (`full_text.rstrip(" \t\u00a0")`) nhằm tránh `19,310` khoảng trắng đệm cuối bài gây tràn context window mà không làm thay đổi bất kỳ từ hay dấu câu nào của học sinh.
   - **CẤM TUYỆT ĐỐI**: KHÔNG sửa lỗi chính tả, ngữ pháp, chuẩn hóa biến đổi từ ngữ, đổi chữ hoa/thường hay xóa ký tự đặc trưng trong bài viết học sinh.
4. **`computed_word_count`**: `len(full_text.split())` (đếm trên chuỗi tách khoảng trắng mà không làm biến đổi nội dung bài viết; khác 0 trên 100% dòng).
5. **`paragraph_count`**: Số đoạn khác rỗng khi tách theo `\n\n` (đặc trưng phụ trợ cho `B0b` và EDA).
6. **`assignment_for_prompt`**: Lấy nguyên giá trị `assignment` gốc nếu khác `"NA"`; chỉ tra cứu theo `prompt_name` trong bộ nhớ khi `assignment == "NA"` (`28` dòng) để đảm bảo prompt đầy đủ đề bài.

---

## 3. Schema Tri thức & Artifact Đã xử lý (`PROPOSED` — Chưa triển khai)

### 3.1 `data/processed/source_texts.json` *(Lưu trong Git qua ngoại lệ `.gitignore`)*
```json
{
  "schema_version": "1.0",
  "prompts": {
    "Driverless cars": {
      "prompt_name": "Driverless cars",
      "grade_level": 10,
      "source_pdf": "IN2_driverless_cars.pdf",
      "extraction_method": "pymupdf_tesseract_human_verified",
      "ocr_preprocessing": ["upscale", "deskew", "contrast_enhancement"],
      "low_resolution_pages": [2, 3],
      "verified_by_human": true,
      "verified_at_utc": "2026-XX-XXTXX:XX:XXZ",
      "assignment": "...",
      "passages": [
        {
          "passage_id": "IN2_S1",
          "title": "Driverless Cars are Coming",
          "author": "...",
          "text": "...",
          "word_count": 0
        }
      ],
      "combined_text": "...",
      "sha256": "..."
    }
  }
}
```
> **Cổng kiểm soát (Gate)**: Các pipeline `E2`–`E5` BẮT BUỘC từ chối chạy trên bất kỳ đề bài nào có `verified_by_human == false`. Riêng `6` trang `52–55 PPI` (`IN1`, `IN2`, `IN3` trang `2`–`3`) phải được đánh dấu rõ trong `low_resolution_pages`; tiền xử lý `upscale` không khôi phục thông tin bị mất nên bắt buộc xác minh thủ công 100%.

### 3.2 `data/processed/rubric.json` *(Lưu trong Git qua ngoại lệ `.gitignore`)*
Lưu trữ nguyên văn `intro`, `scale_min: 1`, `scale_max: 6`, `levels` (văn bản nguyên bản từ `"6"` xuống `"1"` trích từ `asap_scoring_rubric.docx`), metadata `official_five_facets`, và mã `sha256`.

### 3.3 `data/processed/splits/` (`anchors.json`, `public_pilot_ids.json`, `partition_manifest.json`)
- `anchors.json`: Ánh xạ mỗi `prompt_name` tới `3` bài mẫu chọn từ **Official Train** theo bộ điểm `{2, 4, 6}` (riêng `"A Cowboy Who Rode the Waves"` dùng điểm `5` thay điểm `6`), kèm `seed = 42`, `essay_id`, `base_essay_id`, `score`, `computed_word_count`, `fallback_used` (`true` với Cowboy), và `raw_text_sha256`.
- `public_pilot_ids.json` *(tùy chọn)*: Danh sách ID phân tầng có `seed` rút từ `Official Public Validation` cho thử nghiệm pilot nhanh (nếu không chạy toàn bộ `2,257` bài ở vòng thử SLM đầu tiên).
- `partition_manifest.json`: Ghi nhận SHA-256 của 2 file CSV gốc, số lượng đếm bất biến (`17,307 / 2,257 / 5,164`), danh sách các ID bất thường được loại khỏi *tập ứng viên chọn anchor*, và xác nhận `anchor_overlap_with_public_or_private == 0`.

### 3.4 `outputs/runs/<run_id>/` (`manifest.json`, `predictions.jsonl`, `failures.jsonl`, `metrics.json`)
Được định nghĩa trong [07_EXPERIMENTAL_PROTOCOL.md §7](07_EXPERIMENTAL_PROTOCOL.md) và [08_SYSTEM_ARCHITECTURE.md](08_SYSTEM_ARCHITECTURE.md). Trong đó `failures.jsonl` lưu toàn bộ các ca giữ `parse_status = "failed"` và `holistic_score = null` sau tối đa `2` lần retry (`ADR-005`).
