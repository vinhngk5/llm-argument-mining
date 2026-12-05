# 02 — Dữ liệu ASAP 2.0, PERSUADE 2.0 & Rubric Chính thức

> Tài liệu này gói gọn toàn bộ sự thật đã kiểm chứng trực tiếp từ dữ liệu gốc để dự án mới không phải mất công kiểm toán lại từ đầu.

## 1. Phân vùng Chính thức ASAP 2.0 (`24,728` bài luận)

Dữ liệu gốc nằm tại `data/ASAP_2.0-main/` (`ASAP_2_Final_github_train.csv` và `ASAP_2_Final_github_test.csv`). Giữ nguyên 3 phân vùng chính thức:

| Phân vùng | Bộ lọc | Số bài | Số đề | Vai trò |
| :--- | :--- | :---: | :---: | :--- |
| **Official Train** | `set="train"`, `pubpriv="0"` | **`17,307`** | `7` (`5 IN*` + `2 FL*`) | Huấn luyện, CV nội bộ, chọn ví dụ mẫu |
| **Official Public Validation** | `set="test"`, `pubpriv="public"` | **`2,257`** | `5` (`IN*`) | Thử nghiệm, so sánh ý tưởng, chọn mô hình/siêu tham số |
| **Official Private Test** | `set="test"`, `pubpriv="private"` | **`5,164`** | `5` (`IN*`) | **Cách ly** — chỉ đánh giá cuối cùng sau khi chốt cấu hình |

## 2. Danh sách Đề bài, Khối lớp & Văn bản Nguồn

Mỗi đề bài ánh xạ 1-1 với một `grade_level` duy nhất (nên không tách rời được hiệu ứng khối lớp khỏi hiệu ứng đề bài):

| `prompt_name` | Khối | Train | Public Val | Private Test | PDF nguồn gốc |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Driverless cars` | `10` | `3,500` | `806` | `1,864` | `IN2_driverless_cars.pdf` (4 trang, ảnh) |
| `Facial action coding system` | `10` | `3,043` | `562` | `1,278` | `IN1_facial_action_coding_system.pdf` (4 trang, ảnh) |
| `Exploring Venus` | `10` | `3,017` | `447` | `1,016` | `IN3_exploring_venus.pdf` (4 trang, ảnh) |
| `The Face on Mars` | `8` | `2,094` | `278` | `643` | `IN6_the_face_on_mars.pdf` (1 trang, ảnh) |
| `"A Cowboy Who Rode the Waves"` | `6` | `1,648` | `164` | `363` | `IN5_a_cowboy_who_rode_the_waves.pdf` (1 trang, ảnh) |
| `Does the electoral college work?` | `9` | `2,046` | `0` | `0` | `FL1_does_the_electoral_college_work.pdf` (7 trang, text) |
| `Car-free cities` | `10` | `1,959` | `0` | `0` | `FL2_car-free_cities.pdf` (8 trang, text) |

**Tài sản đã xử lý sẵn (tái sử dụng trực tiếp được):**
- `data/processed/source_texts.json`: Văn bản nguồn cho cả `7` đề bài (đã OCR 5 file PDF ảnh và được người xác minh 100%).
- `data/processed/rubric.json`: Nguyên văn `Holistic Rating Form` đã trích xuất từ `asap_scoring_rubric.docx`.

## 3. Phân bố Điểm số (`1`–`6`)

Mất cân bằng rất mạnh ở hai đầu thang điểm (đặc biệt điểm `6`):

| Điểm | Official Train (`17,307`) | Public Val (`2,257`) | Private Test (`5,164`) |
| :---: | :---: | :---: | :---: |
| **`1`** | `1,252` (`7.23%`) | `144` (`6.38%`) | `355` (`6.87%`) |
| **`2`** | `4,723` (`27.29%`) | `665` (`29.46%`) | `1,459` (`28.25%`) |
| **`3`** | `6,280` (`36.29%`) | `820` (`36.33%`) | `1,921` (`37.20%`) |
| **`4`** | `3,926` (`22.68%`) | `503` (`22.29%`) | `1,124` (`21.77%`) |
| **`5`** | `970` (`5.60%`) | `113` (`5.01%`) | `273` (`5.29%`) |
| **`6`** | `156` (`0.90%`) | `12` (`0.53%`) | `32` (`0.62%`) |

*Lưu ý đặc biệt*: Đề `"A Cowboy Who Rode the Waves"` có **`0` bài điểm `6`** trong Official Train (`5` điểm có `10` bài).

## 4. Những Điểm Dị biệt Cần Biết (Để Tránh Bẫy)

1. **Bản sao `_cleaned` (6 cặp)**: Có `135` dòng mang hậu tố `_cleaned`, tạo ra 6 cặp gần trùng lặp nội dung (`0.985`–`0.996`):
   - `2` cặp trùng xuyên tập: `AAAOPP13416000071020` (Train ↔ Public Val) và `AAAOPP13416000168299` (Train ↔ Private Test).
   - `4` cặp trùng trong Train, trong đó `AAAOPP13416000020506` có nhãn mâu thuẫn (`3` vs `2`).
   - *Cách xử lý gọn*: Giữ nguyên dataset khi đánh giá chính thức; nên gom nhóm theo `base_essay_id` khi chia CV nội bộ và tránh chọn các ID này làm bài mẫu few-shot.
2. **28 dòng `"NA"` metadata** (`18` Train, `4` Public Val, `6` Private Test): bị `"NA"` ở `assignment`, `essay_word_count`, và các cột nhân khẩu học. Có thể tra cứu `assignment` qua `prompt_name`.
3. **Cột `essay_word_count` bị lệch ở `289` dòng**: Luôn tự tính số từ trực tiếp từ `full_text` (`computed_word_count`) thay vì tin cột có sẵn. Khi đưa vào prompt, chỉ cần `rstrip()` khoảng trắng đệm thừa cuối bài.
4. **Cột nhân khẩu học (chỉ dùng cho đánh giá công bằng)**: `economically_disadvantaged`, `student_disability_status` (thiếu toàn bộ ở `4,005` dòng `FL*`), `ell_status`, `race_ethnicity`, `gender`, `grade_level`. Các nhóm có `n < 50` không nên rút kết luận thống kê.

## 5. Quan hệ với PERSUADE 2.0 (Nếu dùng Nhãn Cấu trúc Lập luận)

Kết quả đối chiếu bằng nội dung văn bản từ nhánh `duong/argue-then-score`:
- Có **`12,874` bài PERSUADE 2.0 khớp với ASAP 2.0**, và **toàn bộ nằm trong Official Train** (~74% Train).
- **Public Validation**: `0` bài khớp. **Private Test**: `1` bài khớp mức thấp (cần loại nếu huấn luyện).
- **Hệ quả quan trọng**: Public Validation và Private Test **không có nhãn vàng lập luận**. Nếu đánh giá F1 cấu trúc lập luận (7 loại của PERSUADE: `Lead`, `Position`, `Claim`, `Counterclaim`, `Rebuttal`, `Evidence`, `Concluding Statement`), cần giữ lại một tập con tách sạch từ Official Train (gom theo `base_essay_id`).
- *Lưu ý giấy phép*: ASAP 2.0 ghi `CC BY 4.0`; cần kiểm tra lại điều khoản sử dụng của PERSUADE 2.0 trước khi công bố nếu sử dụng bộ này.

## 6. Nguyên văn Rubric Chính thức (`Holistic Rating Form`, Bất biến)

Trích nguyên văn từ `data/ASAP_2.0-main/asap_scoring_rubric.docx` (giữ nguyên cả lỗi chính tả/ngữ pháp nhỏ của tài liệu gốc; lưu ý tài liệu chỉ có biểu mẫu tổng thể, không có analytical rating form đi kèm):

> **Holistic Rating Form**
>
> After reading each essay and completing the analytical rating form, assign a holistic score based on the rubric below. For the following evaluations you will need to use a grading scale between 1 (minimum) and 6 (maximum). As with the analytical rating form, the distance between each grade (e.g., 1-2, 3-4, 4-5) should be considered equal.
>
> **SCORE OF 6:** An essay in this category demonstrates clear and consistent mastery, although it may have a few minor errors. A typical essay effectively and insightfully develops a point of view on the issue and demonstrates outstanding critical thinking; the essay uses clearly appropriate examples, reasons, and other evidence taken from the source text(s) to support its position; the essay is well organized and clearly focused, demonstrating clear coherence and smooth progression of ideas; the essay exhibits skillful use of language, using a varied, accurate, and apt vocabulary and demonstrates meaningful variety in sentence structure; the essay is free of most errors in grammar, usage, and mechanics.
>
> **SCORE OF 5:** An essay in this category demonstrates reasonably consistent mastery, although it will have occasional errors or lapses in quality. A typical essay effectively develops a point of view on the issue and demonstrates strong critical thinking; the essay generally using appropriate examples, reasons, and other evidence taken from the source text(s) to support its position; the essay is well organized and focused, demonstrating coherence and progression of ideas; the essay exhibits facility in the use of language, using appropriate vocabulary demonstrates variety in sentence structure; the essay is generally free of most errors in grammar, usage, and mechanics.
>
> **SCORE OF 4:** An essay in this category demonstrates adequate mastery, although it will have lapses in quality. A typical essay develops a point of view on the issue and demonstrates competent critical thinking; the essay using adequate examples, reasons, and other evidence taken from the source text(s) to support its position; the essay is generally organized and focused, demonstrating some coherence and progression of ideas exhibits adequate; the essay may demonstrate inconsistent facility in the use of language, using generally appropriate vocabulary demonstrates some variety in sentence structure; the essay may have some errors in grammar, usage, and mechanics.
>
> **SCORE OF 3:** An essay in this category demonstrates developing mastery, and is marked by ONE OR MORE of the following weaknesses: develops a point of view on the issue, demonstrating some critical thinking, but may do so inconsistently or use inadequate examples, reasons, or other evidence taken from the source texts to support its position; the essay is limited in its organization or focus, or may demonstrate some lapses in coherence or progression of ideas displays; the essay may demonstrate facility in the use of language, but sometimes uses weak vocabulary or inappropriate word choice and/or lacks variety or demonstrates problems in sentence structure; the essay may contain an accumulation of errors in grammar, usage, and mechanics.
>
> **SCORE OF 2:** An essay in this category demonstrates little mastery, and is flawed by ONE OR MORE of the following weaknesses: develops a point of view on the issue that is vague or seriously limited, and demonstrates weak critical thinking; the essay provides inappropriate or insufficient examples, reasons, or other evidence taken from the source text to support its position; the essay is poorly organized and/or focused, or demonstrates serious problems with coherence or progression of ideas; the essay displays very little facility in the use of language, using very limited vocabulary or incorrect word choice and/or demonstrates frequent problems in sentence structure; the essay contains errors in grammar, usage, and mechanics so serious that meaning is somewhat obscured.
>
> **SCORE OF 1:** An essay in this category demonstrates very little or no mastery, and is severely flawed by ONE OR MORE of the following weaknesses: develops no viable point of view on the issue, or provides little or no evidence to support its position; the essay is disorganized or unfocused, resulting in a disjointed or incoherent essay; the essay displays fundamental errors in vocabulary and/or demonstrates severe flaws in sentence structure; the essay contains pervasive errors in grammar, usage, and mechanics that persistently interfere with meaning.
