# 02 — Kiểm toán Bộ dữ liệu ASAP 2.0 (Các Quan sát Thực nghiệm Đã xác minh)

> **Trạng thái Tài liệu**: Kiểm toán Thực nghiệm Đã xác minh (`2026-11-28`) — **Nguyên tắc: Chỉ ghi nhận và báo cáo, KHÔNG tự ý xóa hay sửa dữ liệu gốc**  
> **Thư mục Đã kiểm tra**: `data/ASAP_2.0-main/`  
> **Tài liệu Liên quan**: [03_DATA_DICTIONARY.md](03_DATA_DICTIONARY.md) | [04_DATA_SPLIT_PROTOCOL.md](04_DATA_SPLIT_PROTOCOL.md) | [05_RUBRIC_SPECIFICATION.md](05_RUBRIC_SPECIFICATION.md) | [06_RESEARCH_PROTOCOL.md](06_RESEARCH_PROTOCOL.md) | [ADR-002](decisions/ADR-002-image-pdf-source-text-ocr-strategy.md) | [ADR-003](decisions/ADR-003-leakage-free-splitting-and-duplicate-handling.md)

---

## 1. Danh mục File & Kiểm chứng Định dạng

| File | Dung lượng / Số lượng Đã xác minh | Định dạng / Trạng thái |
| :--- | :--- | :--- |
| `ASAP_2_Final_github_train.csv` | `46,535,902` byte; **`17,307` dòng**, `15` cột | UTF-8 (không BOM); **Official Train** (`set = "train"`, `pubpriv = "0"` trên toàn bộ `17,307` dòng) |
| `ASAP_2_Final_github_test.csv` | `18,908,401` byte; **`7,421` dòng**, `15` cột | UTF-8 (không BOM); chia làm **Official Public Validation** (`pubpriv = "public"`, `2,257` dòng) và **Official Private Test** (`pubpriv = "private"`, `5,164` dòng) |
| `asap_scoring_rubric.docx` | Tài liệu Word chính thức | Chứa `Holistic Rating Form` (Điểm `1`–`6`); biểu mẫu phân tích vắng mặt |
| `README.md` | `15` dòng | Mô tả chính thức bộ dữ liệu, giấy phép CC BY 4.0, liên kết bản in trước Zenodo |
| `ASAP2_source-texts/*.pdf` | `7` file PDF | **`2` file tìm kiếm văn bản được (`FL1`, `FL2`), `5` file chỉ chứa ảnh (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`)** |

---

## 2. Điều tra Sai lệch Số lượng Bài luận & Nhân khẩu học

### 2.1 Sai lệch Tổng số Bài luận (`17,307` + `7,421` so với `24,278` và `24,700`)

Kết quả đếm dòng trực tiếp từ các file CSV cục bộ xác nhận:
- **Official Train (`set="train"`)**: `17,307` dòng
- **Official Public Validation (`set="test"`, `pubpriv="public"`)**: `2,257` dòng
- **Official Private Test (`set="test"`, `pubpriv="private"`)**: `5,164` dòng
- **Tổng gộp File Test (`public + private`)**: `7,421` dòng
- **Tổng số quan sát được khi gộp toàn bộ dataset**: **`24,728` dòng** (`17,307 + 7,421`)

Khi đối chiếu với `data/ASAP_2.0-main/README.md`:
1. `README.md` ghi *"24,278 persuasive essays"* → chênh lệch **`+450` bài luận** (`24,728 - 24,278 = 450`). Lưu ý rằng `24,728` và `24,278` có cùng các chữ số với cặp `72` và `27` đảo vị trí, **tuy nhiên việc `24,278` có phải lỗi đánh máy đảo chữ số từ nguồn gốc hay không là `UNVERIFIED`**.
2. Ngay ở câu tiếp theo, `README.md` ghi *"Of the ~25,000 essays, 12,871 essays were sourced from the PERSUADE 2.0 corpus ... and 11,829 of the essays have never been released"* → `12,871 + 11,829 = 24,700`, lớn hơn `24,278` là `+422` và **thấp hơn `24,728` đúng `28` dòng**.
3. **Trùng khớp Cấu trúc Đã xác minh (Quan hệ nhân quả `UNVERIFIED`)**: Có đúng **`28` dòng** (`18` ở Official Train, `4` ở Official Public Validation, `6` ở Official Private Test) mang giá trị `"NA"` đồng thời trên tất cả các cột `assignment`, `essay_word_count`, `gender`, `race_ethnicity`, `ell_status`, `economically_disadvantaged`, và `student_disability_status`. Trong 28 dòng này, `25` dòng kết thúc bằng `_cleaned` và `3` dòng không có hậu tố đó (`5161731`, `5179241`, `AAAOPP13416000114637`). Liệu `28` dòng thiếu metadata này có phải phần được bổ sung sau mốc đếm `24,700` trong `README.md` hay không vẫn là **`UNVERIFIED`**.
4. **Phân rã Nguồn gốc theo Mẫu ID**:
   - ID ngắn (`len < 20`: `3,908` mã hex/số 7 ký tự + `97` mã 15 ký tự `502..._cleaned`, tất cả đều thuộc `Car-free cities` và `Does the electoral college work?`): **`4,005` dòng** (100% nằm trong Official Train).
   - ID dài `AAA*` (`len >= 20`, các tiền tố `AAAOPP`, `AAATRP`, `AAAVUP`): **`20,723` dòng** (`13,302` Official Train + `7,421` Public Validation/Private Test).

### 2.2 Sai lệch Thống kê Thiếu dữ liệu Nhân khẩu học so với `README.md`

| Thuộc tính | Số liệu `README.md` nêu | `NA` Thực tế ở Train | `NA` Thực tế ở Test (`Public+Private`) | Tổng `NA` Thực tế | Giải thích Cấu trúc Chính xác |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `economically_disadvantaged` | `4,005` | `4,019` (`23.22%`) | `10` (`0.13%`) | **`4,029` (`16.29%`)** | Toàn bộ `4,005` dòng FL (`1,959` + `2,046`) + `24` dòng `AAA*` thiếu metadata (`14` train + `4` public + `6` private). |
| `student_disability_status` | `4,005` | `4,019` (`23.22%`) | `10` (`0.13%`) | **`4,029` (`16.29%`)** | Trùng khớp đúng `4,029` dòng với `economically_disadvantaged`. |
| `ell_status` | `41 + 309 = 350` | `240` (`1.39%`) | `230` (`3.10%`) | **`470` (`1.90%`)** | Còn `442` nếu loại trừ `28` dòng thiếu metadata; vượt mức `350` là `120` (hoặc `92`). Nguyên nhân nguồn gốc `UNVERIFIED`. |
| `race_ethnicity` | `5` | `19` (`0.11%`) | `13` (`0.18%`) | **`32` (`0.13%`)** | `28` dòng thiếu metadata + **`4` dòng `AAAVUP` riêng lẻ** (`AAAVUP14319000014481` ở train; `AAAVUP14319000012568`, `AAAVUP14319000014488`, `AAAVUP14319000014526` ở test). |
| `gender`, `assignment`, `essay_word_count` | Không đề cập | `18` (`0.10%`) | `10` (`0.13%`: `4` public, `6` private) | **`28` (`0.11%`)** | Chính xác cùng `28` dòng thiếu metadata (`25` `_cleaned` + `3` không `_cleaned`). |
| `grade_level` | `6, 8, 9, 10` | `0` (`0.00%`) | `0` (`0.00%`) | **`0` (`0.00%`)** | Đầy đủ trên toàn bộ `24,728` dòng. |

---

## 3. Tính duy nhất của Định danh, Bản sao `_cleaned` & Bất thường Xuyên tập

- **Tính duy nhất của `essay_id` chính xác**: `17,307 / 17,307` duy nhất ở Official Train; `7,421 / 7,421` duy nhất ở file Test (`2,257` Public + `5,164` Private); `0` giao thoa `essay_id` chính xác.
- **Tính duy nhất của `full_text` chính xác**: `0` bản sao trùng khớp nguyên văn, trùng sau chuẩn hóa khoảng trắng, hoặc trùng khi chỉ giữ ký tự chữ-số trong nội bộ hoặc xuyên tập.
- **Phát hiện Hậu tố `_cleaned`**: Có **`135` dòng** (`125` ở Train, `4` ở Public Validation, `6` ở Private Test) có `essay_id` kết thúc bằng `_cleaned`. Khi tước bỏ `_cleaned` để lấy `base_essay_id`, phát hiện **6 cặp va chạm `base_essay_id`** (độ tương đồng `0.9851`–`0.9956`, khác ở bước ẩn danh `PROPER_NAME` và vài `\n\n` → `' '`):

| `base_essay_id` của Cặp | Bản ghi A (`phân vùng`, `id`, `score`) | Bản ghi B (`phân vùng`, `id`, `score`) | Độ tương đồng Thô | Khác biệt Quan sát & Hướng Xử lý Theo Bảo toàn Dataset |
| :--- | :--- | :--- | :---: | :--- |
| `AAAOPP13416000071020` | `Public Validation`, `...071020`, điểm `2` | `Official Train`, `...071020_cleaned`, điểm `2` | `0.9923` | `Jalen` → `PROPER_NAME`, `\n\n` → `' '` — **Trùng xuyên Train ↔ Public** (Giữ nguyên dataset; loại khỏi ứng viên anchor; ghi nhận độ nhạy) |
| `AAAOPP13416000168299` | `Private Test`, `...168299`, điểm `2` | `Official Train`, `...168299_cleaned`, điểm `2` | `0.9883` | `Jennifer` → `PROPER_NAME` — **Trùng xuyên Train ↔ Private** (Giữ nguyên dataset; loại khỏi ứng viên anchor; báo cáo phân tích độ nhạy) |
| `AAAOPP13416000001647` | `Official Train`, `...001647`, điểm `3` | `Official Train`, `...001647_cleaned`, điểm `3` | `0.9907` | `luke`/`Katie` → `PROPER_NAME` — **Trùng lặp trong Train** (Giữ nguyên dataset; loại khỏi ứng viên anchor) |
| `AAAOPP13416000020506` | `Official Train`, `...020506`, **điểm `3`** | `Official Train`, `...020506_cleaned`, **điểm `2`** | `0.9956` | `John` → `PROPER_NAME` — **Trùng trong Train + MÂU THUẪN NHÃN (`3` vs `2`)** (Giữ nguyên dataset, không sửa nhãn; loại khỏi ứng viên anchor) |
| `AAAOPP13416000072364` | `Official Train`, `...072364`, điểm `3` | `Official Train`, `...072364_cleaned`, điểm `3` | `0.9851` | `Luke`/`Jully`/`Ashley` → `PROPER_NAME`, `\n\n` → `' '` — **Trùng lặp trong Train** (Giữ nguyên dataset; loại khỏi ứng viên anchor) |
| `AAATRP14318001047802` | `Official Train`, `...1047802`, điểm `3` | `Official Train`, `...1047802_cleaned`, điểm `3` | `0.9885` | `Kiah` → `PROPER_NAME` — **Trùng lặp trong Train** (Giữ nguyên dataset; loại khỏi ứng viên anchor) |

> **Nguyên tắc Bảo toàn**: Tuyệt đối không xóa `6` cặp này khỏi CSV hay làm thay đổi số lượng phân vùng chính thức (`17,307 / 2,257 / 5,164`); chỉ loại trừ khỏi tập ứng viên chọn **Anchor Essays** và báo cáo riêng kết quả độ nhạy khi đánh giá baseline/mô hình.

---

## 4. Phân bố Đề bài, Khối lớp, 3 Phân vùng Chính thức & PDF Văn bản Nguồn

### 4.1 Ma trận Đề bài × Phân vùng Chính thức × Khối lớp

- **Official Train (`17,307`)**: `7` đề bài (`set = "train"`, `pubpriv = "0"`).
- **Official Public Validation (`2,257`)**: `5` đề bài `IN*` (`set = "test"`, `pubpriv = "public"`, `30.41%` file test).
- **Official Private Test (`5,164`)**: `5` đề bài `IN*` (`set = "test"`, `pubpriv = "private"`, `69.59%` file test).
- **Trùng chập Đề bài – Khối lớp**: Mỗi đề bài ánh xạ 1-1 tới đúng một `grade_level`. Khối `9` (`2,046` dòng) và `Car-free cities` (`1,959` dòng) chỉ có trong Official Train.

| `prompt_name` | Khối | Official Train (`%`) | Public Validation (`2,257`) | Private Test (`5,164`) | File PDF Nguồn & Khả năng Trích xuất |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Driverless cars` | `10` | `3,500` (`20.22%`) | `806` (`35.71%`) | `1,864` (`36.10%`) | `IN2_driverless_cars.pdf` (`4` trang, `512,365` B, **Chỉ ảnh**) |
| `Facial action coding system` | `10` | `3,043` (`17.58%`) | `562` (`24.90%`) | `1,278` (`24.75%`) | `IN1_facial_action_coding_system.pdf` (`4` trang, `701,522` B, **Chỉ ảnh**) |
| `Exploring Venus` | `10` | `3,017` (`17.43%`) | `447` (`19.81%`) | `1,016` (`19.67%`) | `IN3_exploring_venus.pdf` (`4` trang, `468,821` B, **Chỉ ảnh**) |
| `The Face on Mars` | `8` | `2,094` (`12.10%`) | `278` (`12.32%`) | `643` (`12.45%`) | `IN6_the_face_on_mars.pdf` (`1` trang, `415,635` B, **Chỉ ảnh**) |
| `"A Cowboy Who Rode the Waves"` | `6` | `1,648` (`9.52%`) | `164` (`7.27%`) | `363` (`7.03%`) | `IN5_a_cowboy_who_rode_the_waves.pdf` (`1` trang, `154,328` B, **Chỉ ảnh**) |
| `Does the electoral college work?` | `9` | `2,046` (`11.82%`) | `0` (`0.00%`) | `0` (`0.00%`) | `FL1_does_the_electoral_college_work.pdf` (`7` trang, `162,647` B, **Văn bản: `2,399` từ**) |
| `Car-free cities` | `10` | `1,959` (`11.32%`) | `0` (`0.00%`) | `0` (`0.00%`) | `FL2_car-free_cities.pdf` (`8` trang, `163,796` B, **Văn bản: `2,314` từ**) |
| **Tổng** | `6,8,9,10` | **`17,307`** | **`2,257`** | **`5,164`** | `2` file văn bản (`FL*`), `5` file chỉ ảnh (`IN*` = **100% Public & Private**) |

Lệnh `pdfimages -list` xác nhận `IN1`, `IN2`, `IN3` chứa 4 ảnh raster (`550×2694` ở `216–264 ppi`, `550×422` ở `55 ppi`, `550×312` ở `52 ppi`, `1170×547` ở `111 ppi`) và `IN5`, `IN6` chứa 1 ảnh toàn trang (`234 ppi`, `308 ppi`); `pdftotext` chỉ trích xuất được tiêu đề mã (`EN1000611801 - Passage 1`, v.v.).

---

## 5. Phân bố Điểm số (Mất cân bằng Lớp Nghiêm trọng)

### 5.1 Tổng hợp Số lượng theo Điểm (`1`–`6`) qua 3 Phân vùng Chính thức

| Điểm | Official Train `n` (`%`) | Official Public Val `n` (`%`) | Official Private Test `n` (`%`) | Tổng Gộp `n` | Số từ Whitespace TB (Train / Public / Private) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `1,252` (`7.23%`) | `144` (`6.38%`) | `355` (`6.87%`) | `1,751` | `268.0` / *(xem test)* (`232.7` toàn test) |
| **`2`** | `4,723` (`27.29%`) | `665` (`29.46%`) | `1,459` (`28.25%`) | `6,847` | `259.1` / `240.2` toàn test |
| **`3`** | `6,280` (`36.29%`) | `820` (`36.33%`) | `1,921` (`37.20%`) | `9,021` | `353.8` / `341.3` toàn test |
| **`4`** | `3,926` (`22.68%`) | `503` (`22.29%`) | `1,124` (`21.77%`) | `5,553` | `474.9` / `469.2` toàn test |
| **`5`** | `970` (`5.60%`) | `113` (`5.01%`) | `273` (`5.29%`) | `1,356` | `627.8` / `620.7` toàn test |
| **`6`** | `156` (`0.90%`) | `12` (`0.53%`) | `32` (`0.62%`) | `200` | `769.4` / `770.8` toàn test |

### 5.2 Ma trận Đề bài × Điểm số theo Từng Phân vùng Chính thức

**Official Train (`17,307`)**:
- `"A Cowboy Who Rode the Waves"` (`1,648`): `1: 161 | 2: 721 | 3: 606 | 4: 150 | 5: 10 | 6: 0` (**không có bài điểm 6**)
- `Car-free cities` (`1,959`): `1: 139 | 2: 412 | 3: 701 | 4: 539 | 5: 160 | 6: 8`
- `Does the electoral college work?` (`2,046`): `1: 191 | 2: 513 | 3: 674 | 4: 466 | 5: 170 | 6: 32`
- `Driverless cars` (`3,500`): `1: 74 | 2: 700 | 3: 1,352 | 4: 1,144 | 5: 220 | 6: 10`
- `Exploring Venus` (`3,017`): `1: 366 | 2: 872 | 3: 1,009 | 4: 594 | 5: 142 | 6: 34`
- `Facial action coding system` (`3,043`): `1: 196 | 2: 822 | 3: 1,150 | 4: 643 | 5: 177 | 6: 55`
- `The Face on Mars` (`2,094`): `1: 125 | 2: 683 | 3: 788 | 4: 390 | 5: 91 | 6: 17`

**Official Public Validation (`2,257`)**:
- `"A Cowboy Who Rode the Waves"` (`164`): `1: 18 | 2: 64 | 3: 65 | 4: 16 | 5: 1 | 6: 0`
- `Driverless cars` (`806`): `1: 23 | 2: 178 | 3: 302 | 4: 240 | 5: 61 | 6: 2`
- `Exploring Venus` (`447`): `1: 54 | 2: 178 | 3: 136 | 4: 67 | 5: 10 | 6: 2`
- `Facial action coding system` (`562`): `1: 8 | 2: 136 | 3: 226 | 4: 145 | 5: 39 | 6: 8`
- `The Face on Mars` (`278`): `1: 41 | 2: 109 | 3: 91 | 4: 35 | 5: 2 | 6: 0`

**Official Private Test (`5,164`)**:
- `"A Cowboy Who Rode the Waves"` (`363`): `1: 39 | 2: 128 | 3: 156 | 4: 40 | 5: 0 | 6: 0` (**không có bài điểm 5 và 6**)
- `Driverless cars` (`1,864`): `1: 66 | 2: 401 | 3: 701 | 4: 533 | 5: 154 | 6: 9`
- `Exploring Venus` (`1,016`): `1: 147 | 2: 369 | 3: 324 | 4: 147 | 5: 23 | 6: 6`
- `Facial action coding system` (`1,278`): `1: 16 | 2: 295 | 3: 529 | 4: 332 | 5: 89 | 6: 17`
- `The Face on Mars` (`643`): `1: 87 | 2: 266 | 3: 211 | 4: 72 | 5: 7 | 6: 0`

---

## 6. Sai lệch Số từ & Tương quan Độ dài

- **Số từ Whitespace Tính từ Văn bản (`len(full_text.split())`)**:
  - **Official Train (`17,307`)**: `min=150`, `p5=178`, `p25=253`, `median=345`, `mean=368.35`, `sd=150.39`, `p75=452`, `p95=650`, `p99=824`, `max=1,656`.
  - **Official Public Validation (`2,257`)**: `mean=353.31`, `max=1,020`, `Pearson r(ws_word_count, score) = 0.7402`.
  - **Official Private Test (`5,164`)**: `mean=348.82`, `max=1,231`, `Pearson r(ws_word_count, score) = 0.7561`.
  - **Gộp File Test (`7,421`)**: `min=151`, `p5=172`, `p25=240`, `median=323`, `mean=350.18`, `sd=143.06`, `p75=431`, `p95=625`, `p99=784`, `max=1,231`.
- **Sai lệch ở Cột `essay_word_count` Thô**:
  - Train hợp lệ (`17,289`): `min=148`, `median=346`, `mean=376.10`, `sd=241.89`, `max=8,944`. Chỉ khớp chính xác với phép tách khoảng trắng trên `1,592 / 17,289` dòng; **`278` dòng chênh lệch `>50` từ** (lên tới `+8,698`: e.g. `AAAVUP14319000123396` ghi `8,922` vs `224` từ thực; `5342292` ghi `8,944` vs `305` từ thực; `AAAOPP13416000114637` có `20,459` ký tự với `19,310` dấu cách cho `259` từ thực).
  - Test hợp lệ (`7,411`): `min=150`, `median=315`, `mean=342.65`, `sd=141.02`, `max=1,213`. Chỉ khớp chính xác trên `366 / 7,411`; **`11` dòng chênh lệch `>50` từ** (max diff `148`).
- **Tương quan Độ dài – Điểm số**: `Pearson r(ws_word_count, score)` = **`0.6900`** (Train), **`0.7402`** (Public Validation), **`0.7561`** (Private Test), **`0.7510`** (gộp File Test).

---

## 7. Vệ sinh Văn bản & Nhãn Ẩn danh PII

- **Ký tự Ngoài ASCII**: `2,722` dòng train và `189` dòng test chứa ký tự ngoài ASCII: `\xa0` (`37,733` lần ở train), các byte C1 chuẩn Windows-1252 `\x92` (`152`), `\x93` (`142`), `\x94` (`140`), `\x97` (`92`) ở train, `¨` (`560` train, `350` test — dùng như dấu ngoặc kép kiểu bàn phím quốc tế trên dữ liệu học sinh), `´` (`346` train, `175` test — dấu nháy đơn bàn phím quốc tế), dấu ngoặc kép thông minh/gạch ngang dài Unicode (`’`, `“`, `”`, `—`). `0` byte `\r` và `0` ký tự `\ufffd`. Dấu ngắt đoạn `\n\n` xuất hiện trong `16,375` dòng train và `7,014` dòng test.
- **Nhãn Ẩn danh PII**: Phát hiện trong **`310` dòng**, dẫn đầu bởi `PROPER_NAME` (`317`), `OTHER_PII` (`35`), `SCHOOL_NAME` (`21`), `STUDENT_NAME` (`16`), `LOCATION_NAME` (`15`), `MONTH_DAY_YEAR` (`9`), cùng một số lượng ít `PHONE_NUMBER`, `EMAIL_ADDRESS`, `STREET_ADDRESS`, `CITY_STATE_ZIP_CODE`, `DAY_MONTH_YEAR`, `CITY_STATE`, `GENERIC_NAME`, `STATE_NAME`, `TEST_NAME`.

---

## 8. Phân bố Phân nhóm Nhân khẩu học & Điểm Trung bình của Người chấm

| Chiều Phân nhóm | Official Train (`17,307`) `nhóm: n (điểm TB)` | File Test Gộp (`7,421` = Public `2,257` + Private `5,164`) |
| :--- | :--- | :--- |
| **`ell_status`** | `No`: `14,798 (3.02)`; `Yes`: `2,269 (2.49)`; `NA`: `240 (2.94)` | `No`: `6,193 (2.96)`; `Yes`: `998 (2.63)`; `NA`: `230 (3.05)` |
| **`economically_disadvantaged`** | `Economically disadvantaged`: `8,285 (2.77)`; `Not economically disadvantaged`: `5,003 (3.16)`; `NA`: `4,019 (3.05)` | `Economically disadvantaged`: `4,481 (2.79)`; `Not economically disadvantaged`: `2,930 (3.12)`; `NA`: `10 (2.50)` |
| **`student_disability_status`** | `Not identified as having disability`: `11,367 (3.01)`; `NA`: `4,019 (3.05)`; `Identified as having disability`: `1,921 (2.39)` | `Not identified as having disability`: `6,357 (3.01)`; `Identified as having disability`: `1,054 (2.37)`; `NA`: `10 (2.50)` |
| **`gender`** | `F`: `8,727 (3.06)`; `M`: `8,562 (2.84)`; `NA`: `18 (2.61)` | `M`: `3,936 (2.86)`; `F`: `3,475 (2.99)`; `NA`: `10 (2.50)` |
| **`race_ethnicity`** | `White`: `6,989 (3.10)`; `Hispanic/Latino`: `4,995 (2.85)`; `Black/African American`: `3,206 (2.67)`; `Two or more races/Other`: `994 (3.10)`; `Asian/Pacific Islander`: `991 (3.16)`; `American Indian/Alaskan Native`: `113 (2.93)`; `NA`: `19 (2.68)` | `White`: `2,852 (2.93)` (`862` pub / `1,990` priv); `Hispanic/Latino`: `2,186 (2.88)` (`666` / `1,520`); `Black/African American`: `1,382 (2.79)` (`416` / `966`); `Two or more races/Other`: `531 (2.92)` (`164` / `367`); `Asian/Pacific Islander`: `426 (3.51)` (`132` / `294`); `American Indian/Alaskan Native`: `31 (3.06)` (**`11` Public / `20` Private**); `NA`: `13 (2.38)` (`6` / `7`) |
| **`grade_level`** | `10`: `11,519 (3.02)`; `8`: `2,094 (2.85)`; `9`: `2,046 (3.00)`; `6`: `1,648 (2.47)` | `10`: `5,973 (3.03)`; `8`: `921 (2.45)`; `6`: `527 (2.53)` |
