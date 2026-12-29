# Kết quả thực nghiệm (cập nhật 06/12/2026)

> **Nguồn số liệu.** Mọi con số dưới đây được chép từ các tệp báo cáo do notebook sinh ra. Các tệp này nay **đã nằm trong repo** ở `results/reports/` (`report_04..11`) cùng dự đoán trên Public Validation ở `results/predictions_val/` (T0, T1, T1b, 3 seed, và hai hệ của notebook 08 một seed; mỗi tệp 2.257 dòng). Chạy `python src/tai_tinh_ket_qua.py` để tính lại QWK từ dự đoán và so với báo cáo (không cần GPU): kết quả khớp tới 4 chữ số. Dự đoán Private Test nằm ở `results/predictions_test/` (13 tệp, mỗi tệp 5.164 dòng); `python src/tai_tinh_private_test.py` tính lại QWK Private Test và khớp báo cáo notebook 11. Các `.ipynb` trong `notebooks/` là bản sạch **không chứa đầu ra**; bản có đầu ra nằm ở `results/notebooks_da_chay/`. Cũng đã có trong repo: dự đoán `dev_struct` (`results/predictions_dev/`), nhật ký huấn luyện từng bước và trạng thái chạy (`results/logs/`), chỉ số notebook 04 (`results/reports/chi_so_nb04/`) và các notebook **có đầu ra thật** (`results/notebooks_da_chay/`). Chưa đưa lên repo: trọng số adapter (khoảng 120 MB mỗi cái, nằm trên Drive nhóm). Nhãn: `VERIFIED` = chép trực tiếp từ tệp báo cáo; `UNVERIFIED` = giả thuyết hoặc ước tính.
> **Khoảng tin cậy** là bootstrap theo bài (B = 1.000, seed 42, phân tầng theo đề từ notebook 05 trở đi), chỉ phản ánh việc chọn bài, **không** phản ánh phương sai giữa các lần huấn luyện. `p = 0,0` nghĩa là p < 0,001 (giới hạn của B = 1.000).
> **Mô hình:** Qwen2.5-3B-Instruct, QLoRA 4-bit (r = 16), một tập huấn luyện 7.212 bài (70% bài có nhãn lập luận trong Official Train), 1 epoch, 902 bước. Tập đánh giá: Official Public Validation (2.257 bài, chỉ có điểm) và `dev_struct` (300 bài giữ lại từ Train, có nhãn cấu trúc). **Private Test đã dùng đúng một lần (06/12/2026), xem 3.9.**

## 1. Dữ liệu (`VERIFIED`, `results/data_matching/summary.json`, `results/splits/stats_split_v1.json`)

* ASAP 2.0: Official Train 17.307, Public Validation 2.257, Private Test 5.164; khớp số liệu kiểm toán của Vinh (`step1_all_match_vinh = true`).
* PERSUADE 2.0: 25.996 bài. **12.874** bài khớp ASAP theo nội dung văn bản (12.873 khớp chính xác + 2 theo 300 ký tự đầu trong Train; thêm 1 bài khớp mức thấp ở Private Test; 0 bài ở Public Validation). Vì vậy **chỉ Train có nhãn lập luận (khoảng 74%)**; Validation và Test thì không.
* Chia tập (seed 42, gom theo mã bài gốc, phân tầng theo đề): `L_train` 10.340, `dev_struct` 1.001, `test_struct` 1.499, `U_train` 4.467 (không nhãn), `val` 2.257, `test` 5.164. Trung bình 18,7 câu/bài. Nhãn theo câu là nhãn trội nhất theo độ chồng lấn; chỉ số cấu trúc là **F1 theo câu**, xấp xỉ F1 theo đoạn văn.

## 2. Mốc cổ điển (`VERIFIED`, `results/baselines_b0/b0_summary.json`)

Ridge huấn luyện chỉ trên Official Train, `alpha` chọn bằng GroupKFold 5 lần, dự đoán làm tròn về 1-6. **Tự cài đặt, chưa đối chiếu với B0a/B0b của Vinh.**

| Mốc | QWK Validation | QWK TB theo đề | MAE | Chính xác tuyệt đối |
|---|---|---|---|---|
| B0a: độ dài + one-hot đề | 0,7322 [0,7112; 0,7527] | 0,6473 | 0,4067 | 0,6172 |
| B0b: B0a + TF-IDF (1-2 từ) | 0,7609 [0,7433; 0,7785] | 0,6968 | 0,4085 | 0,6079 |

## 3. Lịch sử và kết quả từng bước

### 3.1. Pilot (notebook 03) `VERIFIED`
* Bản 1 (đầu ra chỉ ghi mã nhãn, không có số câu; 100 bài `dev_struct`): chỉ **37%** đầu ra đúng định dạng (55% sai độ dài nhãn vì mô hình đếm sai số câu).
* Bản 2 (nhãn kèm số câu `1:LD 2:PO ...`; SFT 2.000 bài): **99%** đúng định dạng, F1 cấu trúc 0,608, QWK (bài hợp lệ) 0,773 trên 100 bài.

### 3.2. SFT và GRPO (notebook 04), T1 và T2 `VERIFIED`
Đánh giá trên 300 bài `dev_struct`; đầu ra của cả hai đúng định dạng 100%.

| | F1 cấu trúc (macro) | QWK điểm |
|---|---|---|
| T1: SFT | 0,6556 [0,6197; 0,6849] | 0,8209 [0,7777; 0,8565] |
| T2: SFT + GRPO (200 bước, G = 8, lr 2e-5) | 0,6794 [0,6459; 0,7086] | 0,7911 [0,7444; 0,8332] |

F1 theo lớp (T1 / T2): Lead 0,788 / 0,795; Position 0,585 / 0,612; Claim 0,556 / 0,576; Counterclaim 0,520 / 0,511; Rebuttal 0,435 / 0,529; Evidence 0,851 / 0,857; Concluding Statement 0,854 / 0,875.

### 3.3. Đối chứng và Public Validation (notebook 05) `VERIFIED`
T1c = SFT tiếp tục trên đúng 800 bài của GRPO (lr 5e-5, chưa tinh chỉnh).

| Public Validation (2.255 bài hợp lệ) | QWK | QWK TB theo đề | MAE | Chính xác tuyệt đối |
|---|---|---|---|---|
| T1 | 0,7392 [0,719; 0,7579] | 0,6846 | 0,4239 | 0,6004 |
| T2 | 0,7475 [0,7291; 0,7651] | 0,7005 | 0,404 | 0,6137 |
| T1c | 0,7189 [0,6979; 0,7397] | 0,6789 | 0,4408 | 0,5894 |

Ghép cặp (hệ sau trừ hệ trước): T2 trừ T1 +0,0083 [-0,003; +0,0198] (p = 0,148); T2 trừ T1c +0,0286 [+0,0161; +0,0426]; T1c trừ T1 -0,0203 [-0,0342; -0,007]. Trên `dev_struct` (phân tầng, Holm): T2 trừ T1 F1 +0,0238 [-0,0007; +0,0462] (p = 0,054, Holm 0,216), QWK -0,0298 [-0,0552; -0,006] (Holm 0,03). **Nhóm đối chứng yếu hơn cả T1** nên phép so T2 với T1c không dùng làm bằng chứng cho GRPO.

### 3.4. Nhãn đi trước điểm có giúp không? (notebook 06) `VERIFIED`, một seed, bị lẫn phần cứng
T0 = chỉ xuất điểm; T1b = điểm rồi nhãn. Báo cáo ghi GPU của phiên cuối là Tesla T4; T1 gốc huấn luyện trên L4 (bf16). Vì **phần cứng và độ chính xác khác nhau**, khoảng cách T1 - T0 = -0,026 [-0,0388; -0,0136] ở đây **bị phóng đại** (xem 3.5). T1b - T0 = +0,0027 [-0,0065; +0,0119]. F1 cấu trúc T1b 0,6669 so với T1 0,6556 (+0,0113 [-0,0056; +0,0291]).

### 3.5. Có kiểm soát độ chính xác, 3 seed (notebook 07) `VERIFIED`
Cả 9 lần huấn luyện chạy trên NVIDIA L4, **fp16 bắt buộc** (LoRA ép về float32), 902 bước, không bị ngắt.

| QWK Public Validation | seed 42 | seed 43 | seed 44 | Trung bình ± sd |
|---|---|---|---|---|
| T1: nhãn rồi điểm | 0,7534 | 0,7576 | 0,7561 | 0,7557 ± 0,0021 |
| T0: chỉ điểm | 0,7643 | 0,7667 | 0,7700 | 0,7670 ± 0,0029 |
| T1b: điểm rồi nhãn | 0,7663 | 0,7702 | 0,7655 | 0,7673 ± 0,0025 |
| T1 cũ (L4, bf16, seed 42) | 0,7392 | | | |
| B0b (Ridge TF-IDF) | 0,7609 | | | |

Độ chính xác tuyệt đối (3 seed): T1 0,606/0,616/0,613; T0 0,614/0,616/0,624; T1b 0,610/0,612/0,613; B0b 0,608.

Kiểm định chính (trung bình 3 seed, hệ sau trừ hệ trước, bootstrap phân tầng theo đề, Holm trong nhóm 7 kiểm định):

| So sánh | Chênh QWK [khoảng tin cậy 95%] | p (Holm) |
|---|---|---|
| T1 - T1b | -0,0119 [-0,0184; -0,0050] | < 0,001 (0,0) |
| T1 - T0 | -0,0117 [-0,0206; -0,0031] | 0,012 (0,06) |
| T1b - T0 | +0,0002 [-0,0069; +0,0075] | 0,96 (1,0) |
| T1 fp16 - T1 cũ bf16 (seed 42) | +0,0142 [+0,0052; +0,0229] | < 0,001 (0,0) |
| T1 - B0b | -0,0050 [-0,0197; +0,0112] | 0,576 (1,0) |
| T0 - B0b | +0,0067 [-0,0071; +0,0207] | 0,342 (1,0) |
| T1b - B0b | +0,0069 [-0,0075; +0,0224] | 0,348 (1,0) |

Từng seed (mô tả): T1 - T0 = -0,0113 / -0,0096 / -0,0143; T1b - T0 = +0,0017 / +0,0031 / -0,0043; T1 - T1b = -0,0130 / -0,0127 / -0,0100.
Cấu trúc trên `dev_struct` (F1): T1 0,6552 / 0,6647 / 0,6699; T1b 0,6587 / 0,6713 / 0,6618; hiệu T1b - T1 +0,0035 / +0,0067 / -0,0080, không seed nào có ý nghĩa.

### 3.6. GRPO lại từ T1b, LoRA float32 (notebook 08, 08b) `VERIFIED`, **ba seed, không lặp lại được**
Chạy trên Tesla T4 (fp16), seed 42, khởi tạo từ adapter T1b. Đối chứng SFT tiếp tục (`cont_lr5e-5`, lr 5e-5): 100 bước trong 18,3 phút, VRAM đỉnh 3,2 GB. GRPO với thưởng điểm bình phương sai số (`grpo_quad`, G = 8, lr 2e-5, 800 câu lệnh, 200 bước): 4 phiên (60,2 + 82,8 + 82,3 + 61,4 phút, tiếp tục từ checkpoint 38, 110 và 165; VRAM đỉnh 11,7 GB). Dự đoán Validation: 45,2 phút (`cont_lr5e-5`), 34,3 + 30,2 phút (`grpo_quad`). Báo cáo: `results/reports/report_08_grpo_lai_t1b.json` (`complete = true`). Tệp dự đoán: `results/predictions_val/val_v08_*`, `results/predictions_dev/dev_v08_*`.

| Public Validation (bài hợp lệ chung 2.255) | QWK [95%] | QWK TB theo đề | MAE | Chính xác tuyệt đối |
|---|---|---|---|---|
| T1b (seed 42, fp16) | 0,7663 [0,7473; 0,7826] | 0,7166 | 0,4093 | 0,6098 |
| T0 (seed 42, fp16) | 0,7643 [0,7465; 0,7819] | 0,7097 | 0,4118 | 0,6135 |
| `cont_lr5e-5` | 0,7646 [0,7480; 0,7814] | 0,7163 | 0,4047 | 0,6152 |
| **`grpo_quad`** | **0,7770 [0,7604; 0,7935]** | 0,7220 | 0,3958 | 0,6237 |
| B0b (Ridge TF-IDF) | 0,7609 [0,7433; 0,7785] | 0,6968 | 0,4085 | 0,6079 |

Ghép cặp (hiệu = hệ đứng trước trừ hệ đứng sau; Holm trong nhóm 3 kiểm định so với T1b và đối chứng): `grpo_quad` - T1b = +0,0106 [+0,0031; +0,0183] (p = 0,01, Holm 0,02); `grpo_quad` - `cont_lr5e-5` = +0,0124 [+0,0040; +0,0214] (p < 0,001); `cont_lr5e-5` - T1b = -0,0018 [-0,0124; +0,0084] (p = 0,714). So với B0b (không trong nhóm Holm): `grpo_quad` +0,0163 [+0,0012; +0,0321] (p = 0,032); `cont_lr5e-5` +0,0040 [-0,0131; +0,0196]; T1b +0,0057 [-0,0094; +0,0215].
Cấu trúc trên `dev_struct` (F1 macro): T1b 0,6587 [0,6266; 0,6897]; `cont_lr5e-5` 0,6619; `grpo_quad` 0,6619 [0,6318; 0,6926]; chênh so với T1b +0,0031 (p = 0,74) và +0,0032 (p = 0,81), không có ý nghĩa; định dạng đúng 100%.
Trạng thái đầu ra Validation của `grpo_quad`: 2.254 `ok`, 2 `partial`, 1 quá dài (cả 5 hệ đều có đúng 1 bài quá dài); T1b có thêm 1 `no_json`.
**Kiểm chứng độc lập (02/12/2026):** tính lại QWK từ tệp dự đoán ra 0,7770 / 0,7646 / 0,7663 / 0,7643 (khớp báo cáo), bootstrap phân tầng riêng (B = 2.000) ra khoảng tin cậy +0,0106 [+0,0033; +0,0180] cho `grpo_quad` - T1b. Theo từng đề, `grpo_quad` so với T1b: Facial 0,821 so với 0,804; Driverless 0,736 so với 0,722; Face on Mars 0,708 so với 0,696; Venus 0,752 so với 0,753; Cowboy 0,593 so với 0,608 (n = 164).
**Cách đọc (seed 42 đứng riêng):** một seed chưa tách được hiệu ứng của GRPO khỏi nhiễu (độ lệch chuẩn giữa seed của SFT là 0,0021-0,0029; chênh +0,0106 chỉ khoảng 4 lần). Phần bên dưới là bản lặp.

**Bản lặp seed 43 và 44 (notebook 08b, 05/12/2026) `VERIFIED`.** Cùng cấu hình (G = 8, lr 2e-5, 200 bước, khởi tạo từ T1b cùng seed, Tesla T4 fp16, VRAM đỉnh 11,5-11,7 GB); seed 43 chạy 4+ phiên có checkpoint (tiếp từ checkpoint 170), seed 44 một phiên Kaggle 324 phút. Báo cáo: `results/reports/report_08_grpo_seed43_44.json` (`complete = true`); dự đoán `results/predictions_val/val_v08_grpo_quad_s43|s44.jsonl`, `results/predictions_dev/dev_v08_grpo_quad_s43|s44.jsonl`; nhật ký huấn luyện `results/logs/log_nb08_grpo_quad_s43|s44_log_history.json`.

| Seed | T1b | `grpo_quad` | Chênh (`grpo_quad` - T1b) [95%, bootstrap phân tầng, tập chung 2.254 bài] |
|---|---|---|---|
| 42 | 0,7663 | 0,7770 | +0,0106 [+0,0034; +0,0177] |
| 43 | 0,7702 | 0,7669 | -0,0033 [-0,0112; +0,0049] |
| 44 | 0,7655 | 0,7645 | -0,0014 [-0,0081; +0,0053] |
| Trung bình 3 seed | 0,7673 | 0,7695 | **+0,0020 [-0,0031; +0,0072]** (p ≈ 0,42, chưa hiệu chỉnh) |

* **Kết quả seed 42 không lặp lại**: seed 43 và 44 đều thấp hơn T1b một chút (không có ý nghĩa). Trung bình 2 seed mới: -0,0024 [-0,0083; +0,0035] (p = 0,43, báo cáo notebook).
* QWK trung bình 3 seed: `grpo_quad` 0,7695, T1b 0,7673; chênh +0,0020 với khoảng tin cậy gồm 0. Giữa seed, `grpo_quad` dao động 0,7645-0,7770 (khoảng 0,0125), lớn hơn nhiều độ lệch chuẩn giữa seed của SFT (0,0025) nên +0,0106 ở seed 42 phần lớn là nhiễu.
* So với B0b ở 2 seed mới: `grpo_quad` +0,0051 [-0,0093; +0,0200] (p = 0,478); T1b - B0b +0,0075 [-0,0068; +0,0233]. Không hệ nào vượt rõ mốc Ridge.
* F1 cấu trúc (`dev_struct`): `grpo_quad` - T1b -0,0052 (seed 43, p = 0,74) và -0,0158 (seed 44, p = 0,42), không có ý nghĩa.
* Đối chứng SFT tiếp tục (`cont_lr5e-5`) chỉ chạy ở seed 42, nên không còn dùng "hơn đối chứng +0,0124" làm bằng chứng cho GRPO.
* **Kiểm chứng độc lập (05/12/2026):** `python src/tai_tinh_ket_qua.py` tính lại QWK của `grpo_quad` s43 0,7669 và s44 0,7645 từ tệp dự đoán, khớp báo cáo; bootstrap phân tầng riêng (B = 1.500, tập chung 2.254 bài) ra các khoảng tin cậy ở bảng trên.
* **Kết luận cho RQ3: không được ủng hộ.** GRPO với thưởng bình phương sai số không cải thiện QWK một cách nhất quán so với T1b; kết quả seed 42 nên được báo cáo như một lần chạy tốt may mắn, không như hiệu ứng.

### 3.7. Phân tích theo đề, độ dài và công bằng theo nhóm (notebook 09) `VERIFIED`
Chạy trên CPU, chỉ dùng Public Validation (2.257 bài) và dự đoán đã lưu (T0/T1/T1b ba seed, B0a/B0b); Private Test không dùng. Báo cáo: `results/reports/report_09_phan_tich_cong_bang.json`; 11 bảng CSV ở `results/phan_tich_09/`. Nhóm n < 50 không đưa vào kết luận. Không hiệu chỉnh đa kiểm định; chênh lệch giữa nhóm không chứng minh nguyên nhân.

* **Tổng quan (trung bình 3 seed ± sd, `chi_so_tong_quan.csv`):** QWK T0 0,7670 ± 0,0028, T1 0,7557 ± 0,0021, T1b 0,7673 ± 0,0025, B0a 0,7322, B0b 0,7609; MAE 0,405 / 0,410 / 0,407 / 0,407 / 0,409; F1 macro điểm 0,567 / 0,534 / 0,553 / 0,434 / 0,493.
* **QWK theo đề (`qwk_theo_de.csv`):**

| Đề | n | T0 | T1 | T1b | B0a | B0b |
|---|---|---|---|---|---|---|
| "A Cowboy Who Rode the Waves" | 164 | 0,598 | 0,583 | 0,582 | 0,443 | 0,575 |
| Driverless cars | 806 | 0,736 | 0,709 | 0,727 | 0,743 | 0,749 |
| Exploring Venus | 447 | 0,743 | 0,733 | 0,753 | 0,716 | 0,734 |
| Facial action coding system | 562 | 0,806 | 0,797 | 0,806 | 0,746 | 0,777 |
| The Face on Mars | 278 | 0,674 | 0,701 | 0,696 | 0,589 | 0,649 |
| Trung bình theo đề | | 0,712 | 0,705 | 0,713 | 0,647 | 0,697 |

* **Phân bố điểm (`phan_bo_diem.csv`):** chuẩn 1: 6,4%, 2: 29,5%, 3: 36,3%, 4: 22,3%, 5: 5,0%, 6: 0,5%. T1b dự đoán 4,8% / 31,0% / 40,4% / 18,7% / 4,6% / 0,4%: co về giữa (thiếu điểm 1 và điểm 4, thừa điểm 3). T0 và T1 cùng xu hướng.
* **Độ dài (`chan_doan_do_dai.csv`):** tương quan của phần dư với số từ: T0 -0,015, T1b -0,034, T1 -0,104, B0a -0,023, B0b -0,016 (trong từng đề: -0,004, -0,026, -0,087, +0,049, +0,007). Tương quan giữa điểm dự đoán và số từ: T0 0,766, T1b 0,762, T1 0,731, B0b 0,806, B0a 0,872, so với 0,740 ở điểm chuẩn.
* **Công bằng theo nhóm (`cong_bang_theo_nhom.csv`, `tom_tat_khoang_cach.csv`):** khoảng cách QWK giữa nhóm cao nhất và thấp nhất, và nhóm thấp nhất.

| Thuộc tính | Khoảng cách QWK (T0 / T1 / T1b / B0a / B0b) | Nhóm QWK thấp nhất |
|---|---|---|
| ELL | 0,014 / 0,002 / 0,013 / 0,045 / 0,012 | ELL (n = 306) |
| Điều kiện kinh tế | 0,003 / 0,015 / 0,013 / 0,010 / 0,003 | khó khăn (n = 1.364) |
| Khuyết tật học tập | 0,081 / 0,090 / 0,066 / 0,085 / 0,068 | có khuyết tật (n = 316) |
| Giới tính | 0,003 / 0,008 / 0,006 / 0,005 / 0,008 | F hoặc M tùy hệ |
| Chủng tộc | 0,172 / 0,177 / 0,175 / 0,188 / 0,140 | "Two or more races/Other" (n = 164) |
| Lớp (grade_level) | 0,178 / 0,177 / 0,193 / 0,311 / 0,197 | lớp 6 (n = 164) |

Lệch có dấu (SMD, dự đoán trừ chuẩn chia độ lệch chuẩn gộp) của T1b: ELL -0,111; khuyết tật -0,088; lớp 6 -0,432, lớp 8 +0,259; châu Á/Đảo Thái Bình Dương -0,067. B0b: ELL -0,010, khuyết tật -0,004, lớp 6 -0,197, lớp 8 +0,253. Vì `grade_level` gần như trùng với đề (lớp 6 = "Cowboy", n = 164; lớp 8 = "Face on Mars", n = 278), **hiệu ứng lớp không tách được khỏi hiệu ứng đề**. Các nhóm có n < 50 (không có thông tin, American Indian/Alaskan Native n = 11) bị loại khỏi kết luận.
* **Ý nghĩa cho bài báo:** khoảng cách theo khuyết tật xuất hiện ở cả hệ LLM lẫn Ridge nên không riêng mô hình ngôn ngữ; riêng việc học sinh ELL bị chấm thấp hơn (SMD -0,11) chỉ thấy ở các hệ LLM (B0b -0,01), đáng theo dõi khi có thêm seed.

### 3.8. Mốc encoder DeBERTa-v3-base (notebook 10) `VERIFIED`, **một seed, một biến thể**
Hồi quy điểm chuẩn hóa bằng `microsoft/deberta-v3-base` (trung bình mã hóa, đầu tuyến tính), MSE, AdamW lr 2e-5, batch 16, 3 epoch, `max_len` 512, warmup 6%, seed 42, độ chính xác hỗn hợp fp16. Biến thể `all_scored`: huấn luyện trên `L_train` + `U_train` (14.807 bài có điểm, 926 bước mỗi epoch, 2.778 bước), 56,1 phút trên Tesla T4, một phiên. Biến thể `l_train_only` chưa chạy. Báo cáo: `results/reports/report_10_deberta.json`; dự đoán: `results/predictions_val/val_deberta_all_scored_s42.jsonl`.

| Public Validation | n | QWK [95%] | MAE | Chính xác tuyệt đối |
|---|---|---|---|---|
| DeBERTa-v3-base | 2.257 | 0,7589 [0,7398; 0,7771] | 0,4218 | 0,6048 |
| T0 (seed 42) | 2.256 | 0,7643 [0,7465; 0,7819] | 0,4118 | |
| T1b (seed 42) | 2.255 | 0,7663 [0,7473; 0,7826] | 0,4093 | |
| B0b | 2.257 | 0,7609 [0,7433; 0,7785] | 0,4085 | |

Ghép cặp (DeBERTa trừ hệ kia, trên 2.255 bài hợp lệ chung, Holm trong nhóm 3): so với T0 -0,0056 [-0,0193; +0,0072] (p = 0,432, Holm 0,876); so với T1b -0,0077 [-0,0231; +0,0054] (p = 0,292, Holm 0,876); so với B0b -0,0020 [-0,0161; +0,0123] (p = 0,742, Holm 0,876). QWK theo đề (DeBERTa / T0 / T1b / B0b): Cowboy 0,654 / 0,608 / 0,608 / 0,575; Driverless 0,748 / 0,734 / 0,722 / 0,749; Venus 0,731 / 0,740 / 0,753 / 0,734; Facial 0,774 / 0,798 / 0,804 / 0,777; Face on Mars 0,641 / 0,668 / 0,696 / 0,649. Phân bố điểm dự đoán co về giữa (điểm 1: 56 bài so với 144 bài chuẩn; điểm 3: 893 so với 820).
**Kiểm chứng độc lập (03/12/2026):** tính lại QWK từ tệp dự đoán ra 0,7589 (khớp báo cáo); bootstrap phân tầng riêng ra DeBERTa - T0 -0,0056 [-0,0190; +0,0070] và DeBERTa - T1b -0,0077 [-0,0218; +0,0064]. Tính thêm (không có trong báo cáo, chưa hiệu chỉnh đa kiểm định): `grpo_quad` - DeBERTa = +0,0186 [+0,0037; +0,0331] (p ≈ 0,013).
**Cách đọc:** mốc encoder ngang với SFT 3B và Ridge, không hơn. Giới hạn: một seed; huấn luyện và dự đoán chạy trong một phiên trên tài khoản Colab khác, bản chạy cuối chỉ nạp lại dự đoán; dự đoán tạo bằng tokenizer của `transformers`, còn notebook trong repo đã đổi sang đọc `spm.model` trực tiếp (khác 1-4 id ở 29/2.257 bài), nên chạy lại sẽ không trùng từng bit.

### 3.9. Private Test, chạy đúng một lần (notebook 11) `VERIFIED`
Cấu hình đóng băng ngày 05/12/2026 (Phan Xuân Dương chốt trước khi chạy; bạn Nguyễn Đức Vinh xác nhận sau đó, 06/12/2026; **chưa hỏi ý kiến thầy Nguyễn Quang Phúc**), mã băm `111f441d8ac75763`, danh sách bài Private Test mã băm `81f11db217607fc0` (5.164 bài). Hệ đưa vào: T0, T1, T1b, T2_grpo_quad (seed 42, 43, 44) và T1b_cont (seed 42); DeBERTa không đưa vào vì không còn checkpoint (không phải vì điểm). Fp16, greedy, ngưỡng prompt 1.500 token như Validation. Chạy trên Kaggle (Tesla T4) qua nhiều phiên nối tiếp bằng checkpoint từng dòng (`test_<hệ>_s<seed>.jsonl`, tệp khóa `private_test_lock.json`). Báo cáo: `results/reports/report_11_private_test.json`; khóa: `results/reports/private_test_lock.json` (13 mục `done`, `completed = true`); dự đoán: `results/predictions_test/`.

| Hệ | QWK trung bình ± sd | seed 42 | seed 43 | seed 44 | n hợp lệ tối thiểu |
|---|---|---|---|---|---|
| T2_grpo_quad | 0,7909 ± 0,0059 | 0,7976 | 0,7863 | 0,7888 | 5.157 |
| T1b | 0,7901 ± 0,0013 | 0,7915 | 0,7898 | 0,7890 | 5.156 |
| T0 | 0,7861 ± 0,0024 | 0,7877 | 0,7872 | 0,7833 | 5.159 |
| T1b_cont (một seed) | 0,7810 | 0,7810 | | | 5.159 |
| T1 | 0,7729 ± 0,0021 | 0,7749 | 0,7731 | 0,7708 | 5.157 |

QWK theo đề (seed 42, T0 / T1 / T1b / T1b_cont / T2_grpo_quad): Cowboy 0,654 / 0,618 / 0,683 / 0,661 / 0,685; Driverless 0,776 / 0,747 / 0,763 / 0,742 / 0,770; Venus 0,776 / 0,767 / 0,782 / 0,764 / 0,783; Facial 0,802 / 0,815 / 0,828 / 0,828 / 0,834; Face on Mars 0,663 / 0,659 / 0,671 / 0,686 / 0,686.

Ghép cặp (chênh QWK trung bình qua seed, bootstrap theo bài B = 1.000, Holm trong nhóm 5 so sánh định trước): T1 - T0 -0,0131 [-0,0189; -0,0075] (Holm < 0,001, n chung 5.157); T1b - T0 +0,0041 [-0,0003; +0,0083] (0,136; 5.156); T1b - T1 +0,0172 [+0,0126; +0,0216] (< 0,001; 5.155); T2_grpo_quad - T1b +0,0008 [-0,0022; +0,0035] (0,568; 5.156); T2_grpo_quad - T1b_cont +0,0166 [+0,0105; +0,0222] (< 0,001; 5.157; chỉ seed 42).
**Cách đọc:** (1) nhãn trước điểm (T1) kém T0 và T1b có ý nghĩa, nhất quán với Validation; (2) T1b nhỉnh hơn T0 nhưng chưa có ý nghĩa (+0,0041 so với +0,0002 ở Validation); (3) GRPO không hơn T1b (+0,0008): RQ3 vẫn không được ủng hộ, độ lệch giữa seed của GRPO (0,0059) lớn gấp khoảng 4,5 lần T1b (0,0013); (4) chênh +0,0166 so với T1b_cont có ý nghĩa nhưng đối chứng chỉ một seed và tự thấp hơn T1b seed 42 khoảng 0,0105, tức phần lớn đến từ việc SFT tiếp tục làm giảm điểm; (5) QWK Private Test cao hơn Validation khoảng 0,017-0,023 ở mọi hệ, không so tuyệt đối (nguyên nhân `UNVERIFIED`). Mỗi hệ có 5-8 bài không có điểm hợp lệ, báo cáo ở cột n hợp lệ.
**Kiểm chứng độc lập (06/12/2026):** `python src/tai_tinh_private_test.py` tính lại QWK từng seed, trung bình, độ lệch chuẩn và số bài hợp lệ từ `results/predictions_test/` và `splits_v1.csv`; mọi số liệu **khớp** báo cáo notebook 11 và tệp khóa.
**Mốc cổ điển trên Private Test (B0a/B0b, `baseline_b0.py --chay-private-test`, chạy một lần 06/12/2026, CPU):** B0a QWK 0,7474, B0b 0,7755 (Validation: 0,7322 và 0,7609; kết quả Validation tái lập đúng). Chênh QWK (trung bình 3 seed của hệ LLM trừ B0b, bootstrap theo bài, B = 1.000; `src/so_sanh_b0_private.py`): T0 +0,0116 [+0,0030; +0,0214], T1b +0,0156 [+0,0067; +0,0241], T2_grpo_quad +0,0164 [+0,0069; +0,0251]; p thô 0,018, < 0,001, < 0,001 (Holm trong 3 so sánh: 0,018 cho T0). Trên Private Test các hệ LLM **hơn** B0b một chút có ý nghĩa, khác với Validation (ngang nhau); không so tuyệt đối giữa hai tập, nguyên nhân `UNVERIFIED`. B0 là bản tự cài đặt, chưa đối chiếu với B0 của Vinh.
**Giới hạn:** không có số DeBERTa; T1b_cont một seed; cấu hình được Vinh xác nhận sau khi chạy (không phải trước) và chưa được thầy hướng dẫn duyệt; khoảng tin cậy chỉ phản ánh việc chọn bài. Bảng và hình cuối (notebook 12, Colab CPU): `results/bao_cao_12/`.

## 4. Tài nguyên GPU đo được (`VERIFIED`, cận dưới)

| Notebook | GPU | Thời gian (phút) |
|---|---|---|
| 03 bản 1 | L4 | SFT 7,5 + GRPO 5,6 |
| 03 bản 2 | T4 | SFT 41,0 + GRPO 44,4 |
| 04 | L4 | SFT 88,1 (VRAM đỉnh 2,9 GB) + GRPO 189,4 (9,1 GB) |
| 05 | không ghi | đối chứng 9,9; dự đoán Validation (phiên cuối) 53,9 + 27,5 + 58,3 |
| 06 | T4 (phiên cuối) | huấn luyện 119,6 + 148,9; dự đoán 18,8 + 55,9 |
| 07 | L4 (cả 9 lần) | huấn luyện 9 x 100,7-102,7 (VRAM đỉnh 3,1-3,2 GB); dự đoán 12,9-13,0 (T0), 53,8-54,5 (T1, T1b) mỗi lần |
| 08 | T4 | SFT tiếp tục 18,3; GRPO 60,2 + 82,8 + 82,3 + 61,4 (200 bước, VRAM đỉnh 11,7 GB); dự đoán Validation 45,2 (`cont_lr5e-5`), 34,3 + 30,2 (`grpo_quad`) |
| 09 | CPU | phân tích từ dự đoán đã lưu |
| 10 | T4 | DeBERTa `all_scored`: huấn luyện 56,1 (2.778 bước) |
| 11 | T4 (Kaggle) | Private Test, dự đoán 13 tệp x 5.164 bài: T0 khoảng 41 phút mỗi seed, T1 và T1b khoảng 108-110 phút mỗi seed, `T2_grpo_quad` khoảng 102 phút mỗi seed; phiên Commit đầu 40.824 giây (11,3 giờ), phiên cuối 12.628 giây (3,5 giờ), giữa hai phiên có các phiên nháp/hủy không ghi giờ riêng |
| 12 | CPU (Colab) | bảng và hình cuối, vài phút |

Tổng khoảng **43 giờ GPU** (36 giờ của notebook 03-07 và khoảng 7 giờ của notebook 08; chưa gồm notebook 10 và 11, xem hai hàng tương ứng ở trên) (chưa tính phiên bị ngắt, đánh giá `dev_struct` và thời gian nạp mô hình). Chi phí suy luận: hệ xuất cấu trúc (T1, T1b) chậm gấp khoảng 4 lần hệ chỉ-điểm (T0) trên Validation. Notebook 04 ghi bf16 theo mã (bật khi compute capability ≥ 8); báo cáo của notebook 04-06 **không ghi độ chính xác và GPU từng phiên** (đã sửa từ notebook 07).

## 5. Cách đọc và giả thuyết chưa kiểm chứng

1. `VERIFIED`: xuất nhãn trước điểm kém hơn xuất điểm trước khoảng 0,012 QWK, nhất quán ở 3 seed (độ lệch chuẩn giữa seed 0,002-0,003 nhỏ hơn chênh lệch); điểm trước rồi nhãn sau không mất so với chỉ điểm.
2. `VERIFIED`: ở quy mô này, không hệ LLM nào vượt rõ mốc B0b (Ridge TF-IDF).
3. `UNVERIFIED`: lợi thế 0,014 của T1 fp16 so với T1 bf16 có thể do TRL ép LoRA về bf16 (log cũ in `bfloat16: 504` tham số huấn luyện). Dự đoán của T1 cũ có thể chạy ở phiên khác nên chưa tách được độ chính xác huấn luyện khỏi độ chính xác suy luận.
4. `UNVERIFIED`: nguyên nhân nhãn-trước làm hại điểm (điểm bị điều kiện hóa bởi nhãn tự sinh có nhiễu).
5. GRPO ở notebook 04 chạy trên đường LoRA bf16: không cải thiện. Notebook 08 chạy lại với LoRA float32, thưởng bình phương sai số, khởi tạo từ T1b: seed 42 +0,0106 so với T1b, nhưng seed 43 (-0,0033) và 44 (-0,0014) **không lặp lại**; trung bình 3 seed +0,0020 [-0,0031; +0,0072] (xem 3.6). Kết luận: GRPO không cải thiện QWK nhất quán trong thiết lập này.
6. `UNVERIFIED`: với 3 seed, phần cải thiện ở seed 42 nhiều khả năng là nhiễu; chưa thử thưởng gốc (`grpo_orig`) nên chưa biết đổi thưởng có giúp được không.
7. `UNVERIFIED`: ELL bị chấm thấp hơn ở các hệ LLM (3.7) có thể là thiên lệch của mô hình hoặc do khác biệt thật về chất lượng bài; dữ liệu hiện có không phân biệt được hai khả năng.
8. `VERIFIED`: Private Test (3.9) xác nhận ba kết luận chính: nhãn trước điểm kém hơn (T1 - T0 = -0,013, T1b - T1 = +0,017, Holm < 0,001); T1b không kém T0 (+0,0041, chưa có ý nghĩa); GRPO không hơn T1b (+0,0008, Holm 0,568).
9. `UNVERIFIED`: QWK Private Test cao hơn Validation khoảng 0,02 ở mọi hệ; nguyên nhân có thể là thành phần đề hoặc độ khó khác nhau giữa hai tập, chưa phân tích.

## 6. Giới hạn và việc chưa làm

Một mô hình nền 3B 4-bit; B0 tự cài đặt (đã chạy một lần trên Private Test); chưa so với E1-E5 của Vinh; mốc encoder mới một seed, một biến thể (DeBERTa-v3-base; chưa thử ModernBERT) và không có số Private Test; GRPO ba seed (notebook 08, 08b) không cho cải thiện nhất quán, đối chứng SFT tiếp tục chỉ có seed 42, chưa so thưởng gốc `grpo_orig`; phân tích công bằng chỉ mô tả, dựa trên nhãn nhân khẩu học của ASAP 2.0 (có giá trị thiếu) và chỉ làm trên Public Validation; Private Test đã dùng đúng một lần với cấu hình do Dương tự chốt, chưa được thầy Phúc và Vinh duyệt; chưa kiểm tra giấy phép dữ liệu.
