# Argue-then-Score: tổng quan hướng làm của Dương

> **Dành cho Vinh và thầy hướng dẫn.** Tài liệu này giải thích hướng làm của nhánh `duong/argue-then-score`: làm gì, vì sao, đã đo được gì, và những điểm hai bạn cần thống nhất. Toàn bộ nằm trong thư mục `argue-then-score/`, **không sửa tệp nào của `src/llm_aes/` hay tài liệu của Vinh**.
> **Nhãn tri thức** (theo `AGENTS.md`): `VERIFIED` = đọc trực tiếp từ tệp kết quả; `PROPOSED` = đề xuất chưa được duyệt; `UNVERIFIED` = giả thuyết hoặc ước tính chưa kiểm chứng. Số liệu chi tiết và nguồn nằm ở [RESULTS.md](RESULTS.md).

## 1. Tóm tắt

Hai hướng cùng đề tài "chấm điểm bài luận và phân tích lập luận" trên ASAP 2.0. Hướng của Vinh là **không huấn luyện** (prompt cho LLM chạy cục bộ, thang E1-E5). Hướng của Dương là **huấn luyện một mô hình nhỏ** (Qwen2.5-3B, QLoRA 4-bit, Google Colab) để vừa **gán nhãn cấu trúc lập luận từng câu** vừa **cho điểm 1-6**, rồi thử cải thiện bằng GRPO với phần thưởng kiểm chứng được.
Giả thuyết ban đầu ("Argue-then-Score": phân tích lập luận trước thì chấm điểm tốt hơn) **đã được kiểm tra và không được ủng hộ**; hướng hiện tại là mô hình đa nhiệm **điểm trước, nhãn cấu trúc sau**, không mất độ chính xác chấm điểm nhưng vẫn cho phân tích lập luận. Mô hình chưa vượt mốc cổ điển (Ridge TF-IDF) về QWK.

## 2. Quan hệ với hướng của Vinh

| | Hướng của Vinh (`llm_aes`) | Hướng của Dương (thư mục này) |
|---|---|---|
| Phương pháp | Prompt LLM, không huấn luyện, chạy cục bộ (thang E1-E5, mốc B0a/B0b) | SFT (QLoRA) rồi GRPO trên Colab |
| Nhãn lập luận | Mô-đun trích xuất lập luận trong prompt | Học từ nhãn thành phần của PERSUADE 2.0 (7 loại) |
| Đầu ra | JSON theo schema, điểm tổng thể | JSON: điểm và nhãn theo câu (`"1:LD 2:PO ..."`) |
| Dữ liệu | ASAP 2.0, 3 phân vùng chính thức | **Cùng** ASAP 2.0 và 3 phân vùng; nhãn lập luận chỉ có ở Official Train |

**Điểm chung đã bám theo** (đối chiếu với các tài liệu của Vinh khi soạn giao thức: `docs/00`, `03`, `04`, `07`, `09`; chưa đọc hết các tài liệu còn lại, Vinh nên rà lại chỗ trùng hoặc mâu thuẫn): giữ nguyên 3 phân vùng, Private Test cách ly (chưa dùng), chỉ số chính QWK, bootstrap ghép cặp có Holm-Bonferroni, không âm thầm loại bài lỗi (`parse_status`, báo cáo `n_valid / N`). **Điểm khác:** hướng của Dương có huấn luyện nên phải đưa thêm quy tắc chống rò rỉ nhãn và so sánh nhiều seed; xem [docs/GIAO_THUC_DANH_GIA_CHUNG.md](docs/GIAO_THUC_DANH_GIA_CHUNG.md) (`PROPOSED`, chưa được hai bên duyệt; phần Vinh cần rà lại xem có trùng hoặc mâu thuẫn không).

## 3. Câu hỏi nghiên cứu và quyết định thiết kế

* **RQ1.** Một mô hình nhỏ có học được đồng thời nhãn cấu trúc theo câu và điểm tổng thể không, và đạt mức nào so với mốc cổ điển?
* **RQ2.** Thứ tự đầu ra có quan trọng không: nhãn rồi điểm (T1), điểm rồi nhãn (T1b), hay chỉ điểm (T0)?
* **RQ3.** GRPO với phần thưởng kiểm chứng được (định dạng, F1 cấu trúc, sai số điểm; không dùng giám khảo LLM) có cải thiện so với SFT không?

Quyết định thiết kế chính:
1. **Nhãn theo câu** (7 loại thành phần của PERSUADE + `None`), nhãn của câu là nhãn trội theo độ chồng lấn; chỉ số cấu trúc là **F1 theo câu**, chỉ là xấp xỉ F1 theo đoạn văn.
2. **Dữ liệu nhãn:** 12.874 bài PERSUADE 2.0 khớp ASAP 2.0 theo nội dung văn bản, **toàn bộ nằm trong Official Train** (khoảng 74%). Public Validation và Private Test không có nhãn lập luận, nên F1 cấu trúc chỉ đo trên phần giữ lại của Train (`dev_struct`); điểm đo trên Public Validation.
3. **Chống rò rỉ:** huấn luyện chỉ trên Official Train, chia theo mã bài gốc, phân tầng theo đề, seed 42.
4. **Đầu ra đánh số câu** (`1:LD 2:PO ...`) để mô hình không phải tự đếm; lỗi định dạng nhẹ vẫn được chấm phần đúng (`partial`) nhưng báo cáo riêng, không tính là đúng định dạng.
5. **Phần thưởng GRPO:** 0,2 định dạng + 0,4 F1 cấu trúc + 0,4 điểm; bản thay thế dùng thưởng điểm theo bình phương sai số, cùng tinh thần QWK.

## 4. Kết quả chính (`VERIFIED`; Public Validation 2.257 bài, mô hình 3B 4-bit, fp16 bắt buộc, L4)

QWK trung bình ± độ lệch chuẩn qua 3 seed (42, 43, 44):

| Hệ | Đầu ra | QWK |
|---|---|---|
| T1 | nhãn rồi điểm | 0,756 ± 0,002 |
| T0 | chỉ điểm | 0,767 ± 0,003 |
| T1b | điểm rồi nhãn | 0,767 ± 0,003 |
| B0b (Ridge TF-IDF, tự cài đặt) | | 0,761 |
| B0a (Ridge độ dài, tự cài đặt) | | 0,732 |

* **Nhãn đi trước điểm làm giảm QWK khoảng 0,012** (T1 - T1b = -0,012 [-0,018; -0,005], nhất quán ở cả 3 seed).
* **Điểm trước rồi nhãn sau không mất gì** so với chỉ điểm (T1b - T0 = +0,0002 [-0,007; +0,008]) và giữ F1 cấu trúc ở mức khoảng 0,66 trên `dev_struct`.
* **Chưa vượt mốc cổ điển:** T0 - B0b = +0,007 [-0,007; +0,021], không có ý nghĩa thống kê.
* **GRPO chưa cải thiện so với SFT** ở đường huấn luyện đã chạy (T2 - T1 trên Validation +0,008 [-0,003; +0,020]). Đường đó dùng LoRA bf16; chạy lại với LoRA float32 là notebook 08 (**chưa chạy**).
* Chi phí suy luận của đầu ra có cấu trúc gấp khoảng 4 lần chỉ-điểm.

Mọi khoảng tin cậy chỉ phản ánh việc chọn bài, không phản ánh phương sai huấn luyện; chỉ 3 seed cho SFT, 1 seed cho GRPO.

## 5. Những điểm cần hai bạn thống nhất

- [ ] **Phạm vi:** tài liệu của Vinh loại trừ SFT/RLHF khỏi nghiên cứu chính; hướng này là phần mở rộng hay cập nhật phạm vi? Một hay hai bài báo? (cần hỏi thầy Phúc)
- [ ] **Giao thức đánh giá chung** (`docs/GIAO_THUC_DANH_GIA_CHUNG.md`): duyệt hoặc sửa; thống nhất quy tắc trùng khớp khoảng văn bản cho chỉ số cấu trúc.
- [ ] **Mã đánh giá chung:** hiện hai bên có mã riêng (`src/llm_aes/` của Vinh, `src/argue_score_lib.py` ở đây). Cần chạy mọi hệ qua cùng một mã và ghi mã băm.
- [ ] **Mốc B0a/B0b:** bản ở đây tự cài đặt (Ridge trên đặc trưng độ dài, thêm TF-IDF); cần đối chiếu với B0a/B0b của Vinh để dùng chung một bộ số.
- [ ] **Mô hình nền chung** nếu muốn so cùng họ và cùng cỡ.
- [ ] **Giấy phép dữ liệu:** README ASAP 2.0 ghi CC BY 4.0; một số nguồn ghi PERSUADE 2.0 là phi thương mại (`UNVERIFIED`); kiểm tra trước khi công bố.
- [ ] **Quy trình đóng băng cấu hình rồi chạy Private Test đúng một lần.**

## 6. Việc tiếp theo (`PROPOSED`)

1. Chạy notebook 08 (GRPO từ T1b với LoRA float32, kèm nhóm đối chứng SFT tiếp tục) và nhiều seed nếu có hướng.
2. Thêm mốc mạnh hơn Ridge (DeBERTa/ModernBERT) và thử mô hình nền lớn hơn.
3. Đưa kết quả E1-E5 của Vinh vào cùng bảng qua mã đánh giá chung; phân tích công bằng theo nhóm nhân khẩu học.
4. Ứng dụng web (suy luận cục bộ, đầu ra điểm kèm cấu trúc) nếu giữ hướng đa nhiệm.

## 7. Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `src/argue_score_lib.py` | Định dạng prompt/đáp án (3 chế độ `full`, `score_only`, `score_first`), bộ phân tích, hàm thưởng, chỉ số, bootstrap ghép cặp phân tầng, Holm-Bonferroni. Có `_selftest()`. |
| `src/baseline_b0.py` | Mốc Ridge B0a/B0b trên CPU. **Tự cài đặt, chưa đối chiếu với Vinh.** |
| `notebooks/01-08` | Notebook Colab theo thứ tự chạy (bảng bên dưới). **Không chứa đầu ra**: kết quả nằm ở `results/` và `RESULTS.md`. |
| `results/data_matching/` | Đối chiếu ASAP 2.0 và PERSUADE 2.0 theo nội dung (chỉ mã bài). |
| `results/splits/` | Bảng chia tập và thống kê (chỉ mã bài, đề, điểm, nhóm). |
| `results/baselines_b0/` | Dự đoán và tóm tắt B0a/B0b trên Public Validation. |
| `results/reports/` | Báo cáo JSON do notebook 04-08 sinh ra (số liệu gốc: QWK, khoảng tin cậy, kiểm định, F1 cấu trúc). `report_07` là bảng chính T0/T1/T1b. |
| `results/predictions_val/` | Dự đoán T0 (`score_only`), T1 (`full`), T1b (`score_first`) cho 3 seed trên Public Validation. |
| `src/tai_tinh_ket_qua.py` | Tính lại QWK từ dự đoán đã lưu, so với `report_07` (CPU, vài giây). |
| `docs/` | Giao thức đánh giá chung (`PROPOSED`); kế hoạch ban đầu (đã lỗi thời một phần, có ghi chú đầu tệp). |
| `RESULTS.md` | Toàn bộ số liệu đã đo, tài nguyên GPU và giới hạn. |

| Notebook | Việc làm | Trạng thái |
|---|---|---|
| 01 | Kiểm tra dữ liệu ASAP 2.0, đối chiếu với PERSUADE 2.0 | đã chạy |
| 02 | Căn lại span, gán nhãn theo câu, chia tập (seed 42) | đã chạy |
| 03 | Pilot SFT/GRPO (đã được thay bởi 04) | đã chạy |
| 04 | SFT 7.212 bài rồi GRPO 200 bước (T1, T2) | đã chạy |
| 05 | Đối chứng SFT tiếp tục (T1c), đánh giá Public Validation | đã chạy |
| 06 | Chỉ điểm (T0), điểm-trước-nhãn-sau (T1b), mốc B0 | đã chạy |
| 07 | T1, T0, T1b với fp16 bắt buộc, 3 seed | đã chạy |
| 08 | GRPO từ T1b với LoRA float32, kèm đối chứng | **chưa chạy** |

Mỗi notebook đọc/ghi trong thư mục Drive `DACN/` (dữ liệu thô, `du_lieu_xu_ly/`, `ma_nguon/`, `checkpoints/`, `ket_qua/`). Từ notebook 04 có checkpoint và tự tiếp tục sau khi Colab bị ngắt. Cần chạy lần lượt: 01, 02, rồi 04 trở đi (03 chỉ là pilot); notebook 05-08 dùng kết quả của các notebook trước.

## 8. Quy tắc dữ liệu và giới hạn

* **Không commit văn bản bài luận, dữ liệu thô, trọng số hay checkpoint.** Dữ liệu phải lấy từ nguồn chính thức. Báo cáo JSON gốc và các tệp dự đoán `*.jsonl` nằm trên Drive của nhóm, chưa đưa vào repo.
* Chọn mô hình/cấu hình chỉ dựa trên `dev_struct` và Public Validation. **Private Test chưa dùng.**
* Một mô hình nền (3B, 4-bit), một tập huấn luyện; số seed theo từng thí nghiệm. Chưa so với E1-E5 của Vinh; chưa có mốc encoder; chưa phân tích công bằng; chưa làm ứng dụng web. Mã trong thư mục này mặc định theo `LICENSE` của repo.
