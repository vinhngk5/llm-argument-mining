# Argue-then-Score: phân tích lập luận và chấm điểm bài luận bằng mô hình ngôn ngữ nhỏ

> **Dành cho Vinh và thầy hướng dẫn.** Đây là tài liệu chính của nhánh `duong/argue-then-score`: dự án làm gì, vì sao, đã chạy những gì, kết quả nằm ở tệp nào, và cách tự kiểm chứng. Toàn bộ nằm trong thư mục `argue-then-score/`; **không sửa tệp nào của `src/llm_aes/` hay tài liệu của Vinh**.
> **Nhãn tri thức** (theo `AGENTS.md`): `VERIFIED` = đọc trực tiếp từ tệp kết quả; `PROPOSED` = đề xuất chưa được duyệt; `UNVERIFIED` = giả thuyết hoặc ước tính chưa kiểm chứng. Số liệu chi tiết và nguồn nằm ở [RESULTS.md](RESULTS.md).
> **Nhánh gồm hai phần:** (1) **nghiên cứu**: huấn luyện, đánh giá, Private Test, kết quả (mục 1-12); (2) **ứng dụng web ArguScore** (`web/`): chấm bài luận tiếng Anh kèm phân tích lập luận bằng chính mô hình T1b, chạy trên GPU CUDA (mục 13, hướng dẫn tải về và chạy ở [web/README.vi.md](web/README.vi.md)).

## 1. Dự án là gì

**Bài toán.** Chấm điểm tự động bài luận của học sinh (thang 1-6, bộ ASAP 2.0) và đồng thời **phân tích cấu trúc lập luận** của bài (mỗi câu thuộc loại nào: mở bài, luận điểm, lý lẽ, bằng chứng, phản biện, kết luận...). Nhãn lập luận lấy từ bộ PERSUADE 2.0, khớp với ASAP 2.0 theo nội dung văn bản.

**Cách làm.** Huấn luyện một mô hình nhỏ (Qwen2.5-3B-Instruct, lượng tử 4-bit, QLoRA) trên Google Colab theo hai giai đoạn:

1. **SFT** (học có giám sát): mô hình đọc bài luận đã tách câu và sinh ra JSON gồm điểm và nhãn từng câu (`"1:LD 2:PO 3:CL ..."`).
2. **GRPO** (học tăng cường): tinh chỉnh thêm với phần thưởng **kiểm chứng được**, không dùng giám khảo LLM: đúng định dạng, F1 cấu trúc, sai số điểm.

**Câu hỏi nghiên cứu.**

* **RQ1.** Một mô hình nhỏ có học được đồng thời nhãn cấu trúc theo câu và điểm tổng thể không, và đạt mức nào so với mốc cổ điển (Ridge TF-IDF)?
* **RQ2.** Thứ tự đầu ra có quan trọng không: nhãn rồi điểm (T1), điểm rồi nhãn (T1b), hay chỉ điểm (T0)?
* **RQ3.** GRPO với phần thưởng kiểm chứng được có cải thiện so với SFT không?

**Kết luận hiện tại (tóm tắt).** Giả thuyết ban đầu "phân tích lập luận trước thì chấm điểm tốt hơn" (Argue-then-Score) **đã được kiểm tra và không được ủng hộ**: xuất nhãn trước điểm làm QWK **giảm** khoảng 0,012. Hướng hiện tại là mô hình đa nhiệm **điểm trước, nhãn cấu trúc sau** (T1b): không mất độ chính xác chấm điểm so với chỉ chấm điểm, vẫn cho phân tích lập luận. Mô hình SFT **chưa vượt** mốc cổ điển Ridge TF-IDF về QWK, và mốc encoder DeBERTa-v3-base (notebook 10) cũng ngang chứ không hơn (0,7589). Lần chạy lại GRPO từ T1b với thưởng điểm bình phương sai số (notebook 08, 08b) cho QWK Validation 0,7770 ở seed 42 (+0,0106 so với T1b), nhưng **không lặp lại** ở seed 43 (-0,0033) và seed 44 (-0,0014); trung bình 3 seed +0,0020 [-0,0031; +0,0072], tức **RQ3 không được ủng hộ** (xem mục 4). **Private Test đã chạy đúng một lần (06/12/2026)** theo cấu hình đóng băng ngày 05/12/2026 (mục 4): T1b 0,7901 và GRPO 0,7909 nhỉnh hơn T0 (0,7861) nhưng chênh lệch **không có ý nghĩa** (T1b - T0 = +0,0041, Holm 0,136; GRPO - T1b = +0,0008, Holm 0,568); T1 (nhãn trước điểm) kém T0 và T1b có ý nghĩa, đúng như trên Validation. Phân tích công bằng theo nhóm (notebook 09) đã chạy, kết quả ở mục 4.

## 2. Cây thư mục

Phần của Dương nằm gọn trong `argue-then-score/`; phần còn lại của repo (`src/llm_aes/`, `docs/`, `tests/`...) là của Vinh và **không bị sửa**.

```text
argue-then-score/
├── README.md                          tài liệu chính (tệp này)
├── RESULTS.md                         toàn bộ số liệu đã đo, tài nguyên GPU, giới hạn
├── ruff.toml                          cấu hình kiểm tra mã riêng cho thư mục này
│
├── docs/
│   ├── GIAO_THUC_DANH_GIA_CHUNG.md    giao thức đánh giá chung (PROPOSED, chờ hai bên duyệt)
│   ├── FREEZE_NOTE_DU_THAO.md         căn cứ và danh sách hệ khi đóng băng cấu hình Private Test (đã chốt 05/12/2026)
│   ├── HUONG_DAN_KAGGLE.md            chạy tiếp trên Kaggle khi Colab hết đơn vị tính toán
│   └── TODO_ban_dau.md                kế hoạch ban đầu (đã lỗi thời một phần)
│
├── web/                               ỨNG DỤNG WEB ArguScore (mục 13): server FastAPI, giao diện một tệp, notebook Colab
│   ├── README.md, README.vi.md        giới thiệu tính năng và hướng dẫn tải về, chạy (Anh, Việt)
│   ├── app.py, scorer.py              API và engine duy nhất: mô hình T1b trên GPU (kèm so sánh với mô hình gốc)
│   ├── ocr_hw.py                      OCR ảnh bài viết tay (EasyOCR tìm dòng, TrOCR đọc dòng)
│   ├── static/index.html              toàn bộ giao diện (tiếng Anh/tiếng Việt)
│   ├── adapter/                       chỗ đặt adapter LoRA (adapter KHÔNG nằm trong git, ~120 MB)
│   ├── notebooks/colab_gpu.ipynb      chạy web trên GPU T4 của Colab
│   └── examples/essay_450_words.txt   bài mẫu 451 từ để thử
│
├── src/                               mã chạy được ở máy thường (CPU)
│   ├── argue_score_lib.py             định dạng prompt/đáp án, bộ phân tích, hàm thưởng, chỉ số, bootstrap
│   ├── baseline_b0.py                 mốc Ridge B0a/B0b
│   ├── tai_tinh_ket_qua.py            tính lại QWK của T0/T1/T1b từ dự đoán (mục 6)
│   └── tai_tinh_private_test.py       tính lại QWK Private Test từ dự đoán, so với report_11 (mục 6)
│
├── notebooks/                         notebook Colab BẢN SẠCH (không có đầu ra), chạy theo thứ tự
│   ├── 01_kiem_tra_du_lieu.ipynb
│   ├── 02_chia_tap_va_dinh_dang.ipynb
│   ├── 03_pilot_sft_grpo.ipynb
│   ├── 04_sft_day_du_va_grpo_dai.ipynb
│   ├── 05_doi_chung_va_danh_gia_val.ipynb
│   ├── 06_kiem_tra_gia_tri_cua_cau_truc.ipynb
│   ├── 07_so_sanh_dieu_khien_nhieu_seed.ipynb
│   ├── 08_grpo_lai_tu_t1b_lora_fp32.ipynb     (đã gắn nhận nền tảng Colab/Kaggle)
│   ├── 08b_grpo_seed43_44.ipynb               (lặp GRPO ở seed 43, 44; mỗi phiên một seed)
│   ├── 09_phan_tich_chi_tiet_va_cong_bang.ipynb   QWK theo đề, phân bố điểm, công bằng theo nhóm (CPU)
│   ├── 10_moc_encoder_deberta.ipynb           mốc DeBERTa-v3-base (đã chạy một biến thể)
│   ├── 11_private_test_mot_lan.ipynb          Private Test đúng một lần, có khóa (bản gốc cho Colab, khóa mặc định)
│   ├── 11_private_test_kaggle_san_sang.ipynb  bản 11 cho Kaggle, vẫn khóa (mẫu, chưa chốt cấu hình)
│   ├── 11_private_test_kaggle_DA_CHOT.ipynb   bản 11 với cấu hình ĐÃ CHỐT (05/12/2026); bản này đã chạy trên Kaggle
│   ├── 12_bang_va_hinh_cuoi.ipynb             bảng và hình cuối cho bài báo (CPU; đã chạy 06/12/2026)
│   ├── K0_dong_goi_de_chuyen_sang_kaggle.ipynb  đóng gói dữ liệu Drive thành dataset Kaggle (CPU)
│   └── K0b_dong_goi_adapter_T0_T1.ipynb       đóng gói riêng adapter T0, T1 cho Kaggle (CPU)
│
└── results/                           mọi kết quả đo được (chỉ mã bài, điểm, nhãn; không có văn bản bài luận)
    ├── data_matching/                 đối chiếu ASAP 2.0 và PERSUADE 2.0 (summary.json, asap_to_persuade_map.csv)
    ├── splits/                        bảng chia tập (splits_v1.csv) và thống kê (stats_split_v1.json)
    ├── baselines_b0/                  mốc B0a/B0b: b0_summary.json, b0_val_predictions.csv
    │
    ├── reports/                       BÁO CÁO gốc do notebook sinh ra (số liệu trong RESULTS.md chép từ đây)
    │   ├── report_04_sft_grpo_dai.json        T1, T2 (nb04)
    │   ├── report_05_doi_chung_val.json       T1c và Public Validation (nb05)
    │   ├── report_06_gia_tri_cau_truc.json    T0, T1b một seed (nb06)
    │   ├── report_07_multiseed.json           BẢNG CHÍNH: T0/T1/T1b, 3 seed, kiểm định (nb07)
    │   ├── report_08_grpo_lai_t1b.json        GRPO lại từ T1b, đã xong 200 bước, đánh giá Validation (nb08, seed 42)
    │   ├── report_08_grpo_seed43_44.json      GRPO seed 43, 44 (nb08b)
    │   ├── report_09_phan_tich_cong_bang.json PHÂN TÍCH theo đề, điểm, nhóm nhân khẩu học (nb09)
    │   ├── report_10_deberta.json             mốc encoder DeBERTa-v3-base so với T0, T1b, B0b (nb10)
    │   ├── report_11_private_test.json        PRIVATE TEST: T0/T1/T1b/T1b_cont/T2_grpo_quad, so sánh có cặp (nb11, chạy một lần)
    │   ├── private_test_lock.json             tệp khóa của nb11: mã băm cấu hình, danh sách hệ đã xong, cờ `completed`
    │   ├── bang_qwk_tai_tinh.json             đầu ra của tai_tinh_ket_qua.py
    │   └── chi_so_nb04/                       3 tệp metrics_*.json của nb04 (F1 theo lớp)
    │
    ├── predictions_val/               DỰ ĐOÁN từng bài trên Public Validation (2.257 dòng mỗi tệp)
    │   ├── val_T0_score_only_s{42,43,44}.jsonl     T0 (chỉ điểm)
    │   ├── val_T1_full_s{42,43,44}.jsonl           T1 (nhãn rồi điểm)
    │   ├── val_T1b_score_first_s{42,43,44}.jsonl   T1b (điểm rồi nhãn)
    │   ├── val_v08_grpo_quad_s{42,43,44}.jsonl      GRPO từ T1b, thưởng bình phương sai số (nb08)
    │   ├── val_v08_cont_lr5e-5_s42.jsonl           đối chứng: SFT tiếp tục từ T1b (nb08)
    │   ├── val_deberta_all_scored_s42.jsonl        mốc DeBERTa-v3-base (nb10)
    │   └── lich_su_nb04_nb06/                      dự đoán của nb04-06 (bf16, một seed; không dùng cho bảng chính)
    ├── predictions_dev/               dự đoán trên dev_struct (300 bài có nhãn cấu trúc), cùng cách đặt tên
    │   └── lich_su_nb04_nb06/
    │
    ├── predictions_test/              DỰ ĐOÁN từng bài trên Private Test (5.164 dòng mỗi tệp, 13 tệp)
    │   └── test_<hệ>_s<seed>.jsonl                 T0, T1, T1b, T2_grpo_quad (seed 42-44) và T1b_cont (seed 42)
    │
    ├── bao_cao_12/                    bảng và hình cuối (nb12): bang1..bang5 (CSV), bang_ket_qua.md, fig1..fig3 (PNG)
    │
    ├── phan_tich_09/                  11 bảng CSV của notebook 09 (chỉ số tổng quan, QWK theo đề, phân bố điểm,
    │                                  công bằng theo nhóm, nhầm lẫn từng hệ...)
    │
    ├── logs/                          nhật ký huấn luyện từng bước (loss, phần thưởng) log_nb0X_*.json
    │   └── state_run04.json                   trạng thái các lần chạy, thời gian, GPU
    └── notebooks_da_chay/             notebook 01-10 CÓ ĐẦU RA thật của lần chạy trên Colab
```

## 3. Đọc nhanh: các tên T0, T1, T1b... nghĩa là gì

Mọi hệ dưới đây dùng **cùng mô hình nền và cùng dữ liệu huấn luyện**, chỉ khác **định dạng đầu ra** hoặc **bước huấn luyện thêm**. Chế độ đầu ra có tên trong mã là `full`, `score_only`, `score_first` (xem `src/argue_score_lib.py`).

| Tên | Là gì | Đầu ra của mô hình | Mục đích |
|---|---|---|---|
| **T1** | SFT, chế độ `full` | nhãn từng câu **rồi** điểm | giả thuyết gốc "lập luận trước, điểm sau" |
| **T0** | SFT, chế độ `score_only` | **chỉ** điểm | đối chứng: chấm điểm không phân tích lập luận |
| **T1b** | SFT, chế độ `score_first` | điểm **rồi** nhãn từng câu | phương án đa nhiệm không làm hại điểm |
| **T2** | T1 rồi GRPO 200 bước | như T1 | RQ3: tác dụng của GRPO |
| **T1c** | T1 rồi SFT tiếp trên đúng 800 bài dùng cho GRPO | như T1 | đối chứng cho GRPO (cùng dữ liệu, không học tăng cường) |
| **T1b_cont** | T1b rồi SFT tiếp 100 bước (lr 5e-5), notebook 08 (`cont_lr5e-5`) | như T1b | đối chứng cho `T2_grpo_quad`; chỉ seed 42 |
| **T2_grpo_quad** | T1b rồi GRPO 200 bước, thưởng bình phương sai số (notebook 08, 08b; `grpo_quad`) | như T1b | RQ3: tác dụng của GRPO, 3 seed |
| **B0a** | Ridge: độ dài bài + one-hot đề | điểm | mốc cổ điển yếu (tự cài đặt) |
| **B0b** | Ridge: B0a + TF-IDF 1-2 từ | điểm | mốc cổ điển mạnh hơn (tự cài đặt) |

Thuật ngữ khác: **QWK** (quadratic weighted kappa) là chỉ số chính; **Public Validation** = 2.257 bài của ASAP 2.0 có điểm nhưng **không có** nhãn lập luận; **`dev_struct`** = phần giữ lại của Official Train có nhãn lập luận, dùng đo F1 cấu trúc; **Private Test** = 5.164 bài, **đã dùng đúng một lần** (notebook 11, 06/12/2026).

## 4. Kết quả chính (`VERIFIED`)

Public Validation (2.257 bài), mô hình 3B 4-bit, fp16 bắt buộc, GPU L4. QWK trung bình ± độ lệch chuẩn qua 3 seed (42, 43, 44):

| Hệ | QWK | seed 42 | seed 43 | seed 44 |
|---|---|---|---|---|
| T1 (nhãn rồi điểm) | 0,7557 ± 0,0021 | 0,7534 | 0,7576 | 0,7561 |
| T0 (chỉ điểm) | 0,7670 ± 0,0029 | 0,7643 | 0,7667 | 0,7700 |
| T1b (điểm rồi nhãn) | 0,7673 ± 0,0025 | 0,7663 | 0,7702 | 0,7655 |
| B0b (Ridge TF-IDF) | 0,7609 | | | |
| B0a (Ridge độ dài) | 0,7322 | | | |

* **Nhãn đi trước điểm làm giảm QWK khoảng 0,012** (T1 - T1b = -0,012 [-0,018; -0,005], nhất quán ở cả 3 seed).
* **Điểm trước rồi nhãn sau không mất gì** so với chỉ điểm (T1b - T0 = +0,0002 [-0,007; +0,008]); F1 cấu trúc khoảng 0,66 trên `dev_struct`.
* **Chưa vượt mốc cổ điển:** T0 - B0b = +0,007 [-0,007; +0,021], không có ý nghĩa thống kê.
* **GRPO ở đường cũ (notebook 04, LoRA bf16) chưa cải thiện** (T2 - T1 trên Validation +0,008 [-0,003; +0,020]).
* **GRPO ở đường mới (notebook 08/08b, LoRA float32, khởi tạo từ T1b, thưởng bình phương sai số, 200 bước) chỉ cải thiện ở seed 42, không lặp lại ở seed 43, 44**: xem bảng dưới.
* Chi phí suy luận của đầu ra có cấu trúc gấp khoảng 4 lần chỉ-điểm.

**Notebook 08, GRPO từ T1b (một seed 42, Tesla T4, fp16; `results/reports/report_08_grpo_lai_t1b.json`).** Chênh lệch ghép cặp, bootstrap phân tầng theo đề, Holm trong nhóm 3 kiểm định:

| Hệ (seed 42) | QWK Validation [95%] | Chênh so với T1b | p (Holm) | F1 cấu trúc `dev_struct` |
|---|---|---|---|---|
| T1b (khởi tạo) | 0,7663 [0,7473; 0,7826] | | | 0,6587 |
| `cont_lr5e-5` (SFT tiếp tục, đối chứng) | 0,7646 [0,7480; 0,7814] | -0,0018 [-0,0124; +0,0084] | 0,714 | 0,6619 |
| **`grpo_quad`** (GRPO, thưởng bình phương sai số) | **0,7770 [0,7604; 0,7935]** | **+0,0106 [+0,0031; +0,0183]** | **0,02** | 0,6619 |

* `grpo_quad` hơn đối chứng SFT tiếp tục +0,0124 [+0,0040; +0,0214] (p Holm < 0,001): phần cải thiện **không** đến từ việc huấn luyện thêm trên 800 bài, mà từ GRPO.
* So với B0b (Ridge): +0,0163 [+0,0012; +0,0321], p = 0,032 **chưa hiệu chỉnh Holm**: gợi ý GRPO vượt mốc cổ điển, nhưng sát ngưỡng; T1b - B0b = +0,0057 (không có ý nghĩa).
* F1 cấu trúc không đổi (+0,0032 [-0,0224; +0,0301], p = 0,81): GRPO không làm hỏng phân tích lập luận, cũng không cải thiện nó. Định dạng đúng 100% trên `dev_struct`; 2 bài Validation ở trạng thái `partial`.
* Đã tính lại độc lập từ tệp dự đoán: `python src/tai_tinh_ket_qua.py` ra QWK khớp báo cáo (mục 6); bootstrap tính lại riêng cũng ra cùng khoảng tin cậy.
* **Giới hạn của bảng seed 42:** một seed; chênh lệch +0,011 chỉ bằng khoảng 4 lần độ lệch chuẩn giữa seed của SFT (0,0025); bản lặp dưới đây cho thấy đó là nhiễu. Theo từng đề (tính lại từ dự đoán, `UNVERIFIED` trong báo cáo): `grpo_quad` hơn T1b ở 3/5 đề (Facial +0,017, Driverless +0,014, Face on Mars +0,012), ngang ở "Exploring Venus" (0,752 so với 0,753) và kém ở "Cowboy" (0,593 so với 0,608; 164 bài).

**Notebook 09, phân tích công bằng (Public Validation, T0/T1/T1b ba seed, B0a/B0b một lần; `report_09_*.json`, `results/phan_tich_09/`).** Mô tả, không hiệu chỉnh đa kiểm định, nhóm n < 50 không đưa vào kết luận; mọi nguyên nhân đều `UNVERIFIED`:

* **Theo đề:** QWK thấp nhất ở đề "Cowboy" (164 bài, 0,58-0,60) và "Face on Mars" (278 bài, 0,67-0,70); cao nhất ở "Facial action coding system" (562 bài, 0,80-0,81). QWK trung bình theo đề: T1b 0,713, T0 0,712, T1 0,705, B0b 0,697, B0a 0,647.
* **Phân bố điểm:** các hệ LLM cho ít điểm 1 và nhiều điểm 3 hơn chuẩn (điểm 1: chuẩn 6,4%, T1b 4,8%; điểm 3: chuẩn 36,3%, T1b 40,4%): xu hướng co về giữa.
* **Độ dài:** phần dư (dự đoán trừ chuẩn) gần như không tương quan với số từ ở T0 (-0,015) và T1b (-0,034); T1 có tương quan âm rõ hơn (-0,104), tức chấm thấp hơn khi bài dài.
* **Nhóm nhân khẩu học (ASAP 2.0):** khoảng cách QWK lớn nhất giữa các nhóm của cùng một thuộc tính: khuyết tật học tập 0,066-0,090 (nhóm có khuyết tật thấp hơn, ở mọi hệ kể cả B0, nên không riêng gì LLM); chủng tộc 0,14-0,19 (nhóm "Two or more races/Other", n = 164, thấp nhất); ELL, điều kiện kinh tế và giới tính dưới 0,05. Lệch có dấu (SMD): học sinh ELL bị chấm thấp hơn ở các hệ LLM (T1b -0,11, trong khi B0b -0,01); học sinh có khuyết tật cũng thấp hơn (T1b -0,09).
* **Lớp 6 và lớp 8:** QWK thấp (lớp 6: 0,58) và lệch lớn (SMD lớp 6: -0,43; lớp 8: +0,26), nhưng `grade_level` gần như trùng với đề (lớp 6 = "Cowboy", lớp 8 = "Face on Mars") nên **không tách được khỏi hiệu ứng đề**; B0b cũng lệch cùng chiều.

**Notebook 10, mốc encoder DeBERTa-v3-base (một seed 42, một biến thể, Tesla T4; `results/reports/report_10_deberta.json`).** Hồi quy điểm (MSE trên điểm chuẩn hóa) trên 14.807 bài có điểm của Official Train (`L_train` + `U_train`), 3 epoch, 2.778 bước, 56,1 phút; không dùng nhãn lập luận.

| Public Validation | QWK [95%] | Chênh DeBERTa trừ hệ này |
|---|---|---|
| DeBERTa-v3-base (2.257 bài) | 0,7589 [0,7398; 0,7771] | |
| T0 | 0,7643 | -0,0056 [-0,0193; +0,0072], p Holm 0,876 |
| T1b | 0,7663 | -0,0077 [-0,0231; +0,0054], p Holm 0,876 |
| B0b (Ridge TF-IDF) | 0,7609 | -0,0020 [-0,0161; +0,0123], p Holm 0,876 |

* **DeBERTa không hơn các hệ khác**: ngang T0, T1b và Ridge, không chênh lệch nào có ý nghĩa. Mốc encoder này không làm thay đổi kết luận "LLM nhỏ chưa vượt rõ mốc cổ điển" cho SFT.
* `grpo_quad` (notebook 08) hơn DeBERTa +0,0186 [+0,0037; +0,0331] (bootstrap tính thêm, p = 0,013, **chưa hiệu chỉnh Holm**, một seed mỗi bên).
* Giới hạn: một seed, một biến thể (biến thể `l_train_only` chưa chạy); huấn luyện và dự đoán chạy trong một phiên trên một tài khoản Colab khác (bản chạy cuối của notebook chỉ nạp lại dự đoán và tính bảng); dự đoán được tạo bằng tokenizer của `transformers`, còn bản notebook trong repo đã đổi sang đọc `spm.model` trực tiếp (khác 1-4 id ở 29/2.257 bài) nên **nếu chạy lại sẽ không trùng từng bit**.

**Bản lặp GRPO (notebook 08b, seed 43 và 44, Tesla T4 fp16):**

| Seed | T1b | `grpo_quad` | Chênh (`grpo_quad` - T1b) [95%] |
|---|---|---|---|
| 42 | 0,7663 | 0,7770 | +0,0106 [+0,0034; +0,0177] |
| 43 | 0,7702 | 0,7669 | -0,0033 [-0,0112; +0,0049] |
| 44 | 0,7655 | 0,7645 | -0,0014 [-0,0081; +0,0053] |
| TB 3 seed | 0,7673 | 0,7695 | **+0,0020 [-0,0031; +0,0072]** |

Khoảng tin cậy: bootstrap phân tầng theo đề, tập chung 2.254 bài, chưa hiệu chỉnh đa kiểm định. Báo cáo seed 43, 44: `results/reports/report_08_grpo_seed43_44.json` (notebook 08b). **Kết quả seed 42 không lặp lại**: RQ3 không được ủng hộ trong thiết lập này.

Mọi khoảng tin cậy chỉ phản ánh việc chọn bài, không phản ánh phương sai huấn luyện; 3 seed cho SFT và GRPO, 1 seed cho DeBERTa; đối chứng SFT tiếp tục chỉ có seed 42.

**Private Test (5.164 bài; notebook 11, chạy đúng một lần ngày 06/12/2026; `results/reports/report_11_private_test.json`, `results/predictions_test/`).** Cấu hình được đóng băng ngày 05/12/2026 trước khi xem bất kỳ điểm Private Test nào (mã băm `111f441d8ac75763`, `docs/FREEZE_NOTE_DU_THAO.md`): mọi hệ thuộc RQ1-RQ3 và mọi mốc có adapter, mọi seed, không loại hệ nào theo điểm, cấu hình giữ như Validation (fp16, greedy, ngưỡng prompt 1.500 token). Kaggle, Tesla T4. **Cấu hình do Dương chốt trước khi chạy; Vinh đã xác nhận sau đó (06/12/2026), thầy Phúc chưa** (mục 9). QWK trên các bài có điểm hợp lệ của từng hệ:

| Hệ | QWK trung bình ± sd giữa seed | seed 42 | seed 43 | seed 44 | số bài hợp lệ tối thiểu |
|---|---|---|---|---|---|
| T2_grpo_quad (GRPO từ T1b) | 0,7909 ± 0,0059 | 0,7976 | 0,7863 | 0,7888 | 5.157 |
| T1b (điểm rồi nhãn) | 0,7901 ± 0,0013 | 0,7915 | 0,7898 | 0,7890 | 5.156 |
| T0 (chỉ điểm) | 0,7861 ± 0,0024 | 0,7877 | 0,7872 | 0,7833 | 5.159 |
| T1b_cont (đối chứng, một seed) | 0,7810 | 0,7810 | | | 5.159 |
| T1 (nhãn rồi điểm) | 0,7729 ± 0,0021 | 0,7749 | 0,7731 | 0,7708 | 5.157 |

Chênh lệch QWK trung bình qua các seed, ghép cặp trên các bài hợp lệ chung, bootstrap theo bài (B = 1.000), Holm trong nhóm 5 so sánh định trước:

| So sánh | Chênh [95%] | p (Holm) | Có ý nghĩa |
|---|---|---|---|
| T1 - T0 | -0,0131 [-0,0189; -0,0075] | < 0,001 | có |
| T1b - T0 | +0,0041 [-0,0003; +0,0083] | 0,136 | không |
| T1b - T1 | +0,0172 [+0,0126; +0,0216] | < 0,001 | có |
| T2_grpo_quad - T1b | +0,0008 [-0,0022; +0,0035] | 0,568 | không |
| T2_grpo_quad - T1b_cont (chỉ seed 42) | +0,0166 [+0,0105; +0,0222] | < 0,001 | có, nhưng một seed |

* **Nhãn trước điểm vẫn kém:** T1 thấp hơn T0 0,013 và thấp hơn T1b 0,017, có ý nghĩa; đúng hướng với Public Validation (T1 - T1b = -0,012).
* **Điểm trước nhãn sau không mất gì, có thể nhỉnh hơn một chút:** T1b - T0 = +0,0041 (trên Validation +0,0002); chưa có ý nghĩa sau hiệu chỉnh Holm.
* **RQ3 (GRPO) vẫn không được ủng hộ:** `T2_grpo_quad` - T1b = +0,0008 [-0,0022; +0,0035]. Seed 42 cao nhất (0,7976) nhưng seed 43, 44 không; độ lệch giữa seed của GRPO (0,0059) gấp khoảng 4,5 lần của T1b (0,0013). Chênh +0,0166 so với `T1b_cont` có ý nghĩa nhưng chỉ dựa trên một seed của đối chứng, và đối chứng này tự thấp hơn T1b seed 42 khoảng 0,0105 (0,7810 so với 0,7915): phần lớn khác biệt đến từ việc SFT tiếp tục làm giảm điểm, không phải GRPO tăng điểm.
* **QWK Private Test cao hơn Validation khoảng 0,017-0,023** ở mọi hệ (ví dụ T1b 0,7901 so với 0,7673); không so tuyệt đối giữa hai tập, nguyên nhân chưa kiểm chứng (`UNVERIFIED`, có thể do thành phần đề).
* Mỗi hệ có 5-8 bài (khoảng 0,1%) không có điểm hợp lệ (`failed_prompt_too_long` hoặc lỗi định dạng); số bài hợp lệ ghi ở bảng, không bị loại âm thầm.
* **Đã tính lại độc lập:** `python src/tai_tinh_private_test.py` đọc `results/predictions_test/` và điểm thật trong `splits_v1.csv`, ra QWK từng seed, trung bình, độ lệch chuẩn và số bài hợp lệ **khớp báo cáo notebook 11**.
* **Mốc cổ điển trên Private Test (B0a/B0b, `baseline_b0.py --chay-private-test`, chạy một lần 06/12/2026, CPU):** B0a QWK 0,7474, B0b 0,7755 (Validation: 0,7322 và 0,7609; kết quả Validation tái lập đúng). Chênh QWK (trung bình 3 seed của hệ LLM trừ B0b, bootstrap theo bài, B = 1.000; `src/so_sanh_b0_private.py`): T0 +0,0116 [+0,0030; +0,0214], T1b +0,0156 [+0,0067; +0,0241], T2_grpo_quad +0,0164 [+0,0069; +0,0251]; p thô 0,018, < 0,001, < 0,001 (Holm trong 3 so sánh: 0,018 cho T0). Trên Private Test các hệ LLM **hơn** B0b một chút có ý nghĩa, khác với Validation (ngang nhau); không so tuyệt đối giữa hai tập, nguyên nhân `UNVERIFIED`. B0 là bản tự cài đặt, chưa đối chiếu với B0 của Vinh.
* **Chưa có:** DeBERTa không có số Private Test (không còn checkpoint, không loại vì điểm); T1b_cont chỉ một seed. Bảng và hình cuối cho bài báo: `results/bao_cao_12/` (notebook 12).

## 5. Đã chạy gì, đang dở gì

| Notebook | Việc làm | Trạng thái |
|---|---|---|
| 01 | Kiểm tra dữ liệu ASAP 2.0, đối chiếu với PERSUADE 2.0 | đã chạy |
| 02 | Căn lại span, gán nhãn theo câu, chia tập (seed 42) | đã chạy |
| 03 | Pilot SFT/GRPO (đã được thay bởi 04) | đã chạy (hai bản: `v1_L4`, `v2b_loi_grpo_bf16`) |
| 04 | SFT 7.212 bài rồi GRPO 200 bước (T1, T2) | đã chạy |
| 05 | Đối chứng SFT tiếp tục (T1c), đánh giá Public Validation | đã chạy |
| 06 | Chỉ điểm (T0), điểm-trước-nhãn-sau (T1b), mốc B0 (một seed, bị lẫn phần cứng) | đã chạy |
| 07 | T1, T0, T1b với fp16 bắt buộc, 3 seed (kết quả chính) | đã chạy |
| 08 | GRPO từ T1b với LoRA float32 (phần thưởng bình phương sai số), kèm đối chứng SFT tiếp tục | đã chạy xong (4 phiên T4, 200 bước), seed 42; lặp ở seed 43, 44 bằng 08b: không lặp lại được cải thiện |
| 09 | Phân tích theo đề, phân bố điểm, độ dài, công bằng theo nhóm | đã chạy (CPU) |
| 10 | Mốc encoder DeBERTa-v3-base (hồi quy điểm) | đã chạy một biến thể (`all_scored`, seed 42); `l_train_only` chưa chạy |
| 11 | Private Test đúng một lần (sau khi đóng băng cấu hình) | **đã chạy một lần** (05-06/12/2026, Kaggle T4, nhiều phiên nối tiếp bằng checkpoint từng dòng); kết quả ở mục 4 |
| 12 | Bảng và hình cuối cho bài báo | đã chạy (06/12/2026, Colab CPU); đầu ra ở `results/bao_cao_12/` |
| K0 | Đóng gói dữ liệu Drive để chạy tiếp trên Kaggle (xem `docs/HUONG_DAN_KAGGLE.md`) | đã dùng thật để chạy notebook 11 trên Kaggle; bài học ở cuối `docs/HUONG_DAN_KAGGLE.md` |

**Notebook 08 (`VERIFIED`, `results/reports/report_08_grpo_lai_t1b.json`, `results/logs/log_nb08_*`):** chạy trên T4 trong phiên ngắn có checkpoint. Đối chứng SFT tiếp tục (lr 5e-5) xong 100 bước (18,3 phút). GRPO (`grpo_quad`) xong 200 bước qua 4 phiên (60, 83, 82 và 61 phút; VRAM đỉnh 11,7 GB); dự đoán Validation và `dev_struct` đã có cho cả hai hệ. Kết quả ở mục 4. Một seed.

**Notebook 09 (`VERIFIED`, `report_09_phan_tich_cong_bang.json`):** chạy trên CPU từ các dự đoán đã lưu, không dùng Private Test. Kết quả ở mục 4. Bản đã chạy (`results/notebooks_da_chay/`) là bản Colab; bản trong `notebooks/` có thêm nhận nền tảng Kaggle (đã kiểm thử trên máy với thư mục `/kaggle` giả, chưa chạy thử trên Kaggle thật).

**Notebook 10 (`VERIFIED`, `report_10_deberta.json`):** xem mục 4. Một seed, một biến thể.

**Notebook 11 và 12 (`VERIFIED`):** notebook 11 mặc định **khóa** (`FREEZE_CONFIRMED = False`); bản `11_private_test_kaggle_DA_CHOT.ipynb` đã ghi lý do đóng băng và chạy đúng một lần theo cấu hình đã chốt. Tệp khóa (`results/reports/private_test_lock.json`) ghi mã băm cấu hình, 13 mục `done` và `completed = true`; chạy lại bị từ chối. Phiên bị ngắt được nối tiếp bằng checkpoint từng dòng nên dự đoán không bị tính lại. Notebook 12 gom bảng và hình cuối vào `results/bao_cao_12/` (đọc báo cáo, không tính lại điểm). B0a/B0b trên Private Test đã chạy một lần (tệp khóa `results/baselines_b0/b0_private_DA_CHAY.lock`).

## 6. Kiểm chứng kết quả (không cần GPU)

```bash
cd argue-then-score
python src/tai_tinh_ket_qua.py
```

Script đọc dự đoán trong `results/predictions_val/` và điểm thật trong `results/splits/splits_v1.csv`, tính lại QWK của T0, T1, T1b cho từng seed rồi so với `results/reports/report_07_multiseed.json`; đồng thời tính lại QWK của `cont_lr5e-5`, `grpo_quad` (notebook 08) và so với `report_08_grpo_lai_t1b.json`, và QWK của DeBERTa (notebook 10) so với `report_10_deberta.json`. Kết quả hiện tại **khớp tới 4 chữ số**. Với Private Test, `python src/tai_tinh_private_test.py` đọc `results/predictions_test/` và điểm thật trong `splits_v1.csv`, tính lại QWK từng seed, trung bình, độ lệch chuẩn, số bài hợp lệ và so với `report_11_private_test.json` cùng tệp khóa: **khớp**. Cần `scikit-learn` (hàm `qwk` dùng `cohen_kappa_score`): `pip install scikit-learn`.

Muốn xem gì thì mở đâu (đường dẫn đầy đủ ở cây thư mục, mục 2):

| Muốn xem | Tệp |
|---|---|
| Bảng chính T0/T1/T1b, kiểm định, F1 cấu trúc | `results/reports/report_07_multiseed.json` |
| Pilot, SFT/GRPO ban đầu, đối chứng, kiểm tra giá trị cấu trúc | `results/reports/report_04_*`, `report_05_*`, `report_06_*` |
| GRPO lại từ T1b | `results/reports/report_08_*` |
| Phân tích theo đề, công bằng theo nhóm | `results/reports/report_09_*`, `results/phan_tich_09/` |
| Chạy tiếp trên Kaggle | `docs/HUONG_DAN_KAGGLE.md` |
| Dự đoán từng bài trên Public Validation | `results/predictions_val/` |
| Dự đoán trên `dev_struct` | `results/predictions_dev/` |
| Private Test: QWK, so sánh có cặp, tệp khóa | `results/reports/report_11_private_test.json`, `private_test_lock.json`; dự đoán ở `results/predictions_test/` |
| Bảng và hình cuối cho bài báo | `results/bao_cao_12/` |
| Đường cong huấn luyện, trạng thái chạy | `results/logs/` |
| Mốc B0a/B0b | `results/baselines_b0/` |
| Bảng chia tập, đối chiếu ASAP-PERSUADE | `results/splits/`, `results/data_matching/` |
| Notebook đã chạy, có đầu ra | `results/notebooks_da_chay/` |

Các notebook trong `notebooks/` là bản sạch (**không có đầu ra**, để đọc mã và chạy lại); bản có đầu ra thật của lần chạy trên Colab nằm ở `results/notebooks_da_chay/`.

## 7. Quan hệ với hướng của Vinh

| | Hướng của Vinh (`llm_aes`) | Hướng của Dương (thư mục này) |
|---|---|---|
| Phương pháp | Prompt LLM, không huấn luyện, chạy cục bộ (thang E1-E5, mốc B0a/B0b) | SFT (QLoRA) rồi GRPO trên Colab |
| Nhãn lập luận | Mô-đun trích xuất lập luận trong prompt | Học từ nhãn thành phần của PERSUADE 2.0 (7 loại) |
| Đầu ra | JSON theo schema, điểm tổng thể | JSON: điểm và nhãn theo câu (`"1:LD 2:PO ..."`) |
| Dữ liệu | ASAP 2.0, 3 phân vùng chính thức | **Cùng** ASAP 2.0 và 3 phân vùng; nhãn lập luận chỉ có ở Official Train |

**Điểm chung đã bám theo** (đối chiếu với các tài liệu của Vinh khi soạn giao thức: `docs/00`, `03`, `04`, `07`, `09`; chưa đọc hết các tài liệu còn lại, Vinh nên rà lại chỗ trùng hoặc mâu thuẫn): giữ nguyên 3 phân vùng, Private Test cách ly (chỉ dùng một lần, 06/12/2026), chỉ số chính QWK, bootstrap ghép cặp có Holm-Bonferroni, không âm thầm loại bài lỗi (`parse_status`, báo cáo `n_valid / N`). **Điểm khác:** hướng của Dương có huấn luyện nên phải đưa thêm quy tắc chống rò rỉ nhãn và so sánh nhiều seed; xem [docs/GIAO_THUC_DANH_GIA_CHUNG.md](docs/GIAO_THUC_DANH_GIA_CHUNG.md) (`PROPOSED`, chưa được hai bên duyệt).

## 8. Quyết định thiết kế chính

1. **Nhãn theo câu** (7 loại thành phần của PERSUADE + `None`), nhãn của câu là nhãn trội theo độ chồng lấn; chỉ số cấu trúc là **F1 theo câu**, chỉ là xấp xỉ F1 theo đoạn văn.
2. **Dữ liệu nhãn:** 12.874 bài PERSUADE 2.0 khớp ASAP 2.0 theo nội dung văn bản, **toàn bộ nằm trong Official Train** (khoảng 74%). Public Validation và Private Test không có nhãn lập luận, nên F1 cấu trúc chỉ đo trên phần giữ lại của Train (`dev_struct`); điểm đo trên Public Validation.
3. **Chống rò rỉ:** huấn luyện chỉ trên Official Train, chia theo mã bài gốc, phân tầng theo đề, seed 42.
4. **Đầu ra đánh số câu** (`1:LD 2:PO ...`) để mô hình không phải tự đếm; bản đầu (không đánh số) chỉ đúng định dạng 37%, bản đánh số 99%. Lỗi định dạng nhẹ vẫn được chấm phần đúng (`partial`) nhưng báo cáo riêng.
5. **Phần thưởng GRPO:** 0,2 định dạng + 0,4 F1 cấu trúc + 0,4 điểm; bản thay thế dùng thưởng điểm theo bình phương sai số, sát tinh thần QWK.
6. **fp16 bắt buộc, LoRA float32:** thư viện TRL tự ép tham số LoRA về bf16 khi tạo trainer gây lỗi `GradScaler`; mã sửa lại bằng `fix_trainable_dtype`. Lợi thế 0,014 QWK của fp16 so với bf16 là có thật nhưng **nguyên nhân chưa kiểm chứng** (`UNVERIFIED`).

## 9. Những điểm cần hai bạn thống nhất

- [ ] **Phạm vi:** tài liệu của Vinh loại trừ SFT/RLHF khỏi nghiên cứu chính; hướng này là phần mở rộng hay cập nhật phạm vi? Một hay hai bài báo? (cần hỏi thầy Phúc)
- [ ] **Giao thức đánh giá chung** (`docs/GIAO_THUC_DANH_GIA_CHUNG.md`): duyệt hoặc sửa; thống nhất quy tắc trùng khớp khoảng văn bản cho chỉ số cấu trúc.
- [ ] **Mã đánh giá chung:** hiện hai bên có mã riêng (`src/llm_aes/` của Vinh, `src/argue_score_lib.py` ở đây). Cần chạy mọi hệ qua cùng một mã và ghi mã băm.
- [ ] **Mốc B0a/B0b:** bản ở đây tự cài đặt; cần đối chiếu với B0a/B0b của Vinh để dùng chung một bộ số.
- [ ] **Mô hình nền chung** nếu muốn so cùng họ và cùng cỡ.
- [ ] **Giấy phép dữ liệu:** README ASAP 2.0 ghi CC BY 4.0; một số nguồn ghi PERSUADE 2.0 là phi thương mại (`UNVERIFIED`); kiểm tra trước khi công bố.
- [ ] **Duyệt việc đóng băng (Vinh đã chốt, còn thầy Phúc).** Private Test đã chạy đúng một lần theo cấu hình Dương tự chốt ngày 05/12/2026 (`docs/FREEZE_NOTE_DU_THAO.md`), Vinh đã xác nhận việc đóng băng (06/12/2026, sau khi chạy); **chưa hỏi ý kiến thầy Phúc**; cần thầy xác nhận hoặc ghi rõ điều này trong bài báo trước khi công bố.

## 10. Việc tiếp theo (`PROPOSED`)

1. (Đã xong) Seed 43, 44 cho GRPO: không lặp lại cải thiện của seed 42 (mục 4); Private Test cho cùng hướng (GRPO - T1b = +0,0008, Holm 0,568).
2. Nếu cần mốc encoder chặt hơn: thêm seed 43, 44 và biến thể `l_train_only` cho notebook 10 (mỗi lần khoảng 1 giờ T4).
3. (Đã xong) Đóng băng cấu hình, chạy notebook 11 một lần và notebook 12 (mục 4). B0a/B0b trên Private Test cũng đã chạy một lần (mục 4).
4. Đưa kết quả E1-E5 của Vinh vào cùng bảng qua mã đánh giá chung; đối chiếu B0 với B0 của Vinh.
5. Nếu Colab hết đơn vị tính toán: chạy tiếp trên Kaggle theo `docs/HUONG_DAN_KAGGLE.md` (đã dùng thật cho Private Test; bài học ở cuối tệp).
6. (Đã có bản đầu) Ứng dụng web ArguScore (mục 13). Còn lại: đăng adapter ở nơi tải được (GitHub Release hoặc Hugging Face) sau khi kiểm tra giấy phép dữ liệu huấn luyện; thử web với người dùng thật.
7. Trao đổi với thầy Phúc và Vinh về trọng tâm bài báo: kết quả (Validation và Private Test) ủng hộ "điểm trước nhãn sau" nhưng không ủng hộ "nhãn trước điểm" và GRPO, nên hướng hợp lý là bài báo về quy trình đánh giá chặt chẽ và công bằng (`PROPOSED`).

## 11. Chạy lại từ đầu

Mỗi notebook đọc/ghi trong thư mục Drive `DACN/` (dữ liệu thô, `du_lieu_xu_ly/`, `ma_nguon/`, `checkpoints/`, `ket_qua/`). Chạy lần lượt 01, 02, rồi 04 trở đi (03 chỉ là pilot); notebook 05-08 dùng kết quả của các notebook trước. Từ notebook 04 có checkpoint và tự tiếp tục sau khi Colab bị ngắt; notebook 08 còn tự dừng gọn trước giới hạn phiên ngắn của T4. Notebook 08 và 09 cũng tự nhận ra Kaggle (xem `docs/HUONG_DAN_KAGGLE.md`). Dữ liệu thô phải tải từ nguồn chính thức (ASAP 2.0, PERSUADE 2.0). Một lần huấn luyện SFT mất khoảng 100 phút trên L4, dự đoán trên Validation khoảng 13 phút (T0) đến 54 phút (T1, T1b).

## 12. Quy tắc dữ liệu và giới hạn

* **Không có văn bản bài luận, dữ liệu thô, trọng số hay checkpoint trong repo.** Dự đoán chỉ chứa mã bài và đầu ra của mô hình (điểm, nhãn). Trọng số adapter (khoảng 120 MB mỗi cái) nằm trên Drive của nhóm.
* Chọn mô hình/cấu hình chỉ dựa trên `dev_struct` và Public Validation. **Private Test chỉ dùng một lần** (06/12/2026), sau khi đóng băng cấu hình, và không được dùng để chọn hay chỉnh thêm bất cứ điều gì.
* Một mô hình nền (3B, 4-bit), một tập huấn luyện; số seed theo từng thí nghiệm. Chưa so với E1-E5 của Vinh; mốc encoder mới một seed, một biến thể; phân tích công bằng chỉ mô tả trên Public Validation; ứng dụng web (mục 13) là bản demo, chưa đánh giá với người dùng. Mã trong thư mục này mặc định theo `LICENSE` của repo.

## 13. Ứng dụng web ArguScore (`web/`)

**Là gì.** Một web chấm bài luận tiếng Anh dùng đúng mô hình đã nghiên cứu: T1b (điểm trước, nhãn sau; adapter seed 43, Qwen2.5-3B-Instruct + LoRA, nạp 4-bit NF4 như lúc đánh giá). Giao diện tự thiết kế, có tiếng Anh và tiếng Việt (tab Settings). Người dùng viết bài, bấm nộp, và thấy **bước 1: bản đồ lập luận** rồi **bước 2: điểm 1-6** kèm độ tin cậy. Hướng dẫn đầy đủ: [web/README.vi.md](web/README.vi.md) (tiếng Anh: [web/README.md](web/README.md)).

**Chỉ có một engine là mô hình, và chỉ chạy trên GPU.** Không có chế độ demo, không có bộ chấm theo luật, không có thanh rubric ước lượng hay kiểm tra chính tả. Server không khởi động nếu thiếu adapter hoặc không thấy GPU CUDA; nếu không đọc được đầu ra của mô hình thì trả lỗi thay vì trả điểm.

**Tính năng.**

| Tab / phần | Chức năng |
|---|---|
| Practice | Chọn loại đề, lấy đề ngẫu nhiên hoặc tự dán đề, khung soạn thảo đếm từ/câu, độ dài mục tiêu, đồng hồ, OCR ảnh viết tay (EasyOCR + TrOCR) |
| Kết quả bước 1 | Nhãn lập luận từng câu (LD, PO, CL, CC, RB, EV, CS, NO), thành phần có và còn thiếu |
| Kết quả bước 2 | Điểm 1-6, một câu nối cấu trúc với điểm, feedback diễn đạt từ nhãn |
| Độ tin cậy | Xác suất từng điểm 1-6 lấy từ softmax trên token chữ số sau `{"score": `; mức High/Medium/Low |
| So sánh với mô hình gốc | Tùy chọn: chấm thêm bằng Qwen2.5-3B-Instruct chưa tinh chỉnh (tắt adapter bằng `disable_adapter`, cùng prompt, không nạp mô hình thứ hai); hiện điểm, xác suất và tỉ lệ câu trùng nhãn nếu JSON của mô hình gốc đọc được |
| Ghi chú công bằng | Nhắc ELL bị chấm thấp hơn (SMD T1b ≈ -0,11, mục 4) |
| Mock Exam, My Progress, Discussion, Settings | Thi thử 3 câu 60 phút; lịch sử điểm và kỹ năng (lưu trong trình duyệt); bảng thảo luận; chọn ngôn ngữ giao diện |

**Chạy.** Cách dễ nhất là `web/notebooks/colab_gpu.ipynb` trên GPU T4 của Colab. Trên máy có GPU CUDA (repo là private, cần tài khoản có quyền đọc):

```bash
git clone -b duong/argue-then-score https://github.com/vinhngk5/llm-argument-mining.git
cd llm-argument-mining/argue-then-score/web
pip install -r requirements.txt
# đặt adapter_config.json và adapter_model.safetensors vào web/adapter/
python -m uvicorn app:app --port 8765     # rồi mở http://localhost:8765
```

Mã tự dùng `argue_score_lib.py` trong `argue-then-score/src/` (không sao chép lại) nên **phải chạy từ trong repo**. Biến môi trường: `ARGUE_ADAPTER`, `ARGUE_BASE`, `TROCR_DIR`.

**Cách chấm điểm hoạt động (`VERIFIED` từ mã `web/scorer.py`).** Bài được tách câu, dựng prompt đúng như lúc huấn luyện (`argue_score_lib.SYSTEM` và `build_user_text(..., "score_first")`), thêm tiền tố `{"score": `, đọc xác suất của chữ số 1-6, ép chữ số tốt nhất, rồi sinh tiếp nhãn từng câu bằng greedy và phân tích bằng `parse_output`. Điểm và nhãn là đầu ra của mô hình; feedback và danh sách "có / còn thiếu" chỉ diễn đạt lại các nhãn đó, không làm thay đổi điểm.

**Tốc độ đã đo (`VERIFIED`, một người đo, vài lần chạy trên Colab T4, 4-bit; chưa phải benchmark).** Bài ~100 từ: khoảng 6-10 giây; bài ~450 từ (25 câu): 17-18 giây. Bật so sánh với mô hình gốc thì thời gian tăng khoảng gấp đôi. Server mất khoảng 90-115 giây để khởi động trên Colab (nạp mô hình). Kết quả trên GPU **xác định** (cùng bài cho cùng xác suất mỗi lần). Thời gian tăng theo số câu vì mô hình viết một nhãn cho mỗi câu.

**Giới hạn và lưu ý.**

* **Adapter không nằm trong git** (120 MB, vượt giới hạn 100 MB mỗi tệp của GitHub). Notebook Colab và README còn chỗ trống cho link tải adapter (`ADAPTER_URL`, `ADAPTER_CONFIG_URL`, `<LINK_TAI_ADAPTER>`); cần đăng adapter (GitHub Release hoặc Hugging Face) rồi điền, **sau khi kiểm tra giấy phép dữ liệu huấn luyện** (mục 9).
* Mô hình học trên bài luận nghị luận của học sinh Mỹ; thể loại khác (kể chuyện, kiểu TOEFL) nằm ngoài dữ liệu huấn luyện nên điểm kém tin cậy hơn. Không có bước nhận diện ngôn ngữ. Web hiển thị cảnh báo công bằng nhưng **không sửa** độ lệch của mô hình.
* Mức độ tin cậy là heuristic trên xác suất đầu ra, **chưa được hiệu chuẩn** (chưa kiểm tra xem P = 0,6 có thật sự đúng 60%).
* OCR chỉ hỗ trợ nhập liệu, người dùng phải đọc lại văn bản. Bảng thảo luận ghi vào `discussion.json` trên server, không có tài khoản hay kiểm duyệt.
* Notebook Colab mở một đường hầm công khai (cloudflared) trong lúc chạy: tắt notebook khi dùng xong.
* Số liệu QWK của T1b dùng trong web là của nghiên cứu (Validation seed 43: 0,7702; Private Test: 0,7901 ± 0,0013 trung bình 3 seed, mục 4), **không** phải số đo riêng của ứng dụng web.
