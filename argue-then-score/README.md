# Argue-then-Score: phân tích cấu trúc lập luận và chấm điểm bài luận bằng mô hình nhỏ (SFT, GRPO)

> **Nhánh phụ của Phan Xuân Dương** (`duong/argue-then-score`). Thư mục này độc lập với gói `src/llm_aes/` và các tài liệu của Vinh; không sửa tệp nào ngoài thư mục `argue-then-score/`.
> **Nhãn tri thức** (theo `AGENTS.md`): `VERIFIED` = đọc trực tiếp từ tệp kết quả hoặc đầu ra lệnh; `PROPOSED` = đề xuất chưa được duyệt; `UNVERIFIED` = giả thuyết/ước tính chưa kiểm chứng.

## 1. Mục tiêu

Huấn luyện một mô hình ngôn ngữ nhỏ (Qwen2.5-3B-Instruct, QLoRA 4-bit) trên Google Colab để **gán nhãn cấu trúc lập luận từng câu** (7 loại thành phần của PERSUADE 2.0 + `None`) **và cho điểm tổng thể 1-6** trên ASAP 2.0, sau đó thử cải thiện bằng GRPO với phần thưởng kiểm chứng được (không dùng giám khảo LLM). Dùng cùng dữ liệu và cùng chỉ số với hướng prompt-only của Vinh để so sánh được (xem `docs/GIAO_THUC_DANH_GIA_CHUNG.md`, **PROPOSED**, chưa được hai bên duyệt).

## 2. Kết luận ngắn (chi tiết và số liệu trong [RESULTS.md](RESULTS.md))

Tất cả đo trên Official Public Validation (2.257 bài) trừ khi ghi khác; mô hình 3B lượng tử 4-bit; **Private Test chưa được dùng**.

1. `VERIFIED`: xuất nhãn cấu trúc **trước** điểm (T1) cho QWK thấp hơn xuất **điểm trước** rồi nhãn sau (T1b) khoảng 0,012, nhất quán qua 3 seed (độ lệch chuẩn giữa các seed 0,002-0,003). Giả thuyết gốc "cấu trúc đi trước giúp chấm điểm" **không được ủng hộ**.
2. `VERIFIED`: T1b có QWK ≈ mô hình chỉ xuất điểm (T0) (chênh +0,0002) và giữ F1 cấu trúc (khoảng 0,66 trên `dev_struct`); tức mô hình đa nhiệm "điểm trước, giải thích bằng cấu trúc sau" không mất độ chính xác chấm điểm.
3. `VERIFIED`: cả T0, T1, T1b chưa vượt rõ mốc Ridge TF-IDF + độ dài (B0b, QWK 0,761): chênh lệch không có ý nghĩa thống kê. Không thể khẳng định "LLM chấm chính xác hơn mô hình cổ điển".
4. `VERIFIED`: GRPO (60-200 bước, phần thưởng định dạng + cấu trúc + điểm) chưa cải thiện so với SFT trên đường huấn luyện bf16 đã chạy; **chưa thử** trên đường fp16 với LoRA float32 (notebook 08, chưa chạy).
5. `UNVERIFIED`: fp16 (LoRA float32) tốt hơn bf16 khoảng 0,014 QWK có thể do TRL ép LoRA về bf16 khi tạo trainer; chưa tách riêng nguyên nhân.

## 3. Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `src/argue_score_lib.py` | Thư viện dùng chung: định dạng prompt/đáp án (3 chế độ `full`, `score_only`, `score_first`), bộ phân tích đầu ra, hàm thưởng GRPO, chỉ số, bootstrap ghép cặp phân tầng, Holm-Bonferroni. Có `_selftest()`. |
| `src/baseline_b0.py` | Mốc Ridge B0a (độ dài) và B0b (TF-IDF + độ dài), chạy trên CPU. **Tự cài đặt, chưa đối chiếu với B0a/B0b của Vinh.** |
| `notebooks/01-08` | Notebook Colab theo thứ tự chạy (bảng ở mục 4). Tệp không chứa đầu ra (đã xóa). |
| `results/data_matching/` | Kết quả đối chiếu ASAP 2.0 và PERSUADE 2.0 theo nội dung (`summary.json`, `asap_to_persuade_map.csv`; chỉ mã bài). |
| `results/splits/` | Bảng chia tập `splits_v1.csv` (chỉ mã bài, đề, điểm, nhóm) và thống kê (`stats_split_v1.json`). |
| `results/baselines_b0/` | Dự đoán và tóm tắt B0a/B0b trên Public Validation. |
| `docs/GIAO_THUC_DANH_GIA_CHUNG.md` | Giao thức đánh giá chung đề xuất (`PROPOSED`). |
| `docs/TODO_ban_dau.md` | Kế hoạch ban đầu 29/11/2026 (đã lỗi thời một phần, có ghi chú đầu tệp). |
| `RESULTS.md` | Toàn bộ số liệu thực nghiệm đã đo, kèm tài nguyên GPU và giới hạn. |

## 4. Thứ tự chạy trên Colab (Drive `DACN/`)

| Notebook | Việc làm | Trạng thái |
|---|---|---|
| 01 | Kiểm tra dữ liệu ASAP 2.0, đối chiếu với PERSUADE 2.0 | đã chạy |
| 02 | Căn lại span, gán nhãn theo câu, chia tập (seed 42) | đã chạy |
| 03 | Pilot SFT/GRPO (đã được thay bởi 04) | đã chạy |
| 04 | SFT 7.212 bài rồi GRPO 200 bước (T1, T2) | đã chạy |
| 05 | Nhóm đối chứng SFT tiếp tục (T1c) và đánh giá Public Validation | đã chạy |
| 06 | Nhóm chỉ-điểm (T0) và điểm-trước-nhãn-sau (T1b), mốc B0 | đã chạy |
| 07 | Chạy lại T1, T0, T1b với fp16 bắt buộc, 3 seed | đã chạy |
| 08 | GRPO chạy lại từ T1b với LoRA float32, kèm đối chứng | **chưa chạy** |

Mỗi notebook đọc/ghi trong thư mục Drive `DACN/` (dữ liệu thô, `du_lieu_xu_ly/`, `ma_nguon/`, `checkpoints/`, `ket_qua/`). Từ notebook 04 trở đi có checkpoint và tự tiếp tục sau khi Colab bị ngắt.

## 5. Quy tắc dữ liệu và rò rỉ

* **Không commit văn bản bài luận, dữ liệu thô, trọng số hay checkpoint.** Dữ liệu ASAP 2.0 và PERSUADE 2.0 phải lấy từ nguồn chính thức (giấy phép của từng bộ cần được kiểm tra trước khi công bố: README ASAP 2.0 ghi CC BY 4.0, một số nguồn ghi PERSUADE là phi thương mại; `UNVERIFIED`).
* Huấn luyện **chỉ** trên Official Train. Toàn bộ bài có nhãn lập luận (12.874 bài PERSUADE khớp ASAP theo nội dung) nằm trong Official Train; Public Validation và Private Test không có nhãn lập luận. F1 cấu trúc chỉ đo trên phần giữ lại của Train (`dev_struct`).
* Chọn mô hình/cấu hình chỉ dựa trên `dev_struct` và Public Validation. **Private Test chưa dùng, chỉ chạy một lần sau khi đóng băng cấu hình.**

## 6. Giới hạn và việc chưa làm

* Một mô hình nền (3B, 4-bit), một tập huấn luyện; số seed theo từng thí nghiệm (xem RESULTS.md). Khoảng tin cậy bootstrap chỉ phản ánh việc chọn bài, không phản ánh phương sai huấn luyện.
* Chưa so với kết quả E1-E5 của Vinh qua mã đánh giá chung; chưa có mốc mạnh hơn Ridge (ví dụ DeBERTa/ModernBERT); chưa phân tích công bằng theo nhóm nhân khẩu học; chưa làm ứng dụng web.
* Cần thống nhất với Vinh và thầy hướng dẫn: một hay hai bài báo, phạm vi (tài liệu của Vinh loại trừ SFT/RLHF khỏi nghiên cứu chính), giấy phép dữ liệu, quyền sở hữu mã đánh giá.
