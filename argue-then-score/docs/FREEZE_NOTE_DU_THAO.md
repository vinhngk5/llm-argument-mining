# Dự thảo đóng băng cấu hình Private Test (notebook 11)

Trạng thái: **ĐÃ CHỐT ngày 05/12/2026 và ĐÃ CHẠY ngày 06/12/2026** (notebook 11, một lần; mã băm cấu hình `111f441d8ac75763`). Do Phan Xuân Dương chốt trước khi chạy; bạn Nguyễn Đức Vinh đã xác nhận sau đó (06/12/2026, sau khi chạy); thầy Nguyễn Quang Phúc **chưa được hỏi ý kiến**, nên mục "thầy Phúc (và Vinh) đồng ý" bên dưới vẫn để trống và cần xử lý trước khi công bố.

## 1. Quy tắc chọn (viết trước khi xem bất kỳ kết quả Private Test nào)

1. Mọi hệ thống xuất hiện trong một câu hỏi nghiên cứu (RQ1, RQ2, RQ3) hoặc đóng vai trò mốc so sánh hay đối chứng đều được đưa vào, **không loại hệ nào vì điểm thấp**.
2. Mỗi hệ được chạy **đủ mọi seed đã huấn luyện**; không chọn seed theo điểm. Báo cáo trung bình ± độ lệch chuẩn qua seed.
3. Không có lựa chọn nào phụ thuộc vào điểm Private Test. Siêu tham số, cách giải mã (greedy), độ chính xác (fp16) và ngưỡng prompt (1.500 token) giữ như đã dùng trên Public Validation.
4. Các so sánh có cặp được xác định trước: T1 - T0, T1b - T0, T1b - T1 (đã có trong notebook 11, hiệu chỉnh Holm); bổ sung: T2_grpo_quad - T1b (RQ3) và T2_grpo_quad - T1b_cont (chỉ seed 42, vì đối chứng chỉ có một seed).
5. Kết quả được báo cáo như đo được, kể cả khi âm hoặc không có ý nghĩa. Không chạy lại Private Test.

## 2. Danh sách hệ thống

| Hệ | Vai trò | Seed |
|---|---|---|
| T0 | chỉ chấm điểm (đối chứng của RQ1) | 42, 43, 44 |
| T1 | nhãn trước điểm (giả thuyết Argue-then-Score, RQ1) | 42, 43, 44 |
| T1b | điểm trước nhãn sau (hệ đề xuất, RQ2) | 42, 43, 44 |
| T2_grpo_quad | GRPO từ T1b (RQ3) | 42, 43, 44 |
| T1b_cont | đối chứng SFT tiếp tục của GRPO | 42 |
| ~~DeBERTa-v3-base~~ | **bỏ khỏi lần chạy này** (không còn checkpoint); mốc encoder chỉ đo trên Validation | không |
| B0a, B0b | mốc cổ điển (Ridge TF-IDF), chạy riêng bằng `baseline_b0.py --chay-private-test` | một lần |

Quyết định: **giữ seed 42 cho T1b_cont** (không huấn luyện thêm seed); bài báo phải ghi rõ đối chứng này chỉ một seed nên T2_grpo_quad - T1b_cont chỉ mang tính tham khảo.

Quyết định: **bỏ DeBERTa khỏi lần chạy Private Test** (`RUN_DEBERTA = False`, không đặt `INCLUDE_DEBERTA_CKPT` ở K0), vì checkpoint `ckpt_step*.pt` của notebook 10 không tìm thấy. Bài báo ghi rõ: mốc encoder (QWK 0,7589, một seed) chỉ được đo trên Public Validation, không có số Private Test.

## 3. Căn cứ trên Public Validation (đã có, không phải điều kiện chọn)

- T1 thấp hơn T1b khoảng 0,012 QWK ở cả 3 seed (report_07).
- T1b ngang T0 (T1b - T0 = +0,0002).
- GRPO: seed 42 +0,0106, seed 43 -0,0033, seed 44 -0,0014 so với T1b; trung bình +0,0020 [-0,0031; +0,0072], không có ý nghĩa (report_08, report_08_grpo_seed43_44).
- DeBERTa 0,7589, ngang T0 và T1b (report_10). B0b 0,7609.
- Commit GitHub `8ad2af0` (nhánh `duong/argue-then-score`).

## 4. Đoạn dán vào `FREEZE_NOTE`

```
Chốt dd/mm/yyyy bởi <Phan Xuân Dương>, đồng ý của <thầy Nguyễn Quang Phúc>. Quy tắc: đưa mọi hệ thuộc RQ1-RQ3 và mọi mốc/đối chứng (T0, T1, T1b, T2_grpo_quad ba seed; T1b_cont seed 42), không loại hệ nào theo điểm, mọi seed, cấu hình giữ như Validation. Ngoại lệ duy nhất: DeBERTa không đưa vào vì không còn checkpoint (không phải vì điểm); mốc encoder chỉ có số Validation. Căn cứ: report_07, report_08 và report_08_grpo_seed43_44, report_09, report_10; commit 8ad2af0.
```

## 5. Việc cần làm trước khi đặt `FREEZE_CONFIRMED = True`

- [ ] Thầy Phúc (và Vinh) đồng ý danh sách mục 2.
- [x] Điền ngày và tên người chốt vào mục 4.
- [x] Dataset Kaggle có `test.jsonl` (5.164 bài) và adapter `final` của mọi hệ ở mục 2 (T0 và T1 lấy từ gói K0).
- [x] Sao lưu thư mục `DACN` hiện tại.
