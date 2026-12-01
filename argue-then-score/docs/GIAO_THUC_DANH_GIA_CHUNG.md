# Giao thức đánh giá chung (bản đề xuất để thống nhất)

Soạn ngày 29/11/2026 cho hai hướng làm trong cùng đồ án:
- **Hướng của Vinh** (repo `llm-argument-mining`): thang prompt E1–E5 trên ASAP 2.0, không huấn luyện.
- **Hướng của Dương**: "Argue-then-Score", SFT rồi GRPO với phần thưởng lấy từ nhãn lập luận.

Mục tiêu: hai hướng chạy qua **cùng dữ liệu, cùng chỉ số, cùng quy tắc xử lý lỗi**, để kết quả đặt cạnh nhau trong một bảng. Thang E1–E5 của Vinh đóng vai trò nhóm baseline không huấn luyện.

Quy ước: mục có **[Vinh]** lấy nguyên từ tài liệu của Vinh (`docs/04`, `docs/07`), mục có **[Mới]** là đề xuất bổ sung cần hai bạn đồng ý.

---

## 1. Dữ liệu và phân vùng
1. **[Vinh]** Dùng 3 phân vùng chính thức của ASAP 2.0, không chia lại, không xóa bản ghi:
   - Official Train: 17.307 bài (7 đề)
   - Official Public Validation: 2.257 bài (5 đề)
   - Official Private Test: 5.164 bài (5 đề)
2. **[Vinh]** Chọn mô hình, prompt, checkpoint và siêu tham số **chỉ dựa trên Public Validation** (hoặc CV trong Train). Private Test chỉ chạy **một lần** cho mỗi điều kiện, sau khi đóng băng cấu hình.
3. **[Mới] Quy tắc chống rò rỉ khi dùng nhãn lập luận.** Nhãn thành phần lập luận lấy từ PERSUADE 2.0. Mọi bài dùng để huấn luyện (SFT hoặc GRPO) phải thuộc **Official Train**. Các bài có trong PERSUADE 2.0 nhưng nằm ở Public Validation hoặc Private Test của ASAP 2.0 **không được** dùng để huấn luyện.
4. **[Mới] Tập con có nhãn lập luận (gọi là L-subset).** Đã đối chiếu bằng nội dung văn bản ngày 29/11/2026 (mã bài hai bộ khác định dạng): **12.874 bài PERSUADE 2.0 khớp với ASAP 2.0, toàn bộ nằm trong Official Train** (khoảng 74% Train). **Public Validation: 0 bài; Private Test: 1 bài khớp mức thấp** (cần kiểm tra thủ công). Vì vậy **Validation và Test không có nhãn lập luận**; chấm điểm vẫn đánh giá đầy đủ trên hai phân vùng này, còn **F1 cấu trúc chỉ đánh giá trên một phần L-subset trong Train được giữ lại, không dùng để huấn luyện** (cần chốt cách tách và tỷ lệ). Bảng ánh xạ mã bài nằm trong `ket_qua/asap_to_persuade_map.csv`.
5. **[Vinh]** Giữ nguyên các bất thường đã kiểm toán (bài trùng `_cleaned`, 28 dòng `NA`, `essay_word_count` sai); dùng `computed_word_count`; chỉ `rstrip` khoảng trắng cuối bài khi đưa vào prompt.

## 2. Các hệ thống được so sánh

| Mã | Hệ thống | Huấn luyện | Dùng nhãn lập luận |
|---|---|---|---|
| B0a, B0b | Ridge/LightGBM: độ dài; TF-IDF + độ dài **[Vinh]** | Official Train | Không |
| E1–E5 | Prompt LLM: rubric, + văn bản nguồn, + bài mẫu, + phân tích 5 khía cạnh, + trích xuất lập luận **[Vinh]** | Không (bài mẫu lấy từ Official Train) | Không |
| P0 | **[Mới]** Zero-shot cùng mô hình nền với hệ của Dương | Không | Không |
| T1 | **[Mới]** SFT (xuất cấu trúc + điểm) | Official Train | Có (L-subset) |
| T2 | **[Mới]** SFT rồi GRPO (hệ đề xuất) | Official Train | Có (phần thưởng cấu trúc trên L-subset; các bài còn lại chỉ phần thưởng điểm) |
| T-abl | **[Mới]** Ablation: GRPO chỉ thưởng điểm, chỉ thưởng cấu trúc, bỏ thưởng định dạng, SFT chỉ xuất điểm | Official Train | Tùy dòng |

Lưu ý khi viết bài: prompt-only và có huấn luyện **không cùng điều kiện về thông tin và tài nguyên**; phải nêu rõ, không gọi là "so sánh cùng điều kiện" tuyệt đối.

## 3. Đầu vào mô hình
1. **[Vinh]** Không đưa vào mô hình: `set`, `pubpriv`, cột nhân khẩu học, `essay_word_count` thô.
2. **[Mới]** Hệ của Dương chạy hai biến thể: **có** và **không có** văn bản nguồn trong đầu vào. Biến thể có nguồn đối chiếu với E2 trở đi; biến thể không có nguồn dùng khi ngân sách token không đủ. Báo cáo rõ khác biệt thông tin đầu vào của từng dòng trong bảng.
3. **[Vinh]** Giải mã tất định: nhiệt độ 0, `top_p` 1, `seed` 42 khi backend hỗ trợ.

## 4. Chỉ số
**Chấm điểm [Vinh]**
- Chính: QWK, tách riêng Public Validation và Private Test; tổng thể, từng đề, trung bình macro theo đề.
- Phụ: Pearson, Spearman, độ chính xác tuyệt đối và liền kề (sai số ≤ 1), MAE, RMSE, Macro-F1 và F1 từng lớp điểm, ma trận nhầm lẫn 6×6.
- Chẩn đoán độ dài: tương quan giữa điểm dự đoán và số từ, tương quan giữa phần dư và số từ.
- Công bằng: QWK theo nhóm, sai số có dấu trung bình, MAE, SMD cho `ell_status`, `economically_disadvantaged`, `student_disability_status`, `gender`, `race_ethnicity`, `grade_level`; cảnh báo nhóm n < 50.

**Cấu trúc lập luận [Mới] (chỉ tính trên L-subset)**
- F1 theo từng loại thành phần (Lead, Position, Claim, Counterclaim, Rebuttal, Evidence, Concluding Statement) và macro-F1.
- Quy tắc trùng khớp khoảng văn bản cần thống nhất trước khi chạy. Đề xuất: trùng ≥ 50% độ dài (như Ormerod 2025), kèm báo cáo thêm trùng chính xác. Không dùng điểm hiệu quả của từng thành phần (độ đồng thuận người gán nhãn thấp, κ = 0,316).
- Với E5 (không có nhãn trong thiết kế hiện tại của Vinh): đo cùng chỉ số F1 trên L-subset nếu có thể gán trường `Claim`/`Evidence`/... của E5 vào 7 loại nhãn; nếu không ánh xạ được, nêu rõ chỉ so sánh được tầng đối chiếu nguồn tự động.

**Hiệu năng hệ thống [Vinh + Mới]**
- Độ trễ trung bình và p95 mỗi bài, bộ nhớ, thông lượng, tỷ lệ JSON hợp lệ lần đầu, số lần thử lại, tỷ lệ chấm thành công.
- **[Mới]** Với hệ có huấn luyện: số tham số, số tham số huấn luyện, giờ GPU, loại GPU, dữ liệu huấn luyện (băm danh sách mã bài).

## 5. Thống kê
1. **[Vinh]** Khoảng tin cậy bootstrap ghép cặp phân tầng 95% (B = 2.000, seed 42) cho QWK, Macro-F1, MAE.
2. **[Vinh]** Kiểm định ghép cặp cho chênh lệch QWK và Wilcoxon signed-rank trên sai số tuyệt đối; hiệu chỉnh Holm–Bonferroni (α = 0,05).
3. **[Mới]** Với hệ có huấn luyện, chạy **tối thiểu 3 seed** nếu đủ hạn mức; báo cáo trung bình và độ lệch chuẩn. Nếu chỉ chạy được một seed, ghi rõ và không đưa ra kết luận về khác biệt nhỏ.
4. **[Mới]** Các cặp so sánh chính: T2 so với T1, T2 so với E5 (hoặc điều kiện E tốt nhất), T1 so với B0b, P0 so với T1.

## 6. Xử lý lỗi định dạng
- **[Vinh]** Phân tích JSON theo schema; thử lại tối đa 2 lần; nếu vẫn lỗi thì `holistic_score = null`, `parse_status = "failed"`, ghi vào `failures.jsonl`. Không thay bằng điểm trung vị và không loại bỏ lặng lẽ.
- **[Vinh]** Báo cáo `n_valid / N`, `scoring_success_rate`, `failure_rate`; tính chỉ số trên `valid_only` và trên **tập giao hợp lệ chung** của tất cả hệ thống được so sánh.

## 7. Hợp đồng đầu ra mỗi lần chạy
Dùng cấu trúc `outputs/runs/<run_id>/` của Vinh: `manifest.json`, `predictions.jsonl`, `failures.jsonl`, `metrics.json`.
- **[Mới]** `predictions.jsonl` thêm trường `structure` (danh sách thành phần lập luận: loại, khoảng văn bản) cho hệ nào xuất cấu trúc.
- **[Mới]** `manifest.json` thêm: loại hệ thống (P0/T1/T2/...), mô hình nền, mã băm danh sách bài huấn luyện, seed huấn luyện, giờ GPU, hàm thưởng và trọng số (với T2), bản commit của mã đánh giá.
- Cả hai bạn chạy kết quả **qua cùng một mã đánh giá** (module `evaluation` của Vinh); mọi thay đổi mã đánh giá phải qua commit và ghi mã băm.

## 8. Quy trình đóng băng trước khi chạy Private Test
- [ ] Đối chiếu mã bài ASAP 2.0 và PERSUADE 2.0, xác định L-subset, kiểm tra không có bài Validation/Test nào lọt vào huấn luyện
- [ ] Thống nhất quy tắc trùng khớp khoảng văn bản và ánh xạ nhãn E5 sang 7 loại (nếu làm)
- [ ] Đóng băng prompt, schema, bài mẫu, mô hình nền, checkpoint, hàm thưởng (ghi mã băm)
- [ ] Chạy đầy đủ Public Validation cho mọi hệ thống, so sánh trên tập giao hợp lệ chung
- [ ] Hai người cùng xác nhận bằng văn bản rồi mới chạy Private Test, mỗi điều kiện đúng một lần
- [ ] Lưu toàn bộ `manifest` và `predictions`, không chỉnh sau khi xem kết quả Test

## 9. Điểm cần hai bạn thống nhất
1. **Phạm vi của Vinh**: tài liệu hiện loại trừ SFT/RLHF khỏi nghiên cứu chính; hướng của Dương cần được ghi là phần mở rộng (hoặc cập nhật phạm vi) — cần hỏi thầy Phúc nên làm một bài chung hay hai bài.
2. **Nguy cơ dữ liệu có thể nằm trong tiền huấn luyện** (Vinh đã ghi nhận ở mục TV-09): các bài PERSUADE công khai có thể đã nằm trong dữ liệu huấn luyện của một số mô hình nền; áp dụng cho cả hai hướng, phải nêu trong phần hạn chế.
3. **Giấy phép dữ liệu**: README ASAP 2.0 ghi CC BY 4.0; một số bài báo ghi PERSUADE là phi thương mại — cần kiểm tra bản dữ liệu thực tế trước khi công bố.
4. **Quyền sở hữu mã đánh giá** và quy trình sửa đổi (ai merge, ai xác nhận).
5. **Ngân sách tính toán**: Vinh chủ yếu cần suy luận (prompt-only); Dương cần huấn luyện trên Colab Pro. Thống nhất mô hình nền chung để so sánh cùng họ và cùng cỡ khi có thể.

## Ghi chú trung thực
Phần **[Vinh]** được trích từ các tài liệu của Vinh mà mình đã đọc (`docs/00`, `03`, `04`, `07` phần đầu và chỉ số, `09`); mình chưa đọc hết các tài liệu còn lại nên cần Vinh rà lại chỗ nào trùng hoặc mâu thuẫn. Phần **[Mới]** chỉ là đề xuất, chưa được ai duyệt.
