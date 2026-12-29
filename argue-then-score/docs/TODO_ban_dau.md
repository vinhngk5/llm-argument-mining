> **[Bản kế hoạch ban đầu, soạn 29/11/2026 - đã lỗi thời một phần]** Các thực nghiệm sau đó (xem ../RESULTS.md) cho thấy xuất nhãn cấu trúc *trước* điểm làm giảm chất lượng chấm điểm, và GRPO chưa cải thiện so với SFT ở quy mô đã thử. Giữ lại để tham chiếu quy trình; các quyết định hướng đi cần đọc cùng RESULTS.md.

# TO-DO (bản cập nhật 29/11/2026): "Argue-then-Score"

Đề tài (đã sửa so với phiếu cũ): hệ thống phân tích cấu trúc lập luận **và** tự động chấm điểm bài luận. Hướng đề xuất: mô hình nhỏ (QLoRA) xuất cấu trúc lập luận rồi xuất điểm; huấn luyện SFT rồi GRPO với phần thưởng kiểm chứng được. Chạy trên Google Colab Pro. Mục tiêu: nộp tạp chí quốc tế, kèm web demo.

## Các quyết định đã chốt (từ trao đổi, chưa phải xác nhận của giảng viên)
- Thứ tự: zero-shot (baseline prompt) → SFT (baseline mạnh và điểm khởi động) → GRPO. SFT không bỏ vì vừa là baseline vừa là bước khởi tạo.
- Phần thưởng GRPO: F1 thành phần lập luận so với nhãn chuẩn + sai số điểm có thứ tự (hoặc QWK theo cửa sổ) + đúng định dạng. Không dùng giám khảo LLM.
- Để so sánh công bằng với Vinh: dùng chung dữ liệu, chia tập, chỉ số, xử lý lỗi (xem `GIAO_THUC_DANH_GIA_CHUNG.md`).
- Chỉ dùng 7 loại thành phần lập luận; bỏ điểm hiệu quả từng thành phần (độ đồng thuận thấp, κ = 0,316).

Các ước lượng tài nguyên chưa kiểm chứng, phải đo ở pilot (mục 4).

---

## 0. Việc cần làm ngay tuần này
- [ ] Gửi giảng viên (thầy Phúc) phiếu theo dõi đã sửa tuần 1–7 và tên đề tài mới
- [ ] Hỏi thầy: làm **một bài chung** với Vinh hay **hai bài riêng**; hạn nộp đồ án; yêu cầu về bài báo
- [ ] Gửi Vinh trang `GIAO_THUC_DANH_GIA_CHUNG.md` để rà lại và thống nhất
- [x] Tải ASAP 2.0 và PERSUADE 2.0 (train + test), đối chiếu bằng nội dung văn bản (mã bài hai bộ khác định dạng). **Kết quả 29/11/2026** (notebook `colab/01_kiem_tra_du_lieu.ipynb`, số liệu trong `ket_qua/summary.json`):
  - ASAP 2.0 trong máy khớp số liệu của Vinh (số byte, 17.307 / 2.257 / 5.164, tương quan số từ - điểm)
  - 12.874 bài PERSUADE khớp với ASAP 2.0, **toàn bộ nằm trong Official Train** (12.875 trong 17.307 bài, khoảng 74%); Public Validation: 0 bài, Private Test: 1 bài khớp mức thấp (trùng 300 ký tự đầu, cần kiểm tra thủ công)
  - Hệ quả: **Validation và Test không có nhãn lập luận** (khớp với nhận định của Vinh); chấm điểm đánh giá trên Validation/Test như giao thức chung; **F1 cấu trúc chỉ đánh giá được trên phần giữ lại của Train** (cần tách trước khi huấn luyện)
  - Còn lại: 4.432 bài Train là bài mới chưa có nhãn lập luận (chỉ dùng phần thưởng điểm)
- [ ] Kiểm tra giấy phép dữ liệu (ASAP 2.0 ghi CC BY 4.0; một số nguồn ghi PERSUADE phi thương mại)

## 1. Thống nhất với Vinh
- [ ] Thống nhất phạm vi: tài liệu của Vinh hiện loại trừ SFT/RLHF; ghi hướng của bạn là phần mở rộng hoặc cập nhật phạm vi
- [ ] Phân công: Vinh giữ dữ liệu, chia tập, baseline ML, thang prompt E1–E5, kiểm toán công bố bằng; bạn giữ SFT/GRPO và phần cấu trúc lập luận
- [ ] Thống nhất mã đánh giá dùng chung (module `evaluation` của Vinh), cách sửa mã, định dạng `predictions.jsonl` và `manifest.json`
- [ ] Thống nhất quy tắc trùng khớp khoảng văn bản để tính F1 (đề xuất: trùng ≥ 50% như Ormerod) và cách ánh xạ nhãn của E5 sang 7 loại
- [ ] Thống nhất mô hình nền chung để so sánh cùng họ và cùng cỡ

## 2. Môi trường
- [ ] Repo riêng (hoặc nhánh trong repo của Vinh), ghi seed và phiên bản thư viện
- [ ] Colab Pro: gắn Drive, lưu checkpoint định kỳ, chạy tiếp được khi bị ngắt
- [ ] Cài Unsloth hoặc TRL (GRPO), công cụ log (wandb hoặc CSV)
- [ ] Ghi lại cấu hình GPU thực nhận được của Colab mỗi phiên (loại GPU thay đổi theo thời điểm)

## 3. Dữ liệu và tiền xử lý
- [ ] Dùng 3 phân vùng chính thức ASAP 2.0 (Train 17.307 / Public Validation 2.257 / Private Test 5.164), không chia lại
- [ ] Quy tắc chống rò rỉ: bài huấn luyện chỉ lấy từ Official Train; loại bài PERSUADE nằm ở Validation/Test của ASAP 2.0 khỏi huấn luyện
- [ ] Chuyển nhãn khoảng văn bản sang định dạng đầu ra có cấu trúc (JSON: loại, khoảng văn bản) và viết hàm kiểm tra hợp lệ
- [ ] Thống kê độ dài token (bài + văn bản nguồn + đầu ra) để quyết định cắt và ngân sách ngữ cảnh
- [ ] Xác định cách xử lý bài chưa có nhãn: chỉ dùng phần thưởng điểm
- [ ] Phương án dự phòng nếu L-subset quá nhỏ: dùng PERSUADE 2.0 riêng cho huấn luyện cấu trúc và so sánh với Vinh trên phần giao

## 4. Pilot khả thi (go / no-go)
- [ ] Zero-shot mô hình gốc trên Public Validation (hoặc tập con) để có baseline prompt và chọn mô hình
- [ ] SFT QLoRA ngắn trên mô hình 1,5–3B: đo VRAM, tốc độ, độ dài đầu ra
- [ ] Một vòng GRPO ngắn: số mẫu mỗi bài (G), độ dài sinh, thời gian mỗi bước
- [ ] Quyết định cỡ mô hình chính (Qwen3-4B hay Qwen2.5-7B), G, số bước, quy mô dữ liệu RL
- [ ] Nếu vượt tài nguyên: giảm mô hình hoặc dữ liệu, không bỏ thiết kế phần thưởng

## 5. Baseline
- [ ] Baseline ML (B0a, B0b) và thang E1–E5 lấy từ Vinh
- [ ] Bộ chấm DeBERTa-v3 hoặc ModernBERT chỉ dùng văn bản
- [ ] Hướng gắn thẻ kiểu Ormerod: bộ gắn nhãn thành phần + bộ chấm có thẻ
- [ ] Zero-shot cùng mô hình nền với hệ của bạn (P0)
- [ ] SFT xuất cấu trúc + điểm; SFT chỉ xuất điểm
- [ ] Ghi số tham chiếu từ các bài đã đọc (RLAES, HiFTS, RACES, CEAES, Rank-then-Score) và nêu rõ khác bộ dữ liệu

## 6. Mô hình chính: SFT rồi GRPO
- [ ] Viết prompt và schema đầu ra (cấu trúc rồi điểm); SFT mô hình chính
- [ ] Viết hàm thưởng: R_format, R_struct (F1 theo luật trùng khớp), R_score (sai số có thứ tự hoặc QWK theo cửa sổ)
- [ ] **Unit test hàm thưởng**, thử các trường hợp gian lận (đúng định dạng nhưng rỗng, lặp thành phần, luôn trả điểm trung bình)
- [ ] Chọn trọng số thưởng, hệ số KL, learning rate; chạy GRPO, lưu checkpoint lên Drive
- [ ] Chạy tối thiểu 3 seed nếu đủ hạn mức; nếu chỉ một seed, ghi rõ trong bài

## 7. Đánh giá và ablation
- [ ] Ablation: GRPO chỉ thưởng điểm; chỉ thưởng cấu trúc; bỏ thưởng định dạng; SFT chỉ xuất điểm; đưa cấu trúc chuẩn vào đầu vào (oracle)
- [ ] Chạy đầy đủ trên Public Validation, so sánh trên tập giao các bài hợp lệ chung
- [ ] Đóng băng cấu hình rồi chạy Private Test **một lần** (xem danh sách trong giao thức chung)
- [ ] Chỉ số: QWK, độ chính xác tuyệt đối và liền kề, F1 thành phần, nhất quán giữa cấu trúc dự đoán và điểm, độ ổn định khi chấm lặp
- [ ] Khoảng tin cậy bootstrap, hiệu chỉnh Holm–Bonferroni
- [ ] Phân tích lỗi định tính (bài chấm sai nhiều nhất, nhầm Claim/Evidence)
- [ ] Công bằng theo nhóm (ell_status, kinh tế, khuyết tật, giới, chủng tộc) và thiên lệch theo độ dài
- [ ] Mở rộng nếu còn thời gian: thử chéo giữa các đề (bỏ một đề), thử trên bộ khác như ASAP++

## 8. Ứng dụng web
- [ ] Backend FastAPI: nhận bài luận, trả cấu trúc lập luận, điểm, cờ độ tin cậy thấp
- [ ] Frontend: bài luận tô màu theo thành phần, bản đồ lập luận, điểm
- [ ] Gộp LoRA và chạy demo (Hugging Face Spaces có GPU hoặc Colab kèm tunnel; Colab không phù hợp chạy lâu dài)
- [ ] Ghi rõ đây là công cụ hỗ trợ, không thay thế giáo viên

## 9. Viết bài và nộp
- [ ] Chọn 1 tạp chí chính và 1 dự phòng (kiểm tra phạm vi, xếp hạng, phí, thời gian phản hồi, mẫu định dạng)
- [ ] Kiểm tra lại tính mới ngay trước khi viết và trước khi nộp (lĩnh vực ra bài nhanh; tìm lại GRPO + cấu trúc lập luận + chấm điểm)
- [ ] Đọc nốt: Lee et al. 2024 (chain-of-thought), bài tổng quan chấm bài luận nghị luận bằng LLM của EPFL
- [ ] Viết: giới thiệu, bài liên quan, phương pháp, thiết lập thí nghiệm, kết quả, ablation, phân tích lỗi, hạn chế, đạo đức (giấy phép dữ liệu, thiên lệch, nguy cơ dữ liệu nằm trong tiền huấn luyện)
- [ ] Bảng và hình; tái lập được (mã, cấu hình, seed)
- [ ] Hoàn thiện báo cáo đồ án và phiếu theo dõi các tuần 8–12

---

## Rủi ro cần theo dõi
- GRPO vượt VRAM hoặc hạn mức Colab → giảm cỡ mô hình, G, độ dài, tập huấn luyện
- Phần thưởng bị khai thác → unit test và theo dõi đầu ra khi huấn luyện
- QWK không vượt baseline mã hóa (ModernBERT/DeBERTa) → nhấn vào tính giải thích và nhất quán của cấu trúc lập luận
- L-subset quá nhỏ → dùng PERSUADE 2.0 riêng cho phần cấu trúc, so sánh trên phần giao
- Rò rỉ dữ liệu giữa PERSUADE và Validation/Test của ASAP 2.0 → kiểm tra đối chiếu mã bài trước khi huấn luyện
- Bài tương tự xuất hiện trước khi nộp → kiểm tra tính mới định kỳ
- Giấy phép dữ liệu hạn chế → xác nhận trước khi công bố web hoặc dữ liệu phái sinh
- Hai hướng (Vinh, bạn) chồng chéo hoặc mâu thuẫn phạm vi → thống nhất sớm với thầy Phúc
