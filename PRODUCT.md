# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Hội đồng bảo vệ đồ án / giảng viên nghiên cứu**: Cần kiểm chứng trực tiếp năng lực thực tế của hệ thống trên cả 3 chế độ, đối chiếu điểm dự đoán với nhãn thật trên tập mẫu chuẩn, và kiểm tra tính trung thực khoa học (QWK, TreeSHAP, tách biệt chép nguồn vs. diễn giải, không dùng cột nhân khẩu học).
- **Giáo viên tiếng Anh & người học viết luận nghị luận (ASAP / IELTS / bài luận dựa nguồn)**: Cần công cụ chấm nhanh trên máy thường (vài giây trên CPU), nhìn ngay câu/đoạn nào làm vai trò lập luận gì, đoạn nào thuyết phục hay còn yếu, đoạn nào đang chép nguyên văn từ bài đọc nguồn, và biết rõ yếu tố nào đang kéo điểm lên/xuống để sửa bài.

## Product Purpose

Cung cấp một ứng dụng web cục bộ chạy end-to-end cho hệ thống **Chấm điểm Bài luận Tự động dựa trên Văn bản Nguồn kết hợp Phân tích Lập luận (Neuro-Symbolic Source-based AES & Argument Mining)** trên thang điểm `1`–`6`. Thành công của sản phẩm là cân bằng giữa **độ rõ ràng trực quan cho giáo viên/người học** và **bằng chứng giải thích minh bạch cho hội đồng khoa học** mà vẫn chạy gọn nhẹ trên laptop CPU thông thường.

## Positioning

Khác với bộ chấm hộp đen (chỉ ra 1 con số `1`–`6`) và khác với LLM prompting chạy chậm/tốn API, sản phẩm kết hợp kiến trúc **Neuro-Symbolic 2 tầng** (`DeBERTa-v3-base` Dual-Head `BIO-15 × Effectiveness-3` + `Source-Fidelity` + `LightGBM/Ordinal/Ridge` + `TreeSHAP`):
- Vừa đạt hiệu năng vượt mốc học máy mạnh (`0.8286` QWK trên `Official Private Test`), giảm `35%–47%` thiên vị độ dài, và tổng quát hóa sang đề lạ (`LOPO Macro QWK = 0.7432`),
- Vừa chạy hoàn toàn cục bộ trên CPU trong **`1.2`–`2.2` giây/bài** (`$0` chi phí API) và trả lời minh bạch *vì sao bài đạt điểm đó* qua bản đồ lập luận, đối chiếu chép nguồn và đóng góp đặc trưng TreeSHAP.

## Operating Context

- Chạy cục bộ qua FastAPI + giao diện web 1 trang tại `http://127.0.0.1:8000` (kèm Swagger API `/docs`), lệnh khởi chạy `.venv/bin/uvicorn aes_am.web.app:app --host 127.0.0.1 --port 8000`.
- Phần cứng mục tiêu điển hình: laptop CPU phổ thông (`Intel Core i7-5500U`, `7.7 GiB` RAM, không yêu cầu GPU rời; tự dùng CUDA nếu có).
- Kịch bản sử dụng điển hình: (1) chọn đề ASAP 2.0 và nạp bài mẫu Thấp/Trung bình/Cao để demo nhanh, (2) sửa trực tiếp nội dung bài luận rồi chấm lại để kiểm chứng phản ứng của mô hình, (3) dán đề bài & văn bản nguồn mới hoàn toàn (Zero-Shot), hoặc (4) chấm bài nghị luận tự do không có văn bản nguồn (như IELTS Writing Task 2).

## Capabilities and Constraints

- **3 chế độ chấm điểm**:
  - `in_domain`: 7 đề ASAP 2.0 có sẵn (`NS-Blend [MeanPreserving]`, kèm 21 bài mẫu từ `Official Public Validation` / `Official Train`, tuyệt đối không chứa bài `Official Private Test`).
  - `zero_shot_new_prompt`: đề & văn bản nguồn mới bất kỳ (`NS-PromptAgnostic [MeanPreserving]`, 0 TF-IDF, bỏ ID đề).
  - `independent_no_source`: bài nghị luận tự do không nguồn (`NS-NoSource-Agnostic [MeanPreserving]`).
- **2 chế độ suy luận Span Miner**: `fast_1fold` (`fold1_best.pt`, mặc định, nhanh ~5×) và `ensemble_5fold` (`fold0..4_best.pt`, độ chính xác cao nhất).
- **Trực quan hóa giải thích**: Điểm tổng thể `1`–`6`, điểm liên tục + thước 5 ngưỡng cắt `t1..t5`, tóm tắt Rubric + 5 khía cạnh trung gian, bản đồ tô màu 7 vai trò lập luận (`Lead`, `Position`, `Claim`, `Counterclaim`, `Rebuttal`, `Evidence`, `Concluding Statement`) × 3 mức thuyết phục (`Effective`, `Adequate`, `Ineffective`), đối chiếu đoạn chép nguyên văn (`>=6-gram`) + độ phủ từng đoạn nguồn, và biểu đồ TreeSHAP tiếng Việt.
- **Ràng buộc bất biến**:
  - Giao diện mặc định **Tiếng Việt**, giữ nguyên thuật ngữ chuyên ngành (`QWK`, `MAE`, `TreeSHAP`, `Zero-Shot`, tên 7 vai trò/3 mức thuyết phục) và nguyên văn văn bản bài luận/rubric **Tiếng Anh**.
  - `Holistic Rating Form` (`1`–`6`) là chuẩn điểm duy nhất có nhãn thật; 5 khía cạnh Rubric là chỉ báo diễn giải trung gian, không được trình bày như điểm chấm độc lập có nhãn vàng.
  - Không tự ý sửa lỗi chính tả/ngữ pháp bài viết học sinh; không dùng cột nhân khẩu học trong chấm điểm; không để lộ dữ liệu `Official Private Test`.
  - Bài luận đầu vào hỗ trợ **Tiếng Anh** (với `DeBERTa-v3-base`).
  - Tên thương hiệu / bộ nhận diện riêng: chưa cố định (open decision).

## Evidence on Hand

- `outputs/v2/bundle/demo_samples.json`: 21 bài mẫu sạch cho 7 đề ASAP 2.0 + ví dụ Zero-Shot và Tự do.
- `outputs/v2/step2_hybrid/step2_summary.csv`: Public Validation (`n = 2,257`) — `NS-Blend [MeanPreserving]` đạt `0.8129` QWK (`bundle 0.8132`, `p = 0.002` vs `B0b-LGBM` `0.7966`), `MAE = 0.3651`.
- `outputs/v2/stage1_validation/lopo_summary.csv`: Cross-Prompt LOPO (5 đề `IN*`) — `LOPO-NS-PromptAgnostic` đạt `0.7432` Macro QWK / `0.8010` Pooled QWK (vượt `LOPO-S0-Source` `0.6179`, riêng `Cowboy` tăng `+0.3610`).
- `outputs/v2/private_test_final/private_test_summary.csv`: Official Private Test (`n = 5,164`, 1-shot đóng băng) — `NS-PromptAgnostic` `0.8286` QWK (`MAE 0.3387`, `p = 0.000` vs `B0b-LGBM` `0.8114`), `NS-Blend` `0.8263` QWK, `NS-Pure [QWK]` `0.7802` Macro QWK (`Cowboy 0.7118`), `Iso-Length Acc = 0.8031`, giảm `35%–47%` `resid_wc_r`.
- Smoke test thực tế trên CPU `i7-5500U`: `1.19s`–`2.19s`/bài ở `fast_1fold`.
- Không có đánh giá người dùng thật bên ngoài hay bài kiểm thử ngôn ngữ ngoài tiếng Anh — không được tự bịa testimonial hay số liệu chưa đo.

## Product Principles

1. **Trung thực khoa học ở mọi chi tiết hiển thị**: Phân tách rõ điểm tổng thể `1`–`6` (có nhãn thật) với chỉ báo diễn giải trung gian (5 khía cạnh, TreeSHAP của `NS-Pure`), và chỉ trích dẫn số liệu đã đo trong kho mã nguồn.
2. **Đọc hiểu tức thì, đi sâu khi cần**: Giáo viên/người học nhìn thấy ngay điểm số, đoạn mạnh/yếu và chỗ chép nguồn ở lớp trên; hội đồng khoa học có thể mở sâu vào ngưỡng cắt, điểm thành phần và TreeSHAP mà không làm rối màn hình chính.
3. **Lấy văn bản bài luận làm trung tâm**: Bài viết của học sinh và văn bản nguồn phải luôn dễ đọc, giữ nguyên văn bản gốc, không bị chi tiết trang trí lấn át.
4. **Phản hồi nhanh & đáng tin trên phần cứng phổ thông**: Ưu tiên trải nghiệm mượt trên CPU local (`1-Fold Fast` mặc định), minh bạch trạng thái xử lý, thời gian chạy và cảnh báo rõ các trường hợp biên (bài quá ngắn hoặc thiếu văn bản nguồn).
