# AGENTS.md — Nguyên tắc Cốt lõi cho Dự án ASAP 2.0 AES & Argument Mining

> **Triết lý tài liệu**: Tối thiểu ràng buộc thủ tục, tối đa không gian sáng tạo. AI được khuyến khích chủ động đề xuất ý tưởng mới, phản biện giả định cũ, thử nghiệm nhanh và tự chọn kiến trúc/công cụ phù hợp nhất với bài toán — miễn giữ vững 5 nguyên tắc khoa học bất biến bên dưới.

## 1. Mục tiêu Chung

Xây dựng và nghiên cứu giải pháp **Chấm điểm Bài luận Tự động dựa trên Văn bản Nguồn (Source-based Automated Essay Scoring — AES)** kết hợp **Phân tích Lập luận / Tính giải thích (Argument Analysis & Interpretability)** và **Đánh giá Công bằng (Fairness)** trên bộ dữ liệu **ASAP 2.0** (thang điểm tổng thể `1`–`6`).

Ngôn ngữ giao tiếp và tài liệu mặc định: **Tiếng Việt** (giữ nguyên thuật ngữ chuyên ngành, tên file, định danh code, tên cột dữ liệu và nguyên văn rubric/prompt tiếng Anh).

## 2. Năm Nguyên tắc Khoa học Bắt buộc (Chỉ giữ phần cốt lõi)

1. **Trung thực số liệu**: Tuyệt đối không bịa đặt kết quả, thống kê hay đầu ra mô hình. Chỉ báo cáo những con số quan sát trực tiếp từ lệnh chạy hoặc tệp kết quả; phân tách rõ giữa dữ kiện đã đo và giả thuyết đang thử.
2. **Bảo toàn dữ liệu & Cách ly `Official Private Test`**:
   - Không sửa hay xóa dữ liệu gốc trong `data/ASAP_2.0-main/` (`17,307` Official Train / `2,257` Official Public Validation / `5,164` Official Private Test).
   - Mọi bước khám phá, chọn mô hình, tinh chỉnh prompt/siêu tham số/checkpoint chỉ được dùng `Official Train` và `Official Public Validation`.
   - `Official Private Test` chỉ đánh giá cuối cùng sau khi đã đóng băng cấu hình. Nếu dùng thêm dữ liệu ngoài (như PERSUADE 2.0), đảm bảo không có bài nào của Validation/Test lọt vào tập huấn luyện.
3. **Nhân khẩu học chỉ để đánh giá**: Các cột `gender`, `race_ethnicity`, `ell_status`, `economically_disadvantaged`, `student_disability_status`, `grade_level` (cùng `set`, `pubpriv`) không được đưa làm đầu vào cho mô hình chấm điểm; chỉ dùng khi phân tích công bằng/sai số.
4. **Tôn trọng bài viết & Rubric gốc**: Không tự ý sửa lỗi chính tả/ngữ pháp trong bài viết của học sinh. `Holistic Rating Form` (`1`–`6`) trong ASAP 2.0 là chuẩn điểm duy nhất có nhãn thật (mọi tiêu chí phân tích hay nhãn lập luận bổ sung đều là biểu diễn trung gian do phương pháp đề xuất).
5. **Minh bạch lỗi & So sánh công bằng**: Không âm thầm xóa mẫu lỗi định dạng hoặc điền bù bằng điểm trung vị; luôn báo cáo tỷ lệ chấm thành công. Khi so sánh giữa các hệ thống, đánh giá trên cùng tập hợp lệ chung, đo `QWK` (chính) kèm chỉ số sai số (`MAE`, theo từng đề) và chi phí thực tế.

## 3. Không gian Mở cho Sáng tạo (Không bị khóa cứng)

Ngoài 5 nguyên tắc ở mục 2, mọi quyết định còn lại đều **hoàn toàn mở** để bạn và AI tự do thiết kế:

- **Phương pháp**: Prompting, Agentic workflow, Multi-agent debate/critique, Fine-tuning (SFT/LoRA), Reinforcement Learning (GRPO/DPO/RLVR), Encoder chuyên dụng (DeBERTa/ModernBERT), Hybrid kết hợp đặc trưng lập luận với mô hình cổ điển/neural, hay bất kỳ kiến trúc mới nào.
- **Hạ tầng & Mô hình**: Local CPU/GPU (`Ollama`, `llama.cpp`, `vLLM`), Colab/Kaggle, hay API thương mại/mã nguồn mở — tự do chọn theo bài toán và tài nguyên thực có.
- **Cấu trúc mã nguồn & Quy trình**: Không bắt buộc theo khung `E1–E5`, không bắt buộc duy trì chuỗi `ADR` hay ma trận truy xuất dày đặc. Ưu tiên mã sạch, dễ tái lập (ghi rõ seed, cấu hình, đầu ra mỗi lần chạy) và vòng lặp thử nghiệm nhanh.

## 4. Bộ Tài liệu Tham chiếu Nhanh

| Tài liệu | Nội dung |
| :--- | :--- |
| [01_PROBLEM_AND_GOALS.md](docs/01_PROBLEM_AND_GOALS.md) | Bài toán cốt lõi, các nút thắt khoa học đáng giải và gợi ý hướng sáng tạo mở |
| [02_DATA_AND_RUBRIC.md](docs/02_DATA_AND_RUBRIC.md) | Sự thật đã kiểm toán về ASAP 2.0, PERSUADE 2.0, tài sản dùng lại được và nguyên văn Rubric |
| [03_PRIOR_FINDINGS.md](docs/03_PRIOR_FINDINGS.md) | Tóm tắt kết quả và bài học thực nghiệm từ 2 nhánh trước (`main` và `duong/argue-then-score`) |
