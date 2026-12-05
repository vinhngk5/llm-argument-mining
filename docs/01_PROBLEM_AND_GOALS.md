# 01 — Bài toán, Nút thắt Khoa học & Không gian Sáng tạo

## 1. Bối cảnh Bài toán

Bộ dữ liệu **ASAP 2.0** (`24,728` bài luận nghị luận/giải thích của học sinh lớp `6`–`10`) yêu cầu học sinh đọc **văn bản nguồn** và viết bài dựa trên bằng chứng từ nguồn đó, được chấm theo thang tổng thể `1`–`6`.

Mục tiêu khi tách ra làm lại từ đầu là tìm ra một cách tiếp cận **đủ mới, đủ sắc và chứng minh được bằng thực nghiệm** — vừa đạt chất lượng chấm điểm cạnh tranh (vượt hoặc bổ sung giá trị rõ ràng so với mốc cổ điển), vừa tạo ra phân tích lập luận/giải thích có ích thực sự và minh bạch về công bằng.

## 2. Bốn Nút thắt Thực sự Đáng giải

Thay vì đóng khung vào một danh sách câu hỏi nghiên cứu cứng nhắc, dưới đây là 4 thách thức gốc rễ đã lộ rõ qua dữ liệu và thực nghiệm trước đó:

1. **Vượt qua "đường tắt độ dài" (Length Bias vs. True Reasoning)**
   - Số từ bài luận tương quan rất mạnh với điểm người chấm (`Pearson r = 0.6900` ở Train, `0.7402` ở Public Val, `0.7561` ở Private Test).
   - Một mô hình cổ điển nhẹ (`TF-IDF + computed_word_count + LightGBM` với tinh chỉnh ngưỡng) đã đạt **QWK `0.7966`** trên Public Validation (và `0.7794` khi làm tròn chuẩn) — cao hơn cả `DeBERTa-v3-base` (`0.7589`) lẫn `Qwen2.5-3B` fine-tune (`0.7673`) ở các lần thử trước!
   - **Câu hỏi mở**: Làm thế nào để mô hình thực sự hiểu lập luận và việc sử dụng văn bản nguồn để *vượt qua* mốc bề mặt này, hoặc ít nhất giảm phụ thuộc vào độ dài?

2. **Lập luận nên hỗ trợ Chấm điểm theo cách nào?**
   - Thử nghiệm ở nhánh `duong/argue-then-score` cho thấy cách tiếp cận trực giác *"ép SLM 3B sinh nhãn lập luận từng câu trước, rồi mới chấm điểm"* (`T1`) lại làm **giảm QWK khoảng `-0.012`** so với chỉ chấm điểm (`T0`) hoặc chấm điểm trước rồi phân tích sau (`T1b`).
   - Trong khi đó, thử nghiệm smoke trên `main` cho thấy ở chế độ prompting không huấn luyện, mô hình nhỏ 3B khi nhận ngữ cảnh dài (`E2`, `E3`) nhưng chỉ xuất điểm bị tụt QWK mạnh (`0.42 → 0.14`), còn phân tích cấu trúc theo rubric (`E4`) lại kéo QWK tăng trở lại (`0.49`).
   - **Câu hỏi mở**: Vì sao cấu trúc giúp ở ngữ cảnh này nhưng lại gây nhiễu ở ngữ cảnh kia? Liệu có kiến trúc khác (tách pha, biểu diễn đồ thị lập luận, đối chiếu bằng chứng nguồn tường minh, đặc trưng lập luận cấp cao đưa vào bộ chấm điểm, hoặc mô hình mạnh hơn) giúp lập luận *thực sự* nâng chất lượng chấm điểm?

3. **Đối chiếu Văn bản Nguồn (Source Grounding)**
   - 100% bài luận trong ASAP 2.0 là `Text dependent`. Tuy nhiên, đưa nguyên văn bản nguồn dài vào mô hình nhỏ có thể gây loãng sự chú ý (attention dilution) hoặc vượt giới hạn ngữ cảnh (`DeBERTa` bị cắt ở `512` token, `SLM` trên Colab/CPU chậm gấp nhiều lần).
   - **Câu hỏi mở**: Có cách nào nén, lập chỉ mục mệnh đề/sự kiện nguồn, hoặc kiểm chứng bằng chứng theo kiểu retrieval/NLI trước khi chấm điểm?

4. **Mất cân bằng điểm cực biên & Công bằng theo nhóm (Fairness)**
   - Điểm `6` chỉ chiếm `0.53%` ở Public Val (`12` bài) và `0.90%` ở Train (`156` bài); các mô hình có xu hướng co dự đoán về điểm `3`.
   - Phân tích trên nhánh trước ghi nhận khoảng cách theo nhóm khuyết tật học tập xảy ra ở cả LLM lẫn Ridge, còn nhóm học sinh học tiếng Anh (`ELL`) bị LLM 3B chấm thấp hơn đáng kể (`SMD = -0.111`) so với Ridge (`-0.010`).
   - **Câu hỏi mở**: Có thể thiết kế cơ chế hiệu chuẩn (calibration), tối ưu trực tiếp cho thang thứ tự/QWK, hoặc giảm thiên vị ELL mà không đánh đổi độ chính xác?

## 3. Gợi ý Hướng Khám phá (Chỉ để tham khảo, không ràng buộc)

AI và người làm có thể tự do kết hợp, biến đổi hoặc bỏ qua hoàn toàn các hướng sau để đề xuất hướng riêng:

- **Hybrid / Neuro-Symbolic AES**: Dùng LLM hoặc mô hình trích xuất lập luận & kiểm chứng nguồn (claim-evidence graph, source coverage, reasoning depth, fallacy/copy detection) để tạo bộ đặc trưng diễn giải được, kết hợp với LightGBM/Ordinal Regression/Encoder.
- **Tách vai (Decoupled Pipeline / Multi-Agent)**: Một thành phần chuyên đối chiếu nguồn & lập luận, một thành phần chuyên hiệu chuẩn điểm theo rubric hoặc so sánh cặp (pairwise ranking / comparative judgment) thay vì chấm điểm tuyệt đối từ đầu.
- **Huấn luyện / Tinh chỉnh theo góc nhìn mới**: Dùng encoder ngữ cảnh dài (`ModernBERT`, `DeBERTa-v3-large`), học đa nhiệm có kiểm soát cổng thông tin (tránh lỗi nhãn tự sinh làm nhiễu điểm), hàm mất mát tối ưu trực tiếp QWK / thứ tự (CORAL, QWK loss), hoặc distillation từ mô hình thầy mạnh sang mô hình gọn nhẹ.
- **Prompting / Reasoning với mô hình mạnh hơn**: Khảo sát reasoning models hoặc mô hình `7B`–`32B`+ / frontier APIs với chiến lược chấm điểm tương đối, tự phản biện, hoặc truy xuất bằng chứng nguồn chọn lọc.

## 4. Thước đo Thành công Gợi ý

Mọi hướng đi mới nên trả lời được bằng số đo thực tế trên `Official Public Validation` (`2,257` bài) trước khi chạm vào `Private Test`:

- **Chính xác chấm điểm**: `QWK` tổng thể, `QWK` trung bình theo đề, `MAE`, độ chính xác liền kề (`|ŷ - y| <= 1`), phân bố điểm dự đoán (đặc biệt điểm `1`, `5`, `6`).
- **Giá trị của phần lập luận/giải thích**: F1 cấu trúc (nếu dùng nhãn PERSUADE trên tập giữ lại từ Train), độ trung thực trích dẫn/đối chiếu nguồn, hoặc đánh giá định tính có cấu trúc.
- **Công bằng & Độ dài**: Chênh lệch `QWK` và `SMD` theo các nhóm nhân khẩu học (`n >= 50`), tương quan phần dư với số từ.
- **Tính thực tế**: Thời gian/chi phí suy luận và huấn luyện, tỷ lệ đầu ra hợp lệ.
