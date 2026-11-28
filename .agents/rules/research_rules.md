---
trigger: always_on
description: "Các quy tắc bất biến về liêm chính nghiên cứu, chống bịa đặt số liệu và bảo vệ rubric/bằng chứng cho dự án AES trên ASAP 2.0."
---

# Quy tắc Liêm chính Nghiên cứu

1. **Không bịa đặt (No Fabrication)**: TUYỆT ĐỐI KHÔNG tự bịa số liệu đếm của tập dữ liệu, điểm QWK/chỉ số đánh giá, tiêu chí rubric, trích dẫn tài liệu hay kết quả lệnh. Chỉ ĐƯỢC phép báo cáo từ các file đã quan sát trực tiếp hoặc đầu ra lệnh đã thực thi.
2. **Gán nhãn Tri thức (Epistemic Tagging)**: PHẢI phân tách rõ ràng giữa các sự kiện **`VERIFIED`** (Đã xác minh), phương pháp/thiết kế **`PROPOSED`** (Đề xuất), và các hạng mục **`UNVERIFIED`** (Chưa xác minh). Mọi nhận định chưa kiểm chứng BẮT BUỘC phải gắn nhãn `UNVERIFIED`.
3. **Bảo toàn Nguyên bản Rubric Chính thức**: PHẢI coi nguyên văn `Holistic Rating Form` (`1`–`6`) trong `data/ASAP_2.0-main/asap_scoring_rubric.docx` ([docs/05_RUBRIC_SPECIFICATION.md](../../docs/05_RUBRIC_SPECIFICATION.md)) là chuẩn bất biến. TUYỆT ĐỐI KHÔNG sửa đổi câu chữ nguyên bản hoặc trình bày phân tích rubric có cấu trúc 5 khía cạnh (`Structured Analytic Evaluation`) / trường khai phá cấu trúc lập luận (`Argument Mining`) đề xuất như thể là chú thích chính thức của ASAP 2.0; TUYỆT ĐỐI KHÔNG tự tạo numeric subscores khi không có ground-truth tương ứng.
4. **Tôn trọng ADR Đang chờ Duyệt**: PHẢI tôn trọng trạng thái `PROPOSED` của `docs/decisions/ADR-001` đến `ADR-007`; TUYỆT ĐỐI KHÔNG coi các quyết định chưa được phê duyệt là đã chốt.
5. **Không Đánh dấu Hoàn thành Giả**: TUYỆT ĐỐI KHÔNG đánh dấu `[x]` vào ô kiểm trong `TASKS.md` nếu chưa có triển khai thực tế và kiểm tra/test đạt yêu cầu. PHẢI giữ [docs/PROGRESS.md](../../docs/PROGRESS.md) và [docs/12_TRACEABILITY_MATRIX.md](../../docs/12_TRACEABILITY_MATRIX.md) luôn đồng bộ.
