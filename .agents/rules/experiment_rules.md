---
trigger: model_decision
description: "Áp dụng bất cứ khi nào thiết kế, cấu hình, chạy, theo dõi hoặc đánh giá prompt LLM (E1-E5), pilot SLM, baseline ML truyền thống, kiểm định thống kê, phân tích công bằng (fairness) hoặc đánh giá argument-mining."
---

# Quy tắc Thực nghiệm & Đánh giá

BẮT BUỘC tuân thủ [docs/06_RESEARCH_PROTOCOL.md](../../docs/06_RESEARCH_PROTOCOL.md) và [docs/07_EXPERIMENTAL_PROTOCOL.md](../../docs/07_EXPERIMENTAL_PROTOCOL.md):

1. **Thiết kế Tuyến tính Có kiểm soát (`E1`–`E5`)**: Tuân thủ lộ trình tăng dần `E1 (Zero-shot + Rubric) → E2 (+Source-aware) → E3 (+Few-shot Anchors) → E4 (+Structured Analytic Evaluation 5 khía cạnh, không yêu cầu hidden Chain-of-Thought, không tự tạo numeric subscores) → E5 (+Structured Argument Mining: Claim, Evidence, Reasoning, Counterargument)`, tách riêng module `argument_mining/` và `scoring/`, đồng thời bao gồm các mô hình cơ sở `B0a` (chỉ độ dài `computed_word_count`) và `B0b` (`TF-IDF + computed_word_count`).
2. **Suy luận Tất định & Hồ sơ Mô hình (Deterministic Inference)**: PHẢI cố định `temperature = 0.0`, `top_p = 1.0`, `seed = 42` (nếu backend hỗ trợ), kiểm tra ngưỡng ngữ cảnh trước khi gọi (không cắt cụt bài luận hoặc văn bản nguồn), và ghi đủ `llm_provider`, `model_id`, `quantization`, `context_length`, `inference_config` trong mọi `manifest.json`.
3. **Chiến lược Pilot & Đánh giá Khóa**: Dùng SLM cục bộ chạy Pilot trên **Official Public Validation** (`2,257`) trước; lựa chọn mô hình dựa trên **6 tiêu chí**: `QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency` và **tài nguyên phần cứng** (`RAM/VRAM`); TUYỆT ĐỐI KHÔNG dùng **Official Private Test** (`5,164`) để chọn mô hình, và CHỈ chạy Private Test cho đánh giá cuối cùng sau khi đóng băng prompt và cấu hình.
4. **Quy trình Parse Failure & Không Bỏ sót Thầm lặng (`ADR-005`)**: Parse JSON và retry tối đa `2` lần; nếu vẫn thất bại PHẢI đặt `holistic_score = null`, giữ `parse_status = "failed"`, ghi chi tiết lỗi vào `outputs/runs/<run_id>/failures.jsonl`; TUYỆT ĐỐI KHÔNG dùng median score của `Official Train` để thay thế, không tự ý loại bỏ ca thất bại khỏi báo cáo; phải báo cáo `scoring_success_rate`, `failure_rate`, công khai số bài thất bại và dùng quy tắc so sánh nhất quán giữa các model.
5. **Đầy đủ Chỉ số, Thống kê & Công bằng**: Báo cáo QWK tổng thể, theo từng đề bài, trung bình macro theo đề bài (trên Public Validation và Private Test riêng biệt), Pearson `r`, Spearman `ρ`, Exact/Adjacent Accuracy, MAE, RMSE, Macro-F1, Bootstrap 95% (`B >= 1,000`), Holm–Bonferroni, và phân nhóm nhân khẩu học kèm `NA` và cảnh báo `n < 50`.
