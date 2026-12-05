# 03 — Tổng hợp Kết quả & Bài học từ Các Nhánh Trước

> Đây là **bản đồ kinh nghiệm** đúc kết từ `main` (hướng Prompting + ML baselines) và `origin/duong/argue-then-score` (hướng SFT + GRPO + DeBERTa) để đợt làm lại từ đầu đứng trên vai kết quả cũ và tránh lặp lại các ngõ cụt đã biết. Toàn bộ số liệu dưới đây đều trích trực tiếp từ các tệp báo cáo đã chạy trên hai nhánh.

## 1. Bảng Mốc Tham chiếu trên `Official Public Validation` (`2,257` bài)

*Lưu ý*: `Official Private Test` (`5,164` bài) **chưa từng được chạy LLM** trên cả hai nhánh (chỉ có ML baselines của `main` đã đo Private Test).

| Nhánh | Hệ thống | Thiết lập chính | QWK (Public Val) | MAE | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `main` | `B0a` | Độ dài + prompt (Linear/Ridge) | `0.7193` *(tuned)* / `0.6769` *(round-clip)* | `0.5330` / `0.4484` | Private Test: `0.7341` / `0.6845` |
| `main` | `B0b-Ridge` | TF-IDF + độ dài + prompt | `0.7815` *(tuned)* / `0.7625` *(round-clip)* | `0.4444` / `0.3988` | Private Test: `0.7967` / `0.7796` |
| `main` | `B0b-Ordinal` | TF-IDF + độ dài (Ordinal) | `0.7926` *(tuned)* / `0.7763` *(round-clip)* | `0.4183` / `0.3806` | Private Test: `0.8039` / `0.7896` |
| `main` | **`B0b-LGBM`** | **TF-IDF + độ dài (LightGBM)** | **`0.7966`** *(tuned)* / `0.7794` *(round-clip)* | `0.4103` / `0.3753` | Private Test: **`0.8114`** / `0.7980` |
| `duong` | `B0a` / `B0b` | Ridge tự cài đặt (round-clip) | `0.7322` / `0.7609` | `0.4067` / `0.4085` | Chưa đối chiếu mã với `main` |
| `duong` | `DeBERTa-v3-base` | Hồi quy MSE, `max_len=512`, 1 seed (`all_scored` 14.8k bài) | `0.7589` | `0.4218` | Co điểm về giữa, thiếu điểm 1 |
| `duong` | `Qwen2.5-3B` `T0` | QLoRA 4-bit SFT — **chỉ xuất điểm** (TB 3 seed) | `0.7670 ± 0.0028` | `0.405` | Chạy nhanh nhất trong các hệ LLM (`~13 phút/L4`) |
| `duong` | `Qwen2.5-3B` `T1` | QLoRA 4-bit SFT — **nhãn lập luận trước, điểm sau** (3 seed) | `0.7557 ± 0.0021` | `0.410` | Kém `T0`/`T1b` ~`-0.012` QWK ở cả 3 seed |
| `duong` | `Qwen2.5-3B` `T1b` | QLoRA 4-bit SFT — **điểm trước, nhãn lập luận sau** (3 seed) | `0.7673 ± 0.0025` | `0.407` | Giữ nguyên QWK ngang `T0`, F1 cấu trúc `~0.66` trên `dev_struct` |
| `duong` | `Qwen2.5-3B` `GRPO` | GRPO từ `T1b` (thưởng sai số bình phương + F1, 3 seed) | `0.7695` *(TB 3 seed)* | — | Δ so với `T1b`: `+0.0020` (`p ≈ 0.42`, không có ý nghĩa) |

**Smoke Pilot bổ sung trên `main` (`25` bài phân tầng trong Public Val, `Qwen2.5-3B-Instruct Q4_K_M`, CPU `llama.cpp`):**
- `E1` (chỉ rubric): QWK `0.4209` (`MAE 1.00`)
- `E2` (+ văn bản nguồn, chỉ xuất điểm): QWK `0.1706` (`MAE 1.16`)
- `E3` (+ 3 bài mẫu anchor, chỉ xuất điểm): QWK `0.1367` (`MAE 1.08`)
- `E4` (+ phân tích cấu trúc 5 khía cạnh): QWK `0.4898` (`MAE 0.76`, Adjacent Acc `0.88`)
- So với `B0b-LGBM` trên đúng 25 bài đó: `0.8605` (`MAE 0.32`).

## 2. Sáu Bài học Đắt giá Nên Biết Trước Khi Thiết kế Hướng Mới

1. **Mốc cổ điển rất khó vượt nếu chỉ dùng LLM nhỏ 3B**: `TF-IDF + độ dài + LightGBM` với tinh chỉnh ngưỡng đã chạm **`0.7966`** trên Public Val (`0.8114` Private Test), trong khi cả `Qwen2.5-3B` SFT/GRPO lẫn `DeBERTa-v3-base` đều quanh `0.76–0.77`. Điểm khác biệt lớn nằm ở cả biểu diễn văn bản dài lẫn **tinh chỉnh ngưỡng làm tròn (threshold tuning)** cho QWK.
2. **Thứ tự sinh đầu ra ảnh hưởng trực tiếp tới điểm**: Ở cỡ 3B fine-tune (`duong`), sinh nhãn lập luận trước rồi mới sinh điểm (`T1`) làm **giảm QWK `-0.012`** nhất quán qua 3 seed (giả thuyết: điểm bị điều kiện hóa lên chuỗi nhãn tự sinh có nhiễu). Ngược lại, sinh điểm trước rồi giải thích cấu trúc sau (`T1b`) không làm mất điểm nhưng cần cẩn trọng xem giải thích đó có thực sự trung thực (faithful) với quyết định chấm điểm hay không.
3. **Ngữ cảnh dài có thể làm hại SLM nhỏ ở chế độ zero/few-shot**: Trên `main`, khi thêm văn bản nguồn và 3 bài mẫu (`E2`, `E3`) nhưng yêu cầu xuất điểm trực tiếp, Qwen 3B bị lệch điểm mạnh (`+0.84` đến `+0.92`) và tụt QWK sâu; phân tích cấu trúc (`E4`) giúp khôi phục nhưng tốc độ trên CPU rất chậm (`~3.6 phút/bài`).
4. **Đừng kết luận RL từ 1 seed**: `GRPO` ở seed `42` tăng `+0.0106` QWK (`0.7770`), trông rất hứa hẹn — nhưng khi chạy lại ở seed `43` (`-0.0033`) và seed `44` (`-0.0014`) thì hiệu ứng biến mất hoàn toàn. Luôn kiểm chứng nhiều seed nếu huấn luyện RL/SFT.
5. **Mẹo kỹ thuật thực chiến đáng nhớ**:
   - Đánh số câu tường minh (`1:LD 2:PO ...`) giúp tỷ lệ đúng định dạng đầu ra nhảy từ `37%` lên `99%` vì mô hình không phải tự đếm số câu.
   - Với TRL + LoRA trên `fp16`, kiểm tra dtype của tham số trainable (`float32` cho LoRA) để tránh lỗi `GradScaler` hoặc suy giảm chất lượng do ép `bf16`.
   - Sắp xếp bài theo `(prompt_name, essay_id)` giúp tận dụng KV prefix cache khi suy luận local.
   - Sinh kèm cấu trúc lập luận làm chậm suy luận khoảng `4x` so với chỉ sinh điểm.
6. **Tín hiệu công bằng cần theo dõi**: Khoảng cách QWK ở nhóm học sinh khuyết tật học tập xuất hiện ở cả LLM lẫn Ridge (`0.066`–`0.090`), nhưng thiên vị chấm thấp cho học sinh `ELL` (`SMD = -0.111` ở `T1b` vs `-0.010` ở `B0b`) nổi rõ ở LLM 3B.

## 3. Tài sản Cũ Có Thể Tái sử dụng Khi Tách Nhánh Mới

Khi bạn tạo nhánh mới (hoặc repo mới) từ dự án này, những thứ **đáng giữ lại** để tiết kiệm thời gian:
- `data/ASAP_2.0-main/` (dữ liệu gốc, giữ ngoài Git).
- `data/processed/source_texts.json` và `data/processed/rubric.json` (đã OCR & xác minh xong, rất tốn công nếu làm lại).
- Mã tính chỉ số chuẩn (`QWK`, bootstrap phân tầng, fairness) có thể tham khảo từ `src/llm_aes/evaluation/` hoặc `argue-then-score/src/argue_score_lib.py` nếu muốn giữ chung thước đo để so sánh với kết quả cũ.

Khi sẵn sàng chuyển hẳn sang bộ tài liệu mới này trên một nhánh mới, bạn chỉ cần chuyển `docs_v2/AGENTS.md` ra thư mục gốc làm `AGENTS.md` và đưa 3 file `01`–`03` vào `docs/` (đồng thời bỏ bớt `.agents/rules/`, `TASKS.md`, `docs/decisions/` cũ).
