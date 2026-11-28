# 06 — Giao thức Nghiên cứu & Quản trị Tính hợp lệ

> **Trạng thái Tài liệu**: Giao thức Nghiên cứu Chính thức (Đồng bộ Bảo toàn Dataset & Local-first)  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Liên quan**: [00_PROJECT_BRIEF.md](00_PROJECT_BRIEF.md) | [02_DATASET_AUDIT.md](02_DATASET_AUDIT.md) | [04_DATA_SPLIT_PROTOCOL.md](04_DATA_SPLIT_PROTOCOL.md) | [05_RUBRIC_SPECIFICATION.md](05_RUBRIC_SPECIFICATION.md) | [07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md)

---

## 1. Kỷ luật Tri thức & Báo cáo

Mọi tài liệu nghiên cứu, chú thích mã nguồn, notebook và bản thảo báo cáo đồ án/luận văn PHẢI tuân thủ ba nhãn tri thức nghiêm ngặt:

| Nhãn | Ý nghĩa | Yêu cầu |
| :--- | :--- | :--- |
| **`VERIFIED`** | Quan sát trực tiếp trong file của repository, byte CSV/DOCX/PDF gốc hoặc kết quả lệnh đã thực thi. | Phải dẫn chiếu chính xác đường dẫn file, số đếm hoặc ID hồ sơ lần chạy. |
| **`PROPOSED`** | Kiến trúc dự kiến, chiến lược prompting (`E1`–`E5`), heuristic hoặc quy trình đánh giá chưa thực thi/kiểm chứng. | TUYỆT ĐỐI KHÔNG được mô tả như đã triển khai hoặc đã chứng minh. |
| **`UNVERIFIED`** | Nhận định từ bên ngoài, thông tin trong tài liệu nguồn dataset không tái lập được từ file cục bộ, hoặc khả năng runtime chưa kiểm thử. | Phải gắn nhãn rõ `UNVERIFIED` cho tới khi được kiểm thử hoặc làm rõ. |

---

## 2. Câu hỏi Nghiên cứu & Giả thuyết Có thể Bác bỏ (Falsifiable Hypotheses)

| RQ | Giả thuyết (`H1`–`H5`) | Tiêu chuẩn Bác bỏ (Falsification Criterion) |
| :--- | :--- | :--- |
| **RQ1** | Các SLM/LLM dùng ngữ cảnh nguồn và bài mẫu (`E3`) hoặc Argument Mining có cấu trúc (`E5`) đạt QWK trên Official Private Test cao hơn Zero-shot chỉ có rubric (`E1`), đồng thời đạt QWK cạnh tranh hoặc vượt trội so với mô hình cơ sở có giám sát `TF-IDF + computed_word_count` (`B0b`) với mức phụ thuộc độ dài bài viết thấp hơn. | `E3`/`E5` không vượt được `E1` hoặc `B0b` có ý nghĩa thống kê (`p >= 0.05` sau hiệu chỉnh Holm–Bonferroni), hoặc có tương quan phần dư độ dài `|r(ŷ - y, computed_word_count)|` bằng hoặc cao hơn. |
| **RQ2** | Chèn văn bản nguồn đã xác minh (`E2`) cải thiện QWK và Adjacent Accuracy so với `E1` nhờ phát hiện được các luận điểm bịa đặt/sai nguồn; bổ sung các bài mẫu chuẩn `{2, 4, 6}` (Cowboy `5`) từ Official Train (`E3`) tiếp tục giảm trôi dạt độ nghiêm khắc/nương tay có hệ thống và nâng Macro-F1 ở các mức điểm cực biên. | `QWK(E2) <= QWK(E1)` hoặc `QWK(E3) <= QWK(E2)` theo kiểm định Bootstrap ghép cặp trên tập Private Test khóa. |
| **RQ3** | Bổ sung **Structured Analytic Evaluation 5 khía cạnh (`E4`, không yêu cầu hidden Chain-of-Thought, không tạo numeric subscores)** và tiếp tục bổ sung **Structured Argument Mining tường minh (`E5`: `Claim`, `Evidence`, `Reasoning`, `Counterargument`)** theo tuyến tính `E3 → E4 → E5` cải thiện dần QWK và MAE/RMSE, đồng thời các thành phần `argument_analysis` trích xuất ở `E5` bám bài viết và nhất quán với văn bản nguồn. | `QWK(E5) <= QWK(E4)` (hoặc `QWK(E4) <= QWK(E3)`), hoặc tính hợp lệ bám nguồn dưới ngưỡng (`AC-13`), hoặc phép gây nhiễu phản thực tế lên lập luận/bằng chứng không làm dịch chuyển dự đoán tương ứng. |
| **RQ4** | Chấm điểm có cấu trúc và bám nguồn (`E5`) thu hẹp khoảng cách thiên vị điểm số giữa các phân nhóm nhân khẩu học (`Mean Signed Error = mean(ŷ - y)`) và cải thiện độ phủ ở các điểm thiểu số (`1`, `5`, `6`) so với ML truyền thống nhạy độ dài (`B0b`). | `E5` có độ lớn thiên vị phân nhóm `|MSE_group|` lớn hơn hoặc QWK phân nhóm thấp hơn `B0b`/`E1` trên `ell_status`, `economically_disadvantaged`, `student_disability_status`, `gender` hoặc `race_ethnicity`. |
| **RQ5** | Chạy Pilot SLM local (`Ollama`/`llama.cpp`) trên `Official Public Validation` (`2,257`) và đối chiếu với mô hình mở rộng (`vLLM`/API) giúp lựa chọn model dựa trên **6 tiêu chí**: `QWK`, `MAE`, `JSON validity`, `scoring_success_rate`, `latency` và **tài nguyên phần cứng (`RAM/VRAM`)** (không dùng `Official Private Test` để chọn model). | Không xác lập được cấu hình mô hình đạt ngưỡng độ tin cậy cấu trúc hoặc không phân tách được đánh đổi giữa chất lượng và chi phí phần cứng theo benchmark. |

---

## 3. Sổ đăng ký Các Mối đe dọa Tính hợp lệ (Threats to Validity — Rủi ro Thực nghiệm Đã xác minh)

| Mã | Nhóm Rủi ro | Bằng chứng Đã xác minh trong ASAP 2.0 | Quy trình Giảm thiểu |
| :--- | :--- | :--- | :--- |
| **TV-01** | **Trùng chập 1-1 giữa Đề bài & Khối lớp** | Mỗi đề bài trong số 7 đề bài chỉ xuất hiện ở đúng một `grade_level` (`"A Cowboy..."` = Lớp `6`; `Face on Mars` = Lớp `8`; `Electoral College` = Lớp `9`; `Car-free`, `Driverless`, `Venus`, `FACS` = Lớp `10`). | Không khẳng định khả năng khái quát hóa liên khối lớp độc lập với đề bài; luôn báo cáo QWK từng đề bài bên cạnh QWK tổng thể và trung bình macro theo đề bài. |
| **TV-02** | **Dịch chuyển Đề bài Train → Public/Private** | `Car-free cities` (`1,959`) và `Does the electoral college work?` (`2,046`) chỉ có **trong Official Train** (`0` dòng trong Public Validation & Private Test). Khối `9` (`2,046` dòng) hoàn toàn không có ở Public/Private. | Huấn luyện & kiểm tra `B0b` trên cả chế độ 7 đề bài và 5 đề bài khớp Public/Private trên Official Train CV; đánh giá công bằng trên Public Validation (`2,257`) và Private Test (`5,164`). |
| **TV-03** | **Trùng lặp `_cleaned` Xuyên tập & Mâu thuẫn Nhãn (Khi Bảo toàn Dataset)** | `AAAOPP13416000071020_cleaned` (Train) trùng bản Public; `AAAOPP13416000168299_cleaned` (Train) trùng bản Private; `AAAOPP13416000020506` có 2 nhãn (`3` vs `2`) trong Train. Theo nguyên tắc bảo toàn, không xóa các dòng này khỏi dataset. | Loại bỏ toàn bộ các ID va chạm này khỏi tập ứng viên chọn **Anchor Essays**; sử dụng `StratifiedGroupKFold(base_essay_id)` cho CV nội bộ ML; và báo cáo thêm phân tích độ nhạy khi loại 2 dòng trùng xuyên tập khỏi tập đánh giá. |
| **TV-04** | **Nhiễu Độ dài Mạnh (Length Confounding)** | Riêng `computed_word_count` tương quan `r = 0.6900` (Train), `0.7402` (Public Validation), `0.7561` (Private Test) với điểm người chấm. | Bổ sung baseline chỉ dùng độ dài `B0a`, báo cáo `r(ŷ - y, computed_word_count)` và QWK theo decile độ dài, kèm thử nghiệm đệm nhiễu phản thực tế. |
| **TV-05** | **Lỗi Cột `essay_word_count` Thô** | `289` dòng lệch `>50` từ so với số từ thực tế (lên tới `8,944` vs `305` từ thực) do khoảng trắng/NBSP dư; `28` dòng là `"NA"`. | Cấm dùng `essay_word_count` thô; luôn dùng `computed_word_count` tính từ `full_text` trong bộ nhớ. |
| **TV-06** | **Lan truyền Lỗi OCR từ PDF Nguồn** | Toàn bộ `5` file PDF nguồn của Public Validation & Private Test (`IN1`, `IN2`, `IN3`, `IN5`, `IN6`) là **ảnh quét**, trong đó **`6` trang giữa `IN1`–`IN3` chỉ có `52–55 PPI`**. | Bắt buộc dùng `PyMuPDF` (trích text trước với `FL*`, kết xuất `IN*`) + `Tesseract OCR` (dependency hệ thống Phase 2, không tự cài) kèm tiền xử lý (`upscale`, `deskew`, `contrast enhancement` — **không coi `upscale` là khôi phục thông tin bị mất**), đánh dấu riêng `6` trang `52–55 PPI` và **xác minh thủ công 100%** bởi con người trước khi mở `E2`–`E5` (`ADR-002`). |
| **TV-07** | **Mất cân bằng Lớp Nghiêm trọng & Ô Rỗng** | Điểm `6` chiếm `0.90%` (Train), `0.53%` (Public), `0.62%` (Private). Ở Private Test, `"A Cowboy Who Rode the Waves"` (`363` bài) có **`0` bài điểm `5` và `6`**, còn `The Face on Mars` (`643` bài) có `0` bài điểm `6`. | Báo cáo Macro-F1, F1 từng lớp, ma trận nhầm lẫn và Adjacent Accuracy cùng QWK; áp dụng dự phòng điểm `5` cho anchor Cowboy (`ADR-003`). |
| **TV-08** | **Thiếu dữ liệu Nhân khẩu học & Nhóm Cỡ nhỏ** | `economically_disadvantaged` và `student_disability_status` là `"NA"` trên `4,029` dòng; `American Indian/Alaskan Native` chỉ có `n = 11` ở Public Validation và `n = 20` ở Private Test (`n = 31` gộp). | Không bỏ qua dòng `"NA"`; báo cáo đầy đủ `n` từng nhóm, khoảng tin cậy Bootstrap rộng và cảnh báo cỡ mẫu nhỏ (`n < 50`). |
| **TV-09** | **Nguy cơ Nhiễm Dữ liệu Tiền huấn luyện** | `12,871` bài từ PERSUADE 2.0 và ASAP 2.0 đã công bố công khai (`2024`/`2025`), có thể nằm trong dữ liệu tiền huấn luyện của một số SLM/LLM hiện đại (`UNVERIFIED`). | Báo cáo đối chiếu kết quả giữa `Official Public Validation` (`2,257`) và `Official Private Test` (`5,164`) và công bố rõ hạn chế này. |

---

## 4. Quy tắc Quản trị Cách ly Official Private Test

1. Phân vùng **Official Private Test** (`pubpriv == "private"`, `5,164` dòng trong `ASAP_2_Final_github_test.csv`) là **tập đánh giá cuối cùng chỉ đọc tuyệt đối**.
2. TUYỆT ĐỐI KHÔNG sử dụng dữ liệu `Official Private Test` để tối ưu prompt, chọn anchor essays, tinh chỉnh siêu tham số, hay lựa chọn mô hình trong giai đoạn Pilot.
3. Mọi thử nghiệm phát triển, so sánh kích thước/lượng tử hóa SLM và điều chỉnh phương pháp PHẢI thực hiện trên **Official Train** (`17,307`) và **Official Public Validation** (`2,257`).
4. Toàn bộ prompt, schema, danh sách ID anchor (`anchors.json`), mô hình được chọn từ Pilot và tham số giải mã PHẢI được **đóng băng và băm kiểm tra** (`git` commit + SHA-256 trong `manifest.json`) trước khi chạy đánh giá trên `Official Private Test`.
5. **Chạy lại trên Private Test**: Nếu phát hiện lỗi kỹ thuật sau khi đã đánh giá Private Test, PHẢI ghi nhận rõ bản sửa lỗi, nguyên nhân và cả hai `run_id` cũ/mới vào `docs/PROGRESS.md`; TUYỆT ĐỐI KHÔNG chọn lọc kết quả có lợi hoặc xóa các lần chạy thất bại.
