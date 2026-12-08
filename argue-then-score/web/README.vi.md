# ArguScore (Tiếng Việt)

**Chấm bài luận tiếng Anh kèm phân tích lập luận.** ArguScore đọc cấu trúc lập luận của bài luận (luận điểm chính,
claim, bằng chứng, ý kiến đối lập, phản bác, kết luận), rồi cho điểm từ 1 đến 6 kèm giải thích, độ tin cậy và các
chỗ cần sửa được tô sáng. Giao diện web bằng tiếng Anh. Thư mục này (`argue-then-score/web/`) là web demo độc lập nằm trong repo `llm-argument-mining`, không sửa phần nào khác của repo.

Đây là web demo của đề tài *Argue-then-Score*: một mô hình ngôn ngữ nhỏ (Qwen2.5-3B-Instruct + LoRA, QLoRA) gán nhãn
vai trò lập luận cho từng câu và dự đoán điểm.

> **Công cụ hỗ trợ học tập, không thay thế giáo viên.** Điểm là ước lượng của mô hình. Trong thí nghiệm Validation
> của chúng tôi, các hệ LLM chấm bài của người học tiếng Anh thấp hơn trung bình khoảng 0,11 độ lệch chuẩn
> (Qwen T1b); web hiển thị ghi chú công bằng trong mỗi kết quả.

## Tính năng

| Tab | Chức năng |
|---|---|
| **Practice** | Chọn loại đề (Argumentative, Opinion, Narrative, Independent kiểu TOEFL), lấy đề ngẫu nhiên hoặc tự dán đề, viết bài trong khung soạn thảo có đếm từ / ký tự / câu, độ dài mục tiêu (150–450 từ), đồng hồ bấm giờ, nộp bài. |
| **Kết quả, bước 1: phân tích lập luận** | Bản đồ lập luận theo từng câu (Lead, Position, Claim, Counterclaim, Rebuttal, Evidence, Conclusion), thành phần đã có, thành phần còn thiếu, kèm số câu. |
| **Kết quả, bước 2: điểm** | Điểm 1–6, bốn thanh rubric (Content, Organization, Language, Argument strength) và câu giải thích "vì sao điểm này" suy ra từ cấu trúc. |
| **Độ tin cậy** | Xác suất của từng điểm 1–6 lấy từ phân phối đầu ra của mô hình, kèm mức High / Medium / Low. (Ở chế độ demo là giả lập và có ghi rõ.) |
| **Ghi chú công bằng** | Cảnh báo điểm có thể thấp hơn thực tế với người học tiếng Anh; nhấn mạnh hơn khi bài có nhiều mẫu lỗi chính tả/ngữ pháp. |
| **Bài viết được chú thích** | Bài tô màu theo vai trò lập luận, hoặc gạch chân lỗi chính tả, ngữ pháp, văn phong (rê chuột để xem gợi ý). |
| **Feedback** | Gợi ý cụ thể: thành phần còn thiếu, bằng chứng, độ dài, ngôn ngữ. |
| **Mock Exam** | 3 câu, đếm ngược 60 phút, tự nộp khi hết giờ, tổng điểm trên 18. |
| **My Progress** | Biểu đồ điểm theo thời gian, rubric trung bình, cây kỹ năng (cấu trúc, lập luận, ngôn ngữ); một kỹ năng được coi là đạt khi xuất hiện trong phần lớn 5 bài gần nhất. Lưu trong trình duyệt. |
| **Discussion** | Bảng thảo luận đơn giản (lưu ở `discussion.json` trên server). |
| **Upload ảnh viết tay (OCR)** | Chuyển ảnh bài viết tay hoặc bài in thành văn bản (cần `easyocr`; luôn đọc lại kết quả). |

## Hai cách chạy

| Chế độ | Cần | Điểm số |
|---|---|---|
| **Demo** (mặc định) | Chỉ Python, không GPU, không tải mô hình | Luật heuristic, **không phải mô hình nghiên cứu**. Dùng để thử giao diện. |
| **Mô hình thật** | Adapter LoRA + Qwen2.5-3B-Instruct (~6 GB) + GPU (nên có) | Mô hình T1b (điểm rồi nhãn, seed 43). |

### 1. Lấy mã nguồn về

Repo là private: cần tài khoản GitHub có quyền truy cập (đăng nhập bằng `gh auth login` hoặc tài khoản của bạn).

```bash
git clone -b duong/argue-then-score https://github.com/vinhngk5/llm-argument-mining.git
cd llm-argument-mining/argue-then-score/web
```

Không có git? Trên GitHub chuyển sang nhánh `duong/argue-then-score`, bấm **Code → Download ZIP**, giải nén rồi mở thư mục
`argue-then-score/web`. (Giữ nguyên thư mục `argue-then-score/src/` trong ZIP: web đọc `argue_score_lib.py` từ đó.)

### 2. Chạy chế độ demo (khoảng 2 phút)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app:app --port 8765
```

Mở **http://localhost:8765**. Thẻ kết quả hiện `engine: heuristic-mock`.

### 3. Chạy với mô hình thật

1. Cài thư viện cho mô hình:
   ```bash
   pip install -r requirements-model.txt
   ```
2. Tải adapter (`adapter_config.json` và `adapter_model.safetensors`, ~120 MB) từ `<LINK_TAI_ADAPTER>` rồi đặt
   cả hai tệp vào thư mục `adapter/` (xem [adapter/README.md](adapter/README.md)). Adapter không nằm trong repo vì
   lớn hơn giới hạn 100 MB mỗi tệp của GitHub.
3. Khởi động server như trên. Lần đầu, mô hình nền (Qwen/Qwen2.5-3B-Instruct, ~6 GB) được tải từ Hugging Face. Thẻ
   kết quả sẽ hiện `engine: qwen2.5-3b + LoRA T1b ...`.

Tốc độ đã đo (các lần chạy của chúng tôi):

| Phần cứng | ~100 từ (8 câu) | ~450 từ (25 câu) |
|---|---|---|
| CPU (bf16, RAM 15 GB) | 100 giây | khoảng 260 giây cho bài 294 từ |
| Google Colab T4 GPU (4-bit) | 6,3 giây | khoảng 18 giây |

Thời gian tăng theo số câu vì mô hình viết một nhãn cho mỗi câu. CPU chạy được nhưng chậm.

### 4. Chạy trên GPU miễn phí (Google Colab)

Mở [notebooks/colab_gpu.ipynb](notebooks/colab_gpu.ipynb) trong Colab (Runtime → Change runtime type → T4 GPU), điền
`ADAPTER_URL` và `ADAPTER_CONFIG_URL` ở ô đầu tiên (repo là private nên notebook sẽ hỏi token GitHub có quyền đọc), rồi chạy các ô từ trên xuống. Ô cuối in ra đường link tới web. Link này công
khai trong lúc notebook chạy, nên hãy tắt notebook khi dùng xong.

## Cấu hình

| Biến môi trường | Ý nghĩa |
|---|---|
| `ARGUE_ADAPTER` | Thư mục adapter (mặc định `./adapter`). |
| `ARGUE_BASE` | Mô hình nền (mặc định `Qwen/Qwen2.5-3B-Instruct`). |
| `ARGUE_MOCK=1` | Ép chạy chế độ demo kể cả khi đã có adapter. |

Ví dụ PowerShell: `$env:ARGUE_MOCK = "1"; python -m uvicorn app:app --port 8765`

## API

| Endpoint | Mô tả |
|---|---|
| `GET /api/info` | Engine đang chạy. |
| `POST /api/score` | Body `{"text": "...", "target": 300}` → điểm, nhãn từng câu, rubric, độ tin cậy, lỗi, feedback. |
| `GET /api/prompt?type=argumentative` | Đề ngẫu nhiên (`argumentative`, `opinion`, `narrative`, `independent`). |
| `GET /api/exam` | Ba đề cho phòng thi thử. |
| `POST /api/ocr` | Ảnh (multipart) → văn bản. |
| `GET/POST /api/discussion` | Đọc / thêm tin nhắn. |

Tài liệu API tương tác: http://localhost:8765/docs

## Cấu trúc thư mục

```
app.py                 server FastAPI và các endpoint
scorer.py              engine demo, engine mô hình, rubric, độ tin cậy, kiểm tra ngôn ngữ, ghi chú công bằng
(../src/argue_score_lib.py   định dạng prompt và bộ phân tích đầu ra, dùng chung với mã huấn luyện; không sao chép lại ở đây)
static/index.html      toàn bộ giao diện (một tệp, không cần build)
adapter/               đặt adapter LoRA vào đây (không lưu trong git)
notebooks/colab_gpu.ipynb   chạy web trên GPU của Colab
examples/              bài mẫu 451 từ để thử
```

## Cách chấm điểm hoạt động

1. Bài luận được tách câu và đánh số.
2. Mô hình (prompt `score_first`) viết `{"score": k, "labels": "1:LD 2:PO 3:CL ..."}`. Trước khi viết điểm, chúng tôi
   đọc xác suất của từng chữ số 1–6 để lấy độ tin cậy.
3. Nhãn tạo thành bản đồ lập luận; các thanh rubric và câu giải thích được **suy ra từ nhãn và điểm bằng luật** (mô
   hình không xuất ra chúng), nên bốn giá trị rubric chỉ là ước lượng.
4. Các dấu lỗi chính tả / ngữ pháp / văn phong đến từ luật mẫu đơn giản, không phải từ mô hình.

## Hạn chế

- Chế độ demo dùng luật heuristic; chỉ mô hình thật mới phản ánh kết quả nghiên cứu.
- Hệ thống được huấn luyện trên bài luận nghị luận của học sinh Mỹ; thể loại khác (kể chuyện, kiểu TOEFL) nằm ngoài
  dữ liệu huấn luyện nên điểm kém tin cậy hơn.
- Kiểm tra ngôn ngữ còn cơ bản (danh sách ngắn lỗi thường gặp và mẫu lỗi).
- Chạy CPU chậm; nên dùng GPU.
- Giấy phép dữ liệu và mô hình: hãy kiểm tra giấy phép của dữ liệu huấn luyện trước khi phát hành adapter hoặc dữ
  liệu phái sinh.

## Kết quả nghiên cứu (để tham khảo)

Trên Private Test giữ riêng, hệ T1b đạt QWK 0,790 ± 0,001 (3 seed). Xem bài báo / ghi chú dự án để biết đầy đủ quy
trình và lưu ý.

## Giấy phép

Giấy phép `LICENSE` ở thư mục gốc của repo áp dụng cho mã nguồn. Adapter và dữ liệu huấn luyện có thể có điều khoản riêng.
