# ArguScore (Tiếng Việt)

**Chấm bài luận tiếng Anh kèm phân tích lập luận.** ArguScore đọc cấu trúc lập luận của bài luận (mở bài, luận điểm chính,
claim, bằng chứng, ý kiến đối lập, phản bác, kết luận), rồi cho điểm tổng từ 1 đến 6 kèm xác suất của từng mức điểm.
Thư mục này (`argue-then-score/web/`) là web demo độc lập nằm trong repo `llm-argument-mining`, không sửa phần nào khác của repo.

Đây là web demo của đề tài *Argue-then-Score*: Qwen2.5-3B-Instruct + adapter LoRA T1b (điểm rồi nhãn, seed 43),
nạp 4-bit NF4 trên GPU CUDA, đúng cấu hình của các thí nghiệm.

**Chỉ có một engine là mô hình.** Nhãn từng câu, điểm và P(điểm = 1..6) đều do mô hình sinh ra. Không có bộ chấm
theo luật, không có thanh rubric ước lượng, không có kiểm tra chính tả và không có engine dự phòng:

* server không khởi động nếu thiếu adapter hoặc không thấy GPU CUDA;
* nếu không đọc được đầu ra của mô hình, yêu cầu trả về lỗi thay vì trả về điểm.

> **Công cụ hỗ trợ học tập, không thay thế giáo viên.** Điểm là ước lượng của mô hình. Trong thí nghiệm Validation
> của chúng tôi, các hệ LLM chấm bài của người học tiếng Anh thấp hơn trung bình khoảng 0,11 độ lệch chuẩn
> (Qwen T1b); web hiển thị ghi chú công bằng trong mỗi kết quả.

## Tính năng

| Phần | Chức năng |
|---|---|
| **Practice** | Chọn loại đề (Argumentative, Opinion, Narrative, Independent kiểu TOEFL), lấy đề ngẫu nhiên hoặc tự dán đề, viết bài có đếm từ / ký tự / câu, độ dài mục tiêu, đồng hồ bấm giờ, nộp bài. |
| **Kiểm tra lạc đề** | Khi có đề bài, mô hình nền Qwen2.5-3B-Instruct (tắt LoRA) kiểm tra trong một lượt forward xem bài viết có bàn đúng chủ đề của đề bài không; nếu lạc đề, hệ thống dừng ngay, hiện thông báo lạc đề và chấm `0 / 6` điểm. |
| **Bước 1: phân tích lập luận** | Bản đồ lập luận theo từng câu (Lead, Position, Claim, Counterclaim, Rebuttal, Evidence, Concluding Statement), thành phần đã có, thành phần còn thiếu, kèm số câu. |
| **Bước 2: điểm** | Điểm 1–6 và một câu nối cấu trúc vừa tìm được với điểm. |
| **Độ tin cậy** | Xác suất của từng điểm 1–6 đọc từ phân phối token kế tiếp của mô hình, kèm mức High / Medium / Low. |
| **So sánh với mô hình gốc** (tùy chọn) | Tích ô cạnh nút "Submit": bài được chấm thêm bằng Qwen2.5-3B-Instruct chưa tinh chỉnh (xem bên dưới). |
| **Ghi chú công bằng** | Nhắc rằng điểm của người học tiếng Anh có thể bị chấm thấp hơn. |
| **Bài viết được chú thích, feedback** | Bài tô màu theo vai trò lập luận; gợi ý dựng từ nhãn (thiếu luận điểm chính, bằng chứng, ý kiến đối lập, phản bác, kết luận, độ dài). |
| **Mock Exam** | 3 câu, đếm ngược 60 phút, tự nộp khi về 00:00, tổng điểm trên 18. |
| **My Progress** | Lịch sử điểm và tiến độ kỹ năng, lưu trong trình duyệt. |
| **Discussion** | Bảng thảo luận đơn giản (lưu ở `discussion.json` trên server). |
| **Settings** | Ngôn ngữ giao diện: tiếng Anh hoặc tiếng Việt (feedback và giải thích đổi theo). |
| **Upload ảnh (OCR)** | Chuyển ảnh bài viết tay thành văn bản: EasyOCR tìm các dòng, TrOCR (`microsoft/trocr-base-handwritten`, MIT) đọc từng dòng; luôn đọc lại kết quả. |

### So sánh với mô hình gốc

Phần so sánh dùng chính bộ trọng số 4-bit đã nạp, tắt adapter LoRA (`PeftModel.disable_adapter`), cùng prompt và cùng
cách giải mã, nên không phải nạp mô hình thứ hai. Điểm của mô hình gốc là chữ số có xác suất cao nhất sau
`{"score": ` (giống cách chọn điểm của T1b). Nhãn từng câu của mô hình gốc chỉ hiện khi đầu ra JSON của nó đọc được,
kèm tỉ lệ câu mà hai mô hình gán cùng nhãn. Thời gian chấm tăng khoảng gấp đôi.

## Cách chạy

Cần GPU NVIDIA có CUDA (GPU T4 miễn phí của Colab là đủ). Lần đầu khởi động, mô hình nền Qwen/Qwen2.5-3B-Instruct
(~6 GB) được tải từ Hugging Face.

### Trên Google Colab (khuyên dùng)

Mở [notebooks/colab_gpu.ipynb](notebooks/colab_gpu.ipynb) trong Colab (Runtime → Change runtime type → T4 GPU), điền
`ADAPTER_URL` và `ADAPTER_CONFIG_URL` ở ô đầu tiên (repo là private nên notebook sẽ hỏi token GitHub có quyền đọc), rồi
chạy các ô từ trên xuống. Ô đo tốc độ dừng với lỗi nếu server không chạy mô hình trên GPU.

### Trên máy có GPU CUDA

Repo là private: cần tài khoản GitHub có quyền truy cập.

```bash
git clone -b duong/argue-then-score https://github.com/vinhngk5/llm-argument-mining.git
cd llm-argument-mining/argue-then-score/web
pip install -r requirements.txt
# đặt adapter_config.json và adapter_model.safetensors (~120 MB) vào ./adapter (xem adapter/README.md)
python -m uvicorn app:app --port 8765     # mở http://localhost:8765
```

Adapter không nằm trong repo vì lớn hơn giới hạn 100 MB mỗi tệp của GitHub; link tải: `<LINK_TAI_ADAPTER>`.
Giữ nguyên thư mục `argue-then-score/src/` của repo: web đọc `argue_score_lib.py` (định dạng prompt và bộ phân tích
đầu ra, dùng chung với mã huấn luyện) từ đó.

Tốc độ đã đo (các lần chạy của chúng tôi, Colab T4, 4-bit): khoảng 6–10 giây cho bài ~100 từ và 17–18 giây cho bài
~450 từ (25 câu). Thời gian tăng theo số câu vì mô hình viết một nhãn cho mỗi câu. Kết quả trên GPU là tất định
(cùng một bài cho cùng xác suất).

## Cấu hình

| Biến môi trường | Ý nghĩa |
|---|---|
| `ARGUE_ADAPTER` | Thư mục adapter (mặc định `./adapter`). |
| `ARGUE_BASE` | Mô hình nền (mặc định `Qwen/Qwen2.5-3B-Instruct`). |
| `TROCR_DIR` | Thư mục TrOCR cục bộ cho chức năng upload ảnh (mặc định `~/trocr_model`); thiếu thì OCR chỉ dùng EasyOCR. |

## API

| Endpoint | Mô tả |
|---|---|
| `POST /api/score` | Body `{"text": "...", "prompt": "...", "target": 300, "lang": "vi", "compare": false, "feedback": true}` -> nếu bài lạc đề so với `prompt` thì trả về `{"off_topic": true, "score": 0, ...}`; nếu đúng đề thì trả về điểm 1-6, trạng thái, nhãn từng câu, số lượng, độ tin cậy, giải thích, feedback do mô hình viết, ghi chú công bằng (và `compare` khi `"compare": true`). |
| `GET /api/prompt?type=argumentative` | Đề ngẫu nhiên (`argumentative`, `opinion`, `narrative`, `independent`). |
| `GET /api/exam` | Ba đề cho phòng thi thử. |
| `POST /api/ocr` | Ảnh (multipart) → văn bản. |
| `GET/POST /api/discussion` | Đọc / thêm tin nhắn. |

Tài liệu API tương tác: http://localhost:8765/docs

## Cấu trúc thư mục

```
app.py                 server FastAPI và các endpoint
scorer.py              engine mô hình, độ tin cậy, so sánh mô hình gốc, câu chữ dựng từ nhãn
ocr_hw.py              OCR chữ viết tay (EasyOCR tìm dòng + TrOCR đọc dòng)
(../src/argue_score_lib.py   định dạng prompt và bộ phân tích đầu ra, dùng chung với mã huấn luyện; không sao chép lại ở đây)
static/index.html      toàn bộ giao diện (một tệp, không cần build, tiếng Anh/tiếng Việt)
adapter/               đặt adapter LoRA vào đây (không lưu trong git)
notebooks/colab_gpu.ipynb   chạy web trên GPU của Colab
examples/              bài mẫu 451 từ để thử
```

## Cách chấm điểm hoạt động

1. Bài luận được tách câu và đánh số.
2. Prompt được dựng đúng như lúc huấn luyện (`argue_score_lib.SYSTEM`, `build_user_text(..., "score_first")`), thêm
   tiền tố `{"score": `. Web đọc xác suất của từng chữ số 1–6 (độ tin cậy), ép chữ số cao nhất, rồi để mô hình viết
   nhãn từng câu theo greedy; `parse_output` đọc các nhãn đó.
3. Nhãn tạo thành bản đồ lập luận; gợi ý feedback và danh sách "đã có / còn thiếu" được diễn đạt từ nhãn mô hình
   gán. Không có thành phần nào khác làm thay đổi điểm.

## Hạn chế

- Chỉ chạy được trên GPU: không có GPU CUDA thì server không khởi động.
- Mô hình được huấn luyện trên bài luận nghị luận của học sinh Mỹ; thể loại khác (kể chuyện, kiểu TOEFL) nằm ngoài
  dữ liệu huấn luyện nên điểm kém tin cậy hơn. Không có bước nhận diện ngôn ngữ: văn bản không phải tiếng Anh vẫn bị chấm.
- Bộ tách câu chỉ tách trước chữ in hoa hoặc chữ số, nên bài viết toàn chữ thường có thể bị từ chối vì "ít hơn 2 câu".
- Mức độ tin cậy là ngưỡng đặt tay trên xác suất đầu ra, chưa được hiệu chỉnh.
- Giấy phép dữ liệu và mô hình: hãy kiểm tra giấy phép của dữ liệu huấn luyện trước khi phát hành adapter.

## Kết quả nghiên cứu (để tham khảo)

Trên Private Test giữ riêng, hệ T1b đạt QWK 0,790 ± 0,001 (3 seed). Đây là kết quả nghiên cứu, không phải phép đo
riêng của web.

## Giấy phép

Giấy phép `LICENSE` ở thư mục gốc của repo áp dụng cho mã nguồn. Adapter và dữ liệu huấn luyện có thể có điều khoản riêng.
