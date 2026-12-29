# Chạy tiếp đề tài trên Kaggle (khi Colab hết đơn vị tính toán)

**Tình trạng kiểm thử.** Phần nạp dữ liệu, gộp trạng thái và đếm giờ phiên đã được kiểm thử trên máy với một thư mục `/kaggle` giả, rồi **đã chạy thật trên Kaggle** với notebook 11 (Private Test, 05-06/12/2026, GPU T4). Các bài học thực tế ở cuối tệp. Notebook 08, 09, 10 chưa chạy lại trên Kaggle.

## Vì sao đổi sang Kaggle được
- Kaggle cho GPU miễn phí (T4 x2 hoặc P100), khoảng 30 giờ GPU mỗi tuần, mỗi phiên tối đa khoảng 12 giờ. Dài hơn nhiều so với phiên T4 miễn phí của Colab (khoảng 1 giờ 40 phút).
- Kaggle không gắn Google Drive. Thay vào đó: dữ liệu vào bằng **Dataset** (và đầu ra của phiên trước), kết quả ra ở `/kaggle/working` và chỉ được lưu khi **commit** (Save Version).
- Các notebook 08 và 09 đã tự nhận ra Kaggle (không cần sửa mã). Trên Colab chúng vẫn chạy như cũ.

## Bước 1. Đóng gói dữ liệu từ Drive (làm trên Colab, không tốn đơn vị)
1. Mở `K0_dong_goi_de_chuyen_sang_kaggle.ipynb` trên Colab, chọn runtime **CPU**, chạy hết.
2. Notebook ghi `MyDrive/DACN/kaggle_goi/DACN_kaggle.zip`: thư viện, chia tập, dự đoán đã có, adapter T1b seed 42, checkpoint hoàn chỉnh mới nhất của GRPO (nếu có), `ASAP_2.0-main.zip`. Không có trọng số Qwen gốc.
3. Mặc định gói chỉ đủ cho notebook 08, 09, 10, 12. Muốn chạy notebook 11 (Private Test) thì sửa ô cấu hình K0 trước khi chạy: `V07_MODES = ("score_only", "full", "score_first")` và `SEEDS_V07 = (42, 43, 44)`; nếu muốn đưa DeBERTa vào bảng thì thêm `INCLUDE_DEBERTA_CKPT = True`. (Gói lớn hơn, kiểm tra dung lượng K0 in ra.)

## Bước 2. Tạo dataset Private trên Kaggle
1. Tải `DACN_kaggle.zip` từ Drive về máy.
2. kaggle.com > **Datasets > New Dataset**, kéo tệp zip vào, đặt tên `dacn-goi`, chọn **Private**, bấm Create. Kaggle tự giải nén; bên trong có thư mục `DACN/`.
3. Dữ liệu có văn bản bài luận của ASAP/PERSUADE: **không để Public**.

## Bước 3. Chạy notebook 08 (GRPO) trên Kaggle
1. Kaggle > **Code > New Notebook > File > Import Notebook**, chọn `08_grpo_lai_tu_t1b_lora_fp32.ipynb`.
2. Panel phải:
   - **Add Input**: dataset `dacn-goi`.
   - **Accelerator**: **GPU T4 x2** (hoặc P100). Mã chỉ dùng 1 GPU (tự đặt `CUDA_VISIBLE_DEVICES=0`), nên P100 cũng được; chọn máy nào còn hạn mức.
   - **Internet**: **On** (tải Qwen2.5-3B từ Hugging Face và cài `trl==1.19.0`, `transformers==5.22.1`).
   - **Persistence**: có thể để mặc định; cái cần giữ là đầu ra khi commit.
3. Bấm **Save Version > Save & Run All (Commit)**. Chạy nền, tắt máy được. Giới hạn giờ trong notebook là 690 phút; khi còn khoảng 12 phút nó tự dừng gọn và lưu checkpoint.
4. Khi xong: tab **Output** của phiên (Version) chứa thư mục `DACN/` với `checkpoints/...`, `ket_qua/...` mới.

## Bước 4. Chạy tiếp ở phiên sau (nếu chưa xong)
- Mở lại notebook, **Add Input > Your Work / Notebook Output**, chọn phiên vừa xong (giữ cả dataset `dacn-goi`). Notebook tự tìm mọi thư mục `DACN` trong `/kaggle/input`, gộp `state.json` (cờ hoàn thành là OR, danh sách phiên giữ bản dài hơn) và lấy checkpoint mới nhất, rồi chạy tiếp từ đó.
- Có thể gỡ dataset gốc nếu đầu ra phiên trước đã chứa đủ (đầu ra là bản đầy đủ của `DACN/`).

## Bước 5. Mang kết quả về
- Tải tab **Output** về (hoặc chỉ các tệp `ket_qua/.../*.json, *.jsonl`) và bỏ vào repo/Drive. Checkpoint nặng không cần đưa lên GitHub.

## Notebook nào chạy ở đâu
| Notebook | Phần cứng | Ghi chú |
|---|---|---|
| 08 GRPO từ T1b | GPU | Kaggle hoặc Colab (đã gắn nhận nền tảng) |
| 09 phân tích và công bằng | CPU | Kaggle (Accelerator: None) hoặc Colab CPU |
| 10 mốc DeBERTa | GPU | cùng cơ chế nền tảng |
| 11 Private Test (một lần) | GPU | chỉ chạy sau khi đóng băng cấu hình |
| 12 bảng và hình cuối | CPU | đọc kết quả đã có |

## Lỗi thường gặp
- *Không thấy dữ liệu DACN trong /kaggle/input*: chưa Add Input dataset, hoặc zip giải nén không có thư mục `DACN/`.
- *Hết VRAM*: giảm `EVAL_BS`, `DEV_BS`, `VAL_BS` ở ô cấu hình của notebook.
- *Tải mô hình lỗi*: Internet chưa bật (Settings của notebook).
- *Chạy tiếp mà không thấy tiến độ cũ*: chưa Add Input đầu ra của phiên trước.

## Phụ lục. Notebook 08b (GRPO seed 43, 44) trên Kaggle
- Chạy `K0` với `SEEDS_V07 = (42, 43, 44)` để gói có adapter T1b của cả ba seed; notebook 08b đặt `SEED_LIST = [43, 44]`.
- Mỗi phiên Kaggle (tối đa 690 phút) chỉ nên chạy một seed. Trên T4 cần `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (đã có ở đầu 08b) để tránh hết VRAM giữa chừng.
- Chỉ **Save & Run All (Commit)** mới lưu `/kaggle/working`; phiên nháp (draft) mất tệp khi đóng, và Quick Save không lưu đầu ra. Commit chạy lại từ đầu trên máy mới, chỉ thấy các Input đã gắn, nên cần gắn lại đầu ra của lần trước (dataset) nếu muốn tiếp tục từ checkpoint.
- Sau mỗi lần chạy xong, sao lưu `report_08.json` và các tệp `val_v08_*`, `dev_v08_*` ra ngoài trước khi chạy lần sau, vì báo cáo mới ghi đè báo cáo cũ (đã đổi tên thành `report_08_grpo_seed43_44.json` trong repo).

## Bài học từ lần chạy thật (notebook 11, Private Test)
- **Thời gian dự đoán trên T4:** T0 khoảng 41 phút mỗi seed, T1 và T1b khoảng 108-110 phút, GRPO khoảng 102 phút (13 tệp, tổng khoảng 20 giờ GPU). Một phiên 12 giờ không đủ nên phải nối nhiều phiên.
- **Nối phiên bằng checkpoint từng dòng:** mỗi hệ ghi `test_<hệ>_s<seed>.jsonl` từng dòng và tệp khóa `private_test_lock.json` (mã băm cấu hình, danh sách `done`). Khi phiên dừng ở chế độ `partial`, ô cuối cố ý dừng bằng `SystemExit` nên Kaggle ghi phiên là **failed** nhưng vẫn giữ Output.
- **Đầu ra của phiên failed không gắn lại làm Input được**, và một notebook không dùng được đầu ra của chính nó. Cách nối đáng tin cậy: tải `test_*.jsonl` và `private_test_lock.json` từ tab Output về máy, kiểm tra (đủ dòng, JSON hợp lệ, mã băm), đóng gói thành **dataset Private** có cấu trúc `DACN/checkpoints/` và `DACN/ket_qua/<run>/private_test/`, Add Input rồi chạy Commit. Log phiên mới in `[hệ] đã có N | còn M bài`.
- **Dataset được ghim theo phiên bản.** Sau khi tạo phiên bản mới của dataset, vào panel Input > menu của dataset > **Check for updates** > Update, rồi mới Save & Run All; nếu không phiên Commit vẫn dùng bản cũ và làm lại phần đã xong.
- **Phiên nháp (Edit) không lưu đầu ra** và gắn với tab trình duyệt; đóng tab hoặc tắt máy có thể mất phần đang chạy dở. Chỉ phiên **Commit** giữ Output. Muốn tắt máy giữa chừng thì dùng Commit.
- **Hai phiên chạy cùng lúc tốn quota gấp đôi.** Nhớ hủy (Cancel) phiên không cần; phiên đang Queued không tốn quota.
- **Hàng đợi Commit đôi khi treo ở "Queued" hàng giờ**; hủy rồi chạy lại là cách nhanh hơn. Sau khi chạy, mở tab Logs để kiểm tra dòng "Tiếp tục theo tệp khóa" và số hệ đã xong trước khi rời đi.
