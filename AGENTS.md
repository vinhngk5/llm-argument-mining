# AGENTS.md — Hướng dẫn Phát triển Ứng dụng Demo AES & Argument Mining

Ngôn ngữ giao tiếp mặc định: **Tiếng Việt** (giữ nguyên thuật ngữ chuyên ngành, định danh mã nguồn và văn bản bài luận/rubric tiếng Anh).

## 1. Phạm vi Nhánh `demo-app`
Đây là **nhánh Sản phẩm Demo Web sạch (`demo-app`)** cho hệ thống chấm điểm bài luận dựa trên văn bản nguồn kết hợp phân tích lập luận (`DeBERTa-v3-base` Dual-Head `BIO-15 × Effectiveness-3` + `Source-Fidelity` + `LightGBM/Ordinal/Ridge` + `TreeSHAP`). Toàn bộ mã nghiên cứu, báo cáo thí nghiệm và script huấn luyện được lưu nguyên vẹn ở nhánh `fresh-start` trong cùng kho Git.

## 2. Nguyên tắc Bất biến (Giữ gọn cốt lõi)
1. **Trung thực khoa học**: Không bịa đặt số liệu benchmark hay nhận xét; giữ nguyên phân biệt giữa điểm tổng thể `1`–`6` (chuẩn có nhãn thật trong ASAP 2.0) và 5 khía cạnh Rubric / TreeSHAP (chỉ báo diễn giải trung gian).
2. **Bảo toàn văn bản bài viết**: Không tự ý sửa lỗi chính tả/ngữ pháp bài luận học sinh; không đưa thuộc tính nhân khẩu học vào đầu vào mô hình.
3. **Không làm vỡ hợp đồng suy luận**: Các artifact trong `artifacts/bundle/` và `artifacts/miner/` đã đóng băng từ kết quả kiểm chứng `Official Private Test` (`0.8286` QWK `NS-PromptAgnostic`, `0.8263` QWK `NS-Blend`) — không thay đổi trọng số mô hình khi nâng cấp giao diện/API.
4. **Kiểm chứng sau chỉnh sửa**: Chạy `.venv/bin/ruff check src tests`, `.venv/bin/mypy src` và `.venv/bin/pytest -v` sau khi sửa code Python.

## 3. Tài liệu & Công cụ Sẵn có
- [PRODUCT.md](PRODUCT.md): Bản mô tả người dùng, mục tiêu sản phẩm, bối cảnh vận hành và bằng chứng kiểm chứng dùng chung với skill thiết kế **Impeccable** (`.agents/skills/impeccable/`).
- [README.md](README.md): Cấu trúc thư mục, lệnh cài đặt và khởi chạy ứng dụng Demo Web.
