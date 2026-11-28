# Hồ sơ Quyết định Kiến trúc (`docs/decisions/`)

> **Cập nhật lần cuối**: 2026-11-28  
> **Quy tắc Quản trị**: Toàn bộ `ADR-001` đến `ADR-007` đã được chủ dự án phê duyệt chính thức ngày `2026-11-28` (`ACCEPTED`, hoàn tất `T0.3`). Mọi thay đổi kiến trúc mới về sau phải lập ADR mới ở trạng thái `PROPOSED` và chỉ chuyển `ACCEPTED` khi có phê duyệt.

## Định nghĩa Trạng thái ADR

- **`PROPOSED`**: Phương án đề xuất, chờ kiểm tra và phê duyệt chính thức từ con người.
- **`ACCEPTED`**: Đã được chủ dự án xác nhận chính thức (`ADR-001`–`ADR-007` phê duyệt ngày `2026-11-28`).
- **`SUPERSEDED`**: Đã được thay thế bởi một ADR mới hơn.
- **`DEPRECATED`**: Không còn áp dụng.

## Danh mục ADR

| Mã | Tiêu đề | Trạng thái | Phạm vi Chặn cổng |
| :--- | :--- | :--- | :--- |
| [ADR-001](ADR-001-openai-compatible-llm-client-and-compute-tier.md) | Kiến trúc Suy luận Local-first & Giao diện LLM Client Độc lập Backend | `ACCEPTED` (`2026-11-28`) | Giai đoạn 1 (`T1.2b`–`T1.2d`), Giai đoạn 4 (`T4.3`) |
| [ADR-002](ADR-002-image-pdf-source-text-ocr-strategy.md) | Trích xuất Văn bản Nguồn (PyMuPDF + Tesseract OCR), Xác minh Thủ công & Quản lý Git | `ACCEPTED` (`2026-11-28`) | Giai đoạn 2 (`T2.1`), `E2`–`E5` |
| [ADR-003](ADR-003-leakage-free-splitting-and-duplicate-handling.md) | Bảo toàn Phân vùng Chính thức ASAP 2.0 & Tuyển chọn Anchor `{2, 4, 6}` Tái lập | `ACCEPTED` (`2026-11-28`) | Giai đoạn 2 (`T2.2`), Giai đoạn 4 |
| [ADR-004](ADR-004-experimental-design-e1-to-e5-ablation-ladder.md) | Thiết kế Tuyến tính `E1 → E5`, Structured Analytic Evaluation 5 Khía cạnh & Tách Module `argument_mining/` | `ACCEPTED` (`2026-11-28`) | Giai đoạn 3 (`T3.1`–`T3.2`), Giai đoạn 4 |
| [ADR-005](ADR-005-structured-output-and-fallback-parsing.md) | Bắt buộc Đầu ra Có cấu trúc JSON & Quy trình Xử lý Parse Failure Minh bạch | `ACCEPTED` (`2026-11-28`) | Giai đoạn 3 (`T3.1`, `T3.3a`) |
| [ADR-006](ADR-006-demo-ui-and-experiment-tracking-stack.md) | Theo dõi Thực nghiệm Dựa trên File & Giao diện Demo/Nghiên cứu Streamlit | `ACCEPTED` (`2026-11-28`) | Theo dõi Giai đoạn 4, Giai đoạn 5 (`T5.2a`) |
| [ADR-007](ADR-007-python-package-layout-src-llm-aes.md) | Cấu trúc Gói Python Chuẩn `src/llm_aes/` & Chống Xung đột Namespace `./data/` | `ACCEPTED` (`2026-11-28`) | Giai đoạn 1 (`T1.1c`–`T1.1d`), toàn bộ `src/` |

## Mẫu ADR Chuẩn

```markdown
# ADR-NNN: Tiêu đề
- **Status**: PROPOSED | ACCEPTED | SUPERSEDED | DEPRECATED
- **Date**: YYYY-MM-DD
- **Context**: ...
- **Decision**: ...
- **Alternatives Considered**: ...
- **Rationale**: ...
- **Consequences**: ...
- **References**: ...
```
