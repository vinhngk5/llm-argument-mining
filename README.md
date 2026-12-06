# AES Argument Demo — Ứng dụng Chấm điểm & Phân tích Lập luận Bài luận

Ứng dụng Web sạch trên nhánh `demo-app` (tách gọn khỏi mã huấn luyện & nghiên cứu ở nhánh `fresh-start`) phục vụ chấm điểm bài luận nghị luận/dựa nguồn **thang `1`–`6`** kèm giải thích trực quan bằng kiến trúc **Neuro-Symbolic 2 tầng** (`DeBERTa-v3-base` Dual-Head `BIO-15 × Effectiveness-3` + `Source-Fidelity` + `LightGBM/Ordinal/Ridge` + `TreeSHAP`).

## Cấu trúc Thư mục

```text
llm-argument-mining/ (branch: demo-app)
├── AGENTS.md                 # Nguyên tắc phát triển ngắn gọn
├── PRODUCT.md                # Đặc tả sản phẩm (dùng chung với Impeccable)
├── pyproject.toml            # Phụ thuộc gọn nhẹ (tự chọn PyTorch CPU)
├── artifacts/
│   ├── bundle/               # Bộ mô hình scorer đóng băng (.joblib), ngưỡng & 21 bài mẫu
│   ├── miner/                # Liên kết tới 5 checkpoint DeBERTa-v3-base (fold0..4_best.pt)
│   └── resources/            # source_texts.json & rubric.json đã xác minh
├── src/aes_am/
│   ├── data/                 # Tiện ích tải nguồn & nhãn 7 vai trò / 3 mức thuyết phục
│   ├── features/             # Source-Fidelity, Essay Surface & Discourse Aggregation
│   ├── models/               # Calibration & suy luận scorer/TreeSHAP
│   ├── inference/            # EssayScoringPipeline & DebertaSpanMinerBackend
│   └── web/                  # FastAPI API + giao diện Web 1 trang (static/)
└── tests/                    # Kiểm thử Pipeline & FastAPI endpoints
```

## Cài đặt & Khởi chạy

```bash
# 1. Cài môi trường Python sạch (tự tải PyTorch CPU gọn nhẹ qua uv)
uv sync --group dev

# 2. Khởi chạy Demo Web cục bộ
.venv/bin/uvicorn aes_am.web.app:app --host 127.0.0.1 --port 8000
# hoặc dùng entrypoint:
.venv/bin/aes-demo
```

- Giao diện Web: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- API Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Kiểm thử & Chất lượng Mã

```bash
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -v
```
