# ASAP 2.0 Neuro-Symbolic AES & Argument Mining

Hệ thống **Chấm điểm Bài luận Tự động dựa trên Văn bản Nguồn (Source-based AES)** kết hợp **Phân tích Lập luận (Argument Mining)** và **Kiểm toán Công bằng (Fairness)** trên bộ dữ liệu **ASAP 2.0** (thang điểm tổng thể `1`–`6`).

## 1. Kiến trúc Neuro-Symbolic 2 Tầng

1. **Tầng 1 — Span Effectiveness Miner (`microsoft/deberta-v3-base`, Dual-Head)**:
   - Học chuyển giao đa nhiệm (BIO-15 vai trò lập luận PERSUADE × 3 mức thuyết phục `Ineffective / Adequate / Effective`), khởi tạo Stage-1 trên `13,121` bài *Independent* của PERSUADE 2.0 và tinh chỉnh 5-fold trên `12,871` bài khớp ASAP ∩ PERSUADE (đã cách ly hoàn toàn `Official Public Validation` và `Official Private Test`).
   - Xuất đặc trưng cấu trúc lập luận (`Role`), mật độ thuyết phục (`Effectiveness`), và xác suất cấp câu (`p_role_evidence`, `p_eff_effective`, `p_eff_ineffective`).
2. **Tầng 2 — Source-Fidelity × Prompt-Aware/Agnostic Scorer + TreeSHAP**:
   - Kết hợp `Source-Fidelity` (chép nguyên văn `>=6-gram`, *non-copied word count*, độ phủ đoạn nguồn, từ vựng diễn giải *paraphrase*, trích dẫn) với đặc trưng lập luận từ tầng 1, và hiệu chuẩn ngưỡng giữ trung bình theo đề (*Mean-Preserving Thresholds*).
   - Hỗ trợ 3 chế độ suy luận trong cùng `EssayScoringPipeline`:
     - **`in_domain`**: `NS-Blend [MeanPreserving]` cho 7 đề ASAP 2.0.
     - **`zero_shot_new_prompt`**: `NS-PromptAgnostic [MeanPreserving]` (0 TF-IDF, bỏ ID đề) cho đề & văn bản nguồn mới bất kỳ.
     - **`independent_no_source`**: `NS-NoSource-Agnostic [MeanPreserving]` cho bài nghị luận tự do không cần văn bản nguồn.

---

## 2. Tổng hợp Kết quả Thực nghiệm Đã Kiểm chứng

| Giai đoạn / Tập dữ liệu | Hệ thống | QWK | Macro QWK | MAE | `resid_wc_r` | Ghi chú / Đối chứng `B0b-LGBM` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Public Val** (`n = 2,257`) | `B0b-LGBM` *(Mốc cũ)* | `0.7966` | `0.7241` | `0.4103` | `0.2631` | Mốc baseline |
| **Public Val** (`n = 2,257`) | `NS-Blend [MeanPreserving]` (5-Fold) | **`0.8129`** *(bundle `0.8132`)* | **`0.7589`** | **`0.3651`** | **`0.1708`** | `p = 0.002` vs `B0b-LGBM` |
| **Public Val** (`n = 2,257`) | `NS-Blend [MeanPreserving]` (1-Fold F1) | `0.8110` | `0.7549` | `0.3748` | `0.1582` | `Δ = -0.0019` (`p = 0.581`), nhanh 5× |
| **Cross-Prompt LOPO** (5 đề `IN*`) | `LOPO-S0-Source` | `0.7438` *(pooled)* | `0.6179` | `0.4843` | `0.1264` | Đề `Cowboy`: `0.2717` |
| **Cross-Prompt LOPO** (5 đề `IN*`) | **`LOPO-NS-PromptAgnostic`** | **`0.8010`** *(pooled)* | **`0.7432`** | **`0.3939`** | `0.1741` | Đề `Cowboy`: **`0.6327`** (`+0.3610`) |
| **Private Test** (`n = 5,164`, 1-shot) | `B0b-LGBM` *(Mốc cũ)* | `0.8114` | `0.7503` | `0.3832` | `0.2356` | Mốc baseline Private Test |
| **Private Test** (`n = 5,164`, 1-shot) | **`NS-PromptAgnostic [MeanPreserving]`** | **`0.8286`** | `0.7759` | **`0.3387`** | `0.1516` | **`+0.0172`** vs `B0b` (`p = 0.000`) |
| **Private Test** (`n = 5,164`, 1-shot) | `NS-Pure [MeanPreserving]` (0 TF-IDF) | `0.8277` | `0.7777` | `0.3393` | `0.1543` | `+0.0163` vs `B0b` (`p = 0.000`) |
| **Private Test** (`n = 5,164`, 1-shot) | `NS-Pure [QWK]` (0 TF-IDF) | `0.8271` | **`0.7802`** | `0.3455` | `0.1692` | `Cowboy 0.7118` / `Mars 0.7211` |
| **Private Test** (`n = 5,164`, 1-shot) | `NS-Blend [MeanPreserving]` *(Chính)* | `0.8263` | `0.7755` | `0.3464` | `0.1934` | `+0.0149` (`p = 0.000`); sensitivity `-1` dup: `Δ = +0.000019` |
| **Private Test** (`n = 5,164`, 1-shot) | `NS-NoSource-Agnostic [MeanPreserving]` | `0.8258` | `0.7739` | `0.3402` | **`0.1256`** | Giảm 46.7% length bias vs `B0b` |
| **Private Test** (`n = 5,164`, 1-shot) | `NS-Blend [MeanPreserving]` (1-Fold F1) | `0.8190` | `0.7670` | `0.3654` | `0.1737` | `+0.0076` vs `B0b` (`p = 0.033`) |

---

## 3. Chạy Demo Web Cục bộ (FastAPI + DeBERTa-v3 Span Miner)

### Cài đặt môi trường Demo
```bash
# Cài PyTorch CPU gọn nhẹ (khuyến nghị trên laptop không có GPU rời)
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch

# Cài FastAPI, Transformers và phần còn lại của nhóm [demo]
uv pip install --python .venv/bin/python -e ".[demo,dev]"
```

### Khởi chạy Web App & API Docs
```bash
.venv/bin/uvicorn aes_am.web.app:app --host 127.0.0.1 --port 8000
```
- Giao diện Web 1 trang: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- Tài liệu API tương tác (Swagger UI): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 4. Kiểm thử & Chất lượng Mã

```bash
.venv/bin/ruff check src scripts tests
.venv/bin/mypy src
.venv/bin/pytest -v
```
