# NS-PromptAgnostic v2.0 — Mô tả kiến trúc

Bộ chấm điểm bài luận dựa trên văn bản nguồn kết hợp phân tích lập luận (Neuro-Symbolic). Cấu hình **đóng băng** theo `artifacts/bundle/bundle_manifest.json` (`bundle_version: v2.0-frozen`, `seed: 42`). Đã đánh giá đúng 1 lần trên `Official Private Test` (5,164 bài).

## 1. Kết quả đã kiểm chứng

| Hệ thống | Private Test QWK | Ghi chú |
|---|---|---|
| **NS-PromptAgnostic** | **0.8286** (MAE 0.3387) | Bộ chấm zero-shot, không dùng `prompt_cat` |
| NS-Blend | 0.8263 | Paired bootstrap vs `B0b-LGBM` (0.8114): p = 0.000 |
| NS-Pure [QWK] | Macro QWK 0.7802, Cowboy 0.7118 | In-domain |

Public Val (parity lúc đóng băng): `NS-PromptAgnostic` 0.8110, `NS-Blend` 0.8132, `NS-Pure` 0.8095.

> Điểm tổng thể `1`–`6` là nhãn thật của ASAP 2.0. 5 khía cạnh Rubric và TreeSHAP chỉ là chỉ báo diễn giải trung gian, không phải nhãn gold.

## 2. Sơ đồ tổng thể

```mermaid
flowchart LR
    E[Bài luận] --> M[Span Miner<br/>DeBERTa-v3-base Dual-Head]
    M --> D[Đặc trưng Discourse<br/>Role x Effectiveness]
    S[Văn bản nguồn] --> SF[Source-Fidelity<br/>copy 6-gram, độ phủ]
    E --> SF
    E --> SU[Essay Surface]
    D --> F[Vector đặc trưng<br/>Neuro-Symbolic]
    SF --> F
    SU --> F
    D -. tương tác Evidence x copy .-> F
    F --> L[LightGBM regressor]
    L --> R[raw_score liên tục]
    R --> T[Global Thresholds<br/>5 ngưỡng cắt]
    T --> H[Điểm 1-6]
    L --> X[TreeSHAP contributions]
```

## 3. Thành phần

### 3.1 Span Miner (tầng "neural")
- Backbone `microsoft/deberta-v3-base` + dropout 0.1 + **2 đầu tuyến tính** trên token:
  - `role_head`: 15 lớp `BIO` (7 vai trò × B/I + O): `Lead`, `Position`, `Claim`, `Counterclaim`, `Rebuttal`, `Evidence`, `Concluding Statement`.
  - `eff_head`: 3 lớp `Effectiveness` (`Ineffective` / `Adequate` / `Effective`).
- Huấn luyện trên PERSUADE 2.0: Stage-1 pretrain trên bài `Independent` (13,121 bài), sau đó fine-tune **5-fold** (`fold0..4_best.pt`, SHA256 trong `bundle_manifest.json`). Các bài trùng với tập đánh giá bị loại khỏi huấn luyện miner.
- Suy luận: cửa sổ trượt `max_len = 1024`, `stride = 512`. Hai chế độ:
  - `fast_1fold`: dùng `fold1_best.pt` (chênh −0.0019 QWK so với 5-fold trên Public Val, p = 0.581).
  - `ensemble_5fold`: trung bình xác suất 5 fold.
- Trọng số (`.pt`) không nằm trong Git.

### 3.2 Tầng đặc trưng (tầng "symbolic")
Chi tiết ở `src/aes_am/features/`.
1. **Discourse** (`discourse_agg.py`): đếm/tỷ lệ/độ dài span theo vai trò, entropy, tần suất chuyển vai trò, xác suất `Effective`/`Ineffective` trung bình/max theo vai trò, `eff_net_score_*`.
2. **Source-Fidelity** (`source_fidelity.py`): chép nguyên văn `>= 6-gram`, độ phủ đoạn nguồn, tỷ lệ tự viết so với chép nguồn.
3. **Essay Surface** (`essay_surface.py`): đặc trưng bề mặt của bài (độ dài, câu, từ vựng…).
4. **Tương tác Miner × Source**: `non_copied_effective_evidence_frac`, `copied_evidence_frac`, `non_copied_eff_evidence_score`. Các đặc trưng này phân biệt Evidence do học sinh tự lập luận với Evidence chép từ nguồn.

Số cột (theo manifest): `source_surface` 37, `full_neuro_symbolic` 118, `independent_no_source` 91.

### 3.3 Bộ chấm
- `NS-PromptAgnostic`: giống `NS-Pure` (không TF-IDF/SVD), **bỏ `prompt_cat`**, nên không phụ thuộc ID đề. Có thể áp cho đề và văn bản nguồn hoàn toàn mới (zero-shot).
- Hồi quy `LightGBM` ra `raw_score` liên tục, rồi cắt bằng **Global Thresholds** (5 ngưỡng, fit trên OOF Train; xem `artifacts/bundle/thresholds.json`).
- `assert_no_demographic_leakage` chặn cột nhân khẩu học đi vào mô hình (`models/scorers.py`).
- Giải thích: `compute_lgbm_tree_contributions` (TreeSHAP) cho biểu đồ yếu tố kéo điểm lên hoặc xuống.

### 3.4 Ba chế độ suy luận (`src/aes_am/inference/pipeline.py`)

| Chế độ | Điều kiện | Bộ chấm |
|---|---|---|
| `in_domain` | 1 trong 7 đề ASAP | `NS-Blend`/`NS-Pure` (prompt-aware) |
| `zero_shot_new_prompt` | Đề + nguồn mới | `NS-PromptAgnostic` |
| `independent_no_source` | Chỉ có bài luận | `NS-NoSource-Agnostic` |

`NS-Blend` là convex blend các scorer in-domain (`S0-Source-LGBM`, `NS-Pure`, `NS-Hybrid-LGBM`, `NS-Hybrid-Ordinal`, `NS-Ridge`) với trọng số OOF trong `blend_weights.json`. Nó chỉ dùng cho in-domain.

## 4. Cấu trúc artifact

```
artifacts/
├── miner/fold0..fold4/        # DeBERTa-v3-base checkpoints (git-ignored)
└── bundle/
    ├── bundle_manifest.json   # SHA256 checkpoint, feature_counts, parity
    ├── thresholds.json        # prompt-aware + global thresholds
    ├── blend_weights.json
    ├── in_domain/             # s0_source_lgbm, ns_pure, ns_hybrid_*, ns_ridge (.joblib)
    ├── zero_shot/ns_prompt_agnostic.joblib
    └── independent/ns_no_source_agnostic.joblib
```

## 5. Giới hạn
- Trần biểu diễn của `DeBERTa-v3-base` trên span mining (Comp F1 khoảng 0.61–0.62); các nâng cấp V3/V3.1 và Phase 2 chỉ là nghiên cứu, chưa chạy Private Test.
- Số liệu Rubric 5 khía cạnh là diễn giải, không phải điểm gold.
- Không tự sửa chính tả/ngữ pháp bài luận; không dùng thuộc tính nhân khẩu học làm đầu vào.
