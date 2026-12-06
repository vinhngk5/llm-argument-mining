"""End-to-end single-essay inference pipeline for ASAP in-domain, zero-shot, and independent modes."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd

from aes_am.data.asap import SourcePromptData, load_source_texts, normalize_essay_text
from aes_am.data.persuade import EFF_NAMES, ROLE_NAMES
from aes_am.features.discourse_agg import ROLE_SLUG_MAP, assemble_discourse_features
from aes_am.features.essay_surface import extract_essay_surface_features
from aes_am.features.source_fidelity import (
    build_adhoc_source_prompt_data,
    build_prompt_source_index,
    extract_source_fidelity_features,
    extract_verbatim_copy_spans_and_coverage,
    sentence_copy6_ratios,
    split_sentences,
)
from aes_am.models.calibration import apply_thresholds
from aes_am.models.scorers import (
    compute_lgbm_tree_contributions,
    predict_from_bundle_artifact,
)

_ROLE_NAMES_VI: dict[str, str] = {
    "lead": "Mở dẫn (Lead)",
    "position": "Lập trường (Position)",
    "claim": "Luận điểm (Claim)",
    "counterclaim": "Phản đề (Counterclaim)",
    "rebuttal": "Phản bác (Rebuttal)",
    "evidence": "Bằng chứng (Evidence)",
    "concluding_statement": "Kết luận (Concluding Statement)",
}


def _build_feature_labels_vi() -> dict[str, str]:
    labels: dict[str, str] = {
        "eff_effective_token_count": "Lượng từ lập luận đạt mức Effective",
        "eff_effective_token_ratio": "Tỷ lệ lập luận đạt mức Effective trên toàn bài",
        "eff_ineffective_token_count": "Lượng từ lập luận yếu (Ineffective)",
        "eff_ineffective_token_ratio": "Tỷ lệ lập luận yếu (Ineffective) trên toàn bài",
        "eff_overall_p_eff": "Xác suất chất lượng lập luận Effective trung bình",
        "eff_overall_p_adeq": "Xác suất chất lượng lập luận Adequate trung bình",
        "eff_overall_p_ineff": "Xác suất lập luận Ineffective trung bình",
        "eff_overall_net_score": "Hiệu số chất lượng lập luận (Effective - Ineffective)",
        "eff_entropy": "Độ đa dạng mức độ thuyết phục lập luận",
        "non_copied_eff_evidence_score": "Điểm bằng chứng Effective diễn giải (không chép vẹt)",
        "non_copied_effective_evidence_frac": "Tỷ lệ câu Evidence chất lượng cao không chép nguyên văn",
        "copied_evidence_frac": "Tỷ lệ câu Evidence bị chép nguyên văn nguồn",
        "non_copied_word_count": "Số từ tự viết thực chất (loại trừ đoạn chép nguồn)",
        "non_copied_log_wc": "Độ dài thực chất tự viết (log)",
        "non_copied_unique_word_count": "Số từ vựng duy nhất tự viết (không chép nguồn)",
        "copy4_ratio": "Tỷ lệ trùng cụm từ 4-gram với nguồn",
        "copy6_ratio": "Tỷ lệ chép nguyên văn nguồn (>=6-gram)",
        "copy8_ratio": "Tỷ lệ chép nguyên văn dài (>=8-gram)",
        "sent_copy6_frac": "Tỷ lệ câu có chứa đoạn chép nguồn (>=6-gram)",
        "longest_copy_tokens": "Chuỗi chép nguyên văn nguồn dài nhất",
        "longest_copy_ratio": "Tỷ lệ chuỗi chép dài nhất trên độ dài bài",
        "copy6_x_log_wc": "Tương tác tỷ lệ chép nguồn × độ dài bài",
        "src_para_coverage_15": "Độ phủ các đoạn văn bản nguồn (>=0.15)",
        "src_para_coverage_25": "Độ phủ sâu các đoạn văn bản nguồn (>=0.25)",
        "src_para_coverage_35": "Độ phủ rất sâu các đoạn văn bản nguồn (>=0.35)",
        "src_para_max_sim_mean": "Mức liên kết trung bình giữa câu viết và nguồn",
        "src_para_max_sim_p90": "Mức liên kết cao nhất (P90) giữa câu viết và nguồn",
        "src_para_best_match_entropy": "Độ trải đều nội dung sang các đoạn văn bản nguồn",
        "src_doc_tfidf_sim": "Độ tương đồng chủ đề TF-IDF với văn bản nguồn",
        "paraphrase_source_vocab_cov": "Độ phủ từ vựng nguồn dưới dạng diễn giải (paraphrase)",
        "paraphrase_essay_token_ratio": "Tỷ lệ từ vựng bài tự viết liên quan nguồn",
        "paraphrase_to_copy_ratio": "Tỷ lệ diễn giải (paraphrase) so với chép nguyên văn",
        "citation_cue_count": "Số tín hiệu dẫn nguồn tường minh (according to...)",
        "quote_pair_count": "Số cặp dấu ngoặc kép trích dẫn",
        "quoted_word_ratio": "Tỷ lệ từ đặt trong ngoặc kép trích dẫn",
        "prompt_assignment_jaccard": "Độ bám sát từ khóa yêu cầu đề bài",
        "role_has_counterclaim_rebuttal": "Có cặp phản đề & phản bác (Counterclaim + Rebuttal)",
        "role_total_spans": "Tổng số phân đoạn lập luận trong bài",
        "role_frac_O": "Tỷ lệ phần chữ nằm ngoài cấu trúc lập luận (O)",
        "role_entropy": "Độ cân đối & đa dạng các vai trò lập luận",
        "role_transition_count": "Số lần chuyển tiếp mạch lập luận",
        "role_transition_rate": "Tần suất chuyển tiếp mạch lập luận",
        "char_count": "Độ dài ký tự bài viết",
        "computed_word_count": "Tổng số từ bài viết",
        "log_wc": "Độ dài bài viết theo thang log",
        "avg_word_len": "Độ dài trung bình mỗi từ",
        "unique_word_count": "Tổng số từ vựng duy nhất",
        "root_ttr": "Độ đa dạng từ vựng (Root TTR)",
        "sent_count": "Tổng số câu trong bài",
        "mean_sent_len": "Độ dài trung bình mỗi câu",
        "std_sent_len": "Độ biến thiên độ dài câu",
        "max_sent_len": "Độ dài câu dài nhất",
        "para_count": "Số đoạn văn tổ chức bài",
        "mean_para_words": "Độ dài trung bình mỗi đoạn văn",
        "punct_ratio": "Tỷ lệ dấu câu & cấu trúc ngắt nghỉ",
    }
    for slug, r_vi in _ROLE_NAMES_VI.items():
        labels[f"role_span_count_{slug}"] = f"Số đoạn {r_vi}"
        labels[f"role_frac_{slug}"] = f"Tỷ lệ nội dung {r_vi}"
        labels[f"role_mean_len_{slug}"] = f"Độ dài trung bình của {r_vi}"
        labels[f"role_max_len_{slug}"] = f"Độ dài lớn nhất của {r_vi}"
        labels[f"eff_mean_p_eff_{slug}"] = f"Chất lượng Effective trung bình của {r_vi}"
        labels[f"eff_max_p_eff_{slug}"] = f"Đỉnh chất lượng Effective của {r_vi}"
        labels[f"eff_mean_p_ineff_{slug}"] = f"Mức yếu (Ineffective) trung bình của {r_vi}"
        labels[f"eff_max_p_ineff_{slug}"] = f"Mức yếu (Ineffective) cực đại của {r_vi}"
        labels[f"eff_net_score_{slug}"] = f"Chất lượng ròng (Effective - Ineffective) của {r_vi}"
    return labels


FEATURE_LABELS_VI: dict[str, str] = _build_feature_labels_vi()


@dataclass(frozen=True)
class MinerSpan:
    """Character-level predicted argument span with role and effectiveness probabilities."""

    char_start: int
    char_end: int
    text: str
    role: str
    effectiveness: str
    p_ineffective: float
    p_adequate: float
    p_effective: float


@dataclass
class MinerPrediction:
    """Output of a SpanMinerBackend for one essay."""

    essay_agg: dict[str, float]
    sentence_probs: list[dict[str, float]]
    spans: list[MinerSpan]


class SpanMinerBackend(Protocol):
    """Protocol implemented by Precomputed, Mock, or Torch DeBERTa Span Miner backends."""

    def predict(self, essay_text: str, essay_id: str | None = None) -> MinerPrediction:
        """Predict token-aggregated discourse features, sentence probs, and UI spans."""


class PrecomputedMinerBackend:
    """Offline backend backed by precomputed 5-fold (or 1-fold) miner parquets."""

    def __init__(
        self,
        token_agg_df: pd.DataFrame,
        sent_probs_df: pd.DataFrame,
        essay_id_by_norm_text: dict[str, str] | None = None,
    ) -> None:
        self._agg_map: dict[str, dict[str, float]] = {}
        for _, row in token_agg_df.iterrows():
            eid = str(row["essay_id"])
            self._agg_map[eid] = {
                str(k): float(v) for k, v in row.items() if str(k) != "essay_id"
            }

        self._sent_map: dict[str, list[dict[str, float]]] = {}
        if len(sent_probs_df) > 0:
            for eid_raw, grp in sent_probs_df.groupby("essay_id", sort=False):
                ordered = grp.sort_values("sent_idx")
                rows: list[dict[str, float]] = []
                for idx_val, p_ev, p_eff, p_ineff in zip(
                    ordered["sent_idx"].to_numpy(dtype=float),
                    ordered["p_role_evidence"].to_numpy(dtype=float),
                    ordered["p_eff_effective"].to_numpy(dtype=float),
                    ordered["p_eff_ineffective"].to_numpy(dtype=float),
                    strict=True,
                ):
                    rows.append(
                        {
                            "sent_idx": float(idx_val),
                            "p_role_evidence": float(p_ev),
                            "p_eff_effective": float(p_eff),
                            "p_eff_ineffective": float(p_ineff),
                        }
                    )
                self._sent_map[str(eid_raw)] = rows
        self._text_to_id = essay_id_by_norm_text or {}

    def predict(self, essay_text: str, essay_id: str | None = None) -> MinerPrediction:
        eid = essay_id or self._text_to_id.get(normalize_essay_text(essay_text))
        if eid is None or eid not in self._agg_map:
            raise KeyError(f"Essay not found in PrecomputedMinerBackend (essay_id={eid!r})")
        return MinerPrediction(
            essay_agg=self._agg_map[eid],
            sentence_probs=self._sent_map.get(eid, []),
            spans=[],
        )


class TorchSpanMinerBackend:
    """Real-time DeBERTa-v3-base Span Miner backend (lazy-imports torch & transformers)."""

    def __init__(
        self,
        ckpt_paths: Sequence[str | Path],
        model_name: str = "microsoft/deberta-v3-base",
        device: str | None = None,
        max_len: int = 1024,
        stride: int = 512,
        fast_fold_idx: int = 1,
        keep_all_in_memory: bool | None = None,
    ) -> None:
        import torch
        import torch.nn as nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        if not ckpt_paths:
            raise ValueError("ckpt_paths must contain at least one checkpoint file.")

        self._torch = torch
        self._max_len = max_len
        self._stride = stride
        self._ckpt_paths = [Path(p) for p in ckpt_paths]
        self._fast_idx = fast_fold_idx if 0 <= fast_fold_idx < len(self._ckpt_paths) else 0
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self._device.type == "cuda":
            self.device_label = f"cuda ({torch.cuda.get_device_name(0)})"
        else:
            self.device_label = "cpu"
        self.available_folds = [p.stem for p in self._ckpt_paths]
        self._lock = threading.Lock()
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        cfg = AutoConfig.from_pretrained(model_name)

        class _DualHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                auto_model_cls: Any = AutoModel
                self.backbone = auto_model_cls.from_config(cfg)
                hidden = int(cfg.hidden_size)
                self.dropout = nn.Dropout(0.1)
                self.role_head = nn.Linear(hidden, 15)
                self.eff_head = nn.Linear(hidden, 3)

            def forward(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                h = self.dropout(
                    self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                )
                return self.role_head(h), self.eff_head(h)

        self._build_shell = _DualHead
        self._keep_all = (
            keep_all_in_memory
            if keep_all_in_memory is not None
            else (self._device.type == "cuda" or len(self._ckpt_paths) <= 1)
        )

        def _load_model(path: Path) -> Any:
            m = _DualHead().float()
            sd = {k: v.float() for k, v in torch.load(path, map_location="cpu").items()}
            m.load_state_dict(sd, strict=True)
            m.to(self._device)
            m.eval()
            return m

        self._all_models: list[Any] = []
        self._fast_model: Any
        if self._keep_all:
            self._all_models = [_load_model(p) for p in self._ckpt_paths]
            self._fast_model = self._all_models[self._fast_idx]
        else:
            self._fast_model = _load_model(self._ckpt_paths[self._fast_idx])
        self._scratch_model: Any | None = None

    def predict_mode(
        self,
        essay_text: str,
        miner_mode: str = "fast_1fold",
        essay_id: str | None = None,
    ) -> MinerPrediction:
        """Predict using either fast_1fold (fold1) or ensemble_5fold."""
        del essay_id
        torch = self._torch
        enc = self._tokenizer(
            essay_text,
            truncation=False,
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        all_ids: list[int] = enc["input_ids"]
        offsets: list[tuple[int, int]] = enc["offset_mapping"]
        n_tok = len(all_ids)
        if n_tok == 0:
            return MinerPrediction(essay_agg={}, sentence_probs=[], spans=[])

        cls_id = int(self._tokenizer.cls_token_id)
        sep_id = int(self._tokenizer.sep_token_id)
        content_max = self._max_len - 2
        step = max(1, content_max - self._stride)

        windows: list[tuple[int, int, Any, Any]] = []
        start = 0
        while start < n_tok:
            end = min(n_tok, start + content_max)
            w_ids = torch.tensor(
                [[cls_id] + all_ids[start:end] + [sep_id]], dtype=torch.long, device=self._device
            )
            w_mask = torch.ones_like(w_ids)
            windows.append((start, end, w_ids, w_mask))
            if end >= n_tok:
                break
            start += step

        r_logits_sum = np.zeros((n_tok, 15), dtype=np.float32)
        e_logits_sum = np.zeros((n_tok, 3), dtype=np.float32)
        counts = np.zeros(n_tok, dtype=np.float32)

        use_ensemble = miner_mode == "ensemble_5fold" and len(self._ckpt_paths) > 1
        with self._lock, torch.no_grad():
            if not use_ensemble:
                for w_start, w_end, w_ids, w_mask in windows:
                    span_len = w_end - w_start
                    rl, el = self._fast_model(w_ids, w_mask)
                    r_logits_sum[w_start:w_end] += rl[0, 1 : 1 + span_len].float().cpu().numpy()
                    e_logits_sum[w_start:w_end] += el[0, 1 : 1 + span_len].float().cpu().numpy()
                    counts[w_start:w_end] += 1.0
            elif self._keep_all:
                for m in self._all_models:
                    for w_start, w_end, w_ids, w_mask in windows:
                        span_len = w_end - w_start
                        rl, el = m(w_ids, w_mask)
                        r_logits_sum[w_start:w_end] += rl[0, 1 : 1 + span_len].float().cpu().numpy()
                        e_logits_sum[w_start:w_end] += el[0, 1 : 1 + span_len].float().cpu().numpy()
                        counts[w_start:w_end] += 1.0
            else:
                if self._scratch_model is None:
                    self._scratch_model = self._build_shell().float().to(self._device)
                for idx_ckpt, ckpt_path in enumerate(self._ckpt_paths):
                    if idx_ckpt == self._fast_idx:
                        active_m = self._fast_model
                    else:
                        sd = {
                            k: v.float()
                            for k, v in torch.load(ckpt_path, map_location="cpu").items()
                        }
                        self._scratch_model.load_state_dict(sd, strict=True)
                        self._scratch_model.eval()
                        active_m = self._scratch_model
                    for w_start, w_end, w_ids, w_mask in windows:
                        span_len = w_end - w_start
                        rl, el = active_m(w_ids, w_mask)
                        r_logits_sum[w_start:w_end] += rl[0, 1 : 1 + span_len].float().cpu().numpy()
                        e_logits_sum[w_start:w_end] += el[0, 1 : 1 + span_len].float().cpu().numpy()
                        counts[w_start:w_end] += 1.0

        r_logits = r_logits_sum / np.maximum(counts[:, None], 1.0)
        e_logits = e_logits_sum / np.maximum(counts[:, None], 1.0)
        r_exp = np.exp(r_logits - r_logits.max(axis=1, keepdims=True))
        r_bio = r_exp / r_exp.sum(axis=1, keepdims=True)
        e_exp = np.exp(e_logits - e_logits.max(axis=1, keepdims=True))
        e_probs = e_exp / e_exp.sum(axis=1, keepdims=True)

        return _probs_to_miner_prediction(essay_text, offsets, r_bio, e_probs)

    def predict(self, essay_text: str, essay_id: str | None = None) -> MinerPrediction:
        return self.predict_mode(essay_text, miner_mode="fast_1fold", essay_id=essay_id)


DebertaSpanMinerBackend = TorchSpanMinerBackend


def _probs_to_miner_prediction(
    essay_text: str,
    offsets: list[tuple[int, int]],
    r_bio: np.ndarray,
    e_probs: np.ndarray,
) -> MinerPrediction:
    """Convert token-level BIO-15 + Eff-3 probabilities into UI spans, sentence probs, and essay agg."""
    n_tok = len(offsets)
    bio_to_base = [0] + list(range(1, 8)) + list(range(1, 8))
    bio_pred = np.argmax(r_bio, axis=1)
    base_pred = np.array([bio_to_base[int(b)] for b in bio_pred], dtype=int)

    r_base = np.zeros((n_tok, 8), dtype=np.float32)
    r_base[:, 0] = r_bio[:, 0]
    for idx_r in range(7):
        r_base[:, 1 + idx_r] = r_bio[:, 1 + idx_r] + r_bio[:, 8 + idx_r]

    spans_by_role: dict[str, list[int]] = {r: [] for r in ROLE_NAMES}
    ui_spans: list[MinerSpan] = []
    transitions = 0
    prev_r = int(base_pred[0])
    cur_r = int(base_pred[0])
    cur_start_tok = 0

    def _flush_span(r_id: int, s_tok: int, e_tok: int) -> None:
        if r_id <= 0 or e_tok <= s_tok:
            return
        rname = ROLE_NAMES[r_id - 1]
        spans_by_role[rname].append(e_tok - s_tok)
        valid_chars = [offsets[ti] for ti in range(s_tok, e_tok) if offsets[ti][1] > offsets[ti][0]]
        if not valid_chars:
            return
        c_start = int(valid_chars[0][0])
        c_end = int(valid_chars[-1][1])
        if c_end <= c_start or not essay_text[c_start:c_end].strip():
            return
        avg_e = e_probs[s_tok:e_tok].mean(axis=0)
        eff_label = EFF_NAMES[int(np.argmax(avg_e))]
        ui_spans.append(
            MinerSpan(
                char_start=c_start,
                char_end=c_end,
                text=essay_text[c_start:c_end],
                role=rname,
                effectiveness=eff_label,
                p_ineffective=round(float(avg_e[0]), 4),
                p_adequate=round(float(avg_e[1]), 4),
                p_effective=round(float(avg_e[2]), 4),
            )
        )

    for i in range(1, n_tok):
        r_i = int(base_pred[i])
        b_i = int(bio_pred[i])
        if r_i != prev_r and r_i != 0 and prev_r != 0:
            transitions += 1
        if r_i != 0:
            prev_r = r_i
        is_new_b = (1 <= b_i <= 7) or (r_i != cur_r)
        if is_new_b:
            _flush_span(cur_r, cur_start_tok, i)
            cur_r = r_i
            cur_start_tok = i
    _flush_span(cur_r, cur_start_tok, n_tok)

    agg: dict[str, float] = {}
    total_spans = 0
    for r_idx, rname in enumerate(ROLE_NAMES):
        slug = ROLE_SLUG_MAP[rname]
        rid = r_idx + 1
        lens = spans_by_role[rname]
        total_spans += len(lens)
        agg[f"role_span_count_{slug}"] = float(len(lens))
        agg[f"role_frac_{slug}"] = float(r_base[:, rid].mean())
        agg[f"role_mean_len_{slug}"] = float(np.mean(lens)) if lens else 0.0
        agg[f"role_max_len_{slug}"] = float(np.max(lens)) if lens else 0.0

        w_r = r_base[:, rid]
        w_sum = float(w_r.sum())
        if w_sum > 1e-4:
            p_eff_r = float((w_r * e_probs[:, 2]).sum() / w_sum)
            p_ineff_r = float((w_r * e_probs[:, 0]).sum() / w_sum)
            mask_r = base_pred == rid
            max_eff_r = float(e_probs[mask_r, 2].max()) if mask_r.any() else p_eff_r
            max_ineff_r = float(e_probs[mask_r, 0].max()) if mask_r.any() else p_ineff_r
        else:
            p_eff_r = p_ineff_r = max_eff_r = max_ineff_r = 0.0
        agg[f"eff_mean_p_eff_{slug}"] = p_eff_r
        agg[f"eff_max_p_eff_{slug}"] = max_eff_r
        agg[f"eff_mean_p_ineff_{slug}"] = p_ineff_r
        agg[f"eff_max_p_ineff_{slug}"] = max_ineff_r
        agg[f"eff_net_score_{slug}"] = p_eff_r - p_ineff_r

    agg["role_frac_O"] = float(r_base[:, 0].mean())
    agg["role_total_spans"] = float(total_spans)
    agg["role_has_counterclaim_rebuttal"] = float(
        len(spans_by_role["Counterclaim"]) > 0 and len(spans_by_role["Rebuttal"]) > 0
    )
    r_dist = np.clip(r_base[:, 1:].mean(axis=0), 1e-8, 1.0)
    r_dist = r_dist / r_dist.sum()
    agg["role_entropy"] = float(-(r_dist * np.log(r_dist)).sum() / math.log(7.0))
    agg["role_transition_count"] = float(transitions)
    agg["role_transition_rate"] = float(transitions) / float(max(n_tok, 1))

    w_arg = np.clip(1.0 - r_base[:, 0], 1e-4, 1.0)
    w_arg_sum = float(w_arg.sum())
    ov_ineff = float((w_arg * e_probs[:, 0]).sum() / w_arg_sum)
    ov_adeq = float((w_arg * e_probs[:, 1]).sum() / w_arg_sum)
    ov_eff = float((w_arg * e_probs[:, 2]).sum() / w_arg_sum)
    agg["eff_overall_p_ineff"] = ov_ineff
    agg["eff_overall_p_adeq"] = ov_adeq
    agg["eff_overall_p_eff"] = ov_eff
    agg["eff_overall_net_score"] = ov_eff - ov_ineff
    agg["eff_effective_token_count"] = float((w_arg * e_probs[:, 2]).sum())
    agg["eff_ineffective_token_count"] = float((w_arg * e_probs[:, 0]).sum())
    agg["eff_effective_token_ratio"] = float((w_arg * e_probs[:, 2]).sum() / float(n_tok))
    agg["eff_ineffective_token_ratio"] = float((w_arg * e_probs[:, 0]).sum() / float(n_tok))
    e_dist = np.clip(np.array([ov_ineff, ov_adeq, ov_eff]), 1e-8, 1.0)
    e_dist = e_dist / e_dist.sum()
    agg["eff_entropy"] = float(-(e_dist * np.log(e_dist)).sum() / math.log(3.0))

    # Sentence probs matching local split_sentences()
    sents = split_sentences(essay_text)
    sent_probs: list[dict[str, float]] = []
    evid_id = 6  # Evidence is index 6 in ROLE_NAMES (1-based)
    search_pos = 0
    for s_idx, sent in enumerate(sents):
        pos = essay_text.find(sent, search_pos)
        if pos < 0:
            pos = search_pos
        s_end = pos + len(sent)
        search_pos = s_end
        toks = [ti for ti, (ts, te) in enumerate(offsets) if te > ts and not (te <= pos or ts >= s_end)]
        if toks:
            p_evid = float(r_base[toks, evid_id].mean())
            p_eff = float(e_probs[toks, 2].mean())
            p_ineff = float(e_probs[toks, 0].mean())
        else:
            p_evid = p_eff = p_ineff = 0.0
        sent_probs.append(
            {
                "sent_idx": float(s_idx),
                "p_role_evidence": p_evid,
                "p_eff_effective": p_eff,
                "p_eff_ineffective": p_ineff,
            }
        )
    return MinerPrediction(essay_agg=agg, sentence_probs=sent_probs, spans=ui_spans)


class EssayScoringPipeline:
    """Unified Neuro-Symbolic scoring & explanation pipeline for Demo Web and batch eval."""

    def __init__(
        self,
        bundle_dir: str | Path,
        source_texts_json: str | Path,
        miner_backend: SpanMinerBackend,
        rubric_json: str | Path | None = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.source_texts = load_source_texts(source_texts_json)
        self.miner = miner_backend

        rubric_path = Path(rubric_json) if rubric_json is not None else Path("data/processed/rubric.json")
        self.rubric: dict[str, Any] = (
            json.loads(rubric_path.read_text(encoding="utf-8")) if rubric_path.exists() else {}
        )

        self.manifest = json.loads((self.bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.thresholds = json.loads((self.bundle_dir / "thresholds.json").read_text(encoding="utf-8"))
        self.blend_weights: dict[str, float] = json.loads(
            (self.bundle_dir / "blend_weights.json").read_text(encoding="utf-8")
        )["convex_blend"]

        self.in_domain_models: dict[str, dict[str, Any]] = {
            "S0-Source-LGBM": joblib.load(self.bundle_dir / "in_domain/s0_source_lgbm.joblib"),
            "NS-Pure": joblib.load(self.bundle_dir / "in_domain/ns_pure.joblib"),
            "NS-Hybrid-LGBM": joblib.load(self.bundle_dir / "in_domain/ns_hybrid_lgbm.joblib"),
            "NS-Hybrid-Ordinal": joblib.load(self.bundle_dir / "in_domain/ns_hybrid_ordinal.joblib"),
            "NS-Ridge": joblib.load(self.bundle_dir / "in_domain/ns_ridge.joblib"),
        }
        self.zero_shot_model: dict[str, Any] = joblib.load(
            self.bundle_dir / "zero_shot/ns_prompt_agnostic.joblib"
        )
        self.independent_model: dict[str, Any] = joblib.load(
            self.bundle_dir / "independent/ns_no_source_agnostic.joblib"
        )

    def _resolve_thresholds(
        self,
        model_key: str,
        prompt_name: str | None,
        calibration_mode: str,
    ) -> list[float]:
        cal_cfg = self.thresholds[model_key][calibration_mode]
        if cal_cfg["type"] == "prompt_aware" and prompt_name is not None:
            th = cal_cfg["per_prompt"].get(prompt_name, cal_cfg["global_thresholds"])
        else:
            th = cal_cfg["global_thresholds"]
        return [float(x) for x in th]

    def _calibrate(
        self,
        model_key: str,
        raw_score: float,
        prompt_name: str | None,
        calibration_mode: str,
    ) -> int:
        th = self._resolve_thresholds(model_key, prompt_name, calibration_mode)
        return int(apply_thresholds(np.array([raw_score]), th)[0])

    def _build_rubric_summary(
        self,
        holistic_score: int,
        mode: str,
        disc_row: dict[str, float],
        surf_row: dict[str, float],
        src_row: dict[str, float],
    ) -> dict[str, Any]:
        level_desc = str(self.rubric.get("levels", {}).get(str(holistic_score), ""))
        official_facets: list[dict[str, str]] = list(self.rubric.get("official_five_facets", []))
        if not official_facets:
            official_facets = [
                {"id": "point_of_view_and_critical_thinking", "label_vi": "Quan điểm & Tư duy phản biện", "label_en": "Point of view & Critical thinking"},
                {"id": "source_evidence_and_reasoning", "label_vi": "Bằng chứng nguồn & Lý lẽ", "label_en": "Source evidence & Reasoning"},
                {"id": "organization_and_coherence", "label_vi": "Tổ chức & Tính mạch lạc", "label_en": "Organization & Coherence"},
                {"id": "language_facility_and_style", "label_vi": "Năng lực ngôn ngữ & Phong cách diễn đạt", "label_en": "Language facility & Style"},
                {"id": "grammar_usage_and_mechanics", "label_vi": "Ngữ pháp, Cách dùng từ & Quy chuẩn viết", "label_en": "Grammar, Usage & Mechanics"},
            ]

        p_eff = disc_row.get("eff_overall_p_eff", 0.0)
        p_pos = disc_row.get("eff_mean_p_eff_position", 0.0)
        has_cc_reb = disc_row.get("role_has_counterclaim_rebuttal", 0.0) >= 0.5
        ev_eff = disc_row.get("eff_mean_p_eff_evidence", 0.0)
        non_copy_ev = disc_row.get("non_copied_effective_evidence_frac", ev_eff)
        cov15 = src_row.get("src_para_coverage_15", 0.0)
        copy6 = src_row.get("copy6_ratio", 0.0)
        para_cnt = int(round(surf_row.get("para_count", 0.0)))
        role_ent = disc_row.get("role_entropy", 0.0)
        ttr = surf_row.get("root_ttr", 0.0)
        mean_slen = surf_row.get("mean_sent_len", 0.0)
        non_copy_wc = int(round(surf_row.get("non_copied_word_count", surf_row.get("computed_word_count", 0.0))))

        facet_details: dict[str, tuple[str, str]] = {
            "point_of_view_and_critical_thinking": (
                f"Eff(Position)={p_pos:.0%}, {'có' if has_cc_reb else 'chưa có'} phản đề–phản bác",
                "Thể hiện lập trường và tư duy phản biện qua các đoạn Claim / Counterclaim / Rebuttal.",
            ),
            "source_evidence_and_reasoning": (
                (
                    f"Evidence Effective={ev_eff:.0%}, Phủ nguồn={cov15:.0%}, Chép={copy6:.1%}"
                    if mode != "independent_no_source"
                    else f"Evidence Effective={ev_eff:.0%}, Tỷ lệ diễn giải={non_copy_ev:.0%}"
                ),
                (
                    "Đánh giá mức độ dùng bằng chứng từ văn bản nguồn bằng diễn giải thay vì chép nguyên văn."
                    if mode != "independent_no_source"
                    else "Chế độ tự do (không nguồn): đánh giá chất lượng bằng chứng và lý lẽ nội tại."
                ),
            ),
            "organization_and_coherence": (
                f"{para_cnt} đoạn văn, Cân đối vai trò={role_ent:.2f}",
                "Tổ chức bố cục đoạn văn và sự liền mạch giữa mở dẫn, luận điểm, bằng chứng và kết luận.",
            ),
            "language_facility_and_style": (
                f"Root-TTR={ttr:.2f}, TB={mean_slen:.1f} từ/câu",
                "Độ đa dạng từ vựng tự viết và sự linh hoạt cấu trúc câu.",
            ),
            "grammar_usage_and_mechanics": (
                f"Tổng thể Effective={p_eff:.0%}, {non_copy_wc} từ tự viết",
                "Chỉ báo gián tiếp từ độ rõ ràng cấu trúc câu & chất lượng diễn đạt (giữ nguyên chính tả gốc).",
            ),
        }

        facets_out = []
        for f in official_facets:
            fid = f["id"]
            signal_str, summary_str = facet_details.get(fid, ("—", ""))
            facets_out.append(
                {
                    "id": fid,
                    "label_vi": f["label_vi"],
                    "label_en": f["label_en"],
                    "indicator": signal_str,
                    "summary_vi": summary_str,
                }
            )

        return {
            "holistic_level_text": level_desc,
            "facets": facets_out,
            "note_vi": "Thang Holistic 1–6 trong ASAP 2.0 là chuẩn điểm duy nhất có nhãn thật; 5 khía cạnh là chỉ báo diễn giải trung gian từ Span Miner & Source-Fidelity.",
        }

    def score_essay(
        self,
        essay_text: str,
        source_text: str | None = None,
        prompt_name: str | None = None,
        assignment: str | None = None,
        calibration_mode: str = "MeanPreserving",
        top_k_explanations: int = 8,
        essay_id: str | None = None,
        mode_override: str | None = None,
        miner_mode: str = "fast_1fold",
    ) -> dict[str, Any]:
        """Score one essay in in_domain, zero_shot_new_prompt, or independent_no_source mode."""
        t_total_start = time.perf_counter()
        cleaned_essay = essay_text.rstrip()
        if not cleaned_essay.strip():
            raise ValueError("Essay text must not be empty.")

        is_asap_prompt = prompt_name is not None and prompt_name in self.source_texts
        has_custom_source = bool(source_text and source_text.strip())

        if mode_override is not None:
            if mode_override == "in_domain":
                if not is_asap_prompt:
                    raise ValueError(f"Unknown ASAP prompt for in_domain mode: {prompt_name!r}")
                mode = "in_domain"
                active_prompt = str(prompt_name)
                prompt_data: SourcePromptData | None = self.source_texts[active_prompt]
            elif mode_override == "zero_shot_new_prompt":
                if has_custom_source:
                    src_for_custom = str(source_text)
                    assign_for_custom = assignment or ""
                elif is_asap_prompt:
                    src_for_custom = self.source_texts[str(prompt_name)].combined_source_text
                    assign_for_custom = assignment or self.source_texts[str(prompt_name)].assignment
                else:
                    raise ValueError("source_text is required for zero_shot_new_prompt mode.")
                mode = "zero_shot_new_prompt"
                active_prompt = prompt_name.strip() if prompt_name and prompt_name.strip() else "Custom Prompt"
                prompt_data = build_adhoc_source_prompt_data(
                    src_for_custom, prompt_name=active_prompt, assignment=assign_for_custom
                )
            elif mode_override == "independent_no_source":
                mode = "independent_no_source"
                active_prompt = prompt_name.strip() if prompt_name and prompt_name.strip() else "Independent"
                prompt_data = None
            else:
                raise ValueError(f"Unsupported mode_override: {mode_override!r}")
        elif is_asap_prompt and not has_custom_source:
            mode = "in_domain"
            active_prompt = str(prompt_name)
            prompt_data = self.source_texts[active_prompt]
        elif has_custom_source:
            mode = "zero_shot_new_prompt"
            active_prompt = prompt_name.strip() if prompt_name and prompt_name.strip() else "Custom Prompt"
            prompt_data = build_adhoc_source_prompt_data(
                str(source_text), prompt_name=active_prompt, assignment=assignment or ""
            )
        else:
            mode = "independent_no_source"
            active_prompt = prompt_name.strip() if prompt_name and prompt_name.strip() else "Independent"
            prompt_data = None

        # 1. Run Span Miner
        t_miner_start = time.perf_counter()
        if hasattr(self.miner, "predict_mode"):
            miner_pred = self.miner.predict_mode(
                cleaned_essay, miner_mode=miner_mode, essay_id=essay_id
            )
        else:
            miner_pred = self.miner.predict(cleaned_essay, essay_id=essay_id)
        miner_ms = (time.perf_counter() - t_miner_start) * 1000.0
        eid_key = essay_id or "single_essay"
        essay_df = pd.DataFrame(
            [{"essay_id": eid_key, "prompt_name": active_prompt, "full_text": cleaned_essay}]
        )
        token_agg_row = {"essay_id": eid_key, **miner_pred.essay_agg}
        token_agg_df = pd.DataFrame([token_agg_row])
        sent_rows = [{"essay_id": eid_key, **s} for s in miner_pred.sentence_probs]
        sent_probs_df = (
            pd.DataFrame(sent_rows)
            if sent_rows
            else pd.DataFrame(
                columns=["essay_id", "sent_idx", "p_role_evidence", "p_eff_effective", "p_eff_ineffective"]
            )
        )

        # 2. Extract Surface, Source-Fidelity, and Discourse features
        t_feat_start = time.perf_counter()
        if prompt_data is not None:
            local_source_map = {active_prompt: prompt_data}
            src_df = extract_source_fidelity_features(essay_df, local_source_map)
            surf_df = extract_essay_surface_features(essay_df, copy6_ratios=src_df["copy6_ratio"])
            disc_df, role_cols, eff_cols = assemble_discourse_features(
                essay_df, token_agg_df, sent_probs_df, local_source_map
            )
            source_analysis = extract_verbatim_copy_spans_and_coverage(cleaned_essay, prompt_data)
            src_row_dict: dict[str, float] = {
                str(k): round(float(v), 4) for k, v in src_df.iloc[0].to_dict().items()
            }
            source_analysis["metrics"] = src_row_dict

            sents = split_sentences(cleaned_essay)
            p_idx = build_prompt_source_index(prompt_data)
            sent_copy = sentence_copy6_ratios(cleaned_essay, p_idx.src_6grams)
        else:
            surf_df = extract_essay_surface_features(essay_df, copy6_ratios=None)
            disc_df, role_cols, eff_cols = assemble_discourse_features(
                essay_df, token_agg_df, None, {}
            )
            src_df = pd.DataFrame(index=essay_df.index)
            src_row_dict = {}
            source_analysis = {
                "verbatim_copy_spans": [],
                "paragraph_coverage": [],
                "n_paragraphs_total": 0,
                "n_paragraphs_covered": 0,
                "metrics": {},
            }
            sents = split_sentences(cleaned_essay)
            sent_copy = [0.0] * len(sents)
        features_ms = (time.perf_counter() - t_feat_start) * 1000.0

        # 3. Score + TreeSHAP Contributions
        t_scorer_start = time.perf_counter()
        texts_s = pd.Series([cleaned_essay])
        prompts_s = pd.Series([active_prompt])
        component_scores: dict[str, float] = {}

        if mode == "in_domain":
            ss_df = pd.concat([src_df, surf_df], axis=1)
            full_df = pd.concat([ss_df, disc_df[role_cols + eff_cols]], axis=1)
            for mname, bobj in self.in_domain_models.items():
                in_df = ss_df if mname == "S0-Source-LGBM" else full_df
                pred_val = float(
                    predict_from_bundle_artifact(bobj, in_df, texts=texts_s, prompts=prompts_s)[0]
                )
                component_scores[mname] = pred_val
            raw_score = sum(self.blend_weights[k] * component_scores[k] for k in self.blend_weights)
            active_scorer = f"NS-Blend [{calibration_mode}]"
            used_thresholds = self._resolve_thresholds("NS-Blend", active_prompt, calibration_mode)
            holistic_score = int(apply_thresholds(np.array([raw_score]), used_thresholds)[0])
            contrib_raw = compute_lgbm_tree_contributions(
                self.in_domain_models["NS-Pure"], full_df, cleaned_essay, prompt_name=active_prompt
            )
        elif mode == "zero_shot_new_prompt":
            ss_df = pd.concat([src_df, surf_df], axis=1)
            full_df = pd.concat([ss_df, disc_df[role_cols + eff_cols]], axis=1)
            raw_score = float(predict_from_bundle_artifact(self.zero_shot_model, full_df)[0])
            component_scores["NS-PromptAgnostic"] = raw_score
            active_scorer = f"NS-PromptAgnostic [{calibration_mode}]"
            used_thresholds = self._resolve_thresholds("NS-PromptAgnostic", None, calibration_mode)
            holistic_score = int(apply_thresholds(np.array([raw_score]), used_thresholds)[0])
            contrib_raw = compute_lgbm_tree_contributions(
                self.zero_shot_model, full_df, cleaned_essay, prompt_name=None
            )
        else:
            indep_disc_cols = [
                c
                for c in (role_cols + eff_cols)
                if c not in {
                    "non_copied_effective_evidence_frac",
                    "copied_evidence_frac",
                    "non_copied_eff_evidence_score",
                }
            ]
            indep_surf_cols = [c for c in surf_df.columns if c != "non_copied_unique_word_count"]
            full_df = pd.concat([surf_df[indep_surf_cols], disc_df[indep_disc_cols]], axis=1)
            raw_score = float(predict_from_bundle_artifact(self.independent_model, full_df)[0])
            component_scores["NS-NoSource-Agnostic"] = raw_score
            active_scorer = f"NS-NoSource-Agnostic [{calibration_mode}]"
            used_thresholds = self._resolve_thresholds("NS-NoSource-Agnostic", None, calibration_mode)
            holistic_score = int(apply_thresholds(np.array([raw_score]), used_thresholds)[0])
            contrib_raw = compute_lgbm_tree_contributions(
                self.independent_model, full_df, cleaned_essay, prompt_name=None
            )
        scorer_ms = (time.perf_counter() - t_scorer_start) * 1000.0

        # Confidence relative to nearest grading boundary
        nearest_b = min(used_thresholds, key=lambda b: abs(b - raw_score))
        margin = abs(raw_score - nearest_b)
        conf_level = "Cao" if margin >= 0.25 else ("Trung bình" if margin >= 0.12 else "Sát ngưỡng")

        disc_row = {str(k): float(v) for k, v in disc_df.iloc[0].to_dict().items()}
        surf_row = {str(k): float(v) for k, v in surf_df.iloc[0].to_dict().items()}
        role_summary = {
            "overall_p_effective": round(disc_row.get("eff_overall_p_eff", 0.0), 4),
            "overall_p_adequate": round(disc_row.get("eff_overall_p_adeq", 0.0), 4),
            "overall_p_ineffective": round(disc_row.get("eff_overall_p_ineff", 0.0), 4),
            "has_counterclaim_rebuttal": bool(disc_row.get("role_has_counterclaim_rebuttal", 0.0) >= 0.5),
            "total_spans": int(round(disc_row.get("role_total_spans", 0.0))),
            "roles": [
                {
                    "role": rname,
                    "slug": ROLE_SLUG_MAP[rname],
                    "label_vi": _ROLE_NAMES_VI[ROLE_SLUG_MAP[rname]],
                    "span_count": int(round(disc_row.get(f"role_span_count_{ROLE_SLUG_MAP[rname]}", 0.0))),
                    "token_frac": round(disc_row.get(f"role_frac_{ROLE_SLUG_MAP[rname]}", 0.0), 4),
                    "mean_p_eff": round(disc_row.get(f"eff_mean_p_eff_{ROLE_SLUG_MAP[rname]}", 0.0), 4),
                }
                for rname in ROLE_NAMES
            ],
        }
        rubric_summary = self._build_rubric_summary(
            holistic_score, mode, disc_row, surf_row, src_row_dict
        )

        # 4. Format UI explanations & sentence analysis
        top_explanations = []
        sorted_c = sorted(contrib_raw.items(), key=lambda kv: abs(kv[1]), reverse=True)
        for fname, cval in sorted_c:
            if fname == "prompt_cat":
                continue
            fval = float(full_df.iloc[0][fname]) if fname in full_df.columns else 0.0
            top_explanations.append(
                {
                    "feature": fname,
                    "label_vi": FEATURE_LABELS_VI.get(fname, fname),
                    "value": round(fval, 4),
                    "contribution": round(float(cval), 4),
                    "direction": "positive" if cval >= 0.0 else "negative",
                }
            )
            if len(top_explanations) >= top_k_explanations:
                break

        sentence_analysis = []
        for idx_s, sent_txt in enumerate(sents):
            sp = miner_pred.sentence_probs[idx_s] if idx_s < len(miner_pred.sentence_probs) else {}
            sentence_analysis.append(
                {
                    "sent_idx": idx_s,
                    "text": sent_txt,
                    "p_role_evidence": round(float(sp.get("p_role_evidence", 0.0)), 4),
                    "p_eff_effective": round(float(sp.get("p_eff_effective", 0.0)), 4),
                    "p_eff_ineffective": round(float(sp.get("p_eff_ineffective", 0.0)), 4),
                    "copy6_ratio": round(float(sent_copy[idx_s] if idx_s < len(sent_copy) else 0.0), 4),
                }
            )

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        return {
            "mode": mode,
            "active_scorer": active_scorer,
            "miner_mode": miner_mode,
            "prompt_name": active_prompt,
            "calibration_mode": calibration_mode,
            "holistic_score": holistic_score,
            "raw_score": round(float(raw_score), 4),
            "thresholds": [round(float(x), 4) for x in used_thresholds],
            "confidence": {
                "level": conf_level,
                "margin_to_boundary": round(float(margin), 4),
                "nearest_boundary": round(float(nearest_b), 4),
            },
            "component_scores": {k: round(float(v), 4) for k, v in component_scores.items()},
            "word_count": int(surf_df.iloc[0]["computed_word_count"]),
            "argument_spans": [
                {
                    "char_start": sp.char_start,
                    "char_end": sp.char_end,
                    "text": sp.text,
                    "role": sp.role,
                    "effectiveness": sp.effectiveness,
                    "p_ineffective": sp.p_ineffective,
                    "p_adequate": sp.p_adequate,
                    "p_effective": sp.p_effective,
                }
                for sp in miner_pred.spans
            ],
            "role_summary": role_summary,
            "rubric_summary": rubric_summary,
            "sentence_analysis": sentence_analysis,
            "source_analysis": source_analysis,
            "top_explanations": top_explanations,
            "timing_ms": {
                "miner_ms": round(miner_ms, 1),
                "features_ms": round(features_ms, 1),
                "scorer_ms": round(scorer_ms, 1),
                "total_ms": round(total_ms, 1),
            },
            "bundle_version": self.manifest.get("bundle_version", "v2"),
        }
