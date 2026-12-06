"""Self-contained Colab GPU script for Dual-Head Span Effectiveness Miner (BIO-15 + Eff-3).

Runs standalone via `colab exec -s <name> -f scripts/colab/train_span_miner.py` (no local package imports).
Auto-adapts to L4 (bf16, bs=4, ga=4) or Tesla T4 (fp16, bs=2, ga=8).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, log_loss
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROLE_NAMES = (
    "Lead",
    "Position",
    "Claim",
    "Counterclaim",
    "Rebuttal",
    "Evidence",
    "Concluding Statement",
)
ROLE_SLUGS = {
    "Lead": "lead",
    "Position": "position",
    "Claim": "claim",
    "Counterclaim": "counterclaim",
    "Rebuttal": "rebuttal",
    "Evidence": "evidence",
    "Concluding Statement": "concluding_statement",
}
ROLE_TO_BASE_ID = {name: i + 1 for i, name in enumerate(ROLE_NAMES)}

# BIO-15 label space: 0=O, 1..7=B-{role}, 8..14=I-{role}
BIO_LABELS = (
    ["O"] + [f"B-{r}" for r in ROLE_NAMES] + [f"I-{r}" for r in ROLE_NAMES]
)
BIO_B_IDS = {r: 1 + i for i, r in enumerate(ROLE_NAMES)}
BIO_I_IDS = {r: 8 + i for i, r in enumerate(ROLE_NAMES)}
BIO_TO_BASE_ROLE = [0] + list(range(1, 8)) + list(range(1, 8))

EFF_NAMES = ("Ineffective", "Adequate", "Effective")
EFF_TO_ID = {name: i for i, name in enumerate(EFF_NAMES)}

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_sentence_char_spans(text: str) -> list[tuple[int, int]]:
    """Return character spans (start, end) matching local split_sentences() boundaries."""
    stripped = text.strip()
    if not stripped:
        return [(0, len(text))]
    offset = text.find(stripped)
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _SENT_SPLIT_RE.finditer(stripped):
        seg = stripped[pos : m.start()].strip()
        if seg:
            local_s = stripped.find(seg, pos)
            spans.append((offset + local_s, offset + local_s + len(seg)))
        pos = m.end()
    tail = stripped[pos:].strip()
    if tail:
        local_s = stripped.find(tail, pos)
        spans.append((offset + local_s, offset + local_s + len(tail)))
    return spans if spans else [(0, len(text))]


def encode_essay_windows(
    tokenizer: Any,
    text: str,
    max_len: int,
    stride: int,
    spans: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Tokenize essay into 1 or more overlapping windows with BIO-15 + Eff-3 alignment."""
    enc = tokenizer(
        text,
        truncation=False,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    all_ids: list[int] = enc["input_ids"]
    all_offsets: list[tuple[int, int]] = enc["offset_mapping"]
    n_tok = len(all_ids)

    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    content_max = max_len - 2

    if spans is not None:
        role_full = [0] * n_tok
        eff_full = [-100] * n_tok
        for sp in spans:
            s_char = int(sp["start"])
            e_char = int(sp["end"])
            rname = str(sp["role"])
            ename = str(sp.get("eff", ""))
            if rname not in BIO_B_IDS:
                continue
            b_id = BIO_B_IDS[rname]
            i_id = BIO_I_IDS[rname]
            e_id = EFF_TO_ID.get(ename, -100)
            first_tok = True
            for ti, (ts, te) in enumerate(all_offsets):
                if te <= ts:
                    continue
                if te <= s_char or ts >= e_char:
                    continue
                overlap = min(te, e_char) - max(ts, s_char)
                tok_len = max(te - ts, 1)
                if overlap / tok_len >= 0.5 or (ts >= s_char and te <= e_char):
                    role_full[ti] = b_id if first_tok else i_id
                    if e_id != -100:
                        eff_full[ti] = e_id
                    first_tok = False
    else:
        role_full = []
        eff_full = []

    windows: list[dict[str, Any]] = []
    if n_tok == 0:
        windows.append(
            {
                "input_ids": [cls_id, sep_id],
                "attention_mask": [1, 1],
                "offsets": [(0, 0), (0, 0)],
                "tok_start": 0,
                "role_labels": [-100, -100],
                "eff_labels": [-100, -100],
            }
        )
        return windows

    step = max(1, content_max - stride) if stride > 0 else content_max
    start = 0
    while start < n_tok:
        end = min(n_tok, start + content_max)
        w_ids = [cls_id] + all_ids[start:end] + [sep_id]
        w_attn = [1] * len(w_ids)
        w_off = [(0, 0)] + all_offsets[start:end] + [(0, 0)]
        if spans is not None:
            w_role = [-100] + role_full[start:end] + [-100]
            w_eff = [-100] + eff_full[start:end] + [-100]
        else:
            w_role = []
            w_eff = []
        windows.append(
            {
                "input_ids": w_ids,
                "attention_mask": w_attn,
                "offsets": w_off,
                "tok_start": start,
                "role_labels": w_role,
                "eff_labels": w_eff,
            }
        )
        if end >= n_tok:
            break
        start += step
    return windows


class SpanWindowDataset(Dataset):
    """Dataset of tokenized essay windows."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


class LengthBucketSampler(Sampler[list[int]]):
    """Randomly permute length-sorted buckets to minimize padding overhead on T4."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        indices = np.arange(len(self.lengths))
        noisy_lens = np.array(self.lengths, dtype=float) + rng.uniform(-16.0, 16.0, size=len(self.lengths))
        sorted_idx = indices[np.argsort(noisy_lens)]
        batches = [
            sorted_idx[i : i + self.batch_size].tolist()
            for i in range(0, len(sorted_idx), self.batch_size)
        ]
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_collate_fn(pad_id: int, with_labels: bool):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_l), dtype=torch.long)
        for i, item in enumerate(batch):
            l_i = len(item["input_ids"])
            input_ids[i, :l_i] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :l_i] = torch.tensor(item["attention_mask"], dtype=torch.long)
        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if with_labels:
            role_labels = torch.full((bs, max_l), -100, dtype=torch.long)
            eff_labels = torch.full((bs, max_l), -100, dtype=torch.long)
            for i, item in enumerate(batch):
                l_i = len(item["input_ids"])
                role_labels[i, :l_i] = torch.tensor(item["role_labels"], dtype=torch.long)
                eff_labels[i, :l_i] = torch.tensor(item["eff_labels"], dtype=torch.long)
            out["role_labels"] = role_labels
            out["eff_labels"] = eff_labels
        return out

    return collate


class DualHeadSpanMiner(nn.Module):
    """DeBERTa-v3-base with parallel BIO-15 role head and Eff-3 effectiveness head."""

    def __init__(self, model_name: str, dropout_p: float = 0.1) -> None:
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name)
        cfg.attention_probs_dropout_prob = dropout_p
        cfg.hidden_dropout_prob = dropout_p
        self.backbone = AutoModel.from_pretrained(model_name, config=cfg)
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        hidden = int(cfg.hidden_size)
        self.dropout = nn.Dropout(dropout_p)
        self.role_head = nn.Linear(hidden, len(BIO_LABELS))
        self.eff_head = nn.Linear(hidden, len(EFF_NAMES))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = self.dropout(out.last_hidden_state)
        return self.role_head(h), self.eff_head(h)


def focal_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Class-weighted focal loss in float32 with ignore_index=-100."""
    logits_f = logits.float().view(-1, logits.size(-1))
    targets_f = targets.view(-1)
    valid = targets_f != -100
    if int(valid.sum()) == 0:
        return logits_f.sum() * 0.0
    l_val = logits_f[valid]
    t_val = targets_f[valid]
    log_probs = F.log_softmax(l_val, dim=-1)
    probs = log_probs.exp()
    pt = probs.gather(1, t_val.unsqueeze(1)).squeeze(1)
    log_pt = log_probs.gather(1, t_val.unsqueeze(1)).squeeze(1)
    w = class_weights.to(l_val.device)[t_val]
    loss = -w * ((1.0 - pt) ** gamma) * log_pt
    return loss.mean()


@torch.no_grad()
def predict_essay_token_probs(
    model: DualHeadSpanMiner,
    tokenizer: Any,
    essays_df: pd.DataFrame,
    max_len: int,
    stride: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, dict[str, Any]]:
    """Run sliding-window inference once per essay, averaging overlapping window logits."""
    model.eval()
    all_windows: list[dict[str, Any]] = []
    essay_meta: dict[str, dict[str, Any]] = {}

    for row in essays_df[["essay_id", "full_text"]].itertuples(index=False):
        eid = str(row.essay_id)
        text = str(row.full_text)
        enc = tokenizer(
            text, truncation=False, return_offsets_mapping=True, add_special_tokens=False
        )
        n_tok = len(enc["input_ids"])
        essay_meta[eid] = {
            "text": text,
            "offsets": enc["offset_mapping"],
            "n_tok": n_tok,
            "role_logits_sum": np.zeros((max(n_tok, 1), len(BIO_LABELS)), dtype=np.float32),
            "eff_logits_sum": np.zeros((max(n_tok, 1), len(EFF_NAMES)), dtype=np.float32),
            "counts": np.zeros(max(n_tok, 1), dtype=np.float32),
        }
        wins = encode_essay_windows(tokenizer, text, max_len=max_len, stride=stride, spans=None)
        for w in wins:
            w["essay_id"] = eid
            all_windows.append(w)

    # Sort windows by length for fast batched inference
    order = np.argsort([len(w["input_ids"]) for w in all_windows])
    pad_id = int(tokenizer.pad_token_id or 0)
    collate = make_collate_fn(pad_id, with_labels=False)

    for pos in range(0, len(order), batch_size):
        idxs = order[pos : pos + batch_size]
        batch_items = [all_windows[int(i)] for i in idxs]
        batch_t = collate(batch_items)
        input_ids = batch_t["input_ids"].to(device, non_blocking=True)
        attention_mask = batch_t["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            r_logits, e_logits = model(input_ids, attention_mask)
        r_np = r_logits.float().cpu().numpy()
        e_np = e_logits.float().cpu().numpy()

        for b_i, item in enumerate(batch_items):
            meta = essay_meta[item["essay_id"]]
            n_tok = meta["n_tok"]
            if n_tok == 0:
                continue
            tok_start = int(item["tok_start"])
            content_len = len(item["input_ids"]) - 2
            end_tok = min(n_tok, tok_start + content_len)
            span_len = end_tok - tok_start
            meta["role_logits_sum"][tok_start:end_tok] += r_np[b_i, 1 : 1 + span_len]
            meta["eff_logits_sum"][tok_start:end_tok] += e_np[b_i, 1 : 1 + span_len]
            meta["counts"][tok_start:end_tok] += 1.0

    results: dict[str, dict[str, Any]] = {}
    for eid, meta in essay_meta.items():
        cnt = np.maximum(meta["counts"][:, None], 1.0)
        r_logits = meta["role_logits_sum"] / cnt
        e_logits = meta["eff_logits_sum"] / cnt
        # Softmax
        r_exp = np.exp(r_logits - r_logits.max(axis=1, keepdims=True))
        r_probs = r_exp / r_exp.sum(axis=1, keepdims=True)
        e_exp = np.exp(e_logits - e_logits.max(axis=1, keepdims=True))
        e_probs = e_exp / e_exp.sum(axis=1, keepdims=True)
        results[eid] = {
            "text": meta["text"],
            "offsets": meta["offsets"],
            "n_tok": meta["n_tok"],
            "role_probs_bio": r_probs,
            "eff_probs": e_probs,
        }
    return results


def evaluate_gold_spans(
    preds: dict[str, dict[str, Any]],
    gold_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate BIO-15 + Eff-3 predictions pooled over gold PERSUADE spans."""
    y_role_true: list[int] = []
    y_role_pred: list[int] = []
    y_eff_true: list[int] = []
    y_eff_pred: list[int] = []
    y_eff_probs: list[np.ndarray] = []

    for row in gold_df[["essay_id", "spans_json"]].itertuples(index=False):
        eid = str(row.essay_id)
        p = preds.get(eid)
        if p is None or p["n_tok"] == 0:
            continue
        offsets = p["offsets"]
        r_bio = p["role_probs_bio"]
        e_probs = p["eff_probs"]
        # Collapse BIO-15 into 8 base classes (0=O, 1..7=ROLE_NAMES)
        r_base = np.zeros((r_bio.shape[0], 8), dtype=np.float32)
        r_base[:, 0] = r_bio[:, 0]
        for idx_r in range(7):
            r_base[:, 1 + idx_r] = r_bio[:, 1 + idx_r] + r_bio[:, 8 + idx_r]

        for sp in json.loads(str(row.spans_json)):
            rname = str(sp["role"])
            if rname not in ROLE_TO_BASE_ID:
                continue
            s_c, e_c = int(sp["start"]), int(sp["end"])
            tok_idxs = [
                ti for ti, (ts, te) in enumerate(offsets) if te > ts and not (te <= s_c or ts >= e_c)
            ]
            if not tok_idxs:
                continue
            avg_r = r_base[tok_idxs].mean(axis=0)
            y_role_true.append(ROLE_TO_BASE_ID[rname])
            y_role_pred.append(int(np.argmax(avg_r[1:]) + 1))

            ename = str(sp.get("eff", ""))
            if ename in EFF_TO_ID:
                avg_e = e_probs[tok_idxs].mean(axis=0)
                avg_e = avg_e / max(float(avg_e.sum()), 1e-8)
                y_eff_true.append(EFF_TO_ID[ename])
                y_eff_pred.append(int(np.argmax(avg_e)))
                y_eff_probs.append(avg_e)

    role_f1 = float(f1_score(y_role_true, y_role_pred, labels=list(range(1, 8)), average="macro"))
    eff_per_cls = f1_score(y_eff_true, y_eff_pred, labels=[0, 1, 2], average=None, zero_division=0.0)
    eff_macro = float(np.mean(eff_per_cls))
    eff_ll = float(log_loss(y_eff_true, np.vstack(y_eff_probs), labels=[0, 1, 2]))
    return {
        "n_gold_role_spans": len(y_role_true),
        "n_gold_eff_spans": len(y_eff_true),
        "role_macro_f1": role_f1,
        "eff_macro_f1": eff_macro,
        "eff_ineffective_f1": float(eff_per_cls[0]),
        "eff_adequate_f1": float(eff_per_cls[1]),
        "eff_effective_f1": float(eff_per_cls[2]),
        "eff_logloss": eff_ll,
    }


def aggregate_predictions_to_tables(
    preds: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert token-level predictions to compact essay-level & sentence-level tables."""
    essay_rows: list[dict[str, float | str]] = []
    sent_rows: list[dict[str, float | int | str]] = []

    for eid, p in preds.items():
        n_tok = p["n_tok"]
        text = p["text"]
        offsets = p["offsets"]
        r_bio = p["role_probs_bio"]
        e_probs = p["eff_probs"]

        if n_tok == 0:
            essay_rows.append({"essay_id": eid})
            continue

        bio_pred = np.argmax(r_bio, axis=1)
        base_pred = np.array([BIO_TO_BASE_ROLE[int(b)] for b in bio_pred], dtype=int)

        # Collapsed 8-class probabilities (0=O, 1..7=ROLE_NAMES)
        r_base = np.zeros((n_tok, 8), dtype=np.float32)
        r_base[:, 0] = r_bio[:, 0]
        for idx_r in range(7):
            r_base[:, 1 + idx_r] = r_bio[:, 1 + idx_r] + r_bio[:, 8 + idx_r]

        # Extract contiguous predicted spans per base role
        spans_by_role: dict[str, list[int]] = {r: [] for r in ROLE_NAMES}
        transitions = 0
        prev_r = int(base_pred[0])
        cur_r = int(base_pred[0])
        cur_len = 1
        for i in range(1, n_tok):
            r_i = int(base_pred[i])
            b_i = int(bio_pred[i])
            if r_i != prev_r and r_i != 0 and prev_r != 0:
                transitions += 1
            if r_i != 0:
                prev_r = r_i
            is_new_b = (1 <= b_i <= 7) or (r_i != cur_r)
            if is_new_b:
                if cur_r > 0:
                    spans_by_role[ROLE_NAMES[cur_r - 1]].append(cur_len)
                cur_r = r_i
                cur_len = 1
            else:
                cur_len += 1
        if cur_r > 0:
            spans_by_role[ROLE_NAMES[cur_r - 1]].append(cur_len)

        row: dict[str, float | str] = {"essay_id": eid}
        total_spans = 0
        for rname in ROLE_NAMES:
            slug = ROLE_SLUGS[rname]
            rid = ROLE_TO_BASE_ID[rname]
            lens = spans_by_role[rname]
            total_spans += len(lens)
            row[f"role_span_count_{slug}"] = float(len(lens))
            row[f"role_frac_{slug}"] = float(r_base[:, rid].mean())
            row[f"role_mean_len_{slug}"] = float(np.mean(lens)) if lens else 0.0
            row[f"role_max_len_{slug}"] = float(np.max(lens)) if lens else 0.0

            # Role-conditioned Effectiveness (weighted by P(role))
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
            row[f"eff_mean_p_eff_{slug}"] = p_eff_r
            row[f"eff_max_p_eff_{slug}"] = max_eff_r
            row[f"eff_mean_p_ineff_{slug}"] = p_ineff_r
            row[f"eff_max_p_ineff_{slug}"] = max_ineff_r
            row[f"eff_net_score_{slug}"] = p_eff_r - p_ineff_r

        row["role_frac_O"] = float(r_base[:, 0].mean())
        row["role_total_spans"] = float(total_spans)
        row["role_has_counterclaim_rebuttal"] = float(
            len(spans_by_role["Counterclaim"]) > 0 and len(spans_by_role["Rebuttal"]) > 0
        )
        r_dist = np.clip(r_base[:, 1:].mean(axis=0), 1e-8, 1.0)
        r_dist = r_dist / r_dist.sum()
        row["role_entropy"] = float(-(r_dist * np.log(r_dist)).sum() / math.log(7.0))
        row["role_transition_count"] = float(transitions)
        row["role_transition_rate"] = float(transitions) / float(max(n_tok, 1))

        # Overall Effectiveness (weighted by non-O probability)
        w_arg = np.clip(1.0 - r_base[:, 0], 1e-4, 1.0)
        w_arg_sum = float(w_arg.sum())
        ov_ineff = float((w_arg * e_probs[:, 0]).sum() / w_arg_sum)
        ov_adeq = float((w_arg * e_probs[:, 1]).sum() / w_arg_sum)
        ov_eff = float((w_arg * e_probs[:, 2]).sum() / w_arg_sum)
        row["eff_overall_p_ineff"] = ov_ineff
        row["eff_overall_p_adeq"] = ov_adeq
        row["eff_overall_p_eff"] = ov_eff
        row["eff_overall_net_score"] = ov_eff - ov_ineff
        row["eff_effective_token_count"] = float((w_arg * e_probs[:, 2]).sum())
        row["eff_ineffective_token_count"] = float((w_arg * e_probs[:, 0]).sum())
        row["eff_effective_token_ratio"] = float((w_arg * e_probs[:, 2]).sum() / float(n_tok))
        row["eff_ineffective_token_ratio"] = float((w_arg * e_probs[:, 0]).sum() / float(n_tok))
        e_dist = np.clip(np.array([ov_ineff, ov_adeq, ov_eff]), 1e-8, 1.0)
        e_dist = e_dist / e_dist.sum()
        row["eff_entropy"] = float(-(e_dist * np.log(e_dist)).sum() / math.log(3.0))
        essay_rows.append(row)

        # Sentence-level summary for local Evidence x Non-Copy interaction
        evid_id = ROLE_TO_BASE_ID["Evidence"]
        for s_idx, (sc, ec) in enumerate(split_sentence_char_spans(text)):
            toks = [ti for ti, (ts, te) in enumerate(offsets) if te > ts and not (te <= sc or ts >= ec)]
            if toks:
                p_evid = float(r_base[toks, evid_id].mean())
                p_e_eff = float(e_probs[toks, 2].mean())
                p_e_ineff = float(e_probs[toks, 0].mean())
            else:
                p_evid = p_e_eff = p_e_ineff = 0.0
            sent_rows.append(
                {
                    "essay_id": eid,
                    "sent_idx": s_idx,
                    "p_role_evidence": p_evid,
                    "p_eff_effective": p_e_eff,
                    "p_eff_ineffective": p_e_ineff,
                }
            )

    return pd.DataFrame(essay_rows).fillna(0.0), pd.DataFrame(sent_rows)


def main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    stage1_pretrain = os.environ.get("STAGE1_PRETRAIN", "0").strip() == "1"
    fold = int(os.environ.get("FOLD", "0"))
    default_epochs = "2" if stage1_pretrain else "3"
    epochs = int(os.environ.get("EPOCHS", default_epochs))
    seed = int(os.environ.get("SEED", "42")) + (0 if stage1_pretrain else fold)
    max_len = int(os.environ.get("MAX_LEN", "1024"))
    stride = int(os.environ.get("STRIDE", "512"))
    model_name = os.environ.get("MODEL_NAME", "microsoft/deberta-v3-base")
    data_dir = Path(os.environ.get("DATA_DIR", "/content/work"))
    out_dir = Path(os.environ.get("OUT_DIR", "/content/work/out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    pretrain_ckpt = os.environ.get("PRETRAIN_CKPT", "").strip()

    seed_everything(seed)
    assert torch.cuda.is_available(), "CUDA GPU is required on Colab!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())

    if bf16_ok and total_vram_gb >= 20.0:
        amp_dtype = torch.bfloat16
        use_scaler = False
        batch_size = int(os.environ.get("BATCH_SIZE", "4"))
        grad_accum = int(os.environ.get("GRAD_ACCUM", "4"))
    else:
        amp_dtype = torch.float16
        use_scaler = True
        batch_size = int(os.environ.get("BATCH_SIZE", "2"))
        grad_accum = int(os.environ.get("GRAD_ACCUM", "8"))

    infer_batch_size = int(os.environ.get("INFER_BATCH_SIZE", "8"))
    mode_tag = "STAGE1-INDEP" if stage1_pretrain else f"FOLD-{fold}"
    print(
        f"[Hardware] GPU={gpu_name} ({total_vram_gb:.2f} GB) | bf16={bf16_ok} | "
        f"amp={amp_dtype} | bs={batch_size} x ga={grad_accum} | mode={mode_tag}"
    )

    if stage1_pretrain:
        indep_path = data_dir / "persuade_indep_min.parquet"
        if not indep_path.exists():
            indep_path = data_dir / "persuade_independent_spans.parquet"
        indep_df = pd.read_parquet(indep_path)
        if "essay_id" not in indep_df.columns and "persuade_id" in indep_df.columns:
            indep_df = indep_df.rename(columns={"persuade_id": "essay_id"})
        indep_df = indep_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n_val = max(200, int(0.05 * len(indep_df)))
        va_spans_df = indep_df.iloc[:n_val].reset_index(drop=True)
        tr_spans_df = indep_df.iloc[n_val:].reset_index(drop=True)
        asap_val = None
        va_all_asap_df = None
        print(f"[Data Stage-1] span_train={len(tr_spans_df)} | span_val={len(va_spans_df)}")
    else:
        tr_path = data_dir / "asap_train_min.parquet"
        if not tr_path.exists():
            tr_path = data_dir / "asap_train_folds.parquet"
        va_path = data_dir / "asap_val_min.parquet"
        if not va_path.exists():
            va_path = data_dir / "asap_public_val.parquet"
        sp_path = data_dir / "persuade_spans_min.parquet"
        if not sp_path.exists():
            sp_path = data_dir / "persuade_train_spans.parquet"

        asap_train = pd.read_parquet(tr_path)
        asap_val = pd.read_parquet(va_path)
        persuade_train = pd.read_parquet(sp_path)
        if "full_text" not in persuade_train.columns:
            persuade_train = persuade_train.merge(
                asap_train[["essay_id", "full_text"]], on="essay_id", how="left"
            )

        tr_spans_df = persuade_train[persuade_train["fold"] != fold].reset_index(drop=True)
        va_spans_df = persuade_train[persuade_train["fold"] == fold].reset_index(drop=True)
        va_all_asap_df = asap_train[asap_train["fold"] == fold].reset_index(drop=True)
        print(
            f"[Data] span_train={len(tr_spans_df)} | span_val={len(va_spans_df)} | "
            f"oof_all_asap={len(va_all_asap_df)} | public_val={len(asap_val)}"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 0)

    t0 = time.time()
    train_windows: list[dict[str, Any]] = []
    eff_tok_counts = np.zeros(len(EFF_NAMES), dtype=np.float64)
    for row in tr_spans_df[["full_text", "spans_json"]].itertuples(index=False):
        spans = json.loads(str(row.spans_json))
        wins = encode_essay_windows(tokenizer, str(row.full_text), max_len=max_len, stride=stride, spans=spans)
        for w in wins:
            train_windows.append(w)
            for eid_tok in w["eff_labels"]:
                if 0 <= eid_tok < len(EFF_NAMES):
                    eff_tok_counts[eid_tok] += 1.0

    # Inverse-sqrt class weights normalized to mean 1.0
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eff_tok_counts, 1.0))
    class_weights = torch.tensor(inv_sqrt / inv_sqrt.mean(), dtype=torch.float32)
    print(f"[Eff token counts] {eff_tok_counts.tolist()} -> weights={class_weights.tolist()}")

    tr_ds = SpanWindowDataset(train_windows)
    tr_lengths = [len(w["input_ids"]) for w in train_windows]
    sampler = LengthBucketSampler(tr_lengths, batch_size=batch_size, seed=seed)
    tr_loader = DataLoader(
        tr_ds,
        batch_sampler=sampler,
        collate_fn=make_collate_fn(pad_id, with_labels=True),
        num_workers=2,
        pin_memory=True,
    )

    model = DualHeadSpanMiner(model_name=model_name, dropout_p=0.1).float().to(device)
    has_pretrain = bool(pretrain_ckpt and Path(pretrain_ckpt).exists())
    if has_pretrain:
        print(f"Loading Stage-1 checkpoint (cast to float32) from {pretrain_ckpt}")
        loaded_sd = {k: v.float() for k, v in torch.load(pretrain_ckpt, map_location="cpu").items()}
        model.load_state_dict(loaded_sd, strict=True)
    assert all(p.dtype == torch.float32 for p in model.parameters()), "Master weights must be float32 for GradScaler!"

    default_lr_bb = "1.5e-5" if has_pretrain else "2.0e-5"
    default_lr_hd = "5.0e-5" if has_pretrain else "1.0e-4"
    lr_backbone = float(os.environ.get("LR_BACKBONE", default_lr_bb))
    lr_head = float(os.environ.get("LR_HEAD", default_lr_hd))
    print(f"[Optimizer] lr_backbone={lr_backbone} | lr_head={lr_head} | pretrain={has_pretrain}")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": lr_backbone, "weight_decay": 0.01},
            {"params": model.role_head.parameters(), "lr": lr_head, "weight_decay": 0.01},
            {"params": model.eff_head.parameters(), "lr": lr_head, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, (len(tr_loader) // grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    role_ce = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    epoch_logs: list[dict[str, Any]] = []
    ckpt_name = "stage1_independent.pt" if stage1_pretrain else f"fold{fold}_best.pt"
    ckpt_path = out_dir / ckpt_name

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step_idx, batch in enumerate(tr_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            role_labels = batch["role_labels"].to(device, non_blocking=True)
            eff_labels = batch["eff_labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                r_logits, e_logits = model(input_ids, attention_mask)

            loss_r = role_ce(r_logits.float().view(-1, len(BIO_LABELS)), role_labels.view(-1))
            loss_e = focal_cross_entropy_loss(e_logits, eff_labels, class_weights, gamma=2.0)
            loss = (loss_r + 1.5 * loss_e) / float(grad_accum)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {ep} step {step_idx}")

            scaler.scale(loss).backward()
            running_loss += float(loss.item() * grad_accum)
            n_batches += 1

            if (step_idx + 1) % 1000 == 0:
                print(
                    f"  [Epoch {ep} step {step_idx + 1}/{len(tr_loader)}] "
                    f"avg_loss={running_loss / n_batches:.4f} elapsed={time.time() - ep_t0:.0f}s",
                    flush=True,
                )

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale() if use_scaler else 1.0
                scaler.step(optimizer)
                scaler.update()
                if (not use_scaler) or (scaler.get_scale() >= scale_before):
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_preds = predict_essay_token_probs(
            model, tokenizer, va_spans_df, max_len, stride, infer_batch_size, device, amp_dtype
        )
        m = evaluate_gold_spans(val_preds, va_spans_df)
        m["epoch"] = ep
        m["train_loss"] = running_loss / max(n_batches, 1)
        m["epoch_sec"] = round(time.time() - ep_t0, 1)
        comb = 0.4 * m["role_macro_f1"] + 0.6 * m["eff_macro_f1"]
        m["combined_score"] = comb
        epoch_logs.append(m)
        print(
            f"[Epoch {ep}/{epochs}] loss={m['train_loss']:.4f} | role_f1={m['role_macro_f1']:.4f} | "
            f"eff_f1={m['eff_macro_f1']:.4f} (ineff={m['eff_ineffective_f1']:.4f}, "
            f"adeq={m['eff_adequate_f1']:.4f}, eff={m['eff_effective_f1']:.4f}) | "
            f"logloss={m['eff_logloss']:.4f} | {m['epoch_sec']}s"
        )
        if comb > best_score:
            best_score = comb
            best_metrics = m
            torch.save({k: v.detach().cpu().half() for k, v in model.state_dict().items()}, ckpt_path)

    total_min = round((time.time() - t0) / 60.0, 2)
    if stage1_pretrain:
        summary = {
            "mode": "stage1_independent",
            "model_name": model_name,
            "gpu_name": gpu_name,
            "total_vram_gb": round(total_vram_gb, 2),
            "amp_dtype": str(amp_dtype),
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "total_minutes": total_min,
            "best_metrics": best_metrics,
            "epoch_logs": epoch_logs,
        }
        (out_dir / "stage1_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Completed Stage-1 pretraining in {total_min} min. Checkpoint saved to {ckpt_path}")
        return

    assert va_all_asap_df is not None and asap_val is not None
    # Reload best checkpoint (cast fp16 back to float32) and infer full unseen fold OOF + Public Val
    print("Running best-checkpoint inference on unseen OOF fold and Public Validation...")
    state_dict = {k: v.float() for k, v in torch.load(ckpt_path, map_location="cpu").items()}
    model.load_state_dict(state_dict)
    model.to(device)

    oof_preds = predict_essay_token_probs(
        model, tokenizer, va_all_asap_df, max_len, stride, infer_batch_size, device, amp_dtype
    )
    oof_agg_df, oof_sent_df = aggregate_predictions_to_tables(oof_preds)
    oof_agg_df.to_parquet(out_dir / f"fold{fold}_oof_token_agg.parquet", index=False)
    oof_sent_df.to_parquet(out_dir / f"fold{fold}_oof_sent_probs.parquet", index=False)

    val_preds = predict_essay_token_probs(
        model, tokenizer, asap_val, max_len, stride, infer_batch_size, device, amp_dtype
    )
    val_agg_df, val_sent_df = aggregate_predictions_to_tables(val_preds)
    val_agg_df.to_parquet(out_dir / f"fold{fold}_val_token_agg.parquet", index=False)
    val_sent_df.to_parquet(out_dir / f"fold{fold}_val_sent_probs.parquet", index=False)

    total_min = round((time.time() - t0) / 60.0, 2)
    summary = {
        "fold": fold,
        "pretrain_used": has_pretrain,
        "model_name": model_name,
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "amp_dtype": str(amp_dtype),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "total_minutes": total_min,
        "best_metrics": best_metrics,
        "epoch_logs": epoch_logs,
        "n_oof_essays": len(oof_agg_df),
        "n_val_essays": len(val_agg_df),
    }
    (out_dir / f"fold{fold}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed Fold {fold} in {total_min} min. Artifacts saved to {out_dir}")


if __name__ == "__main__":
    main()
