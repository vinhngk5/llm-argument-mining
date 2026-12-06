"""Self-contained Colab GPU inference script for Official Private Test (5,164 rows).

HARD GUARD: Exits immediately unless CONFIRM_FREEZE=YES_LOCKED is explicitly set.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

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
BIO_LABELS = ["O"] + [f"B-{r}" for r in ROLE_NAMES] + [f"I-{r}" for r in ROLE_NAMES]
BIO_TO_BASE_ROLE = [0] + list(range(1, 8)) + list(range(1, 8))
EFF_NAMES = ("Ineffective", "Adequate", "Effective")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentence_char_spans(text: str) -> list[tuple[int, int]]:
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


class DualHeadSpanMiner(nn.Module):
    """Exact architecture matching train_span_miner.py."""

    def __init__(self, model_name: str) -> None:
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=cfg)
        hidden = int(cfg.hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.role_head = nn.Linear(hidden, len(BIO_LABELS))
        self.eff_head = nn.Linear(hidden, len(EFF_NAMES))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        return self.role_head(h), self.eff_head(h)


def encode_windows_infer(
    tokenizer: Any, text: str, max_len: int, stride: int
) -> tuple[list[dict[str, Any]], list[tuple[int, int]], int]:
    enc = tokenizer(text, truncation=False, return_offsets_mapping=True, add_special_tokens=False)
    all_ids: list[int] = enc["input_ids"]
    all_offsets: list[tuple[int, int]] = enc["offset_mapping"]
    n_tok = len(all_ids)
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    content_max = max_len - 2
    if n_tok == 0:
        return [{"input_ids": [cls_id, sep_id], "attention_mask": [1, 1], "tok_start": 0}], all_offsets, 0

    step = max(1, content_max - stride)
    windows: list[dict[str, Any]] = []
    start = 0
    while start < n_tok:
        end = min(n_tok, start + content_max)
        w_ids = [cls_id] + all_ids[start:end] + [sep_id]
        windows.append({"input_ids": w_ids, "attention_mask": [1] * len(w_ids), "tok_start": start})
        if end >= n_tok:
            break
        start += step
    return windows, all_offsets, n_tok


def main() -> None:
    if os.environ.get("CONFIRM_FREEZE", "") != "YES_LOCKED":
        print("REFUSED: Private Test inference requires CONFIRM_FREEZE=YES_LOCKED.", file=sys.stderr)
        sys.exit(2)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    fold = int(os.environ.get("FOLD", "0"))
    ckpt_path = Path(os.environ.get("CKPT_PATH", f"/content/work/fold{fold}_best.pt"))
    data_path = Path(os.environ.get("PRIVATE_PARQUET", "/content/work/asap_private_test_min.parquet"))
    out_dir = Path(os.environ.get("OUT_DIR", "/content/work/out_private"))
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = os.environ.get("MODEL_NAME", "microsoft/deberta-v3-base")
    max_len = int(os.environ.get("MAX_LEN", "1024"))
    stride = int(os.environ.get("STRIDE", "512"))
    batch_size = int(os.environ.get("INFER_BATCH_SIZE", "8"))

    assert torch.cuda.is_available(), "CUDA GPU required on Colab!"
    device = torch.device("cuda")
    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported() and torch.cuda.get_device_properties(0).total_memory >= 20 * (1024**3)
        else torch.float16
    )

    df = pd.read_parquet(data_path)
    assert len(df) == 5164, f"Expected 5,164 Official Private Test rows, got {len(df)}"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    pad_id = int(tokenizer.pad_token_id or 0)

    model = DualHeadSpanMiner(model_name).float()
    sd = {k: v.float() for k, v in torch.load(ckpt_path, map_location="cpu").items()}
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()

    t0 = time.time()
    all_windows: list[dict[str, Any]] = []
    essay_meta: dict[str, dict[str, Any]] = {}
    for row in df[["essay_id", "full_text"]].itertuples(index=False):
        eid = str(row.essay_id)
        text = str(row.full_text)
        wins, offsets, n_tok = encode_windows_infer(tokenizer, text, max_len=max_len, stride=stride)
        essay_meta[eid] = {
            "text": text,
            "offsets": offsets,
            "n_tok": n_tok,
            "role_logits_sum": np.zeros((max(n_tok, 1), len(BIO_LABELS)), dtype=np.float32),
            "eff_logits_sum": np.zeros((max(n_tok, 1), len(EFF_NAMES)), dtype=np.float32),
            "counts": np.zeros(max(n_tok, 1), dtype=np.float32),
        }
        for w in wins:
            w["essay_id"] = eid
            all_windows.append(w)

    order = np.argsort([len(w["input_ids"]) for w in all_windows])
    with torch.no_grad():
        for pos in range(0, len(order), batch_size):
            idxs = order[pos : pos + batch_size]
            batch = [all_windows[int(i)] for i in idxs]
            max_l = max(len(x["input_ids"]) for x in batch)
            bs = len(batch)
            input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
            attn = torch.zeros((bs, max_l), dtype=torch.long)
            for i, it in enumerate(batch):
                l_i = len(it["input_ids"])
                input_ids[i, :l_i] = torch.tensor(it["input_ids"], dtype=torch.long)
                attn[i, :l_i] = torch.tensor(it["attention_mask"], dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                rl, el = model(input_ids.to(device), attn.to(device))
            r_np = rl.float().cpu().numpy()
            e_np = el.float().cpu().numpy()
            for b_i, it in enumerate(batch):
                meta = essay_meta[it["essay_id"]]
                n_tok = meta["n_tok"]
                if n_tok == 0:
                    continue
                ts = int(it["tok_start"])
                clen = len(it["input_ids"]) - 2
                te = min(n_tok, ts + clen)
                slen = te - ts
                meta["role_logits_sum"][ts:te] += r_np[b_i, 1 : 1 + slen]
                meta["eff_logits_sum"][ts:te] += e_np[b_i, 1 : 1 + slen]
                meta["counts"][ts:te] += 1.0

    essay_rows: list[dict[str, float | str]] = []
    sent_rows: list[dict[str, float | int | str]] = []
    for eid, meta in essay_meta.items():
        n_tok = meta["n_tok"]
        if n_tok == 0:
            essay_rows.append({"essay_id": eid})
            continue
        cnt = np.maximum(meta["counts"][:, None], 1.0)
        rl = meta["role_logits_sum"] / cnt
        el = meta["eff_logits_sum"] / cnt
        rexp = np.exp(rl - rl.max(axis=1, keepdims=True))
        r_bio = rexp / rexp.sum(axis=1, keepdims=True)
        eexp = np.exp(el - el.max(axis=1, keepdims=True))
        e_probs = eexp / eexp.sum(axis=1, keepdims=True)

        bio_pred = np.argmax(r_bio, axis=1)
        base_pred = np.array([BIO_TO_BASE_ROLE[int(b)] for b in bio_pred], dtype=int)
        r_base = np.zeros((n_tok, 8), dtype=np.float32)
        r_base[:, 0] = r_bio[:, 0]
        for idx_r in range(7):
            r_base[:, 1 + idx_r] = r_bio[:, 1 + idx_r] + r_bio[:, 8 + idx_r]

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
            if (1 <= b_i <= 7) or (r_i != cur_r):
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

        evid_id = ROLE_TO_BASE_ID["Evidence"]
        offsets = meta["offsets"]
        for s_idx, (sc, ec) in enumerate(split_sentence_char_spans(meta["text"])):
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

    pd.DataFrame(essay_rows).fillna(0.0).to_parquet(
        out_dir / f"private_fold{fold}_token_agg.parquet", index=False
    )
    pd.DataFrame(sent_rows).to_parquet(
        out_dir / f"private_fold{fold}_sent_probs.parquet", index=False
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    (out_dir / f"private_fold{fold}_infer_stats.json").write_text(
        json.dumps({"fold": fold, "n_essays": len(essay_rows), "elapsed_minutes": elapsed_min}, indent=2),
        encoding="utf-8",
    )
    print(f"Completed Private Test inference for fold {fold} ({len(essay_rows)} essays) in {elapsed_min} min.")


if __name__ == "__main__":
    main()
