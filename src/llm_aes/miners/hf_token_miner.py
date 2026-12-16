"""Pluggable HuggingFace pretrained BIO-15 Argument Miner with sliding-window & post-processing."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from llm_aes.miners.postprocess import (
    ArgumentSpan,
    PostprocessConfig,
    postprocess_bio_predictions,
)

_MINER_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class MinerResult:
    """Sentence-level argument mining output produced by a pretrained HF token classifier."""

    labels: list[str]
    effectiveness: list[str]
    confidences: list[float]
    spans: list[ArgumentSpan]
    model_id: str
    postprocessed: bool


class HFTokenArgumentMiner:
    """Loads any HuggingFace `AutoModelForTokenClassification` model trained on BIO argument tags."""

    def __init__(
        self,
        model_id: str,
        postprocess_config: PostprocessConfig | None = None,
        max_length: int = 512,
        stride: int = 128,
    ) -> None:
        self.model_id = model_id.strip()
        if not self.model_id:
            raise ValueError("HF_MINER_MODEL_ID must be a non-empty HuggingFace repo ID or local path.")
        self.postprocess_config = postprocess_config or PostprocessConfig()
        self.max_length = max_length
        self.stride = stride
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._id2label: dict[int, str] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        self._model = AutoModelForTokenClassification.from_pretrained(self.model_id).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(device)
        raw_map: dict[Any, str] = getattr(self._model.config, "id2label", {})
        self._id2label = {int(k): str(v) for k, v in raw_map.items()}

    def _predict_token_probs(self, text: str) -> tuple[list[list[float]], list[tuple[int, int]]]:
        self._ensure_loaded()
        torch = self._torch
        enc = self._tokenizer(
            text,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            truncation=True,
            max_length=self.max_length,
            stride=self.stride,
            padding=True,
            return_tensors="pt",
        )
        offset_mapping = enc.pop("offset_mapping").tolist()
        enc.pop("overflow_to_sample_mapping", None)
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs_batch = torch.softmax(logits.float(), dim=-1).cpu().tolist()

        # Average probability vectors across overlapping stride windows for stable edge predictions
        by_offset: dict[tuple[int, int], list[list[float]]] = {}
        for window_probs, window_offsets in zip(probs_batch, offset_mapping, strict=True):
            for prob_vec, (start, end) in zip(window_probs, window_offsets, strict=True):
                if end <= start:
                    continue
                key = (int(start), int(end))
                by_offset.setdefault(key, []).append([float(x) for x in prob_vec])

        ordered_offsets = sorted(by_offset.keys(), key=lambda pair: (pair[0], pair[1]))
        ordered_probs: list[list[float]] = []
        for offset in ordered_offsets:
            vecs = by_offset[offset]
            n_vecs = len(vecs)
            if n_vecs == 1:
                ordered_probs.append(vecs[0])
            else:
                n_cls = len(vecs[0])
                ordered_probs.append(
                    [sum(v[c] for v in vecs) / n_vecs for c in range(n_cls)]
                )
        return ordered_probs, ordered_offsets

    def mine(
        self,
        text: str,
        sentences: Sequence[str],
        sentence_offsets: Sequence[tuple[int, int]],
        enable_postprocess: bool = True,
    ) -> MinerResult:
        """Predict sentence-level argument labels with optional BIO post-processing."""
        with _MINER_LOCK:
            token_probs, token_offsets = self._predict_token_probs(text)

        cfg = (
            self.postprocess_config
            if enable_postprocess
            else PostprocessConfig(
                use_rare_class_boost=False,
                use_viterbi_bio=False,
                use_span_filter_merge=False,
            )
        )
        sent_labels, sent_confs, spans = postprocess_bio_predictions(
            text=text,
            sentences=sentences,
            sentence_offsets=sentence_offsets,
            token_probs=token_probs,
            token_offsets=token_offsets,
            id2label=self._id2label,
            config=cfg,
        )
        # Standard BIO-15 token classifiers predict role only; Step 2 LLM evaluates argument strength
        effectiveness = ["None" for _ in sent_labels]
        return MinerResult(
            labels=sent_labels,
            effectiveness=effectiveness,
            confidences=sent_confs,
            spans=spans,
            model_id=self.model_id,
            postprocessed=enable_postprocess,
        )
