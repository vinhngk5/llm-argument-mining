"""Local HuggingFace CausalLM + LoRA engine (ArguScore Qwen2.5-3B T1b)."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any

from llm_aes.core.config import Settings
from llm_aes.core.protocol import SYSTEM, build_user_text, parse_output
from llm_aes.engines.base import LLMInferenceError, LLMScoringEngine, PredictionResult

_LOCK = threading.Lock()


class LocalLoRAEngine(LLMScoringEngine):
    """Local LLM engine loading a HuggingFace causal LM with a PEFT LoRA adapter."""

    def __init__(self, settings: Settings) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch: Any = torch
        self._mode = settings.prompt_mode
        base_model = settings.argue_base_model
        adapter_dir = settings.argue_adapter_dir
        self.name = f"{base_model} + LoRA ({self._mode})"

        self._tok: Any = AutoTokenizer.from_pretrained(base_model)
        if torch.cuda.is_available():
            bnb = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            base: Any = AutoModelForCausalLM.from_pretrained(
                base_model,
                quantization_config=bnb,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            self.name += " [GPU, 4-bit]"
        else:
            base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
            self.name += " [CPU, bf16]"

        self._model: Any = PeftModel.from_pretrained(base, adapter_dir).eval()
        self._digit_ids: list[int] = []
        for digit in range(1, 7):
            tok_ids = self._tok.encode(str(digit), add_special_tokens=False)
            if len(tok_ids) != 1:
                raise ValueError(
                    f"Expected single token for score digit '{digit}', got {tok_ids}."
                )
            self._digit_ids.append(int(tok_ids[0]))

    def predict(self, sentences: Sequence[str]) -> PredictionResult:
        with _LOCK:
            return self._predict_unlocked(sentences)

    def _predict_unlocked(self, sentences: Sequence[str]) -> PredictionResult:
        t0 = time.perf_counter()
        torch = self._torch
        active_mode = self._mode if self._mode in ("score_first", "score_only") else "score_first"
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_user_text(sentences, mode=active_mode)},
        ]
        prompt = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prefix = '{"score": '
        ids = self._tok(
            prompt + prefix,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(self._model.device)

        with torch.no_grad():
            logits = self._model(ids).logits[0, -1]
            probs: list[float] = (
                torch.softmax(logits[self._digit_ids].float(), -1).cpu().tolist()
            )
            best = int(max(range(6), key=lambda idx: probs[idx])) + 1
            if active_mode == "score_only":
                elapsed_ms = round((time.perf_counter() - t0) * 1000)
                return PredictionResult(
                    labels=["None"] * len(sentences),
                    score=best,
                    status="ok",
                    probs=probs,
                    rubric_source="llm",
                    step1_source="Local LoRA (score_only)",
                    step1_latency_ms=0,
                    step2_latency_ms=elapsed_ms,
                )
            next_token = torch.tensor([[self._digit_ids[best - 1]]], device=ids.device)
            ids2 = torch.cat([ids, next_token], 1)
            out = self._model.generate(
                ids2,
                max_new_tokens=min(7 * len(sentences) + 40, 800),
                do_sample=False,
                pad_token_id=self._tok.eos_token_id,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        decoded = self._tok.decode(out[0, ids2.shape[1] :], skip_special_tokens=True)
        text = prefix + str(best) + decoded
        labels, score, status = parse_output(text, len(sentences))
        if score is None or labels is None:
            raise LLMInferenceError(f"Local LoRA output could not be parsed (status={status}).")

        return PredictionResult(
            labels=labels,
            score=score,
            status=status,
            probs=probs,
            rubric_source="llm",
            step1_source="Local LoRA T1b",
            step1_latency_ms=0,
            step2_latency_ms=elapsed_ms,
        )
