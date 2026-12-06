"""Essay surface & structural features (strictly excluding demographics)."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from aes_am.features.source_fidelity import split_sentences, tokenize_alpha

_PUNCT_RE = re.compile(r"[,.;:!?\"'()-]")


def extract_essay_surface_features(
    df: pd.DataFrame,
    copy6_ratios: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute clean length, lexical diversity, and paragraph/sentence statistics."""
    rows: list[dict[str, float]] = []
    for pos, text in enumerate(df["full_text"].astype(str)):
        stripped = text.rstrip()
        words_raw = stripped.split()
        wc = float(len(words_raw))
        tokens = tokenize_alpha(stripped)
        n_tok = len(tokens)
        uniq = len(set(tokens))
        copy_r = float(copy6_ratios.iloc[pos]) if copy6_ratios is not None else 0.0
        non_copied_uniq = float(uniq) * max(0.0, 1.0 - copy_r)

        sents = split_sentences(stripped)
        sent_lens = np.array([max(1, len(s.split())) for s in sents], dtype=float)
        paras = [p for p in stripped.split("\n\n") if p.strip()]
        n_paras = float(max(1, len(paras)))

        char_count = float(len(stripped))
        avg_word_len = (
            float(sum(len(w) for w in words_raw)) / wc if wc > 0 else 0.0
        )
        punct_count = float(len(_PUNCT_RE.findall(stripped)))

        rows.append(
            {
                "computed_word_count": wc,
                "log_wc": math.log1p(wc),
                "char_count": char_count,
                "avg_word_len": avg_word_len,
                "unique_word_count": float(uniq),
                "non_copied_unique_word_count": non_copied_uniq,
                "root_ttr": float(uniq) / math.sqrt(max(float(n_tok), 1.0)),
                "sent_count": float(len(sents)),
                "mean_sent_len": float(sent_lens.mean()),
                "std_sent_len": float(sent_lens.std()),
                "max_sent_len": float(sent_lens.max()),
                "para_count": n_paras,
                "mean_para_words": wc / n_paras,
                "punct_ratio": punct_count / max(char_count, 1.0),
            }
        )
    return pd.DataFrame(rows, index=df.index)
