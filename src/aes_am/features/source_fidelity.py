"""Source-Fidelity, patchwork-plagiarism, and paraphrase-coverage features."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from aes_am.data.asap import SourcePromptData

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_QUOTE_PAIR_RE = re.compile(r'["“]([^"”]{3,})["”]')
_CITATION_CUE_RE = re.compile(
    r"\b(according to|the author|the article|the text|the passage|"
    r"paragraph\s+\d+|states that|claims that|writes that|says that|in the story)\b",
    flags=re.IGNORECASE,
)

# Compact deterministic English stopword list (no external NLTK download needed)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
        "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
        "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for",
        "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
        "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s",
        "same", "she", "should", "so", "some", "such", "t", "than", "that", "the", "their",
        "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
        "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
        "your", "yours", "yourself", "yourselves",
    }
)


def tokenize_alpha(text: str) -> list[str]:
    """Lowercased alphanumeric word tokens for n-gram matching."""
    return _WORD_RE.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    """Split text deterministically into non-empty sentences."""
    parts = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [""])


def _ngram_set(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _verbatim_matched_mask(tokens: list[str], src_ngrams: set[tuple[str, ...]], n: int) -> list[bool]:
    """Mark every token covered by at least one n-gram present in source text."""
    mask = [False] * len(tokens)
    if len(tokens) < n or not src_ngrams:
        return mask
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i : i + n]) in src_ngrams:
            for j in range(i, i + n):
                mask[j] = True
    return mask


def _longest_true_run(mask: list[bool]) -> int:
    best = 0
    cur = 0
    for val in mask:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


@dataclass
class _PromptSourceIndex:
    """Precomputed n-gram sets and source-only TF-IDF index for one prompt."""

    src_tokens: list[str]
    src_4grams: set[tuple[str, ...]]
    src_6grams: set[tuple[str, ...]]
    src_8grams: set[tuple[str, ...]]
    src_content_words: frozenset[str]
    assign_content_words: frozenset[str]
    para_vectorizer: TfidfVectorizer
    para_matrix: np.ndarray
    doc_matrix: np.ndarray


def build_prompt_source_index(prompt_data: SourcePromptData) -> _PromptSourceIndex:
    """Build deterministic source-only matching structures (zero essay/val leakage)."""
    src_tokens = tokenize_alpha(prompt_data.combined_source_text)
    src_content = frozenset(t for t in src_tokens if len(t) >= 3 and t not in _STOPWORDS)
    assign_tokens = tokenize_alpha(prompt_data.assignment)
    assign_content = frozenset(t for t in assign_tokens if len(t) >= 3 and t not in _STOPWORDS)

    paragraphs = list(prompt_data.paragraphs) or [prompt_data.combined_source_text]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
    para_matrix = vec.fit_transform(paragraphs).toarray()
    doc_matrix = vec.transform([prompt_data.combined_source_text]).toarray()

    return _PromptSourceIndex(
        src_tokens=src_tokens,
        src_4grams=_ngram_set(src_tokens, 4),
        src_6grams=_ngram_set(src_tokens, 6),
        src_8grams=_ngram_set(src_tokens, 8),
        src_content_words=src_content,
        assign_content_words=assign_content,
        para_vectorizer=vec,
        para_matrix=para_matrix,
        doc_matrix=doc_matrix,
    )


def build_all_source_indices(
    source_texts: dict[str, SourcePromptData],
) -> dict[str, _PromptSourceIndex]:
    """Precompute source indices for all prompts."""
    return {pname: build_prompt_source_index(pdata) for pname, pdata in source_texts.items()}


def sentence_copy6_ratios(
    essay_text: str,
    src_6grams: set[tuple[str, ...]],
) -> list[float]:
    """Return fraction of tokens in each sentence covered by >=6-gram source matches."""
    ratios: list[float] = []
    for sent in split_sentences(essay_text):
        toks = tokenize_alpha(sent)
        if not toks:
            ratios.append(0.0)
            continue
        mask = _verbatim_matched_mask(toks, src_6grams, 6)
        ratios.append(float(sum(mask)) / float(len(toks)))
    return ratios


def compute_source_fidelity_for_essay(
    essay_text: str,
    idx: _PromptSourceIndex,
) -> dict[str, float]:
    """Compute verbatim copy, patchwork plagiarism, paraphrase coverage, and citation features."""
    tokens = tokenize_alpha(essay_text)
    n_tok = len(tokens)
    denom = float(max(n_tok, 1))

    mask4 = _verbatim_matched_mask(tokens, idx.src_4grams, 4)
    mask6 = _verbatim_matched_mask(tokens, idx.src_6grams, 6)
    mask8 = _verbatim_matched_mask(tokens, idx.src_8grams, 8)

    copy4 = float(sum(mask4)) / denom
    copy6 = float(sum(mask6)) / denom
    copy8 = float(sum(mask8)) / denom
    longest_tok = float(_longest_true_run(mask6))
    longest_ratio = longest_tok / denom

    wc = float(len(essay_text.rstrip().split()))
    non_copied_wc = wc * max(0.0, 1.0 - copy6)

    # Sentence-level copy & TF-IDF paragraph alignment
    sents = split_sentences(essay_text)
    sent_copy_hits = 0
    for sent in sents:
        stoks = tokenize_alpha(sent)
        if len(stoks) >= 6 and any(_verbatim_matched_mask(stoks, idx.src_6grams, 6)):
            sent_copy_hits += 1
    sent_copy6_frac = float(sent_copy_hits) / float(max(len(sents), 1))

    sent_vecs = idx.para_vectorizer.transform(sents).toarray()
    sim_mat = cosine_similarity(sent_vecs, idx.para_matrix)
    max_sims = sim_mat.max(axis=1) if sim_mat.size > 0 else np.zeros(1, dtype=float)
    para_best = sim_mat.max(axis=0) if sim_mat.size > 0 else np.zeros(1, dtype=float)

    # Entropy of matched source paragraph distribution (how evenly essay covers source)
    best_para_ids = sim_mat.argmax(axis=1)
    valid_matches = best_para_ids[max_sims > 0.08]
    if len(valid_matches) > 0:
        counts = np.bincount(valid_matches, minlength=idx.para_matrix.shape[0]).astype(float)
        probs = counts / counts.sum()
        nonzero = probs[probs > 0]
        raw_ent = float(-(nonzero * np.log(nonzero)).sum())
        max_ent = math.log(max(idx.para_matrix.shape[0], 2))
        para_entropy = raw_ent / max_ent if max_ent > 0 else 0.0
    else:
        para_entropy = 0.0

    essay_doc_vec = idx.para_vectorizer.transform([essay_text]).toarray()
    doc_sim = float(cosine_similarity(essay_doc_vec, idx.doc_matrix)[0, 0])

    # Non-copied content-word paraphrase overlap (explicitly excludes 6-gram copied tokens)
    non_copied_content = [
        tok for tok, is_copy in zip(tokens, mask6, strict=True)
        if not is_copy and len(tok) >= 3 and tok not in _STOPWORDS
    ]
    non_copied_content_set = set(non_copied_content)
    para_hits = non_copied_content_set & idx.src_content_words
    para_src_cov = float(len(para_hits)) / float(max(len(idx.src_content_words), 1))
    para_tok_hits = sum(1 for tok in non_copied_content if tok in idx.src_content_words)
    para_essay_ratio = float(para_tok_hits) / denom
    para_to_copy = para_essay_ratio / (copy6 + 0.05)

    # Explicit citation & prompt alignment cues
    quote_matches = _QUOTE_PAIR_RE.findall(essay_text)
    quote_words = sum(len(q.split()) for q in quote_matches)
    citation_cues = len(_CITATION_CUE_RE.findall(essay_text))

    essay_content_set = {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}
    union_assign = essay_content_set | idx.assign_content_words
    assign_jaccard = (
        float(len(essay_content_set & idx.assign_content_words)) / float(len(union_assign))
        if union_assign
        else 0.0
    )

    return {
        "copy4_ratio": copy4,
        "copy6_ratio": copy6,
        "copy8_ratio": copy8,
        "longest_copy_tokens": longest_tok,
        "longest_copy_ratio": longest_ratio,
        "sent_copy6_frac": sent_copy6_frac,
        "copy6_x_log_wc": copy6 * math.log1p(wc),
        "non_copied_word_count": non_copied_wc,
        "non_copied_log_wc": math.log1p(non_copied_wc),
        "src_para_max_sim_mean": float(max_sims.mean()),
        "src_para_max_sim_p90": float(np.percentile(max_sims, 90)),
        "src_para_coverage_15": float((para_best >= 0.15).mean()),
        "src_para_coverage_25": float((para_best >= 0.25).mean()),
        "src_para_coverage_35": float((para_best >= 0.35).mean()),
        "src_para_best_match_entropy": para_entropy,
        "src_doc_tfidf_sim": doc_sim,
        "paraphrase_source_vocab_cov": para_src_cov,
        "paraphrase_essay_token_ratio": para_essay_ratio,
        "paraphrase_to_copy_ratio": para_to_copy,
        "quote_pair_count": float(len(quote_matches)),
        "quoted_word_ratio": float(quote_words) / float(max(wc, 1.0)),
        "citation_cue_count": float(citation_cues),
        "prompt_assignment_jaccard": assign_jaccard,
    }


def extract_source_fidelity_features(
    df: pd.DataFrame,
    source_texts: dict[str, SourcePromptData],
) -> pd.DataFrame:
    """Compute source-fidelity feature matrix indexed like df (zero demographic leakage)."""
    indices = build_all_source_indices(source_texts)
    rows: list[dict[str, float]] = []
    for row in df[["prompt_name", "full_text"]].itertuples(index=False):
        pname = str(row.prompt_name)
        idx = indices[pname]
        rows.append(compute_source_fidelity_for_essay(str(row.full_text), idx))
    return pd.DataFrame(rows, index=df.index)


def build_adhoc_source_prompt_data(
    source_text: str,
    prompt_name: str = "Custom Prompt",
    assignment: str = "",
) -> SourcePromptData:
    """Build a SourcePromptData object from an arbitrary user-entered source text."""
    cleaned_full = source_text.strip()
    paragraphs = [
        " ".join(para.split()).strip()
        for para in cleaned_full.split("\n\n")
        if len(" ".join(para.split()).strip().split()) >= 8
    ]
    if not paragraphs and cleaned_full:
        paragraphs = [" ".join(cleaned_full.split()).strip()]
    return SourcePromptData(
        prompt_name=prompt_name,
        grade_level=10,
        assignment=assignment.strip(),
        combined_source_text=cleaned_full,
        passages=(cleaned_full,),
        paragraphs=tuple(paragraphs),
    )


def extract_verbatim_copy_spans_and_coverage(
    essay_text: str,
    prompt_data: SourcePromptData,
    min_ngram: int = 6,
) -> dict[str, Any]:
    """Return exact char-level verbatim copied spans (>=6-gram) and paragraph coverage for UI."""
    idx = build_prompt_source_index(prompt_data)
    matches = list(_WORD_RE.finditer(essay_text))
    tokens = [m.group(0).lower() for m in matches]
    src_ngrams = _ngram_set(idx.src_tokens, min_ngram)
    mask = _verbatim_matched_mask(tokens, src_ngrams, min_ngram)

    copied_spans: list[dict[str, Any]] = []
    i = 0
    n_tok = len(tokens)
    while i < n_tok:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n_tok and mask[j + 1]:
            j += 1
        c_start = matches[i].start()
        c_end = matches[j].end()
        copied_spans.append(
            {
                "char_start": int(c_start),
                "char_end": int(c_end),
                "n_tokens": int(j - i + 1),
                "text": essay_text[c_start:c_end],
            }
        )
        i = j + 1

    sents = split_sentences(essay_text)
    sent_vecs = idx.para_vectorizer.transform(sents).toarray()
    sim_mat = cosine_similarity(sent_vecs, idx.para_matrix)
    para_best = sim_mat.max(axis=0) if sim_mat.size > 0 else np.zeros(len(prompt_data.paragraphs))
    paragraphs = list(prompt_data.paragraphs) or [prompt_data.combined_source_text]
    para_coverage = [
        {
            "para_idx": int(p_i),
            "max_similarity": round(float(para_best[p_i]), 4),
            "covered": bool(para_best[p_i] >= 0.15),
            "snippet": paragraphs[p_i][:220],
        }
        for p_i in range(len(paragraphs))
    ]
    return {
        "verbatim_copy_spans": copied_spans,
        "paragraph_coverage": para_coverage,
        "n_paragraphs_total": len(paragraphs),
        "n_paragraphs_covered": sum(1 for p in para_coverage if p["covered"]),
    }
