from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd


_SWEDISH_STOPWORDS = {
    "och", "det", "att", "i", "en", "som", "av", "för", "med", "på", "den",
    "de", "var", "från", "om", "är", "inte", "ett", "har", "sig", "till",
    "utan", "under", "efter", "genom", "eller", "bland", "man", "hon",
}


def _tokenize(text: str) -> list[str]:
    if text is None:
        return []
    return re.findall(r"[A-Za-zÅÄÖåäö]+(?:[-'][A-Za-zÅÄÖåäö]+)?", text)


def _count_punctuation(text: str) -> float:
    if not text:
        return 0.0
    punct = sum(1 for ch in text if ch in ".,;:!?\"'()[]{}-—–")
    return punct / max(len(text), 1)


def _count_digits(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(ch.isdigit() for ch in text)
    return digits / max(len(text), 1)


def _stopword_ratio(text: str) -> float:
    tokens = [t.lower() for t in _tokenize(text)]
    if not tokens:
        return 0.0
    stop_count = sum(1 for t in tokens if t in _SWEDISH_STOPWORDS)
    return stop_count / len(tokens)


_PUNCTUATION_CHARS = frozenset(".,;:!?\"'()[]{}-—–")


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    texts = df["text"].fillna("").astype(str).tolist()
    words = (
        df["word"].fillna("").astype(str).tolist()
        if "word" in df.columns
        else [""] * len(texts)
    )

    text_lengths: list[int] = []
    token_counts: list[int] = []
    unique_counts: list[int] = []
    ttrs: list[float] = []
    avg_lens: list[float] = []
    punct_ratios: list[float] = []
    digit_ratios: list[float] = []
    stop_ratios: list[float] = []
    target_in: list[bool] = []
    target_pos: list[int] = []

    for text, word in zip(texts, words):
        text_len = len(text)
        denom_chars = max(text_len, 1)
        lowered = text.lower()
        tokens = _tokenize(text)
        n_tok = len(tokens)
        lower_tokens = [tok.lower() for tok in tokens]
        n_uniq = len(set(lower_tokens))

        text_lengths.append(text_len)
        token_counts.append(len(text.split()))
        unique_counts.append(n_uniq)
        ttrs.append(n_uniq / max(n_tok, 1))
        avg_lens.append(sum(len(tok) for tok in tokens) / n_tok if n_tok else 0.0)
        punct_ratios.append(sum(1 for ch in text if ch in _PUNCTUATION_CHARS) / denom_chars if text else 0.0)
        digit_ratios.append(sum(1 for ch in text if ch.isdigit()) / denom_chars if text else 0.0)
        stop_ratios.append(sum(1 for tok in lower_tokens if tok in _SWEDISH_STOPWORDS) / n_tok if n_tok else 0.0)

        w_lower = word.lower()
        target_in.append(w_lower in lowered)
        target_pos.append(lowered.find(w_lower) if word else -1)

    df["text_length_chars"] = text_lengths
    df["token_count"] = token_counts
    df["unique_token_count"] = unique_counts
    df["type_token_ratio"] = ttrs
    df["avg_token_length"] = avg_lens
    df["punctuation_ratio"] = punct_ratios
    df["digit_ratio"] = digit_ratios
    df["stopword_ratio"] = stop_ratios
    df["lexical_diversity"] = ttrs
    df["target_in_text"] = target_in
    df["target_position"] = target_pos
    return df
