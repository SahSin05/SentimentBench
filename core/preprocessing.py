"""
core/preprocessing.py

Text cleaning shared by the classical (TF-IDF + Naive Bayes) pipeline.
The transformer models (BERT/FinBERT) use their own tokenizers and
should NOT be routed through the aggressive cleaning below - transformers
are trained on natural text including punctuation/casing.
"""

import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9\s.,!?%$]")


def clean_for_classical_model(text: str) -> str:
    """Light cleaning for TF-IDF / Naive Bayes: lowercase, strip URLs,
    collapse whitespace, remove characters that add sparse noisy tokens
    while preserving financially meaningful punctuation ($, %)."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = _URL_RE.sub(" ", text)
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text.lower()


def light_clean_for_transformer(text: str) -> str:
    """Minimal cleaning for BERT/FinBERT - just strip URLs and collapse
    whitespace. Do not lowercase or strip punctuation; the transformer's
    own tokenizer/vocabulary expects natural text."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = _URL_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text
