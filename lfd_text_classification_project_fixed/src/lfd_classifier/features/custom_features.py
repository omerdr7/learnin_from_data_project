from __future__ import annotations

import re
from typing import List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from lfd_classifier.utils.text import tokenize_words, ensure_nltk

_PUNCT = [",", ";", ":", "!", "?", "'", '"', "—", "-", "(", ")", "[", "]"]

# A small function-word list (domain knowledge for stylometry)
FUNCTION_WORDS = [
    "the","and","to","of","a","in","that","it","is","was","i","for","on","you","with",
    "as","he","be","at","by","not","this","have","from","or","one","had","but","what",
    "all","were","we","when","your","can","there","an","which","their","said","if","do",
]

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")

class StylometricFeatures(BaseEstimator, TransformerMixin):
    """Hand-crafted (domain-knowledge) features for author identification.

    Outputs a dense numpy array:
      - length stats, punctuation rates, function-word rates, sentence length stats
    """

    def fit(self, X, y=None):
        ensure_nltk()
        return self

    def transform(self, X):
        feats = [self._featurize(t) for t in X]
        return np.vstack(feats).astype(np.float32)

    def _featurize(self, text: str) -> np.ndarray:
        text = text or ""
        chars = len(text)
        words = tokenize_words(text)
        n_words = max(1, len(words))

        # word length stats
        word_lens = [len(w) for w in words if w.isalpha()]
        avg_word_len = float(np.mean(word_lens)) if word_lens else 0.0
        std_word_len = float(np.std(word_lens)) if word_lens else 0.0

        # punctuation rates
        punct_counts = [text.count(p) for p in _PUNCT]
        punct_rates = [c / max(1, chars) for c in punct_counts]

        # uppercase ratio
        upper_ratio = sum(1 for c in text if c.isupper()) / max(1, chars)

        # function word frequencies
        lower_words = [w.lower() for w in words]
        fw_rates = [lower_words.count(fw) / n_words for fw in FUNCTION_WORDS]

        # sentence length stats (in words)
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        sent_lens = [len(tokenize_words(s)) for s in sentences]
        avg_sent_len = float(np.mean(sent_lens)) if sent_lens else 0.0
        std_sent_len = float(np.std(sent_lens)) if sent_lens else 0.0
        n_sents = len(sentences)

        base = np.array([
            chars,
            n_words,
            avg_word_len,
            std_word_len,
            upper_ratio,
            n_sents,
            avg_sent_len,
            std_sent_len,
        ], dtype=np.float32)

        return np.concatenate([base, np.array(punct_rates, dtype=np.float32), np.array(fw_rates, dtype=np.float32)])
