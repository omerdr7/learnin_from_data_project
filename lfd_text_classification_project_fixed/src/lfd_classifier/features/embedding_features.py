from __future__ import annotations

from typing import List, Optional

import numpy as np
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin

from lfd_classifier.utils.text import tokenize_words

class Word2VecAverager(BaseEstimator, TransformerMixin):
    """Train Word2Vec on the training corpus and represent each document by average word vectors."""

    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 2, workers: int = 2, seed: int = 42):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.seed = seed
        self.model_: Optional[Word2Vec] = None

    def fit(self, X, y=None):
        sentences = [tokenize_words(t) for t in X]
        self.model_ = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            seed=self.seed,
        )
        return self

    def transform(self, X):
        if self.model_ is None:
            raise RuntimeError("Word2VecAverager is not fitted.")
        vectors = [self._avg_vec(t) for t in X]
        return np.vstack(vectors).astype(np.float32)

    def _avg_vec(self, text: str) -> np.ndarray:
        words = tokenize_words(text)
        if not words:
            return np.zeros(self.vector_size, dtype=np.float32)
        wv = self.model_.wv
        vecs = [wv[w] for w in words if w in wv]
        if not vecs:
            return np.zeros(self.vector_size, dtype=np.float32)
        return np.mean(np.vstack(vecs), axis=0)
