from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from lfd_classifier.features.custom_features import StylometricFeatures
from lfd_classifier.features.embedding_features import Word2VecAverager
from lfd_classifier.utils.text import normalize_for_vectorizer

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

@dataclass
class TrainResult:
    name: str
    best_estimator: BaseEstimator
    best_params: Dict
    cv_best_score: float
    train_time_sec: float
    memory_mb: float | None

def _norm_list(X):
    return [normalize_for_vectorizer(x) for x in X]

def build_model_spaces(random_state: int = 42) -> Dict[str, Tuple[Pipeline, Dict]]:
    # Shared normalizer for vectorizers
    norm = FunctionTransformer(_norm_list, validate=False)

    spaces: Dict[str, Tuple[Pipeline, Dict]] = {}

    # 1) Logistic Regression + TF-IDF
    lr = Pipeline([
        ("norm", norm),
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2)),
        ("clf", LogisticRegression(max_iter=2000, solver="lbfgs")),
    ])
    spaces["logreg_tfidf"] = (lr, {"clf__C": [0.2, 1.0, 5.0]})

    # 2) Linear SVM + TF-IDF
    svm = Pipeline([
        ("norm", norm),
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2)),
        ("clf", LinearSVC()),
    ])
    spaces["linearsvm_tfidf"] = (svm, {"clf__C": [0.5, 1.0, 2.0]})

    # 3) MultinomialNB + BoW (Counts)
    nb = Pipeline([
        ("norm", norm),
        ("bow", CountVectorizer(ngram_range=(1,2), min_df=2)),
        ("clf", MultinomialNB()),
    ])
    spaces["nb_bow"] = (nb, {"clf__alpha": [0.1, 0.5, 1.0]})

    # 4) RandomForest + Stylometric (custom features)
    rf = Pipeline([
        ("feat", StylometricFeatures()),
        ("clf", RandomForestClassifier(random_state=random_state, n_estimators=300)),
    ])
    spaces["rf_stylometry"] = (rf, {"clf__max_depth": [None, 15, 30], "clf__min_samples_split": [2, 5]})

    # 5) MLP + Word2Vec embeddings (deep learning / neural network)
    mlp = Pipeline([
        ("w2v", Word2VecAverager(vector_size=120, window=6, min_count=2, workers=2, seed=random_state)),
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=60,
            early_stopping=False,
            random_state=random_state,
        )),
    ])
    spaces["mlp_w2v"] = (mlp, {
        "clf__alpha": [1e-4, 1e-3],
        "clf__hidden_layer_sizes": [(256, 128), (256, 64)],
    })

    return spaces

def train_with_cv(
    X_train: List[str],
    y_train: List[str],
    model_spaces: Dict[str, Tuple[Pipeline, Dict]],
    out_dir: Path,
    cv_folds: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> List[TrainResult]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: List[TrainResult] = []

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    for name, (pipe, grid) in model_spaces.items():
        t0 = time.perf_counter()
        proc = psutil.Process() if psutil else None
        mem0 = proc.memory_info().rss if proc else None

        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=n_jobs,
            verbose=0,
        )
        search.fit(X_train, y_train)

        t1 = time.perf_counter()
        mem1 = proc.memory_info().rss if proc else None
        mem_mb = None if (mem0 is None or mem1 is None) else max(0.0, (mem1 - mem0) / (1024**2))

        # Save estimator + cv results
        joblib.dump(search.best_estimator_, out_dir / f"{name}.joblib")
        cv_df = pd.DataFrame(search.cv_results_)
        cv_df.to_csv(out_dir / f"{name}__cv_results.csv", index=False)

        results.append(TrainResult(
            name=name,
            best_estimator=search.best_estimator_,
            best_params=search.best_params_,
            cv_best_score=float(search.best_score_),
            train_time_sec=float(t1 - t0),
            memory_mb=mem_mb,
        ))

    # summary table
    summary = pd.DataFrame([{
        "model": r.name,
        "cv_best_f1_macro": r.cv_best_score,
        "train_time_sec": r.train_time_sec,
        "memory_mb_delta": r.memory_mb,
        "best_params": r.best_params,
    } for r in results]).sort_values("cv_best_f1_macro", ascending=False)
    summary.to_csv(out_dir / "model_comparison__cv.csv", index=False)
    return results
