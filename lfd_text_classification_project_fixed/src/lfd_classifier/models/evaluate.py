from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import learning_curve

@dataclass
class EvalRow:
    model: str
    split: str
    accuracy: float
    f1_macro: float
    f1_weighted: float

def _save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def plot_confusion(y_true, y_pred, labels: List[str], out_path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, xticks_rotation=45, values_format="d", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def plot_learning_curve(estimator, X, y, out_path: Path, title: str) -> None:
    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=5,
        scoring="f1_macro",
        train_sizes=np.linspace(0.2, 1.0, 6),
        n_jobs=-1,
        shuffle=True,
        random_state=42,
    )
    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(train_sizes, train_mean, marker="o", label="Train F1-macro")
    ax.plot(train_sizes, val_mean, marker="o", label="Validation F1-macro")
    ax.set_title(title)
    ax.set_xlabel("Training samples")
    ax.set_ylabel("F1-macro")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def error_analysis_text(X: List[str], y_true: List[str], y_pred: List[str], max_items: int = 15) -> str:
    lines = []
    mistakes = [(i, yt, yp) for i, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt != yp]
    lines.append(f"Total misclassifications: {len(mistakes)} / {len(y_true)}\n")
    for i, yt, yp in mistakes[:max_items]:
        snippet = (X[i][:250] + "...") if len(X[i]) > 250 else X[i]
        lines.append(f"- idx={i} true={yt} pred={yp}\n  text: {snippet}\n")
    return "\n".join(lines)

def evaluate_saved_models(model_dir: Path, report_dir: Path, X_val: List[str], y_val: List[str], X_test: List[str], y_test: List[str]) -> pd.DataFrame:
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    model_files = sorted(model_dir.glob("*.joblib"))
    if not model_files:
        raise RuntimeError(f"No trained models found in {model_dir}. Run train.py first.")

    labels = sorted(list(set(y_test) | set(y_val)))
    rows: List[EvalRow] = []

    for mf in model_files:
        name = mf.stem
        est = joblib.load(mf)

        # Validation
        yv_pred = est.predict(X_val)
        rows.append(EvalRow(
            model=name,
            split="val",
            accuracy=float(accuracy_score(y_val, yv_pred)),
            f1_macro=float(f1_score(y_val, yv_pred, average="macro")),
            f1_weighted=float(f1_score(y_val, yv_pred, average="weighted")),
        ))
        _save_text(report_dir / f"{name}__val_report.txt", classification_report(y_val, yv_pred))
        plot_confusion(y_val, yv_pred, labels, fig_dir / f"{name}__val_confusion.png", f"{name} - Confusion Matrix (VAL)")
        _save_text(report_dir / f"{name}__val_error_analysis.txt", error_analysis_text(X_val, y_val, yv_pred))

        # Test
        yt_pred = est.predict(X_test)
        rows.append(EvalRow(
            model=name,
            split="test",
            accuracy=float(accuracy_score(y_test, yt_pred)),
            f1_macro=float(f1_score(y_test, yt_pred, average="macro")),
            f1_weighted=float(f1_score(y_test, yt_pred, average="weighted")),
        ))
        _save_text(report_dir / f"{name}__test_report.txt", classification_report(y_test, yt_pred))
        plot_confusion(y_test, yt_pred, labels, fig_dir / f"{name}__test_confusion.png", f"{name} - Confusion Matrix (TEST)")
        _save_text(report_dir / f"{name}__test_error_analysis.txt", error_analysis_text(X_test, y_test, yt_pred))

        # Learning curve (uses full train+val+test? We don't have train here; caller can pass train if desired.
        # We'll do it on val+test combined for a fast proxy.
        try:
            X_all = list(X_val) + list(X_test)
            y_all = list(y_val) + list(y_test)
            plot_learning_curve(est, X_all, y_all, fig_dir / f"{name}__learning_curve.png", f"{name} - Learning Curve (F1-macro)")
        except Exception as e:  # some estimators can't be refit due to transformers needing vocab etc.
            _save_text(report_dir / f"{name}__learning_curve_error.txt", f"Learning curve failed: {e}")

    df = pd.DataFrame([r.__dict__ for r in rows])
    df.to_csv(report_dir / "model_comparison__val_test.csv", index=False)
    return df
