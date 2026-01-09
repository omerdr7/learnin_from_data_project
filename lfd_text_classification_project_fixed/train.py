from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import joblib

from lfd_classifier.data.make_dataset import load_splits
from lfd_classifier.models.train_models import build_model_spaces, train_with_cv
from lfd_classifier.models.evaluate import evaluate_saved_models

def main():
    ap = argparse.ArgumentParser(description="Train & evaluate multiple models for text classification.")
    ap.add_argument("--split_dir", type=str, default="data/processed/splits", help="Folder containing train.csv/val.csv/test.csv")
    ap.add_argument("--model_dir", type=str, default="models", help="Where to save trained models")
    ap.add_argument("--report_dir", type=str, default="reports", help="Where to save reports/figures")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=-1)
    args = ap.parse_args()

    split_dir = Path(args.split_dir)
    model_dir = Path(args.model_dir)
    report_dir = Path(args.report_dir)

    train_df, val_df, test_df = load_splits(split_dir)

    X_train, y_train = train_df["text"].tolist(), train_df["label"].tolist()
    X_val, y_val = val_df["text"].tolist(), val_df["label"].tolist()
    X_test, y_test = test_df["text"].tolist(), test_df["label"].tolist()

    print(f"Loaded splits: train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    spaces = build_model_spaces(random_state=args.seed)

    print("Training models with 5-fold CV + grid search (scoring=f1_macro)...")
    results = train_with_cv(
        X_train=X_train,
        y_train=y_train,
        model_spaces=spaces,
        out_dir=model_dir,
        cv_folds=5,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    print(f"Saved trained models and CV tables to: {model_dir}")

    print("Evaluating saved models on val/test...")
    eval_df = evaluate_saved_models(model_dir=model_dir, report_dir=report_dir, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test)
    print(f"Saved reports/figures to: {report_dir}")

    # Save best model name
    best_row = (
        eval_df[eval_df["split"] == "val"]
        .sort_values("f1_macro", ascending=False)
        .iloc[0]
    )
    best_name = best_row["model"]
    (report_dir / "best_model.txt").write_text(str(best_name), encoding="utf-8")
    best_model = joblib.load(model_dir / f"{best_name}.joblib")
    joblib.dump(best_model, model_dir / "best_model.joblib")
    print(f"Best model (by VAL f1_macro): {best_name}")
    print("Saved: models/best_model.joblib")

if __name__ == "__main__":
    main()
