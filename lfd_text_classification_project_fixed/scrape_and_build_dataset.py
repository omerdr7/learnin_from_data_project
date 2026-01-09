from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lfd_classifier.config import AUTHORS, DEFAULT_MIN_TOTAL_SAMPLES, DEFAULT_RANDOM_SEED
from lfd_classifier.scraping.gutenberg_scraper import GutenbergBook, download_books
from lfd_classifier.data.make_dataset import build_dataset_from_raw, stratified_split, save_splits

def main():
    ap = argparse.ArgumentParser(description="Scrape Project Gutenberg and build a labeled author-classification dataset.")
    ap.add_argument("--raw_dir", type=str, default="data/raw", help="Where to store downloaded Gutenberg texts")
    ap.add_argument("--processed_dir", type=str, default="data/processed", help="Where to store processed dataset CSVs")
    ap.add_argument("--min_samples", type=int, default=DEFAULT_MIN_TOTAL_SAMPLES, help="Minimum total samples (balanced across classes)")
    ap.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    ap.add_argument("--overwrite", action="store_true", help="Re-download books even if present")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    split_dir = processed_dir / "splits"

    books = []
    for author, ids in AUTHORS.items():
        for bid in ids:
            books.append(GutenbergBook(book_id=bid, author_label=author))

    print(f"Downloading {len(books)} Gutenberg books into: {raw_dir}")
    download_books(books, raw_dir, overwrite=args.overwrite)

    print("Building dataset from raw texts...")
    df = build_dataset_from_raw(raw_dir=raw_dir, processed_dir=processed_dir, min_total_samples=args.min_samples, seed=args.seed)
    dataset_csv = processed_dir / "dataset.csv"
    df.to_csv(dataset_csv, index=False)
    print(f"Saved dataset: {dataset_csv} (rows={len(df)})")

    print("Creating train/val/test splits...")
    train_df, val_df, test_df = stratified_split(df, seed=args.seed)
    save_splits(train_df, val_df, test_df, split_dir)

    print("Split sizes:")
    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
    print("Label distribution (train):")
    print(train_df["label"].value_counts().to_string())

    if len(df) < args.min_samples:
        print("\n[WARN] Total samples are below requested min_samples. "
              "Try adding more book IDs per author in src/lfd_classifier/config.py.")

if __name__ == "__main__":
    main()
