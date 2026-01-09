from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from lfd_classifier.config import (
    AUTHORS,
    DEFAULT_MIN_TOTAL_SAMPLES,
    DEFAULT_RANDOM_SEED,
    MIN_WORDS_PER_SAMPLE,
    TARGET_WORDS_PER_SAMPLE,
    MAX_WORDS_PER_SAMPLE,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
)
from lfd_classifier.utils.text import basic_clean, split_paragraphs, word_count

@dataclass
class DatasetPaths:
    raw_dir: Path
    processed_dir: Path
    dataset_csv: Path
    split_dir: Path

def _chunk_paragraphs(paras: List[str], rng: random.Random) -> List[str]:
    samples: List[str] = []
    buf: List[str] = []
    buf_words = 0

    def flush():
        nonlocal buf, buf_words
        if buf_words >= MIN_WORDS_PER_SAMPLE:
            samples.append(" ".join(buf).strip())
        buf = []
        buf_words = 0

    for p in paras:
        p = basic_clean(p)
        if not p:
            continue
        w = word_count(p)
        if w < 3:
            continue
        if buf_words + w <= MAX_WORDS_PER_SAMPLE:
            buf.append(p)
            buf_words += w
            # probabilistic flush around target to diversify sample sizes
            if buf_words >= TARGET_WORDS_PER_SAMPLE and rng.random() < 0.65:
                flush()
        else:
            flush()
            if w <= MAX_WORDS_PER_SAMPLE:
                buf = [p]
                buf_words = w
            else:
                # too long paragraph, split roughly by sentences
                sentences = p.split(". ")
                tmp = []
                tmp_words = 0
                for s in sentences:
                    s = s.strip()
                    if not s:
                        continue
                    sw = word_count(s)
                    if tmp_words + sw <= MAX_WORDS_PER_SAMPLE:
                        tmp.append(s)
                        tmp_words += sw
                        if tmp_words >= TARGET_WORDS_PER_SAMPLE and rng.random() < 0.7:
                            samples.append(" ".join(tmp).strip())
                            tmp, tmp_words = [], 0
                    else:
                        if tmp_words >= MIN_WORDS_PER_SAMPLE:
                            samples.append(" ".join(tmp).strip())
                        tmp, tmp_words = [s], sw
                if tmp_words >= MIN_WORDS_PER_SAMPLE:
                    samples.append(" ".join(tmp).strip())
    flush()
    # remove duplicates
    uniq = list(dict.fromkeys(samples))
    return uniq

def build_dataset_from_raw(raw_dir: Path, processed_dir: Path, min_total_samples: int = DEFAULT_MIN_TOTAL_SAMPLES,
                           seed: int = DEFAULT_RANDOM_SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    per_author: Dict[str, List[str]] = {a: [] for a in AUTHORS.keys()}

    for fp in raw_dir.glob("*.txt"):
        name = fp.stem
        if "__" not in name:
            continue
        author_label = name.split("__", 1)[0]
        if author_label not in per_author:
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        paras = split_paragraphs(text)
        samples = _chunk_paragraphs(paras, rng)
        per_author[author_label].extend(samples)

    # Ensure we have enough samples; balance classes
    counts = {a: len(v) for a, v in per_author.items()}
    min_class = min(counts.values()) if counts else 0
    if min_class == 0:
        raise RuntimeError(f"No samples created. Did you download the raw Gutenberg texts into {raw_dir}?")

    # Determine target per class
    n_classes = len(per_author)
    # Use ceil division so total samples >= requested min_total_samples when possible
    target_per_class = min(min_class, max(1, (min_total_samples + n_classes - 1) // n_classes))
    # If still below requested min_total_samples because of insufficient data,
    # we'll use min_class for all, but we warn in stdout in the CLI.
    target_per_class = min(target_per_class, min_class)

    rows = []
    for author, samples in per_author.items():
        rng.shuffle(samples)
        for s in samples[:target_per_class]:
            rows.append({"text": s, "label": author})

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    return df

def stratified_split(df: pd.DataFrame, seed: int = DEFAULT_RANDOM_SEED) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Stratified split: train / val / test
    from sklearn.model_selection import train_test_split

    train_df, temp_df = train_test_split(df, test_size=(1.0 - TRAIN_RATIO), random_state=seed, stratify=df["label"])
    # val+test split
    test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(temp_df, test_size=test_size, random_state=seed, stratify=temp_df["label"])
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

def load_splits(split_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(split_dir / "train.csv")
    val_df = pd.read_csv(split_dir / "val.csv")
    test_df = pd.read_csv(split_dir / "test.csv")
    return train_df, val_df, test_df