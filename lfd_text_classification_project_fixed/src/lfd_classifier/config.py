from __future__ import annotations

# Project Gutenberg book IDs (public domain). We use multiple books per author
# then split into ~200-350 word chunks to create >= 2,000 labeled samples.

AUTHORS = {
    # author_label: list of Gutenberg book IDs
    "austen": [1342, 158, 161, 105, 121],          # Pride and Prejudice, Emma, Sense and Sensibility, Persuasion, Northanger Abbey
    "twain": [74, 76, 1837, 102, 86],              # Tom Sawyer, Huckleberry Finn, The Prince and the Pauper, A Tramp Abroad, A Connecticut Yankee in King Arthur's Court
    "dickens": [98, 1400, 730, 766, 46],           # A Tale of Two Cities, Great Expectations, Oliver Twist, David Copperfield, A Christmas Carol
}

DEFAULT_RANDOM_SEED = 42

# Chunking
MIN_WORDS_PER_SAMPLE = 180
TARGET_WORDS_PER_SAMPLE = 260
MAX_WORDS_PER_SAMPLE = 380

# Balance target (per class). The dataset builder will cap each class to the same count.
DEFAULT_MIN_TOTAL_SAMPLES = 2000

# Splits
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15