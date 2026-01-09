from __future__ import annotations

import re
from typing import Iterable, List

import nltk

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_NON_PRINT_RE = re.compile(r"[^\x09\x0A\x0D\x20-\x7E]")

def ensure_nltk() -> None:
    """Download minimal NLTK assets if missing."""
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

def basic_clean(text: str) -> str:
    """Lightweight cleaning: remove URLs, normalize whitespace, strip odd control chars."""
    text = _URL_RE.sub(" ", text)
    text = _NON_PRINT_RE.sub(" ", text)
    text = text.replace("\u00a0", " ")
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()

def split_paragraphs(text: str) -> List[str]:
    """Split into paragraphs using blank-line boundaries."""
    # normalize newlines
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
    return paras

def word_count(text: str) -> int:
    return len(text.split())

def tokenize_words(text: str) -> List[str]:
    ensure_nltk()
    # basic word tokenization
    return [w.lower() for w in nltk.word_tokenize(text)]

def lemmatize_words(words: Iterable[str]) -> List[str]:
    ensure_nltk()
    lemmatizer = nltk.WordNetLemmatizer()
    return [lemmatizer.lemmatize(w) for w in words]

def remove_stopwords(words: Iterable[str], language: str = "english") -> List[str]:
    ensure_nltk()
    sw = set(nltk.corpus.stopwords.words(language))
    return [w for w in words if w not in sw and re.search(r"[a-zA-Z]", w)]

def normalize_for_vectorizer(text: str) -> str:
    """Normalize text for BoW/TF-IDF: tokenize -> lemmatize -> stopword removal -> join."""
    words = tokenize_words(text)
    words = lemmatize_words(words)
    words = remove_stopwords(words)
    return " ".join(words)
