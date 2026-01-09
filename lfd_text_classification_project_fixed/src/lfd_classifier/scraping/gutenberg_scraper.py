from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import requests
from tqdm import tqdm

START_RE = re.compile(r"\*\*\*\s*START OF (THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*", re.IGNORECASE)

@dataclass(frozen=True)
class GutenbergBook:
    book_id: int
    author_label: str

def _candidate_urls(book_id: int) -> list[str]:
    # Gutenberg provides multiple mirrors/patterns; we try several.
    return [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt.utf8",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt.utf-8",
    ]

def fetch_book_text(book_id: int, timeout: int = 30) -> str:
    last_err: Optional[Exception] = None
    for url in _candidate_urls(book_id):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "lfd-classifier/1.0 (educational project)"})
            if r.status_code == 200 and len(r.text) > 1000:
                return r.text
        except Exception as e:
            last_err = e
            continue
    if last_err:
        raise RuntimeError(f"Failed to fetch book {book_id}. Last error: {last_err}")
    raise RuntimeError(f"Failed to fetch book {book_id}. Tried multiple Gutenberg URL patterns.")

def strip_gutenberg_header_footer(text: str) -> str:
    lines = text.splitlines()
    start_idx = 0
    end_idx = len(lines)
    for i, line in enumerate(lines):
        if START_RE.search(line):
            start_idx = i + 1
            break
    for i in range(len(lines)-1, -1, -1):
        if END_RE.search(lines[i]):
            end_idx = i
            break
    core = "\n".join(lines[start_idx:end_idx]).strip()
    # remove obvious table-of-contents blocks in some files
    core = re.sub(r"\n\s*\[Illustration\]\s*\n", "\n", core, flags=re.IGNORECASE)
    return core

def download_books(books: Iterable[GutenbergBook], out_dir: Path, overwrite: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for b in tqdm(list(books), desc="Downloading Gutenberg books"):
        out_path = out_dir / f"{b.author_label}__{b.book_id}.txt"
        if out_path.exists() and not overwrite:
            continue
        raw = fetch_book_text(b.book_id)
        core = strip_gutenberg_header_footer(raw)
        out_path.write_text(core, encoding="utf-8")
