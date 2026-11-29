"""Build an Albanian word-frequency lexicon from a folder of ``.txt`` corpora.

Output format (TSV, UTF-8, LF): ``word<TAB>count`` sorted by count desc.

Usage:
    python -m alb_autocorrect.tools.build_lexicon \\
        --input-dir corpus_txt --output lexicons/sq_lexicon.tsv --min-count 3

The cleaner is tuned for two corpus types: plain literary text and
lightly-marked Wikipedia plain-text dumps.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import regex as re

from ..normalize import normalize_unicode

WORD_RE = re.compile(r"\p{L}+(?:['’]\p{L}+)?", re.UNICODE)

# Lines that are pure MediaWiki markup / metadata noise.
_WIKI_NOISE_LINE_RE = re.compile(
    r"^\s*(__[A-Z]+__|\{\{|\}\}|\||!|\{\||\|\}|#REDIRECT|thumb\b|frameless\b)",
    re.IGNORECASE,
)
# Inline markup fragments to drop before tokenizing.
_WIKI_INLINE_RE = re.compile(
    r"\[\[[^\]]*?\||\]\]|\[\[|https?://\S+|\{\{[^}]*\}\}|<[^>]+>|"
    r"\b\d+px\b|\blink=\S*|\balt=\S*",
    re.IGNORECASE,
)
# Namespace-prefixed lines (Kategoria:, Skedar:, File:, Image:, ...).
_WIKI_NS_RE = re.compile(
    r"^\s*(Kategoria|Kategori|Skedar|Skeda|File|Image|Media|Wikipedia|Portali|"
    r"Shabllon|Ndihmë|MediaWiki|Diskutim):",
    re.IGNORECASE,
)

ALB_ALPHABET = set("abcdefghijklmnopqrstuvwxyzçë")
_VOWELS = set("aeiouyë")

# High-frequency English function words that leak in from quoted passages and
# interface text inside the Albanian Wikipedia dump. Removed so they cannot act
# as correction candidates for Albanian words.
_ENGLISH_STOPWORDS = {
    "the", "of", "and", "to", "in", "is", "that", "for", "it", "was", "on",
    "with", "as", "are", "be", "at", "by", "this", "from", "or", "an", "not",
    "but", "have", "has", "had", "were", "they", "you", "all", "we", "can",
    "her", "his", "she", "he", "which", "their", "been", "would", "there",
    "will", "one", "if", "who", "when", "what", "up", "out", "so", "no", "de",
    "la", "el", "und", "der", "die", "das", "von", "ich", "ein", "les",
    "des", "du", "et", "il",
}


def is_good_word(word: str) -> bool:
    """Basic plausibility filter for an Albanian lexicon entry."""
    if not (2 <= len(word) <= 35):
        return False
    if len(set(word)) == 1:  # "aaaa"
        return False
    if not any(ch in _VOWELS for ch in word):
        return False
    if not all(ch in ALB_ALPHABET for ch in word):
        return False
    # Reject long consonant runs (usually markup / foreign strings).
    if re.search(r"[bcçdfgjklmnpqrstvxz]{5,}", word):
        return False
    return True


def iter_words_from_file(path: Path):
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = normalize_unicode(line)
            if _WIKI_NOISE_LINE_RE.match(line) or _WIKI_NS_RE.match(line):
                continue
            line = _WIKI_INLINE_RE.sub(" ", line)
            for m in WORD_RE.findall(line):
                w = m.lower().strip().strip("'’").lstrip("﻿")
                if w:
                    yield w


def build(input_dir: Path, min_count: int, max_words: int) -> list[tuple[str, int]]:
    txt_files = sorted(input_dir.rglob("*.txt"))
    if not txt_files:
        raise SystemExit(f"ERROR: no .txt files under {input_dir}")

    counter: Counter[str] = Counter()
    for i, fp in enumerate(txt_files, 1):
        print(f"[{i}/{len(txt_files)}] {fp}", file=sys.stderr)
        for w in iter_words_from_file(fp):
            counter[w] += 1

    print(f"unique tokens before filtering: {len(counter):,}", file=sys.stderr)
    kept = {
        w: c
        for w, c in counter.items()
        if c >= min_count and is_good_word(w) and w not in _ENGLISH_STOPWORDS
    }
    # NOTE: we deliberately do NOT drop diacritic-free forms here. Deciding that
    # "une" is a misspelling of "unë" but "se" is a real word distinct from "së"
    # is a correction-time decision (see ranker._is_suspicious), not a
    # lexicon-build decision - doing it here removes valid words.
    items = sorted(kept.items(), key=lambda x: (-x[1], x[0]))
    if max_words > 0:
        items = items[:max_words]
    print(f"entries after filtering: {len(items):,}", file=sys.stderr)
    return items


def write_lexicon(items: Sequence[tuple[str, int]], path: Path) -> None:
    """Write ``word<TAB>count`` lines (UTF-8, LF)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for w, c in items:
            f.write(f"{w}\t{c}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=0)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    if not input_dir.is_dir():
        raise SystemExit(f"ERROR: not a directory: {input_dir}")

    write_lexicon(build(input_dir, args.min_count, args.max_words), output_path)
    print(f"wrote {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
