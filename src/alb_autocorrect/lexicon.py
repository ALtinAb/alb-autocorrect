"""Frequency lexicon loading and lookup.

A lexicon maps a lowercased word to an integer frequency (higher = more common)
and optionally tags some entries as proper nouns (``PROPN``). Lexicons are the
knowledge source for both candidate filtering and ranking.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from .config import Config

# Bundled lexicons, in order of preference. The large one is built from the
# Albanian Wikipedia dump + literary corpus and cleaned of diacritic-dropped
# misspellings (see tools/build_lexicon.py); the small one is a hand-written
# fallback so the package still works if package data is stripped.
_DEFAULT_LEXICON_GZ = "sq_freq.txt.gz"
_FALLBACK_LEXICON = "sq_freq_small.txt"


@dataclass(frozen=True)
class Lexicon:
    freq: Dict[str, int]
    propn: set[str]

    def score(self, word: str) -> int:
        return self.freq.get(word, 0)

    def contains(self, word: str) -> bool:
        return word in self.freq

    def is_propn(self, word: str) -> bool:
        return word in self.propn

    def __len__(self) -> int:
        return len(self.freq)

    @property
    def total_count(self) -> int:
        """Sum of all frequencies (cached)."""
        cached = getattr(self, "_total_count", None)
        if cached is None:
            cached = sum(self.freq.values())
            object.__setattr__(self, "_total_count", cached)
        return cached

    @property
    def is_uniform(self) -> bool:
        """True for a plain word list with no real frequency information
        (e.g. a dictionary loaded as ``word<TAB>1``). The ranker falls back to
        membership-only logic in that case."""
        cached = getattr(self, "_is_uniform", None)
        if cached is None:
            cached = (max(self.freq.values(), default=0) <= 2)
            object.__setattr__(self, "_is_uniform", cached)
        return cached


def _load_freq_from_lines(lines: Iterable[str]) -> Tuple[Dict[str, int], set[str]]:
    """Parse a frequency lexicon.

    Accepts either:
      - TSV: ``word<TAB>count[<TAB>TAG]``
      - Whitespace: ``word<space(s)>count[<space>TAG]``

    Optional TAG: ``PROPN`` (proper noun). Words are lowercased for lookup.
    """
    freq: Dict[str, int] = {}
    propn: set[str] = set()

    for raw in lines:
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue

        parts = raw.split("\t") if "\t" in raw else raw.split()
        if len(parts) < 2:
            continue

        w = parts[0].strip().lower()
        w = w.lstrip("﻿")  # strip UTF-8 BOM if present (common on Windows)
        c = parts[1].strip()
        tag = parts[2].strip().upper() if len(parts) >= 3 else ""

        if not w:
            continue

        try:
            freq[w] = int(c)
        except ValueError:
            continue

        if tag == "PROPN":
            propn.add(w)

    return freq, propn


def load_default_lexicon() -> Lexicon:
    """Load the Albanian frequency lexicon bundled with the wheel.

    Prefers the large gzipped corpus lexicon; falls back to the tiny hand-written
    list if the bundled data is unavailable.
    """
    data = resources.files("alb_autocorrect.data")

    gz = data.joinpath(_DEFAULT_LEXICON_GZ)
    if gz.is_file():
        with gz.open("rb") as raw:
            text = gzip.decompress(raw.read()).decode("utf-8")
        freq, propn = _load_freq_from_lines(text.splitlines())
        if freq:
            return Lexicon(freq=freq, propn=propn)

    with data.joinpath(_FALLBACK_LEXICON).open("r", encoding="utf-8") as f:
        freq, propn = _load_freq_from_lines(f)
    return Lexicon(freq=freq, propn=propn)


def load_lexicon_from_path(path: Path) -> Lexicon:
    if not path.exists():
        raise FileNotFoundError(f"Lexicon file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Lexicon path is not a file: {path}")

    with path.open("r", encoding="utf-8") as f:
        freq, propn = _load_freq_from_lines(f)

    if not freq:
        raise ValueError(f"Lexicon is empty or invalid format: {path}")

    return Lexicon(freq=freq, propn=propn)


# Cache lexicons by source key (None -> built-in default).
_LEXICON_CACHE: Dict[Optional[Path], Lexicon] = {None: load_default_lexicon()}


def get_lexicon(config: Optional[Config] = None) -> Lexicon:
    """Return a cached lexicon selected by ``config`` (or the built-in default)."""
    cfg = config or Config.from_env()
    key = cfg.lexicon_path

    if key in _LEXICON_CACHE:
        return _LEXICON_CACHE[key]

    lex = load_lexicon_from_path(key)  # type: ignore[arg-type]
    _LEXICON_CACHE[key] = lex
    return lex
