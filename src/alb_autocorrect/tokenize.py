"""Tokenization that keeps punctuation as separate tokens.

The tokenizer is Unicode-aware (``\p{L}`` / ``\p{N}``) so Albanian letters
``ë`` and ``ç`` are treated as ordinary word characters.
"""

from __future__ import annotations

from typing import List

import regex as re

_TOKEN_RE = re.compile(r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]", re.UNICODE)
_WORD_RE = re.compile(r"\p{L}+")
_PUNCT_RE = re.compile(r"[^\p{L}\p{N}\s]")


def tokenize(text: str) -> List[str]:
    """Split ``text`` into word, number and single-punctuation tokens."""
    return _TOKEN_RE.findall(text)


def is_word(tok: str) -> bool:
    """True if ``tok`` is made entirely of letters."""
    return bool(_WORD_RE.fullmatch(tok))


def is_punct(tok: str) -> bool:
    """True if ``tok`` is a single non-alphanumeric, non-space character."""
    return bool(_PUNCT_RE.fullmatch(tok))


def words(text: str) -> List[str]:
    """The word tokens of ``text``, in order (numbers and punctuation dropped)."""
    return [t for t in tokenize(text) if is_word(t)]
