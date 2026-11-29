"""Text normalization for Albanian input.

Normalization is deliberately conservative: it fixes Unicode form, whitespace,
quote characters and punctuation spacing, but never changes words. Word-level
correction happens later in the pipeline (see :mod:`alb_autocorrect.candidates`
and :mod:`alb_autocorrect.ranker`).
"""

from __future__ import annotations

import unicodedata

import regex as re

_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_SPACE_AROUND_QUOTES_RE = re.compile(r"\s*([\"“”‘’'])\s*")


def normalize_unicode(text: str) -> str:
    """Fold to a single canonical Unicode form (NFKC then NFC)."""
    text = unicodedata.normalize("NFKC", text)
    text = unicodedata.normalize("NFC", text)
    return text


def normalize_quotes(text: str) -> str:
    """Replace typographic quotes with straight ASCII quotes."""
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace to a single space and strip the ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_spacing_punctuation(text: str) -> str:
    """Remove spaces before punctuation, ensure one space after it, tidy quotes."""
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = re.sub(r"([,.;:!?])([^\s\"'])", r"\1 \2", text)
    text = _SPACE_AROUND_QUOTES_RE.sub(r"\1", text)
    return text


def normalize(text: str) -> str:
    """Run the full normalization chain."""
    out = normalize_unicode(text)
    out = normalize_quotes(out)
    out = normalize_whitespace(out)
    out = normalize_spacing_punctuation(out)
    return out

