"""Harvest *real* Albanian spelling errors from naturally noisy text.

The GitHub Typo Corpus (the usual multilingual source) is no longer downloadable
- its S3 bucket was removed. Instead we mine the Albanian Wikipedia corpus,
which is full of genuine user-produced errors, chiefly dropped ``ë`` / ``ç``:
a sentence containing a diacritic-free token whose accented twin is far more
frequent in the lexicon is a real error whose correction we know.

This yields real (not synthetic) pairs, but skewed toward the diacritic error
class. That limitation is stated in the thesis; the synthetic set covers the
other error types.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import regex as re

from ..channel import deaccent
from ..lexicon import Lexicon
from ..tokenize import words
from .dataset import BAD_SENT_CHARS, Pair, iter_corpus_sentences

_DOMINANCE = 20.0          # accented twin must be this many x more frequent
_MAX_ERRORS_PER_SENTENCE = 2
_MIN_ALBANIAN_RATIO = 0.55  # reject English / other-language sentences

# Words that betray an English passage (GNU/GFDL licence text is all over sqwiki).
_ENGLISH_MARKERS = {
    "the", "of", "and", "is", "are", "to", "in", "that", "this", "which",
    "with", "for", "you", "not", "be", "or", "as", "it", "document", "license",
    "software", "version", "copy", "work", "may", "any",
}


def _build_twin_map(lexicon: Lexicon) -> Dict[str, str]:
    """``diacritic-free key -> most frequent accented spelling`` (one pass)."""
    twin: Dict[str, str] = {}
    for word, freq in lexicon.freq.items():
        if "ë" not in word and "ç" not in word:
            continue
        key = deaccent(word)
        cur = twin.get(key)
        if cur is None or freq > lexicon.score(cur):
            twin[key] = word
    return twin


def harvest_pairs(
    corpus_paths: Sequence[Path],
    lexicon: Lexicon,
    max_pairs: int = 2000,
    min_len: int = 30,
    max_len: int = 200,
) -> List[Pair]:
    """Return ``(correct, misspelled)`` pairs mined from the corpus."""
    twin_map = _build_twin_map(lexicon)
    pairs: List[Pair] = []
    seen: set[str] = set()

    for sent in iter_corpus_sentences(corpus_paths):
        _consider(sent, twin_map, lexicon, pairs, seen, min_len, max_len)
        if len(pairs) >= max_pairs:
            break
    return pairs


def _consider(sent, twin_map, lexicon, pairs, seen, min_len, max_len) -> None:
    if not (min_len <= len(sent) <= max_len) or BAD_SENT_CHARS.search(sent):
        return
    sent_words = words(sent)
    lower = [w.lower() for w in sent_words]
    if len(lower) < 5:
        return
    if _ENGLISH_MARKERS.intersection(lower):
        return
    known = sum(1 for w in lower if lexicon.contains(w) or lexicon.contains(deaccent(w)))
    if known / len(lower) < _MIN_ALBANIAN_RATIO:
        return

    # Fix by targeted, boundary-safe replacement so original spacing/punctuation
    # is preserved exactly.
    corrected = sent
    n_fixed = 0
    for tok in dict.fromkeys(sent_words):
        if len(tok) < 3:
            continue
        low = tok.lower()
        if deaccent(low) != low:
            continue
        best = twin_map.get(low)
        if best is None:
            continue
        if lexicon.score(best) < max(lexicon.score(low), 1) * _DOMINANCE:
            continue
        repl = best[:1].upper() + best[1:] if tok[:1].isupper() else best
        new = re.sub(rf"(?<![\p{{L}}]){re.escape(tok)}(?![\p{{L}}])", repl, corrected, count=1)
        if new != corrected:
            corrected = new
            n_fixed += 1
        if n_fixed >= _MAX_ERRORS_PER_SENTENCE:
            break

    if n_fixed == 0 or corrected == sent or corrected in seen:
        return
    seen.add(corrected)
    pairs.append(Pair(correct=corrected, noisy=sent, source="wiki-harvested"))
