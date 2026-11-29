"""Candidate generation: given a possibly-misspelled word, propose corrections.

Sources of candidates:
  1. Albanian diacritic confusions (c/ç, e/ë) - by far the most common error class
  2. Damerau-Levenshtein edit distance 1
  3. Pruned edit distance 2

Only candidates that exist in the lexicon are returned. Ranking of the returned
list is by frequency here; context-aware / edit-weighted ranking lives in
:mod:`alb_autocorrect.ranker`.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Set

from .lexicon import Lexicon

_CONFUSIONS: Dict[str, Sequence[str]] = {
    "c": ("ç",),
    "ç": ("c",),
    "e": ("ë",),
    "ë": ("e",),
    "C": ("Ç",),
    "Ç": ("C",),
    "E": ("Ë",),
    "Ë": ("E",),
}

_LETTERS = "abcdefghijklmnopqrstuvwxyzçë"


def _variants_by_confusions(word: str) -> Set[str]:
    """All words reachable by swapping confusable Albanian characters."""
    outs: Set[str] = {word}
    for i, ch in enumerate(word):
        repls = _CONFUSIONS.get(ch)
        if not repls:
            continue
        new_outs = set(outs)
        for base in outs:
            for r in repls:
                new_outs.add(base[:i] + r + base[i + 1:])
        outs = new_outs
    return outs


def _edits1(word: str) -> Set[str]:
    """Every string one Damerau-Levenshtein edit away from ``word``."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {L + R[1:] for L, R in splits if R}
    transposes = {L + R[1] + R[0] + R[2:] for L, R in splits if len(R) >= 2}
    replaces = {L + c + R[1:] for L, R in splits if R for c in _LETTERS}
    inserts = {L + c + R for L, R in splits for c in _LETTERS}
    return deletes | transposes | replaces | inserts


def generate_candidates(
    word: str,
    lexicon: Lexicon,
    max_edit_distance: int = 1,
    max_candidates: int = 12,
    use_morphology: bool = False,
) -> List[str]:
    """Return in-lexicon spelling candidates.

    Diacritic-restoration candidates (``ë`` / ``ç``) are always kept - they are
    the most likely correction in Albanian and must never be crowded out by the
    ``max_candidates`` cap. The rest are ranked by frequency, descending.

    With ``use_morphology`` the pool also includes correctly spelled inflected
    forms reachable from the word's stem (see :mod:`alb_autocorrect.morphology`).
    """
    w = word.lower()

    # Cheap, always-kept: differ from the input only in ë/ç.
    protected: Set[str] = {
        v for v in _variants_by_confusions(w) if v != w and lexicon.contains(v)
    }

    if use_morphology:
        from .morphology import morph_candidates

        protected |= {m for m in morph_candidates(w, lexicon) if m != w}

    other: Set[str] = set()
    e1_set: Set[str] = set()
    for e1 in _edits1(w):
        e1_set.add(e1)
        if lexicon.contains(e1) and e1 not in protected:
            other.add(e1)

    # Edit distance 2 is expensive; only reach for it when distance-1 and the
    # protected (diacritic / morphology) candidates have not produced much.
    if max_edit_distance >= 2 and len(protected) + len(other) < 3:
        prefix = w[:2] if len(w) >= 2 else w[:1]
        pruned_e1 = [x for x in e1_set if x.startswith(prefix)][:120]
        for e1 in pruned_e1:
            for e2 in _edits1(e1):
                if lexicon.contains(e2) and e2 not in protected:
                    other.add(e2)

    ranked_other = sorted(other, key=lambda x: (-lexicon.score(x), x))
    keep_other = ranked_other[: max(0, max_candidates - len(protected))]

    protected_sorted = sorted(protected, key=lambda x: (-lexicon.score(x), x))
    return protected_sorted + keep_other
