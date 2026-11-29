"""Error model (the "channel" in a noisy-channel speller).

Two things live here:

* :func:`deaccent` and :func:`is_diacritic_restoration` - support for treating
  missing ``ë`` / ``ç`` as its own, dominant error class in Albanian web text.
* :func:`weighted_edit_distance` - a Damerau-Levenshtein distance where a missing
  or wrong diacritic costs far less than inserting, deleting or substituting a
  real letter, plus :func:`channel_logprob` which turns that cost into
  ``log P(observed | candidate)``.
"""

from __future__ import annotations

from functools import lru_cache
from math import log

# Per-operation costs. Diacritic confusions are cheap because dropping ë/ç is
# how a large share of Albanian text is typed; inserting or deleting a whole
# letter is treated as comparatively unlikely.
COST_DIACRITIC = 0.10
COST_TRANSPOSE = 1.10
COST_SUBSTITUTE = 1.60
COST_INSERT = 1.40
COST_DELETE = 1.60

# log P(observed | candidate) ~= -_CHANNEL_K * weighted_distance
_CHANNEL_K = 2.3

_DIACRITIC_PAIRS = {("e", "ë"), ("ë", "e"), ("c", "ç"), ("ç", "c")}
_TRANS = str.maketrans({"ë": "e", "ç": "c", "Ë": "E", "Ç": "C"})


def deaccent(word: str) -> str:
    """Strip Albanian diacritics: ``ë -> e``, ``ç -> c``."""
    return word.translate(_TRANS)


def diacritic_count(word: str) -> int:
    """Number of ë/ç characters in ``word`` (case-insensitive)."""
    return sum(ch in "ëçËÇ" for ch in word)


def is_diacritic_restoration(observed: str, candidate: str) -> bool:
    """True if ``candidate`` differs from ``observed`` only in ë/ç placement."""
    return (
        observed != candidate
        and len(observed) == len(candidate)
        and deaccent(observed.lower()) == deaccent(candidate.lower())
    )


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if (a, b) in _DIACRITIC_PAIRS:
        return COST_DIACRITIC
    return COST_SUBSTITUTE


@lru_cache(maxsize=100_000)
def weighted_edit_distance(a: str, b: str, ceiling: float = 4.0) -> float:
    """Damerau-Levenshtein distance with diacritic-aware costs.

    Returns ``ceiling`` (or more) if the true distance exceeds it; callers use
    that as "too far to be a plausible correction".
    """
    a = a.lower()
    b = b.lower()
    la, lb = len(a), len(b)
    if a == b:
        return 0.0
    if abs(la - lb) > ceiling / min(COST_INSERT, COST_DELETE) + 1:
        return ceiling

    prev2 = [0.0] * (lb + 1)
    prev = [j * COST_INSERT for j in range(lb + 1)]
    for i in range(1, la + 1):
        cur = [i * COST_DELETE] + [0.0] * lb
        row_min = cur[0]
        for j in range(1, lb + 1):
            cost_sub = prev[j - 1] + _sub_cost(a[i - 1], b[j - 1])
            cost_del = prev[j] + COST_DELETE
            cost_ins = cur[j - 1] + COST_INSERT
            best = min(cost_sub, cost_del, cost_ins)
            if (
                i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                best = min(best, prev2[j - 2] + COST_TRANSPOSE)
            cur[j] = best
            if best < row_min:
                row_min = best
        if row_min >= ceiling:
            return ceiling
        prev2, prev = prev, cur
    return min(prev[lb], ceiling)


def channel_logprob(distance: float) -> float:
    """``log P(observed | candidate)`` for a given weighted edit distance."""
    return -_CHANNEL_K * distance


def word_logprob(freq: int, total: int, vocab: int) -> float:
    """``log P(candidate)`` with add-one (Laplace) smoothing."""
    return log((freq + 1.0) / (total + vocab))
