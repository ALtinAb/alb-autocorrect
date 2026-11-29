"""Candidate ranking and selection (the "decode" step of the noisy channel).

Given an observed token and a list of in-lexicon candidates, decide whether to
replace it and with what. Two paths:

1. **Diacritic restoration** - if the observed token is just a candidate with
   ë/ç dropped or swapped, restore it. This is the dominant Albanian error and
   is handled first and with a low bar, because "une" -> "unë" should win even
   though the unrelated word "në" is hundreds of times more frequent.

2. **General correction** - otherwise, score candidates by the noisy-channel
   objective ``log P(candidate) + log P(observed | candidate)`` and apply the
   best one only if it is clearly ahead and close enough to the input.

The step is conservative: when in doubt it leaves the token unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .channel import (
    channel_logprob,
    deaccent,
    diacritic_count,
    is_diacritic_restoration,
    weighted_edit_distance,
    word_logprob,
)
from .config import Config
from .lexicon import Lexicon

# --- tuning knobs (Phase 3 will tune these against the evaluation set) ------
# Diacritic restoration for an in-lexicon, diacritic-free token fires only when
#   (a) the token itself is not already common (below this frequency), and
#   (b) an accented twin is at least this many times more frequent.
# This keeps real words like "se", "te", "ne", "me" untouched while still
# restoring "une" -> "unë", "eshte" -> "është", "pune" -> "punë".
_DIACRITIC_OBSERVED_FREQ_CEIL = 20_000
# Kept at 2.0: raising it to 4.0 nudged aggregate precision up ~0.8 pp in the
# tuning sweep, but that is within one fold's SD and it stops restoring common
# real cases ("pershendetje", "pune"). See docs/notes/ranker-tuning.md.
_DIACRITIC_DOMINANCE = 2.0

# Valid diacritic-free Albanian words that happen to have a much more frequent
# accented twin. Without sentence context we cannot tell "te shtëpia" (correct)
# from "te" mistyped for "të", so we leave these alone.
_PROTECTED_DIACRITIC_FREE = frozenset({
    "se", "te", "ne", "me", "qe", "pe", "ke", "de", "ce", "je", "le",
})

# General (edit-distance) correction: how far ahead the winner must be, how
# close it must be to the input, and the shortest word we will touch this way
# (short words need sentence context we do not have yet).
_APPLY_MARGIN = 2.00          # log-prob units (~7x more probable)
_MAX_APPLY_DISTANCE = 1.60    # weighted edit distance
_MIN_CANDIDATE_FREQ = 3       # ignore hapax-level noise as a correction target
_MIN_GENERAL_LEN = 4
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoredCandidate:
    word: str
    distance: float
    logprob: float


def _min_candidate_freq(lexicon: Lexicon) -> int:
    """Frequency floor for a word to be a correction target - relaxed to 1 for
    a plain word list that has no frequency information."""
    return 1 if lexicon.is_uniform else _MIN_CANDIDATE_FREQ


def _is_affix_of(a: str, b: str) -> bool:
    """True if one word is the other plus a prefix/suffix.

    Such "corrections" almost always just add or strip an Albanian inflectional
    ending (``karrocierin`` -> ``karrocieri``, ``dashuroni`` -> ``dashuron``),
    which needs morphology, not edit distance.
    """
    lo, hi = sorted((a, b), key=len)
    return len(hi) - len(lo) <= 2 and (hi.startswith(lo) or hi.endswith(lo))


def _apply_case(original: str, replacement: str, lexicon: Lexicon, config: Config) -> str:
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    if config.titlecase_proper_nouns and lexicon.is_propn(replacement):
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _dominant_diacritic_twin(
    word: str, candidates: Sequence[str], lexicon: Lexicon
) -> Optional[str]:
    """The best accented twin of ``word``, if one clearly dominates it.

    Prefers twins that *add* diacritics (restoration); a twin that removes
    diacritics has to dominate far more strongly to be accepted.
    """
    obs_dia = diacritic_count(word)
    # restoration only: the twin must ADD diacritics, never remove them
    twins = [
        c
        for c in candidates
        if is_diacritic_restoration(word, c) and diacritic_count(c) > obs_dia
    ]
    if not twins:
        return None
    if lexicon.is_uniform:
        # no frequency signal: accept the twin on membership alone, preferring
        # the spelling with the most diacritics
        return max(twins, key=diacritic_count)
    best = max(twins, key=lexicon.score)
    observed_freq = max(lexicon.score(word), 1)  # 1 if OOV
    if lexicon.score(best) >= observed_freq * _DIACRITIC_DOMINANCE:
        return best
    return None


def _is_suspicious(word: str, candidates: Sequence[str], lexicon: Lexicon) -> bool:
    """Should this token be considered for correction at all?"""
    if word in _PROTECTED_DIACRITIC_FREE:
        return False
    if not lexicon.contains(word):
        return True
    if word != deaccent(word):
        # already has diacritics and is in the lexicon - trust it
        return False
    if lexicon.score(word) > _DIACRITIC_OBSERVED_FREQ_CEIL:
        # a common diacritic-free word - trust it
        return False
    return _dominant_diacritic_twin(word, candidates, lexicon) is not None


def score_candidates(
    observed: str,
    candidates: Sequence[str],
    lexicon: Lexicon,
    use_frequency: bool = True,
) -> List[ScoredCandidate]:
    """Attach a score to each candidate, best first.

    With ``use_frequency`` (default) the score is the noisy-channel
    log-probability ``log P(candidate) + log P(observed | candidate)``. Without
    it, candidates are ordered by edit distance alone - the baseline condition
    for hypothesis H1.
    """
    total = lexicon.total_count
    vocab = len(lexicon)
    out: List[ScoredCandidate] = []
    for cand in candidates:
        dist = weighted_edit_distance(observed.lower(), cand)
        if use_frequency:
            lp = word_logprob(lexicon.score(cand), total, vocab) + channel_logprob(dist)
        else:
            lp = -dist
        out.append(ScoredCandidate(cand, dist, lp))
    out.sort(key=lambda c: c.logprob, reverse=True)
    return out


def choose_best_candidate(
    original: str,
    candidates: Sequence[str],
    lexicon: Lexicon,
    config: Config,
) -> Optional[str]:
    """Return a replacement for ``original`` or ``None`` to leave it unchanged."""
    w = original.lower()
    if len(w) <= 1 or not candidates:
        return None
    if not _is_suspicious(w, candidates, lexicon):
        return None

    min_freq = _min_candidate_freq(lexicon)

    # --- Path 1: diacritic restoration -----------------------------------
    twin = _dominant_diacritic_twin(w, candidates, lexicon)
    if twin is not None and lexicon.score(twin) >= min_freq:
        return _apply_case(original, twin, lexicon, config)

    # --- Path 2: general noisy-channel correction -----------------------
    if lexicon.contains(w) or len(w) < _MIN_GENERAL_LEN:
        # rare in-vocab word, or too short to correct without context
        return None

    if config.use_morphology:
        from .morphology import is_plausible_form, is_valid_inflection_step

        if is_plausible_form(w, lexicon):
            # a valid inflected form the lexicon just does not list - keep it
            return None
    else:
        is_valid_inflection_step = None  # type: ignore[assignment]

    def _affix_ok(cand: str) -> bool:
        if not _is_affix_of(w, cand):
            return True
        # allow only "add a valid ending to reach a known word" (shkoll -> shkollë)
        return bool(
            config.use_morphology
            and len(cand) > len(w)
            and is_valid_inflection_step(w, cand, lexicon)
        )

    scored = [
        c
        for c in score_candidates(w, candidates, lexicon, config.use_frequency_ranking)
        if c.word != w
        and c.distance <= _MAX_APPLY_DISTANCE
        and lexicon.score(c.word) >= min_freq
        and _affix_ok(c.word)
        and diacritic_count(c.word) >= diacritic_count(w)  # never strip ë/ç
    ]
    if not scored:
        return None

    best = scored[0]
    if len(scored) >= 2 and (best.logprob - scored[1].logprob) < _APPLY_MARGIN:
        return None

    return _apply_case(original, best.word, lexicon, config)
