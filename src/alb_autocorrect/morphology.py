"""Rule-based Albanian morphology.

Albanian is heavily inflected: a single noun lemma has ~10 surface forms
(indefinite/definite x singular/plural x case) and a verb many more. A
fixed-size frequency lexicon therefore never contains every valid form, so a
pure edit-distance corrector "fixes" perfectly good inflected words by chopping
their endings off.

This module provides:

* :func:`analyze` - segment a word into ``stem + ending`` hypotheses.
* :func:`is_plausible_form` - is this (possibly OOV) word a regular inflection
  of something the lexicon knows?  Used as a precision filter: if yes, leave it
  alone.
* :func:`inflect` / :func:`morph_candidates` - generate correctly spelled
  inflected forms of a stem, to enrich the candidate pool.

The paradigm tables below are facts of standard Albanian grammar. They were
cross-checked against the ``sq_AL`` Hunspell affix file (L. Kelmendi, 2009, GPL
- consulted as a reference, not redistributed) and the morphological
descriptions in Kote, Lame & Çano (2019) and Sadiku & Biba (2012).
"""

from __future__ import annotations

from typing import Iterator, List, NamedTuple, Sequence

from .channel import deaccent
from .lexicon import Lexicon

# --- paradigm data --------------------------------------------------------

# Nominal endings (noun / adjective): definite article, plural, and oblique
# (genitive / dative / ablative) singular and plural. Longest first.
_NOMINAL_ENDINGS: Sequence[str] = (
    "ëvet", "evet", "avet",
    "ëve", "eve", "ave", "vet",
    "ësh", "esh", "ash",
    "ët", "et", "të", "it", "ut", "in", "un",
    "ja", "së", "ra", "sh", "ve",
    "a", "e", "i", "u", "t", "n", "ë", "s",
)

# Verbal endings: present, imperfect, aorist, admirative, participle. Longest
# first.
_VERBAL_ENDINGS: Sequence[str] = (
    "shim", "shit", "shin", "jmë", "jnë", "nim", "nit", "nin",
    "keni", "kemi", "kam", "kan", "uar", "ur",
    "am", "at", "an", "më", "ni", "in", "en", "ja", "je", "te",
    "va", "ve", "sh", "ke", "ka",
    "a", "e", "i", "u", "n", "j", "ë",
)

_ALL_ENDINGS: Sequence[str] = tuple(
    sorted(set(_NOMINAL_ENDINGS) | set(_VERBAL_ENDINGS), key=len, reverse=True)
)

# Endings safe to *append* to a stem when generating corrections (a small,
# high-precision subset - we would rather miss a correction than invent a form).
_GENERATIVE_ENDINGS: Sequence[str] = (
    "ë", "a", "i", "u", "e", "t", "n",
    "ja", "së", "it", "ut", "in", "un", "të", "et", "ët",
    "ve", "ëve", "eve", "ave",
)

_PREFIXES: Sequence[str] = (
    "çrr", "ç", "sh", "zh", "për", "pa", "mos", "ri", "mbi", "nën",
    "stër", "keq", "jo", "kundër", "para",
)

# Consonant mutations that occur before plural / definite endings; map the
# mutated onset back to the singular stem onset (mik -> miq, zog -> zogj).
_STEM_UNMUTATIONS: Sequence[tuple[str, str]] = (
    ("q", "k"), ("gj", "g"), ("j", "ll"), ("ç", "k"),
)

_MIN_STEM_LEN = 2
_MIN_STEM_FREQ = 1  # stem must be a real lexicon entry


class Analysis(NamedTuple):
    stem: str
    ending: str
    kind: str  # "nominal" | "verbal" | "prefix" | "identity"


# --- segmentation -------------------------------------------------------

def segmentations(word: str) -> Iterator[tuple[str, str]]:
    """Yield ``(stem, ending)`` splits of ``word`` for every known ending.

    Always yields ``(word, "")`` first. Also yields de-mutated stems so that
    e.g. ``miq`` -> stem ``mik``.
    """
    yield word, ""
    for end in _ALL_ENDINGS:
        if len(word) > len(end) + _MIN_STEM_LEN - 1 and word.endswith(end):
            stem = word[: -len(end)]
            yield stem, end
            for mutated, base in _STEM_UNMUTATIONS:
                if stem.endswith(mutated):
                    yield stem[: -len(mutated)] + base, end


def analyze(word: str, lexicon: Lexicon) -> List[Analysis]:
    """Return morphological analyses whose stem is a known lexicon word."""
    w = word.lower()
    out: List[Analysis] = []
    seen: set[tuple[str, str]] = set()

    for stem, ending in segmentations(w):
        if len(stem) < _MIN_STEM_LEN or (stem, ending) in seen:
            continue
        seen.add((stem, ending))
        for cand_stem in (stem, stem + "ë", stem + "j"):
            if lexicon.score(cand_stem) >= _MIN_STEM_FREQ:
                kind = "identity" if ending == "" else (
                    "verbal" if ending in _VERBAL_ENDINGS else "nominal"
                )
                out.append(Analysis(cand_stem, ending, kind))
                break

    for pfx in _PREFIXES:
        if w.startswith(pfx) and len(w) - len(pfx) >= _MIN_STEM_LEN:
            rest = w[len(pfx):]
            if lexicon.score(rest) >= _MIN_STEM_FREQ:
                out.append(Analysis(rest, pfx, "prefix"))

    return out


# --- precision filter --------------------------------------------------

def is_plausible_form(word: str, lexicon: Lexicon) -> bool:
    """True if ``word`` is a lexicon word or a regular inflection of one.

    When this is true the corrector should not apply an edit-distance change:
    the word is very likely a valid form that is simply missing from the
    fixed-size lexicon.
    """
    w = word.lower()
    if lexicon.contains(w):
        return True
    stem_floor = 1 if lexicon.is_uniform else 5
    for a in analyze(w, lexicon):
        if a.kind == "identity":
            continue
        if lexicon.score(a.stem) >= stem_floor:
            return True
    return False


# --- generation ------------------------------------------------------

def inflect(stem: str) -> set[str]:
    """Generate common surface forms of ``stem`` (over-generates slightly)."""
    stem = stem.lower()
    base = stem[:-1] if stem.endswith("ë") else stem
    forms = {stem}
    for end in _GENERATIVE_ENDINGS:
        forms.add(base + end)
        forms.add(stem + end)
    return forms


def morph_candidates(word: str, lexicon: Lexicon, max_out: int = 24) -> List[str]:
    """In-lexicon inflected forms reachable from ``word``'s stem hypotheses."""
    w = word.lower()
    dw = deaccent(w)
    out: set[str] = set()
    for a in analyze(w, lexicon):
        for form in inflect(a.stem):
            if form != w and lexicon.contains(form):
                # keep only forms that stay close to what was typed
                if abs(len(form) - len(w)) <= 3 and deaccent(form)[:3] == dw[:3]:
                    out.add(form)
    ranked = sorted(out, key=lambda x: (-lexicon.score(x), x))
    return ranked[:max_out]


def is_valid_inflection_step(shorter: str, longer: str, lexicon: Lexicon) -> bool:
    """True if ``longer`` == ``shorter`` + a recognised ending and ``longer`` is
    a plausible inflection (used to allow "shkoll" -> "shkollë")."""
    if not longer.startswith(shorter) or longer == shorter:
        return False
    ending = longer[len(shorter):]
    return ending in _GENERATIVE_ENDINGS and lexicon.contains(longer)
