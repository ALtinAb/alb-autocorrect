"""Build evaluation data: gold sentences and their misspelled counterparts.

Two sources of misspellings:

* **Synthetic** - :func:`corrupt_sentence` injects errors into correct text with
  a configurable mix of error types. The default mix is weighted toward
  dropped ``ë`` / ``ç``, which the literature identifies as the dominant real
  error in Albanian (Kadriu & Zejnullahu; arXiv:1901.04216).
* **Real** - :func:`read_pairs_csv` loads ``(correct, misspelled)`` rows
  harvested from resources such as the GitHub Typo Corpus.

Corruption never splits or merges tokens, so gold / noisy / predicted sentences
always have the same token count and can be aligned by index (see
:mod:`alb_autocorrect.eval.metrics`).
"""

from __future__ import annotations

import csv
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from ..channel import deaccent
from ..tokenize import is_word, tokenize

# --- error model --------------------------------------------------------

DEFAULT_ERROR_WEIGHTS: Dict[str, float] = {
    "diacritic": 0.55,
    "keyboard": 0.15,
    "delete": 0.10,
    "insert": 0.08,
    "substitute": 0.07,
    "transpose": 0.05,
}

# Albanian QWERTY-ish neighbours for keyboard-slip errors.
_KEYBOARD_NEIGHBOURS: Dict[str, str] = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "rgy", "y": "tuh",
    "u": "yij", "i": "uok", "o": "ipl", "p": "o",
    "a": "qsz", "s": "awdz", "d": "serfc", "f": "drtgv", "g": "ftyhb",
    "h": "gyujn", "j": "huikm", "k": "jiol", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn",
    "n": "bhjm", "m": "njk",
    "ë": "e", "ç": "c",
}

_LETTERS = "abcdefghijklmnopqrstuvwxyzëç"


@dataclass(frozen=True)
class Pair:
    correct: str
    noisy: str
    source: str = "synthetic"


# --- single-word corruption -------------------------------------------

def _drop_diacritic(word: str, rng: random.Random) -> str:
    positions = [i for i, ch in enumerate(word) if ch in "ëçËÇ"]
    if not positions:
        return word
    i = rng.choice(positions)
    return word[:i] + deaccent(word[i]) + word[i + 1:]


def _keyboard_slip(word: str, rng: random.Random) -> str:
    idx = [i for i, ch in enumerate(word.lower()) if ch in _KEYBOARD_NEIGHBOURS]
    if not idx:
        return word
    i = rng.choice(idx)
    repl = rng.choice(_KEYBOARD_NEIGHBOURS[word[i].lower()])
    if word[i].isupper():
        repl = repl.upper()
    return word[:i] + repl + word[i + 1:]


def _delete(word: str, rng: random.Random) -> str:
    if len(word) <= 2:
        return word
    i = rng.randrange(len(word))
    return word[:i] + word[i + 1:]


def _insert(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word) + 1)
    return word[:i] + rng.choice(_LETTERS) + word[i:]


def _substitute(word: str, rng: random.Random) -> str:
    if not word:
        return word
    i = rng.randrange(len(word))
    return word[:i] + rng.choice(_LETTERS) + word[i + 1:]


def _transpose(word: str, rng: random.Random) -> str:
    if len(word) < 2:
        return word
    i = rng.randrange(len(word) - 1)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


_CORRUPTORS = {
    "diacritic": _drop_diacritic,
    "keyboard": _keyboard_slip,
    "delete": _delete,
    "insert": _insert,
    "substitute": _substitute,
    "transpose": _transpose,
}


def corrupt_word(
    word: str,
    rng: random.Random,
    weights: Dict[str, float] = DEFAULT_ERROR_WEIGHTS,
) -> str:
    """Apply one randomly chosen error to ``word`` (may be a no-op)."""
    types = list(weights)
    kind = rng.choices(types, weights=[weights[t] for t in types], k=1)[0]
    out = _CORRUPTORS[kind](word, rng)
    return out if out and " " not in out else word


# --- sentence corruption --------------------------------------------

def corrupt_sentence(
    sentence: str,
    rng: random.Random,
    error_rate: float = 0.15,
    weights: Dict[str, float] = DEFAULT_ERROR_WEIGHTS,
    min_word_len: int = 3,
    short_rng: Optional[random.Random] = None,
) -> Tuple[str, List[int]]:
    """Return ``(noisy_sentence, corrupted_word_indices)``.

    ``error_rate`` is the probability each eligible word is corrupted. Token
    count is preserved.

    Words shorter than ``min_word_len`` are left alone unless ``short_rng`` is
    given. Then a short word containing ``ë`` / ``ç`` (*të*, *në*, *që* ...)
    loses the diacritic with the probability at which a longer word receives a
    diacritic error (``error_rate`` x the diacritic share of ``weights``). The
    draws come from ``short_rng`` only, so all other errors are the same with
    and without it.
    """
    tokens = tokenize(sentence)
    corrupted: List[int] = []
    p_short = error_rate * weights.get("diacritic", 0.0) / sum(weights.values())
    for i, tok in enumerate(tokens):
        if not is_word(tok):
            continue
        if len(tok) < min_word_len:
            if short_rng is not None and any(ch in "ëçËÇ" for ch in tok) and short_rng.random() < p_short:
                tokens[i] = _drop_diacritic(tok, short_rng)
                corrupted.append(i)
            continue
        if rng.random() < error_rate:
            new = corrupt_word(tok, rng, weights)
            if new != tok:
                tokens[i] = new
                corrupted.append(i)
    return _rejoin(tokens), corrupted


_NO_SPACE_BEFORE = set(",.;:!?)]}%’”") | {"'", '"', "..."}
_NO_SPACE_AFTER = set("([{‘“") | {"'", '"'}


def _rejoin(tokens: Sequence[str]) -> str:
    out: List[str] = []
    for i, tok in enumerate(tokens):
        if i == 0:
            out.append(tok)
            continue
        prev = tokens[i - 1]
        if tok in _NO_SPACE_BEFORE or prev in _NO_SPACE_AFTER:
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out)


def replace_words(sentence: str, chooser: Callable[[int, str], str]) -> str:
    """Rebuild ``sentence`` with its k-th word token replaced by ``chooser(k, word)``."""
    out: List[str] = []
    k = 0
    for tok in tokenize(sentence):
        if is_word(tok):
            out.append(chooser(k, tok))
            k += 1
        else:
            out.append(tok)
    return _rejoin(out)


def make_synthetic_pairs(
    sentences: Iterable[str],
    rng: random.Random,
    error_rate: float = 0.15,
    weights: Dict[str, float] = DEFAULT_ERROR_WEIGHTS,
    keep_clean: bool = True,
) -> List[Pair]:
    """Corrupt each sentence once. ``keep_clean`` keeps sentences that came out
    unchanged (they measure false-positive behaviour)."""
    pairs: List[Pair] = []
    for s in sentences:
        noisy, changed = corrupt_sentence(s, rng, error_rate, weights)
        if changed or keep_clean:
            pairs.append(Pair(correct=s, noisy=noisy, source="synthetic"))
    return pairs


# --- corpus loading -------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")
_WHITESPACE = re.compile(r"\s+")
BAD_SENT_CHARS = re.compile(r"[0-9\"|_\[\]<>@=]")   # digits / markup: not running prose


def iter_corpus_sentences(paths: Sequence[Path]) -> Iterator[str]:
    """Stream sentences (NFC, whitespace collapsed, stripped) from plain-text files.

    The files are read in chunks and normalised per chunk, not all at once - NFC
    on a 300 MB string alone takes ~2 min.
    """
    for p in paths:
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            buf = ""
            for chunk in iter(lambda: fh.read(1 << 20), ""):
                buf = _WHITESPACE.sub(" ", unicodedata.normalize("NFC", buf + chunk))
                sents = _SENT_SPLIT.split(buf)
                buf = sents.pop()  # last piece may be incomplete
                for s in sents:
                    yield s.strip()


def load_corpus_sentences(
    paths: Sequence[Path],
    min_len: int = 30,
    max_len: int = 200,
    require_diacritics: bool = True,
    max_sentences: int = 0,
    stride: int = 1,
) -> List[str]:
    """Extract clean-looking sentences from plain-text corpus files.

    Stops as soon as ``max_sentences`` is reached. With ``stride`` > 1 only every
    ``stride``-th qualifying sentence is kept, which spreads the sample across
    the whole file instead of taking the first articles only.
    """
    out: List[str] = []
    seen_ok = 0
    for s in iter_corpus_sentences(paths):
        if not (min_len <= len(s) <= max_len):
            continue
        if BAD_SENT_CHARS.search(s):
            continue
        if any(len(w) == 1 and w.lower() not in "eiau" for w in s.split()):
            continue
        if require_diacritics and "ë" not in s and "ç" not in s:
            continue
        seen_ok += 1
        if stride > 1 and (seen_ok - 1) % stride:
            continue
        out.append(s)
        if max_sentences and len(out) >= max_sentences:
            break
    return out


# --- CSV I/O -------------------------------------------------------

def write_pairs_csv(path: Path, pairs: Sequence[Pair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["correct", "misspelled", "source"])
        for p in pairs:
            w.writerow([p.correct, p.noisy, p.source])


def read_pairs_csv(path: Path) -> List[Pair]:
    """Read ``(correct, misspelled[, source])`` rows.

    Accepts the header names ``correct``/``original`` and
    ``misspelled``/``noisy``/``incorrect``.
    """
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    keys = {k.lower(): k for k in rows[0]}
    ck = keys.get("correct") or keys.get("original") or keys.get("gold")
    mk = keys.get("misspelled") or keys.get("noisy") or keys.get("incorrect")
    if not ck or not mk:
        raise ValueError(f"{path}: need 'correct' and 'misspelled' columns, got {list(rows[0])}")
    sk = keys.get("source")
    return [
        Pair(correct=r[ck].strip(), noisy=r[mk].strip(),
             source=(r[sk].strip() if sk else "csv"))
        for r in rows
        if r[ck].strip() and r[mk].strip()
    ]


# --- cross-validation --------------------------------------------

def kfold(items: Sequence, k: int, seed: int = 0) -> List[Tuple[list, list]]:
    """Return ``k`` ``(train, test)`` splits."""
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    out = []
    for i in range(k):
        test = set(folds[i])
        out.append((
            [items[j] for j in idx if j not in test],
            [items[j] for j in folds[i]],
        ))
    return out
