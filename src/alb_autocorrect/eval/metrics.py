"""Scoring for spelling correction.

Because corruption preserves token count (see :mod:`alb_autocorrect.eval.dataset`),
gold / noisy / predicted sentences align by word index. For each word position
we know:

* whether it was actually an error   (noisy != gold)
* whether the system flagged it       (predicted != noisy)
* whether the system's output is right (predicted == gold)

From those three bits we compute detection precision/recall/F1 and correction
accuracy, following the standard spell-checker evaluation (e.g. Reynaert 2008;
Kukich 1992).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence

from ..tokenize import words


@dataclass(frozen=True)
class Scores:
    n_sentences: int
    n_words: int
    n_errors: int
    n_flagged: int

    detection_precision: float
    detection_recall: float
    detection_f1: float

    correction_accuracy: float   # errors fixed / errors present  (recall of fixes)
    correction_precision: float  # changes that were right / changes made
    correction_f1: float

    word_accuracy: float         # words equal to gold / words
    sentence_accuracy: float     # sentences fully equal to gold

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class _Tally:
    sents = 0
    sents_ok = 0
    words = 0
    errors = 0            # positions where noisy != gold
    flagged = 0           # positions where pred != noisy
    true_pos = 0          # flagged AND was an error
    fixed = 0             # flagged AND pred == gold
    words_ok = 0          # pred == gold


def score_pairs(
    gold: Sequence[str],
    noisy: Sequence[str],
    predicted: Sequence[str],
) -> Scores:
    """Score aligned triples of sentences."""
    if not (len(gold) == len(noisy) == len(predicted)):
        raise ValueError("gold, noisy, predicted must be the same length")

    t = _Tally()
    for g, n, p in zip(gold, noisy, predicted):
        gw, nw, pw = words(g), words(n), words(p)
        t.sents += 1
        # If tokenisation diverged (rare: punctuation shifts), fall back to a
        # whole-sentence comparison for this item.
        if not (len(gw) == len(nw) == len(pw)):
            t.words += len(gw)
            same = _norm(g) == _norm(p)
            t.words_ok += len(gw) if same else 0
            t.sents_ok += int(same)
            continue

        sent_ok = True
        for gt, nt, pt in zip(gw, nw, pw):
            t.words += 1
            is_err = nt != gt
            is_flag = pt != nt
            t.errors += int(is_err)
            t.flagged += int(is_flag)
            t.true_pos += int(is_flag and is_err)
            t.fixed += int(is_flag and pt == gt and is_err)
            t.words_ok += int(pt == gt)
            if pt != gt:
                sent_ok = False
        t.sents_ok += int(sent_ok)

    det_p = _safe(t.true_pos, t.flagged)
    det_r = _safe(t.true_pos, t.errors)
    cor_acc = _safe(t.fixed, t.errors)
    cor_p = _safe(t.fixed, t.flagged)
    return Scores(
        n_sentences=t.sents,
        n_words=t.words,
        n_errors=t.errors,
        n_flagged=t.flagged,
        detection_precision=det_p,
        detection_recall=det_r,
        detection_f1=_f1(det_p, det_r),
        correction_accuracy=cor_acc,
        correction_precision=cor_p,
        correction_f1=_f1(cor_p, cor_acc),
        word_accuracy=_safe(t.words_ok, t.words),
        sentence_accuracy=_safe(t.sents_ok, t.sents),
    )


def _safe(a: int, b: int) -> float:
    return a / b if b else 0.0


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) else 0.0


def _norm(s: str) -> str:
    return " ".join(words(s)).lower()
