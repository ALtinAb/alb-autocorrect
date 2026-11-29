"""Build the fine-tuning / evaluation splits.

Sentences come from the Albanian Wikipedia corpus, sampled with a stride so the
sample is spread over the whole dump. They are split into disjoint

* ``train``  - used to fine-tune,
* ``dev``    - used only to monitor loss,
* ``test``   - never seen in training; evaluation data for H1-H3.

Errors are injected with the same error model as the rest of the evaluation
(:mod:`alb_autocorrect.eval.dataset`). Training examples come in two modes
(whole sentence / isolated word) so that one model can be evaluated both ways
for hypothesis H2 without a train/test format mismatch.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..eval.dataset import corrupt_sentence, load_corpus_sentences
from ..tokenize import words

TRAIN_ERROR_RATE_RANGE = (0.05, 0.35)   # per-sentence rate drawn from this range
TEST_ERROR_RATE = 0.15                  # matches the earlier synthetic experiments
WORD_EXAMPLES_PER_SENTENCE = 3          # 1 erroneous (if any) + clean words


@dataclass(frozen=True)
class SplitSizes:
    train: int = 14000
    dev: int = 300
    test: int = 1500


def _write_jsonl(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _aligned_words(gold: str, noisy: str):
    """Index-aligned (gold_word, noisy_word) pairs; corruption keeps token count."""
    g, n = words(gold), words(noisy)
    if len(g) != len(n):
        return []
    return list(zip(g, n))


def training_examples(
    gold: str, rng: random.Random, short_rng: Optional[random.Random] = None
) -> List[Dict]:
    """Sentence-mode example + a few isolated-word examples from one sentence.

    ``short_rng`` switches on diacritic drops in one- and two-letter words
    (see :func:`corrupt_sentence`).
    """
    rate = rng.uniform(*TRAIN_ERROR_RATE_RANGE)
    noisy, _ = corrupt_sentence(gold, rng, error_rate=rate, short_rng=short_rng)
    out = [{"mode": "sentence", "input": noisy, "output": gold}]

    pairs = [(g, n) for g, n in _aligned_words(gold, noisy) if len(g) >= 2]
    # Errors in two-letter words exist only with short_rng. They are drawn like
    # clean words, so that rng - and with it every other example - is the same
    # with and without them.
    bad = [p for p in pairs if p[0] != p[1] and len(p[0]) > 2]
    good = [p for p in pairs if p[0] == p[1] or len(p[0]) <= 2]
    picks: List = []
    if bad:
        picks.append(rng.choice(bad))
    rng.shuffle(good)
    picks.extend(good[: WORD_EXAMPLES_PER_SENTENCE - len(picks)])
    for g, n in picks:
        out.append({"mode": "word", "input": n, "output": g})
    return out


def build_dataset(
    corpus_paths: Sequence[Path],
    out_dir: Path,
    sizes: SplitSizes = SplitSizes(),
    seed: int = 13,
    stride: int = 40,
    short_diacritics: bool = False,
) -> Dict[str, int]:
    """Write ``train.jsonl``, ``dev.jsonl`` and ``test.jsonl`` into ``out_dir``.

    With ``short_diacritics`` the train and dev examples also contain dropped
    diacritics in one- and two-letter words, and ``test_short.jsonl`` is
    written next to the unchanged ``test.jsonl``: the same sentences and the
    same errors, plus such short-word errors.
    """
    need = sizes.train + sizes.dev + sizes.test
    sents = load_corpus_sentences(
        list(corpus_paths), max_sentences=int(need * 1.1), stride=stride
    )
    sents = list(dict.fromkeys(sents))          # de-duplicate, keep order
    rng = random.Random(seed)
    rng.shuffle(sents)
    if len(sents) < need:
        raise SystemExit(
            f"only {len(sents)} sentences available, need {need}; lower --stride"
        )

    test_g = sents[: sizes.test]
    dev_g = sents[sizes.test : sizes.test + sizes.dev]
    train_g = sents[sizes.test + sizes.dev : need]

    # test: fixed noisy sentences so every system is scored on identical input
    trng = random.Random(seed + 1)
    test_rows = []
    for g in test_g:
        noisy, _ = corrupt_sentence(g, trng, error_rate=TEST_ERROR_RATE)
        test_rows.append({"gold": g, "noisy": noisy})

    def short(offset: int) -> Optional[random.Random]:
        return random.Random(seed + offset) if short_diacritics else None

    erng, eshort = random.Random(seed + 2), short(5)
    dev_rows = [e for g in dev_g for e in training_examples(g, erng, eshort)]
    prng, pshort = random.Random(seed + 3), short(6)
    train_rows = [e for g in train_g for e in training_examples(g, prng, pshort)]
    random.Random(seed + 4).shuffle(train_rows)

    if short_diacritics:
        trng, tshort = random.Random(seed + 1), short(7)
        _write_jsonl(out_dir / "test_short.jsonl", [
            {"gold": g, "noisy": corrupt_sentence(g, trng, error_rate=TEST_ERROR_RATE, short_rng=tshort)[0]}
            for g in test_g
        ])
    _write_jsonl(out_dir / "test.jsonl", test_rows)
    _write_jsonl(out_dir / "dev.jsonl", dev_rows)
    _write_jsonl(out_dir / "train.jsonl", train_rows)
    counts = {
        "train_sentences": len(train_g),
        "train_examples": len(train_rows),
        "dev_examples": len(dev_rows),
        "test_sentences": len(test_rows),
    }
    extra = {"short_diacritics": True} if short_diacritics else {}
    (out_dir / "manifest.json").write_text(
        json.dumps({"seed": seed, "stride": stride, **extra, **counts}, indent=2),
        encoding="utf-8",
    )
    return counts
