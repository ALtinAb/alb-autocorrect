"""Evaluation framework for alb-autocorrect (thesis Chapters III-V).

    dataset.py      error injection + gold-set / CSV handling
    harvest.py      mine real diacritic-error pairs from the Wikipedia corpus
    metrics.py      token- and sentence-level scoring
    experiments.py  the experimental conditions + k-fold evaluation
    stats.py        significance tests for H1 / H2 / H3
    plots.py        result figures

Requires the ``eval`` extra:  pip install -e ".[eval]"
"""

from .dataset import Pair, make_synthetic_pairs, read_pairs_csv, write_pairs_csv
from .metrics import Scores, score_pairs

__all__ = [
    "Pair",
    "Scores",
    "score_pairs",
    "make_synthetic_pairs",
    "read_pairs_csv",
    "write_pairs_csv",
]
