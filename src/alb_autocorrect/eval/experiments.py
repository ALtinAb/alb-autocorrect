"""Run the thesis experimental conditions and collect per-fold metrics.

Conditions (map to the hypotheses in the thesis Application):

    none      no correction                        -> H1 baseline
    editdist  edit distance only, uniform ranking  -> H1 treatment
    freq      edit distance + frequency ranking
    full      edit distance + frequency + morphology -> H2 treatment

Evaluation uses k independent folds: the gold sentences are partitioned, each
fold's sentences are corrupted with a fold-specific seed, every condition is run
on every fold, and the k score vectors feed the significance tests in
:mod:`alb_autocorrect.eval.stats`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from ..config import Config
from ..corrector import correct
from .dataset import DEFAULT_ERROR_WEIGHTS, Pair, kfold, make_synthetic_pairs
from .metrics import Scores, score_pairs

CONDITIONS: Dict[str, Optional[Config]] = {
    "none": None,
    "editdist": Config(use_frequency_ranking=False, use_morphology=False),
    "freq": Config(use_frequency_ranking=True, use_morphology=False),
    "full": Config(use_frequency_ranking=True, use_morphology=True),
}

# Opt-in extra condition (Phase 6): the full method + local-LLM second opinion.
LLM_CONDITION: Dict[str, Optional[Config]] = {
    "full_llm": Config(use_frequency_ranking=True, use_morphology=True, use_llm=True),
}


@dataclass(frozen=True)
class FoldResult:
    fold: int
    condition: str
    scores: Scores


def predict(noisy: Sequence[str], config: Optional[Config]) -> List[str]:
    """Rule-based corrections of ``noisy``; ``config=None`` means no correction."""
    if config is None:
        return list(noisy)
    return [correct(s, config=config) for s in noisy]


def run_on_pairs(pairs: Sequence[Pair], config: Optional[Config]) -> Scores:
    gold = [p.correct for p in pairs]
    noisy = [p.noisy for p in pairs]
    return score_pairs(gold, noisy, predict(noisy, config))


def _score_conditions(fold, k, pairs, conditions, progress, unit) -> List[FoldResult]:
    out: List[FoldResult] = []
    for name, cfg in conditions.items():
        if progress:
            progress(f"fold {fold + 1}/{k}  {name}  ({len(pairs)} {unit})")
        out.append(FoldResult(fold, name, run_on_pairs(pairs, cfg)))
    return out


def run_experiment(
    sentences: Sequence[str],
    k: int = 5,
    seed: int = 0,
    error_rate: float = 0.15,
    conditions: Optional[Dict[str, Optional[Config]]] = None,
    weights: Dict[str, float] = DEFAULT_ERROR_WEIGHTS,
    progress: Optional[Callable[[str], None]] = None,
) -> List[FoldResult]:
    conditions = conditions or CONDITIONS
    results: List[FoldResult] = []
    for i, (_, test) in enumerate(kfold(list(sentences), k, seed)):
        # each fold is corrupted with its own seed
        pairs = make_synthetic_pairs(test, random.Random(seed * 1000 + i), error_rate, weights)
        results += _score_conditions(i, k, pairs, conditions, progress, "sentences")
    return results


def run_lexicon_experiment(
    sentences: Sequence[str],
    lexicons: Dict[str, Path],
    k: int = 5,
    seed: int = 0,
    error_rate: float = 0.15,
    base_config: Optional[Config] = None,
    weights: Dict[str, float] = DEFAULT_ERROR_WEIGHTS,
    progress: Optional[Callable[[str], None]] = None,
) -> List[FoldResult]:
    """H3: hold the correction method fixed, swap only the lexicon.

    ``lexicons`` maps a short name (used as the "condition") to a lexicon TSV
    path. Compare ``detection_recall`` across the names.
    """
    base = base_config or Config(use_morphology=True, use_frequency_ranking=True)
    conds: Dict[str, Optional[Config]] = {
        name: Config(
            lexicon_path=path,
            titlecase_proper_nouns=base.titlecase_proper_nouns,
            use_morphology=base.use_morphology,
            use_frequency_ranking=base.use_frequency_ranking,
        )
        for name, path in lexicons.items()
    }
    return run_experiment(
        sentences, k=k, seed=seed, error_rate=error_rate,
        conditions=conds, weights=weights, progress=progress,
    )


def run_on_real_pairs(
    pairs: Sequence[Pair],
    k: int = 5,
    seed: int = 0,
    conditions: Optional[Dict[str, Optional[Config]]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> List[FoldResult]:
    """Same, but for a fixed set of real ``(correct, misspelled)`` pairs that
    are only partitioned into folds (not re-corrupted)."""
    conditions = conditions or CONDITIONS
    results: List[FoldResult] = []
    for i, (_, test) in enumerate(kfold(list(pairs), k, seed)):
        results += _score_conditions(i, k, test, conditions, progress, "pairs")
    return results


def results_to_frame(results: Sequence[FoldResult]):
    """Return a pandas DataFrame (fold, condition, <metric columns>)."""
    import pandas as pd

    rows = []
    for r in results:
        row = {"fold": r.fold, "condition": r.condition}
        row.update(r.scores.as_dict())
        rows.append(row)
    return pd.DataFrame(rows)


_REPORT_METRICS = (
    "word_accuracy",
    "sentence_accuracy",
    "detection_precision",
    "detection_recall",
    "detection_f1",
    "correction_accuracy",
    "correction_precision",
)


def summarise(results: Sequence[FoldResult], metrics: Sequence[str] = _REPORT_METRICS):
    """Mean per condition across folds, for the headline rate metrics."""
    df = results_to_frame(results)
    order = ["none", "editdist", "freq", "full"]
    present = [c for c in order if c in set(df.condition)]
    present += [c for c in sorted(set(df.condition)) if c not in present]
    cols = [m for m in metrics if m in df.columns]
    means = df.groupby("condition")[cols].mean().reindex(present)
    return means.round(4)


def write_fold_tables(frame, out_dir: Path) -> Path:
    """Write ``fold_results.csv`` (per fold) and ``summary.csv`` (mean +/- SD)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "fold_results.csv"
    frame.to_csv(path, index=False)
    metric_cols = [c for c in frame.columns if c not in ("fold", "condition")]
    frame.groupby("condition")[metric_cols].agg(["mean", "std"]).to_csv(out_dir / "summary.csv")
    return path


def save_results(results: Sequence[FoldResult], out_dir: Path) -> Path:
    df = results_to_frame(results)
    path = write_fold_tables(df, out_dir)
    try:
        from .plots import metrics_by_condition

        metrics_by_condition(df, out_dir / "metrics_by_condition.png")
    except Exception:  # noqa: BLE001 - plotting is optional
        pass
    return path
