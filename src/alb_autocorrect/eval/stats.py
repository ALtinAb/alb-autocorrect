"""Significance tests for the thesis hypotheses.

Each hypothesis compares two conditions across the k evaluation folds with a
paired test (parametric paired t-test + non-parametric Wilcoxon signed-rank,
since k is small), plus Cohen's d for effect size and a bootstrap CI on the
mean difference.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedTest:
    metric: str
    condition_a: str
    condition_b: str
    mean_a: float
    mean_b: float
    mean_diff: float          # b - a
    ci95_low: float
    ci95_high: float
    t_stat: float
    p_ttest: float
    p_wilcoxon: float
    cohen_d: float
    n_folds: int

    @property
    def significant(self) -> bool:
        return self.p_ttest < 0.05

    def summary(self) -> str:
        verdict = "significant" if self.significant else "not significant"
        return (
            f"{self.metric}: {self.condition_b} - {self.condition_a} = "
            f"{self.mean_diff:+.4f} "
            f"(95% CI [{self.ci95_low:+.4f}, {self.ci95_high:+.4f}]), "
            f"t={self.t_stat:.3f}, p={self.p_ttest:.4f}, d={self.cohen_d:.2f} "
            f"-> {verdict}"
        )


def _bootstrap_ci(diffs: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diffs, size=(n, diffs.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_test(
    frame,
    metric: str,
    condition_a: str,
    condition_b: str,
) -> PairedTest:
    """Paired comparison of two conditions on ``metric`` across folds.

    ``frame`` is the DataFrame from ``experiments.results_to_frame``.
    """
    a = frame[frame.condition == condition_a].sort_values("fold")[metric].to_numpy()
    b = frame[frame.condition == condition_b].sort_values("fold")[metric].to_numpy()
    if a.shape != b.shape or a.size < 2:
        raise ValueError("need the same number of folds (>=2) for both conditions")

    diffs = b - a
    t_stat, p_t = stats.ttest_rel(b, a)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _, p_w = stats.wilcoxon(b, a)
    except ValueError:  # all-zero differences
        p_w = 1.0
    sd = diffs.std(ddof=1)
    cohen_d = float(diffs.mean() / sd) if sd else 0.0
    lo, hi = _bootstrap_ci(diffs)
    return PairedTest(
        metric=metric,
        condition_a=condition_a,
        condition_b=condition_b,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        mean_diff=float(diffs.mean()),
        ci95_low=lo,
        ci95_high=hi,
        t_stat=float(t_stat),
        p_ttest=float(p_t),
        p_wilcoxon=float(p_w),
        cohen_d=cohen_d,
        n_folds=int(a.size),
    )


def anova(frame, metric: str, conditions: Sequence[str]):
    """One-way repeated-measures-style ANOVA across >=3 conditions."""
    groups = [
        frame[frame.condition == c].sort_values("fold")[metric].to_numpy()
        for c in conditions
    ]
    f_stat, p = stats.f_oneway(*groups)
    return {"f_stat": float(f_stat), "p": float(p), "conditions": list(conditions)}


# --- hypothesis-specific wrappers ------------------------------------

def h1(frame) -> PairedTest:
    """H1: edit-distance correction improves accuracy vs no correction."""
    return paired_test(frame, "word_accuracy", "none", "editdist")


def h2(frame) -> PairedTest:
    """H2: adding morphology + frequency ranking improves correction precision
    vs edit distance alone."""
    return paired_test(frame, "correction_precision", "editdist", "full")


def h3(frame, lexicon_a: str = "lexA", lexicon_b: str = "lexB") -> PairedTest:
    """H3 (null): lexicon choice does not change detection recall."""
    return paired_test(frame, "detection_recall", lexicon_a, lexicon_b)


def report(frame, conditions: Sequence[str]) -> List[str]:
    lines = ["Hypothesis tests (paired across folds):", ""]
    for label, test in (("H1", h1), ("H2", h2)):
        try:
            lines.append(f"{label}  " + test(frame).summary())
        except Exception as e:  # noqa: BLE001
            lines.append(f"{label}  skipped: {e}")
    for m in ("word_accuracy", "detection_f1", "correction_accuracy"):
        try:
            a = anova(frame, m, conditions)
            lines.append(f"ANOVA {m}: F={a['f_stat']:.3f}, p={a['p']:.4f}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"ANOVA {m}: skipped: {e}")
    return lines
