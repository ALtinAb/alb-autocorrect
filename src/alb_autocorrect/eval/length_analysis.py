"""Word-length analysis for hypothesis H3.

H3: *shorter words are more likely to be corrected incorrectly than longer words
in LLM-based autocorrect systems.*

Operationalisation (all computed per word token, length = letters in the GOLD
word, because deletions change the noisy length):

* **miscorrection rate** (primary) - among tokens that were actually misspelled
  (noisy != gold), the share whose output is wrong (pred != gold). "Corrected
  incorrectly" = the system had an error to fix and did not produce the gold word.
* **wrong-change rate** - among tokens the system *changed* (pred != noisy), the
  share where the new word is wrong.
* **damage rate** - among tokens that were already correct, the share the system
  broke (pred != gold).

Short = gold length <= ``short_max`` (default 4); long = the rest. The test is a
2x2 chi-square (Fisher's exact if a cell is small) with an odds ratio and a
sentence-level cluster-bootstrap CI on the rate difference, because tokens from
one sentence are not independent. A Spearman correlation between length and
correctness reports the trend across all lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from ..tokenize import words

BUCKETS: Sequence[Tuple[int, int, str]] = (
    (1, 2, "1-2"), (3, 4, "3-4"), (5, 6, "5-6"), (7, 8, "7-8"), (9, 999, "9+"),
)


@dataclass(frozen=True)
class TokenRecord:
    sent: int
    length: int
    gold: str
    noisy: str
    pred: str

    @property
    def is_error(self) -> bool:
        return self.noisy != self.gold

    @property
    def changed(self) -> bool:
        return self.pred != self.noisy

    @property
    def ok(self) -> bool:
        return self.pred == self.gold


def token_records(
    gold: Sequence[str], noisy: Sequence[str], pred: Sequence[str]
) -> List[TokenRecord]:
    """Index-aligned token records; sentences whose token counts differ are skipped."""
    out: List[TokenRecord] = []
    for i, (g, n, p) in enumerate(zip(gold, noisy, pred)):
        gw, nw, pw = words(g), words(n), words(p)
        if not (len(gw) == len(nw) == len(pw)):
            continue
        for a, b, c in zip(gw, nw, pw):
            out.append(TokenRecord(i, len(a), a, b, c))
    return out


def bucket_label(length: int) -> str:
    for lo, hi, lab in BUCKETS:
        if lo <= length <= hi:
            return lab
    return BUCKETS[-1][2]


def by_bucket(records: Sequence[TokenRecord]):
    """Per-length-bucket rates (pandas DataFrame)."""
    import pandas as pd

    rows = []
    for lo, hi, lab in BUCKETS:
        r = [x for x in records if lo <= x.length <= hi]
        err = [x for x in r if x.is_error]
        chg = [x for x in r if x.changed]
        cor = [x for x in r if not x.is_error]
        rows.append({
            "bucket": lab,
            "n_tokens": len(r),
            "n_errors": len(err),
            "miscorrection_rate": _rate(sum(not x.ok for x in err), len(err)),
            "n_changed": len(chg),
            "wrong_change_rate": _rate(sum(not x.ok for x in chg), len(chg)),
            "n_correct_tokens": len(cor),
            "damage_rate": _rate(sum(not x.ok for x in cor), len(cor)),
        })
    return pd.DataFrame(rows)


def _rate(a: int, b: int) -> float:
    return a / b if b else float("nan")


def _table(records, pick, short_max):
    """2x2 counts [[short_wrong, short_right], [long_wrong, long_right]]."""
    sw = sr = lw = lr = 0
    for x in records:
        if not pick(x):
            continue
        short = x.length <= short_max
        wrong = not x.ok
        if short and wrong:
            sw += 1
        elif short:
            sr += 1
        elif wrong:
            lw += 1
        else:
            lr += 1
    return np.array([[sw, sr], [lw, lr]])


def _odds_ratio_ci(t: np.ndarray) -> Tuple[float, float, float]:
    a, b, c, d = (t + 0.5).ravel()          # Haldane correction
    orr = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return float(orr), float(np.exp(np.log(orr) - 1.96 * se)), float(np.exp(np.log(orr) + 1.96 * se))


def _cluster_bootstrap_diff(records, pick, short_max, n_boot=2000, seed=0):
    """CI for (short wrong-rate - long wrong-rate), resampling whole sentences."""
    by_sent: Dict[int, np.ndarray] = {}
    for x in records:
        if not pick(x):
            continue
        row = by_sent.setdefault(x.sent, np.zeros(4))
        k = 0 if x.length <= short_max else 2
        row[k] += 1
        row[k + 1] += int(not x.ok)
    if not by_sent:
        return float("nan"), float("nan")
    arr = np.stack(list(by_sent.values()))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        s = arr[rng.integers(0, len(arr), len(arr))].sum(axis=0)
        if s[0] and s[2]:
            diffs.append(s[1] / s[0] - s[3] / s[2])
    if not diffs:
        return float("nan"), float("nan")
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def short_vs_long(records: Sequence[TokenRecord], short_max: int = 4) -> Dict[str, Dict]:
    """H3 tests for the three outcome definitions."""
    defs = {
        "miscorrection (misspelled tokens)": lambda x: x.is_error,
        "wrong change (changed tokens)": lambda x: x.changed,
        "damage (already-correct tokens)": lambda x: not x.is_error,
    }
    out: Dict[str, Dict] = {}
    for name, pick in defs.items():
        t = _table(records, pick, short_max)
        n_s, n_l = t[0].sum(), t[1].sum()
        res = {
            "n_short": int(n_s), "n_long": int(n_l),
            "rate_short": _rate(int(t[0, 0]), int(n_s)),
            "rate_long": _rate(int(t[1, 0]), int(n_l)),
        }
        if n_s > 0 and n_l > 0 and t.sum() > 0 and (t[:, 0].sum() > 0):
            if t.min() < 5:
                _, p = stats.fisher_exact(t)
                res["test"] = "fisher"
            else:
                _, p, _, _ = stats.chi2_contingency(t, correction=False)
                res["test"] = "chi2"
            orr, lo, hi = _odds_ratio_ci(t)
            res.update(p=float(p), odds_ratio=orr, or_ci=(lo, hi))
            d_lo, d_hi = _cluster_bootstrap_diff(records, pick, short_max)
            res["diff"] = res["rate_short"] - res["rate_long"]
            res["diff_ci_cluster"] = (d_lo, d_hi)
        out[name] = res
    # trend across all lengths for misspelled tokens
    err = [x for x in records if x.is_error]
    if len(err) > 2:
        rho, p = stats.spearmanr([x.length for x in err], [int(not x.ok) for x in err])
        out["trend (misspelled tokens)"] = {"spearman_rho": float(rho), "p": float(p), "n": len(err)}
    return out


# --- length or frequency? ----------------------------------------------

def logistic_regression(x: np.ndarray, y: np.ndarray, groups: Optional[Sequence[int]] = None) -> Dict[str, np.ndarray]:
    """Maximum-likelihood logistic regression of ``y`` (0/1) on the columns of ``x``.

    An intercept is added (first coefficient). With ``groups`` the standard
    errors are cluster-robust (sandwich estimator), because the tokens of one
    sentence are not independent. Returns ``coef``, ``se`` and two-sided ``p``.
    """
    X = np.column_stack([np.ones(len(y)), np.asarray(x, dtype=float)])
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-X @ beta))
        hess = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(hess, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1.0 / (1.0 + np.exp(-X @ beta))
    bread = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    if groups is None:
        cov = bread
    else:
        _, idx = np.unique(np.asarray(groups), return_inverse=True)
        scores = np.zeros((idx.max() + 1, X.shape[1]))
        np.add.at(scores, idx, X * (y - p)[:, None])
        g = len(scores)
        cov = bread @ (scores.T @ scores) @ bread * g / (g - 1)
    se = np.sqrt(np.diag(cov))
    return {"coef": beta, "se": se, "p": 2 * stats.norm.sf(np.abs(beta / se))}


def length_vs_frequency(
    records: Sequence[TokenRecord],
    freq: Callable[[str], int],
    pick: Callable[[TokenRecord], bool] = lambda r: r.is_error,
) -> Dict[str, Dict]:
    """Is a wrong output explained by the length of the word or by its frequency?

    Short words are mostly frequent words, so the two are confounded in the
    plain H3 comparison. Two logistic regressions of "output is wrong" over the
    tokens selected by ``pick``: on length alone, and on length together with
    log10 of the corpus frequency of the gold word (``freq``; 0 = not in the
    lexicon). Reported as odds ratios per additional letter and per tenfold
    frequency, with cluster-robust 95 % intervals.
    """
    rs = [r for r in records if pick(r)]
    y = np.array([int(not r.ok) for r in rs])
    length = np.array([r.length for r in rs], dtype=float)
    logf = np.log10(np.array([freq(r.gold.lower()) for r in rs], dtype=float) + 1.0)
    sent = [r.sent for r in rs]

    def odds(fit: Dict[str, np.ndarray], names: Sequence[str]) -> Dict[str, Dict[str, float]]:
        return {
            n: {"odds_ratio": float(np.exp(b)), "ci_low": float(np.exp(b - 1.96 * s)),
                "ci_high": float(np.exp(b + 1.96 * s)), "p": float(p)}
            for n, b, s, p in zip(names, fit["coef"][1:], fit["se"][1:], fit["p"][1:])
        }

    rho, _ = stats.spearmanr(length, logf)
    return {
        "n": len(rs),
        "length_frequency_spearman": float(rho),
        "length only": odds(logistic_regression(length[:, None], y, sent), ["per letter"]),
        "length + frequency": odds(logistic_regression(np.column_stack([length, logf]), y, sent),
                                   ["per letter", "per tenfold frequency"]),
    }


def format_report(name: str, res: Dict[str, Dict]) -> str:
    lines = [f"H3 word-length analysis - {name}"]
    for k, v in res.items():
        if "spearman_rho" in v:
            lines.append(f"  {k}: rho={v['spearman_rho']:+.3f} (p={v['p']:.4g}, n={v['n']})")
            continue
        if "p" not in v:
            lines.append(f"  {k}: n_short={v['n_short']} n_long={v['n_long']} (too few for a test)")
            continue
        lo, hi = v["diff_ci_cluster"]
        lines.append(
            f"  {k}: short {v['rate_short']:.3f} (n={v['n_short']}) vs long "
            f"{v['rate_long']:.3f} (n={v['n_long']}); diff {v['diff']:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}], OR {v['odds_ratio']:.2f} "
            f"[{v['or_ci'][0]:.2f}, {v['or_ci'][1]:.2f}], {v['test']} p={v['p']:.4g}"
        )
    return "\n".join(lines)
