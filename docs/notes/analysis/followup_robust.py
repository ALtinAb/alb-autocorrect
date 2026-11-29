"""Robustness of 'at equal frequency, shorter misspelled words stay wrong more often'."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alb_autocorrect.eval.h1_analysis import error_type
from alb_autocorrect.eval.length_analysis import logistic_regression, token_records
from alb_autocorrect.lexicon import get_lexicon

lex = get_lexicon()
df = pd.read_csv("docs/results/llm_study/synthetic/predictions.csv", keep_default_na=False)
g, n = df["gold"].tolist(), df["noisy"].tolist()
out = {}


def mh(y, short, strata):
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        a = np.sum(m & short & (y == 1)); b = np.sum(m & short & (y == 0))
        c = np.sum(m & ~short & (y == 1)); d = np.sum(m & ~short & (y == 0))
        t = a + b + c + d
        if t:
            num += a * d / t
            den += b * c / t
    return num / den if den else float("nan")


for s in ("ft1.5b_sentence", "ft3b_sentence", "ft7b_sentence", "full"):
    e = [x for x in token_records(g, n, df[s].astype(str).tolist()) if x.is_error]
    y = np.array([int(not x.ok) for x in e])
    L = np.array([x.length for x in e], dtype=float)
    f = np.array([lex.score(x.gold.lower()) for x in e], dtype=float)
    lf = np.log10(f + 1)
    dia = np.array([float(error_type(x.gold, x.noisy) == "diacritic") for x in e])
    cap = np.array([float(x.gold[:1].isupper()) for x in e])
    sent = np.array([x.sent for x in e])
    res = {}
    specs = {"length + logf + logf^2": np.column_stack([L, lf, lf ** 2]),
             "+ diacritic + capitalised": np.column_stack([L, lf, lf ** 2, dia, cap]),
             "lower-case words in the lexicon only": None,
             "diacritic errors only": None, "other errors only": None}
    for name, X in specs.items():
        m = np.ones(len(e), bool)
        if name.startswith("lower-case"):
            m = (cap == 0) & (f > 0); X = np.column_stack([L, lf, dia])
        elif name == "diacritic errors only":
            m = dia == 1; X = np.column_stack([L, lf])
        elif name == "other errors only":
            m = dia == 0; X = np.column_stack([L, lf])
        try:
            fit = logistic_regression(X[m], y[m], sent[m])
            b, se, p = fit["coef"][1], fit["se"][1], fit["p"][1]
            res[name] = {"n": int(m.sum()), "or_per_letter": round(float(np.exp(b)), 3),
                         "ci": [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)], "p": float(f"{p:.2e}")}
        except np.linalg.LinAlgError:
            res[name] = "separation"
    # Mantel-Haenszel: short (3-4 letters) vs long, within deciles of frequency
    q = np.quantile(lf, np.linspace(0, 1, 11)[1:-1])
    strata = np.searchsorted(q, lf)
    short = L <= 4
    rng = np.random.default_rng(0)
    ids = np.unique(sent)
    idx_by = {i: np.where(sent == i)[0] for i in ids}
    boots = []
    for _ in range(1000):
        pick = np.concatenate([idx_by[i] for i in rng.choice(ids, len(ids))])
        boots.append(mh(y[pick], short[pick], strata[pick]))
    res["mantel_haenszel_short_vs_long_within_frequency_deciles"] = {
        "or": round(float(mh(y, short, strata)), 2), "ci": [round(float(np.nanpercentile(boots, 2.5)), 2), round(float(np.nanpercentile(boots, 97.5)), 2)],
        "crude_or": round(float((np.sum(short & (y == 1)) * np.sum(~short & (y == 0))) / (np.sum(short & (y == 0)) * np.sum(~short & (y == 1)))), 2)}
    out[s] = res
Path("docs/notes/analysis/out/followup_robust.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for s, r in out.items():
    print(s)
    for k, v in r.items():
        print("   ", k, v)
