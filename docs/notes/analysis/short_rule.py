"""Diagnostic comparator: what does a context-free rule (te->të, ne->në, qe->që, always) achieve?
If the retrained LLM is no better than this rule on short words, it has learned the majority
form and not the use of context."""
import json
import statistics
from pathlib import Path

import pandas as pd
from scipy import stats

from alb_autocorrect.eval.dataset import kfold, replace_words
from alb_autocorrect.eval.metrics import score_pairs
from alb_autocorrect.tokenize import words

RULE = {"te": "të", "ne": "në", "qe": "që"}


def blanket(sentence):
    def pick(i, w):
        r = RULE.get(w.lower())
        if r is None:
            return w
        return r.capitalize() if w[:1].isupper() else r
    return replace_words(sentence, pick)


out = {}
for name, path, llm_cols in (
    ("synthetic", "docs/results/llm_short/synthetic/predictions.csv", ["ft1.5b_sw_sentence", "hyb+ft1.5b_sw"]),
    ("curated", "docs/results/llm_short/curated/predictions.csv", ["ft1.5b_sw_sentence", "hyb+ft1.5b_sw"]),
    ("synthetic_short", "docs/results/llm_short_test/synthetic/predictions.csv", ["ft1.5b_sw_sentence", "hyb+ft1.5b_sw", "hyb+ft1.5b"]),
):
    df = pd.read_csv(path, keep_default_na=False)
    g, n = df["gold"].tolist(), df["noisy"].tolist()
    folds = [t for _, t in kfold(list(range(len(g))), 5, 7)]
    preds = {"full": df["full"].astype(str).tolist()}
    preds["full + rule"] = [blanket(s) for s in preds["full"]]
    for c in llm_cols:
        preds[c] = df[c].astype(str).tolist()
    res, fa = {}, {}
    for k, p in preds.items():
        fa[k] = [score_pairs([g[i] for i in t], [n[i] for i in t], [p[i] for i in t]).word_accuracy for t in folds]
        sc = score_pairs(g, n, p)
        fixed = dmg = fs = ds = 0
        for a, b, c in zip(g, n, p):
            for x, y, z in zip(words(a), words(b), words(c)):
                if x != y:
                    fixed += z == x
                    fs += (z == x) and len(x) <= 2
                else:
                    dmg += z != x
                    ds += (z != x) and len(x) <= 2
        res[k] = {"word_acc": round(statistics.mean(fa[k]), 4), "corr_p": round(sc.correction_precision, 3),
                  "sent_acc": round(sc.sentence_accuracy, 3), "fixed": fixed, "fixed_short": fs, "damaged": dmg, "damaged_short": ds}
    tests = {}
    for a, b in (("hyb+ft1.5b_sw", "full + rule"), ("full + rule", "full"), ("hyb+ft1.5b_sw", "full")):
        t, p = stats.ttest_rel(fa[a], fa[b])
        tests[f"{a} - {b}"] = {"diff": round(statistics.mean(fa[a]) - statistics.mean(fa[b]), 4), "p": round(float(p), 4)}
    out[name] = {"systems": res, "tests": tests}
Path("docs/notes/analysis/out/short_rule.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for k, v in out.items():
    print("==", k)
    for s, r in v["systems"].items():
        print(f"  {s:22s}", r)
    for s, r in v["tests"].items():
        print("     ", s, r)
