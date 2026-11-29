"""Which short words does the retrained model repair / damage?"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from alb_autocorrect.tokenize import words

out = {}
for name, path, cols in (
    ("synthetic", "docs/results/llm_short/synthetic/predictions.csv", ["ft1.5b_sw_sentence", "ft1.5b_sw_word", "hyb+ft1.5b_sw"]),
    ("curated", "docs/results/llm_short/curated/predictions.csv", ["ft1.5b_sw_sentence", "hyb+ft1.5b_sw"]),
    ("synthetic_short", "docs/results/llm_short_test/synthetic/predictions.csv", ["ft1.5b_sentence", "ft1.5b_sw_sentence"]),
):
    df = pd.read_csv(path, keep_default_na=False)
    res = {}
    for c in cols:
        ok_tot, dmg, dmg_to = Counter(), Counter(), defaultdict(Counter)
        err_tot, fix = Counter(), Counter()
        for g, n, p in zip(df["gold"], df["noisy"], df[c].astype(str)):
            gw, nw, pw = words(g), words(n), words(p)
            if not (len(gw) == len(nw) == len(pw)):
                continue
            for a, b, x in zip(gw, nw, pw):
                if len(a) > 2:
                    continue
                k = a.lower()
                if a == b:
                    ok_tot[k] += 1
                    if x != a:
                        dmg[k] += 1
                        dmg_to[k][x.lower()] += 1
                else:
                    err_tot[f"{b.lower()}->{k}"] += 1
                    fix[f"{b.lower()}->{k}"] += x == a
        res[c] = {
            "correct_short_words": {k: {"n": ok_tot[k], "damaged": dmg[k], "to": dict(dmg_to[k].most_common(2))}
                                    for k in ("me", "se", "te", "ne", "qe", "të", "në", "që", "më", "së", "e", "i") if ok_tot[k]},
            "other_damaged": {k: v for k, v in dmg.items() if k not in ("me", "se", "te", "ne", "qe", "të", "në", "që", "më", "së", "e", "i")},
            "short_errors": {k: {"n": err_tot[k], "fixed": fix[k]} for k, _ in err_tot.most_common(8)},
        }
    out[name] = res
Path("docs/notes/analysis/out/short_words.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for name, res in out.items():
    print("==", name)
    for c, r in res.items():
        print(" ", c)
        for k, v in r.items():
            print("    ", k, v)
