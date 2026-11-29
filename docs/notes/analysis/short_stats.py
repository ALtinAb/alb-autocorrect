"""Effect of adding short-word diacritic errors to the training data (1.5B model).

Usage: python short_stats.py [baseline]   - 'baseline' only uses the runs that existed before the retraining.
"""
import json
import statistics
import sys
from pathlib import Path

import pandas as pd

from alb_autocorrect.eval.dataset import kfold
from alb_autocorrect.eval.metrics import score_pairs
from alb_autocorrect.tokenize import words

BASELINE_ONLY = len(sys.argv) > 1 and sys.argv[1] == "baseline"
R = Path("docs/results")


def load(*dirs_and_ds):
    frames = [pd.read_csv(R / d / ds / "predictions.csv", keep_default_na=False) for d, ds in dirs_and_ds]
    base = frames[0]
    for f in frames[1:]:
        assert f["gold"].tolist() == base["gold"].tolist() and f["noisy"].tolist() == base["noisy"].tolist()
    return frames


def anatomy(g, n, p):
    """Counts by word class: short = gold word of 1-2 letters."""
    c = {k: 0 for k in ("err_short", "fix_short", "err_long", "fix_long", "ok_short", "dmg_short", "ok_long", "dmg_long",
                        "ok_plain_short", "dmg_plain_short")}
    for gs, ns, ps in zip(g, n, p):
        gw, nw, pw = words(gs), words(ns), words(ps)
        if not (len(gw) == len(nw) == len(pw)):
            continue
        for a, b, x in zip(gw, nw, pw):
            cls = "short" if len(a) <= 2 else "long"
            if a != b:
                c[f"err_{cls}"] += 1
                c[f"fix_{cls}"] += x == a
            else:
                c[f"ok_{cls}"] += 1
                c[f"dmg_{cls}"] += x != a
                if a.lower() in ("te", "ne", "me", "se", "qe"):     # genuine plain short words
                    c["ok_plain_short"] += 1
                    c["dmg_plain_short"] += x != a
    return c


def row(g, n, p):
    sc = score_pairs(g, n, p)
    folds = [score_pairs([g[i] for i in t], [n[i] for i in t], [p[i] for i in t]).word_accuracy
             for _, t in kfold(list(range(len(g))), 5, 7)]
    a = anatomy(g, n, p)
    return {"word_acc": round(statistics.mean(folds), 4), "folds": [round(x, 4) for x in folds],
            "corr_p": round(sc.correction_precision, 3), "corr_r": round(sc.correction_accuracy, 3),
            "sent_acc": round(sc.sentence_accuracy, 3), **a}


def paired(a, b):
    from scipy import stats
    d = [x - y for x, y in zip(a, b)]
    t, p = stats.ttest_rel(a, b)
    return {"diff": round(statistics.mean(d), 4), "t": round(float(t), 2), "p": round(float(p), 4)}


out = {}
# --- original synthetic test set and curated set ---
for ds in ("synthetic", "curated"):
    srcs = [("llm_study", ds), ("llm_seeds", ds)] + ([] if BASELINE_ONLY else [("llm_short", ds)])
    fr = load(*srcs)
    g, n = fr[0]["gold"].tolist(), fr[0]["noisy"].tolist()
    cols = {"editdist": (0, "editdist"), "full": (0, "full"), "ft1.5b": (0, "ft1.5b_sentence"),
            "ft1.5b_s1": (1, "ft1.5b_s1_sentence"), "ft1.5b_s2": (1, "ft1.5b_s2_sentence"),
            "ft1.5b_word": (0, "ft1.5b_word"), "hyb+ft1.5b": (0, "hyb+ft1.5b"), "hyb+ft1.5b_s1": (1, "hyb+ft1.5b_s1"),
            "hyb+ft1.5b_s2": (1, "hyb+ft1.5b_s2"), "ft7b": (0, "ft7b_sentence"), "hyb+ft7b": (0, "hyb+ft7b")}
    if not BASELINE_ONLY:
        cols.update({"ft1.5b_sw": (2, "ft1.5b_sw_sentence"), "ft1.5b_sw_word": (2, "ft1.5b_sw_word"),
                     "hyb+ft1.5b_sw": (2, "hyb+ft1.5b_sw"), "editdist(new run)": (2, "editdist"), "full(new run)": (2, "full")})
    res = {k: row(g, n, fr[i][c].astype(str).tolist()) for k, (i, c) in cols.items() if c in fr[i].columns}
    tests = {}
    if not BASELINE_ONLY:
        for a, b in (("ft1.5b_sw", "ft1.5b"), ("ft1.5b_sw", "ft1.5b_s1"), ("ft1.5b_sw", "ft1.5b_s2"), ("ft1.5b_sw", "editdist"),
                     ("ft1.5b_sw", "full"), ("hyb+ft1.5b_sw", "editdist"), ("hyb+ft1.5b_sw", "full"),
                     ("hyb+ft1.5b_sw", "hyb+ft1.5b"), ("ft1.5b_sw", "ft1.5b_sw_word"), ("ft1.5b_sw", "ft7b"),
                     ("hyb+ft1.5b_sw", "hyb+ft7b")):
            if a in res and b in res:
                tests[f"{a} - {b}"] = paired(res[a]["folds"], res[b]["folds"])
    out[ds] = {"systems": res, "tests": tests}

# --- synthetic test set with short-word errors ---
if not BASELINE_ONLY:
    (fr,) = load(("llm_short_test", "synthetic"))
    g, n = fr["gold"].tolist(), fr["noisy"].tolist()
    cols = [c for c in ("none", "editdist", "full", "ft1.5b_sentence", "ft1.5b_sw_sentence", "ft1.5b_word", "ft1.5b_sw_word",
                        "hyb+ft1.5b", "hyb+ft1.5b_sw") if c in fr.columns]
    res = {c: row(g, n, fr[c].astype(str).tolist()) for c in cols}
    tests = {f"{a} - {b}": paired(res[a]["folds"], res[b]["folds"])
             for a, b in (("ft1.5b_sw_sentence", "ft1.5b_sentence"), ("ft1.5b_sw_sentence", "editdist"),
                          ("ft1.5b_sw_sentence", "full"), ("hyb+ft1.5b_sw", "full"), ("hyb+ft1.5b_sw", "hyb+ft1.5b"),
                          ("ft1.5b_sw_sentence", "ft1.5b_sw_word")) if a in res and b in res}
    out["synthetic_short"] = {"systems": res, "tests": tests}
    logs = {}
    for k, d in (("ft1.5b", "models/ft-qwen2.5-1.5b"), ("ft1.5b_sw", "models/ft-qwen2.5-1.5b-short")):
        m = json.loads((Path(d) / "training_log.json").read_text())
        logs[k] = {"minutes": round(m["minutes"], 1), "dev": [round(r["dev_loss"], 4) for r in m["log"] if "dev_loss" in r][-3:]}
    out["training"] = logs

name = "short_baseline.json" if BASELINE_ONLY else "short.json"
Path("docs/notes/analysis/out", name).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for ds, v in out.items():
    if "systems" not in v:
        print(ds, v)
        continue
    print("==", ds)
    for k, r in v["systems"].items():
        print(f"{k:20s} acc {r['word_acc']:.4f} P {r['corr_p']:.3f} R {r['corr_r']:.3f} sent {r['sent_acc']:.3f} | short err fixed "
              f"{r['fix_short']}/{r['err_short']} long {r['fix_long']}/{r['err_long']} | dmg short {r['dmg_short']}/{r['ok_short']} "
              f"plain-short {r['dmg_plain_short']}/{r['ok_plain_short']} long {r['dmg_long']}/{r['ok_long']}")
    for k, t in v["tests"].items():
        print("  ", k, t)
