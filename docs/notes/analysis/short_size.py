"""Retraining with short-word errors, for any model size (Run 5: 3B).

Usage (from the repository root):
    python docs/notes/analysis/short_size.py 3b            # all analyses
    python docs/notes/analysis/short_size.py 3b baseline   # only the model trained on the old data

Combines what short_stats.py, short_words.py and short_rule.py do for the 1.5B model:
word accuracy per fold, paired tests, repaired / damaged words by length class, the
behaviour on the individual short words, and the context-free comparator
(te -> të, ne -> në, qe -> që on top of the rule-based output).
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from scipy import stats

from alb_autocorrect.eval.dataset import kfold, replace_words
from alb_autocorrect.eval.metrics import score_pairs
from alb_autocorrect.tokenize import words

SIZE = sys.argv[1] if len(sys.argv) > 1 else "3b"
BASELINE_ONLY = len(sys.argv) > 2 and sys.argv[2] == "baseline"
OLD, NEW = f"ft{SIZE}", f"ft{SIZE}_sw"
R = Path("docs/results")
RULE = {"te": "të", "ne": "në", "qe": "që"}
PLAIN = ("te", "ne", "qe", "me", "se")
EXPLORATORY = {"se": "së", "me": "më"}      # not part of the criterion fixed before the run
WATCH = PLAIN + ("të", "në", "që", "më", "së", "e", "i")


def blanket(sentence):
    def pick(i, w):
        r = RULE.get(w.lower())
        if r is None:
            return w
        return r.capitalize() if w[:1].isupper() else r
    return replace_words(sentence, pick)


def read(d, ds):
    return pd.read_csv(R / d / ds / "predictions.csv", keep_default_na=False)


def anatomy(g, n, p):
    c = Counter()
    ok, dmg, dmg_to = Counter(), Counter(), defaultdict(Counter)
    err, fix = Counter(), Counter()
    for gs, ns, ps in zip(g, n, p):
        gw, nw, pw = words(gs), words(ns), words(ps)
        if not (len(gw) == len(nw) == len(pw)):
            c["misaligned_sentences"] += 1
            continue
        for a, b, x in zip(gw, nw, pw):
            cls = "short" if len(a) <= 2 else "long"
            if a != b:
                c[f"err_{cls}"] += 1
                c[f"fix_{cls}"] += x == a
                if cls == "short":
                    err[f"{b.lower()}->{a.lower()}"] += 1
                    fix[f"{b.lower()}->{a.lower()}"] += x == a
            else:
                c[f"ok_{cls}"] += 1
                c[f"dmg_{cls}"] += x != a
                if cls == "short":
                    ok[a.lower()] += 1
                    if x != a:
                        dmg[a.lower()] += 1
                        dmg_to[a.lower()][x.lower()] += 1
    detail = {
        "correct_short_words": {k: {"n": ok[k], "damaged": dmg[k], "to": dict(dmg_to[k].most_common(2))} for k in WATCH if ok[k]},
        "other_damaged": {k: v for k, v in dmg.items() if k not in WATCH},
        "short_errors": {k: {"n": err[k], "fixed": fix[k]} for k, _ in err.most_common(8)},
        "context_use": context_use(ok, dmg, err, fix),
    }
    return dict(c), detail


def context_use(ok, dmg, err, fix):
    """Does the system treat a corrupted te / ne / qe differently from a genuine one?

    The two are identical strings, so a policy that ignores the sentence changes both at the
    same rate: (share of errors changed) - (share of genuine changed) = 0.
    """
    res, tot = {}, Counter()
    for w, r in RULE.items():
        e, f, g, d = err[f"{w}->{r}"], fix[f"{w}->{r}"], ok[w], dmg[w]
        tot.update({"e": e, "f": f, "g": g, "d": d})
        if e and g:
            res[w] = {"errors": e, "errors_changed": f, "genuine": g, "genuine_changed": d,
                      "fisher_p": round(float(stats.fisher_exact([[f, e - f], [d, g - d]])[1]), 5)}
    for w, r in EXPLORATORY.items():
        e, f, g, d = err[f"{w}->{r}"], fix[f"{w}->{r}"], ok[w], dmg[w]
        if e and g:
            res[w] = {"errors": e, "errors_changed": f, "genuine": g, "genuine_changed": d, "exploratory": True,
                      "fisher_p": float(f"{stats.fisher_exact([[f, e - f], [d, g - d]])[1]:.3g}")}
    if tot["e"] and tot["g"]:
        res["all"] = {"errors": tot["e"], "errors_changed": tot["f"], "genuine": tot["g"], "genuine_changed": tot["d"],
                      "repaired_share": round(tot["f"] / tot["e"], 3), "genuine_kept_share": round(1 - tot["d"] / tot["g"], 3),
                      "difference": round(tot["f"] / tot["e"] - tot["d"] / tot["g"], 3)}
    return res


def evaluate(g, n, preds, pairs):
    folds = [t for _, t in kfold(list(range(len(g))), 5, 7)]
    res, fa, details = {}, {}, {}
    for k, p in preds.items():
        fa[k] = [score_pairs([g[i] for i in t], [n[i] for i in t], [p[i] for i in t]).word_accuracy for t in folds]
        sc = score_pairs(g, n, p)
        a, details[k] = anatomy(g, n, p)
        res[k] = {"word_acc": round(statistics.mean(fa[k]), 4), "folds": [round(x, 4) for x in fa[k]],
                  "corr_p": round(sc.correction_precision, 3), "corr_r": round(sc.correction_accuracy, 3),
                  "sent_acc": round(sc.sentence_accuracy, 3), **a}
    tests = {}
    for a, b in pairs:
        if a in fa and b in fa:
            t, p = stats.ttest_rel(fa[a], fa[b])
            tests[f"{a} - {b}"] = {"diff": round(statistics.mean(fa[a]) - statistics.mean(fa[b]), 4),
                                   "t": round(float(t), 2), "p": round(float(p), 4)}
    return {"systems": res, "tests": tests, "short_words": details}


PAIRS = [(NEW, OLD), (NEW, "editdist"), (NEW, "full"), (NEW, f"{NEW}_word"), (NEW, "ft1.5b_sw"), (NEW, "ft7b"),
         (f"hyb+{NEW}", f"hyb+{OLD}"), (f"hyb+{NEW}", "full"), (f"hyb+{NEW}", "editdist"), (f"hyb+{NEW}", "hyb+ft1.5b_sw"),
         (f"hyb+{NEW}", "hyb+ft7b"), (f"hyb+{NEW}", "full + rule"), ("full + rule", "full"), (f"hyb+{NEW}", f"hyb+{OLD} + rule"),
         (f"hyb+{OLD} + rule", f"hyb+{OLD}"), (f"hyb+{OLD}", "full"),
         (OLD, f"{OLD}_word")]

out = {}
for ds in ("synthetic", "curated"):
    study = read("llm_study", ds)
    g, n = study["gold"].tolist(), study["noisy"].tolist()
    preds = {"editdist": study["editdist"], "full": study["full"], OLD: study[f"{OLD}_sentence"], f"{OLD}_word": study[f"{OLD}_word"],
             f"hyb+{OLD}": study[f"hyb+{OLD}"], "ft7b": study["ft7b_sentence"], "hyb+ft7b": study["hyb+ft7b"]}
    if not BASELINE_ONLY:
        short = read("llm_short", ds)
        assert short["gold"].tolist() == g and short["noisy"].tolist() == n
        preds.update({"full": short["full"], "editdist": short["editdist"], "ft1.5b_sw": short["ft1.5b_sw_sentence"],
                      "hyb+ft1.5b_sw": short["hyb+ft1.5b_sw"], NEW: short[f"{NEW}_sentence"],
                      f"{NEW}_word": short[f"{NEW}_word"], f"hyb+{NEW}": short[f"hyb+{NEW}"]})
    preds = {k: v.astype(str).tolist() for k, v in preds.items()}
    preds["full + rule"] = [blanket(s) for s in preds["full"]]
    if f"hyb+{OLD}" in preds:
        preds[f"hyb+{OLD} + rule"] = [blanket(s) for s in preds[f"hyb+{OLD}"]]
    out[ds] = evaluate(g, n, preds, PAIRS)

if not BASELINE_ONLY:
    t = read("llm_short_test", "synthetic")
    g, n = t["gold"].tolist(), t["noisy"].tolist()
    names = {"editdist": "editdist", "full": "full", OLD: f"{OLD}_sentence", NEW: f"{NEW}_sentence", f"{NEW}_word": f"{NEW}_word",
             f"hyb+{OLD}": f"hyb+{OLD}", f"hyb+{NEW}": f"hyb+{NEW}", "ft1.5b_sw": "ft1.5b_sw_sentence", "hyb+ft1.5b_sw": "hyb+ft1.5b_sw"}
    preds = {k: t[c].astype(str).tolist() for k, c in names.items() if c in t.columns}
    preds["full + rule"] = [blanket(s) for s in preds["full"]]
    if f"hyb+{OLD}" in preds:
        preds[f"hyb+{OLD} + rule"] = [blanket(s) for s in preds[f"hyb+{OLD}"]]
    out["synthetic_short"] = evaluate(g, n, preds, PAIRS)
    logs = {}
    for k, d in ((OLD, f"models/ft-qwen2.5-{SIZE}"), (NEW, f"models/ft-qwen2.5-{SIZE}-short")):
        m = json.loads((Path(d) / "training_log.json").read_text())
        logs[k] = {"minutes": round(m["minutes"], 1), "oom_skipped": m.get("oom_skipped_batches"),
                   "dev": [round(r["dev_loss"], 4) for r in m["log"] if "dev_loss" in r][-3:]}
    out["training"] = logs

dest = Path("docs/notes/analysis/out")
dest.mkdir(parents=True, exist_ok=True)
name = f"short_{SIZE}_baseline.json" if BASELINE_ONLY else f"short_{SIZE}.json"
(dest / name).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for ds, v in out.items():
    if "systems" not in v:
        print(ds, v)
        continue
    print("==", ds)
    for k, r in v["systems"].items():
        print(f"{k:16s} acc {r['word_acc']:.4f} P {r['corr_p']:.3f} R {r['corr_r']:.3f} sent {r['sent_acc']:.3f} | short fixed "
              f"{r.get('fix_short', 0)}/{r.get('err_short', 0)} long {r.get('fix_long', 0)}/{r.get('err_long', 0)} | dmg short "
              f"{r.get('dmg_short', 0)}/{r.get('ok_short', 0)} long {r.get('dmg_long', 0)}/{r.get('ok_long', 0)}")
    for k, t in v["tests"].items():
        print("  ", k, t)
    for k in (OLD, NEW, f"{NEW}_word", f"hyb+{NEW}"):
        if k in v["short_words"]:
            print("  --", k)
            for kk, vv in v["short_words"][k].items():
                print("      ", kk, vv)
