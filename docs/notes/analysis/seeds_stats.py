"""Variation between training runs of the 1.5B model (seed 0 = main study, seeds 1 and 2 = repeats)."""
import json
import statistics
from pathlib import Path

import pandas as pd

from alb_autocorrect.eval.dataset import kfold
from alb_autocorrect.eval.h1_analysis import outcome_mix, precision_breakdown
from alb_autocorrect.eval.length_analysis import token_records
from alb_autocorrect.eval.metrics import score_pairs

out = {}
for ds in ("synthetic", "curated"):
    main = pd.read_csv(f"docs/results/llm_study/{ds}/predictions.csv", keep_default_na=False)
    rep = pd.read_csv(f"docs/results/llm_seeds/{ds}/predictions.csv", keep_default_na=False)
    assert main["gold"].tolist() == rep["gold"].tolist() and main["noisy"].tolist() == rep["noisy"].tolist()
    g, n = main["gold"].tolist(), main["noisy"].tolist()
    cols = {"seed0": (main, "ft1.5b"), "seed1": (rep, "ft1.5b_s1"), "seed2": (rep, "ft1.5b_s2")}
    res = {}
    for name, (frame, lab) in cols.items():
        row = {}
        for mode in ("sentence", "word"):
            p = frame[f"{lab}_{mode}"].astype(str).tolist()
            sc = score_pairs(g, n, p)
            pb = precision_breakdown(outcome_mix(token_records(g, n, p)))
            folds = [score_pairs([g[i] for i in t], [n[i] for i in t], [p[i] for i in t]).word_accuracy
                     for _, t in kfold(list(range(len(g))), 5, 7)]
            row[mode] = {"word_acc": sc.word_accuracy, "fold_mean": statistics.mean(folds), "corr_p": sc.correction_precision,
                         "corr_r": sc.correction_accuracy, "fix": 100 * pb["fix_rate_on_errors"],
                         "damage": 100 * pb["damage_rate_on_correct_tokens"]}
        res[name] = row
    ref = {c: score_pairs(g, n, main[c].astype(str).tolist()).word_accuracy for c in ("none", "editdist", "full")}
    summ = {}
    for mode in ("sentence", "word"):
        for k in ("word_acc", "corr_p", "corr_r", "fix", "damage"):
            v = [res[s][mode][k] for s in res]
            summ[f"{mode}_{k}"] = {"values": [round(x, 4) for x in v], "mean": round(statistics.mean(v), 4),
                                   "sd": round(statistics.stdev(v), 4), "range": round(max(v) - min(v), 4)}
    h2 = [res[s]["sentence"]["word_acc"] - res[s]["word"]["word_acc"] for s in res]
    gap = [res[s]["sentence"]["word_acc"] - ref["editdist"] for s in res]
    # agreement between seeds on individual sentences
    p0 = main["ft1.5b_sentence"].astype(str).tolist()
    same = {s: sum(a == b for a, b in zip(p0, rep[f"ft1.5b_{s}_sentence"].astype(str).tolist())) / len(p0) for s in ("s1", "s2")}
    out[ds] = {"per_seed": res, "summary": summ, "reference": ref, "h2_diff_per_seed": [round(x, 4) for x in h2],
               "gap_to_editdist_per_seed": [round(x, 4) for x in gap], "identical_sentence_outputs_vs_seed0": same}
logs = {}
for s, d in ((0, "models/ft-qwen2.5-1.5b"), (1, "models/ft-qwen2.5-1.5b-seed1"), (2, "models/ft-qwen2.5-1.5b-seed2")):
    m = json.loads((Path(d) / "training_log.json").read_text())
    logs[s] = {"minutes": round(m["minutes"], 1), "final_dev": [r["dev_loss"] for r in m["log"] if "dev_loss" in r][-1],
               "skipped": m.get("oom_skipped_batches")}
out["training"] = logs
Path("docs/notes/analysis/out/seeds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1)[:6000])
