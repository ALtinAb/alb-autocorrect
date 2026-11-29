"""Two offline follow-up analyses for the thesis:
1. H3: is it word length or word frequency?   2. lexicon gate extended with morphology."""
import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from alb_autocorrect.eval.dataset import kfold
from alb_autocorrect.eval.h1_analysis import error_type, gated_predictions
from alb_autocorrect.eval.length_analysis import length_vs_frequency, logistic_regression, token_records
from alb_autocorrect.eval.metrics import score_pairs
from alb_autocorrect.lexicon import get_lexicon
from alb_autocorrect.morphology import is_plausible_form
from alb_autocorrect.tokenize import words

lex = get_lexicon()
out = {"h3": {}, "gate": {}}
BANDS = ((10000, 10**12, ">= 10,000"), (1000, 9999, "1,000-9,999"), (100, 999, "100-999"), (1, 99, "1-99"), (0, 0, "not in lexicon"))


def band(f):
    for lo, hi, lab in BANDS:
        if lo <= f <= hi:
            return lab


def rnd(d):
    if isinstance(d, dict):
        return {k: rnd(v) for k, v in d.items()}
    if isinstance(d, float):
        return round(d, 4) if abs(d) >= 1e-4 else float(f"{d:.2e}")
    return d


for ds in ("synthetic", "curated"):
    df = pd.read_csv(f"docs/results/llm_study/{ds}/predictions.csv", keep_default_na=False)
    g, n = df["gold"].tolist(), df["noisy"].tolist()
    folds = [t for _, t in kfold(list(range(len(g))), 5, 7)]

    # ---------------- 1. length or frequency ----------------
    res = {}
    for s in ("editdist", "full", "ft1.5b_sentence", "ft3b_sentence", "ft7b_sentence", "hyb+ft7b"):
        recs = token_records(g, n, df[s].astype(str).tolist())
        if ds == "curated":                       # 1-2 letter words were never trained on: leave them out
            recs = [r for r in recs if r.length >= 3]
        r = {"errors": length_vs_frequency(recs, lex.score)}
        if ds == "synthetic":
            r["damage"] = length_vs_frequency(recs, lex.score, pick=lambda x: not x.is_error)
            # model 3: + not-in-lexicon flag + diacritic-error flag
            e = [x for x in recs if x.is_error]
            y = np.array([int(not x.ok) for x in e])
            f = np.array([lex.score(x.gold.lower()) for x in e], dtype=float)
            X = np.column_stack([[x.length for x in e], np.log10(f + 1), (f == 0).astype(float),
                                 [float(error_type(x.gold, x.noisy) == "diacritic") for x in e]])
            try:
                fit = logistic_regression(X, y, [x.sent for x in e])
            except np.linalg.LinAlgError:      # rule systems never produce a word outside the lexicon: separation
                fit = None
            if fit is not None:
              r["errors_full_model"] = {nm: {"odds_ratio": float(np.exp(b)), "ci_low": float(np.exp(b - 1.96 * se)),
                                           "ci_high": float(np.exp(b + 1.96 * se)), "p": float(p)}
                                      for nm, b, se, p in zip(("per letter", "per tenfold frequency", "not in lexicon", "diacritic error"),
                                                              fit["coef"][1:], fit["se"][1:], fit["p"][1:])}
            # stratified: failure rate of short (3-4) and long (5+) misspelled words within frequency bands
            tab = {}
            for _, _, lab in BANDS:
                row = {}
                for name, sel in (("short", lambda x: x.length <= 4), ("long", lambda x: x.length >= 5)):
                    xs = [x for x in e if band(lex.score(x.gold.lower())) == lab and sel(x)]
                    row[name] = {"n": len(xs), "wrong": round(100 * sum(not x.ok for x in xs) / len(xs), 1) if xs else None}
                tab[lab] = row
            r["by_band"] = tab
        res[s] = rnd(r)
    if ds == "synthetic":
        e = [x for x in token_records(g, n, df["full"].astype(str).tolist()) if x.is_error]
        res["_mean_log_freq_by_length"] = {
            lab: round(float(np.mean([np.log10(lex.score(x.gold.lower()) + 1) for x in e if lo <= x.length <= hi])), 2)
            for lo, hi, lab in ((3, 4, "3-4"), (5, 6, "5-6"), (7, 8, "7-8"), (9, 99, "9+"))}
        res["_median_freq_by_length"] = {
            lab: int(np.median([lex.score(x.gold.lower()) for x in e if lo <= x.length <= hi]))
            for lo, hi, lab in ((3, 4, "3-4"), (5, 6, "5-6"), (7, 8, "7-8"), (9, 99, "9+"))}
    out["h3"][ds] = res

    # ---------------- 2. morphology in the gate ----------------
    def fold_acc(p):
        return [score_pairs([g[i] for i in t], [n[i] for i in t], [p[i] for i in t]).word_accuracy for t in folds]

    def paired(a, b):
        t, p = stats.ttest_rel(a, b)
        return {"diff": round(statistics.mean(a) - statistics.mean(b), 4), "p": round(float(p), 4)}

    rules = df["full"].astype(str).tolist()
    fa = {"editdist": fold_acc(df["editdist"].astype(str).tolist()), "full": fold_acc(rules)}
    gres = {}
    for size in ("1.5b", "3b", "7b"):
        llm = df[f"ft{size}_sentence"].astype(str).tolist()
        row = {}
        preds = {}
        for mode, key in (("rules_then_llm_gate", "lexicon gate"), ("rules_then_llm_morph_gate", "lexicon + morphology gate")):
            p = gated_predictions(n, llm, rules, lex, mode)
            preds[key] = p
            sc = score_pairs(g, n, p)
            recs = token_records(g, n, p)
            fa[key] = fold_acc(p)
            row[key] = {"word_acc": round(statistics.mean(fa[key]), 4), "corr_p": round(sc.correction_precision, 3),
                        "sent_acc": round(sc.sentence_accuracy, 3),
                        "fixed": sum(r.is_error and r.ok for r in recs), "errors": sum(r.is_error for r in recs),
                        "damaged": sum((not r.is_error) and (not r.ok) for r in recs)}
        assert abs(row["lexicon gate"]["word_acc"] - round(statistics.mean(fold_acc(df[f"hyb+ft{size}"].astype(str).tolist())), 4)) < 2e-4
        # what the gate does to the LLM's edits on words the rules left alone
        cnt = {k: 0 for k in ("edits", "lex_pass_right", "lex_pass_wrong", "lex_block_right", "lex_block_wrong",
                              "morph_rescued_right", "morph_rescued_wrong")}
        for gs, ns, ls, rs_ in zip(g, n, llm, rules):
            gw, nw, lw, rw = words(gs), words(ns), words(ls), words(rs_)
            if not (len(gw) == len(nw) == len(lw) == len(rw)):
                continue
            for a, b, c, d in zip(gw, nw, lw, rw):
                if d != b or c == b:
                    continue
                cnt["edits"] += 1
                right = c == a
                if lex.contains(c.lower()):
                    cnt["lex_pass_right" if right else "lex_pass_wrong"] += 1
                else:
                    cnt["lex_block_right" if right else "lex_block_wrong"] += 1
                    if is_plausible_form(c, lex):
                        cnt["morph_rescued_right" if right else "morph_rescued_wrong"] += 1
        row["llm_edits_where_rules_silent"] = cnt
        row["tests"] = {"morph - lexicon gate": paired(fa["lexicon + morphology gate"], fa["lexicon gate"]),
                        "morph - full": paired(fa["lexicon + morphology gate"], fa["full"]),
                        "morph - editdist": paired(fa["lexicon + morphology gate"], fa["editdist"]),
                        "lexicon gate - full": paired(fa["lexicon gate"], fa["full"])}
        gres[size] = row
    gres["reference"] = {"editdist": round(statistics.mean(fa["editdist"]), 4), "full": round(statistics.mean(fa["full"]), 4)}
    out["gate"][ds] = gres

Path("docs/notes/analysis/out/followup.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
