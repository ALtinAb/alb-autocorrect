"""Token-level agreement between the three training runs of the 1.5B model."""
import json
from pathlib import Path

import pandas as pd

from alb_autocorrect.tokenize import words

out = {}
for ds in ("synthetic", "curated"):
    main = pd.read_csv(f"docs/results/llm_study/{ds}/predictions.csv", keep_default_na=False)
    rep = pd.read_csv(f"docs/results/llm_seeds/{ds}/predictions.csv", keep_default_na=False)
    g, n = main["gold"].tolist(), main["noisy"].tolist()
    preds = [main["ft1.5b_sentence"].astype(str).tolist(), rep["ft1.5b_s1_sentence"].astype(str).tolist(),
             rep["ft1.5b_s2_sentence"].astype(str).tolist()]
    n_err = n_ok = 0
    fixed = [0, 0, 0, 0]      # errors fixed by exactly k runs
    damaged = [0, 0, 0, 0]    # correct words damaged by exactly k runs
    same_tok = [0, 0]         # output word identical to seed 0 (s1, s2)
    tot_tok = 0
    skipped = 0
    for i in range(len(g)):
        gw, nw = words(g[i]), words(n[i])
        pw = [words(p[i]) for p in preds]
        if len(gw) != len(nw) or any(len(x) != len(gw) for x in pw):
            skipped += 1
            continue
        for j in range(len(gw)):
            tot_tok += 1
            same_tok[0] += pw[1][j] == pw[0][j]
            same_tok[1] += pw[2][j] == pw[0][j]
            if nw[j] != gw[j]:
                n_err += 1
                fixed[sum(p[j] == gw[j] for p in pw)] += 1
            else:
                n_ok += 1
                damaged[sum(p[j] != gw[j] for p in pw)] += 1
    out[ds] = {"sentences_skipped": skipped, "errors": n_err, "fixed_by_k_runs": fixed, "correct_words": n_ok,
               "damaged_by_k_runs": damaged, "tokens": tot_tok,
               "token_agreement_with_seed0": [round(x / tot_tok, 4) for x in same_tok]}
Path("docs/notes/analysis/out/seeds_overlap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
