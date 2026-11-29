"""How do the short-word training data differ from the original ones?"""
import json
from collections import Counter
from pathlib import Path

from alb_autocorrect.finetune.data import read_jsonl
from alb_autocorrect.tokenize import words

out = {}
for name in ("ft-data", "ft-data-short"):
    d = Path("models") / name
    rows = [r for r in read_jsonl(d / "train.jsonl") if r["mode"] == "sentence"]
    n_words = n_err = n_short_err = n_short_dia_words = 0
    kinds = Counter()
    for r in rows:
        g, n = words(r["output"]), words(r["input"])
        assert len(g) == len(n)
        for a, b in zip(g, n):
            n_words += 1
            if len(a) <= 2 and any(c in "ëçËÇ" for c in a):
                n_short_dia_words += 1
            if a != b:
                n_err += 1
                if len(a) <= 2:
                    n_short_err += 1
                    kinds[f"{b}->{a}"] += 1
    wrows = [r for r in read_jsonl(d / "train.jsonl") if r["mode"] == "word"]
    w_short = sum(1 for r in wrows if r["input"] != r["output"] and len(r["output"]) <= 2)
    out[name] = {"sentences": len(rows), "words": n_words, "errors": n_err, "short_errors": n_short_err,
                 "short_words_with_diacritic": n_short_dia_words, "top": kinds.most_common(8),
                 "word_mode_examples": len(wrows), "word_mode_short_errors": w_short}
# sentence-mode inputs identical apart from short words?
a = {r["output"]: r["input"] for r in read_jsonl(Path("models/ft-data/train.jsonl")) if r["mode"] == "sentence"}
b = {r["output"]: r["input"] for r in read_jsonl(Path("models/ft-data-short/train.jsonl")) if r["mode"] == "sentence"}
diff_other = 0
for g in a:
    for x, y, z in zip(words(g), words(a[g]), words(b[g])):
        if y != z and len(x) > 2:
            diff_other += 1
out["differences_in_longer_words"] = diff_other
# genuine "te"/"ne" without diacritic in gold (how ambiguous is the plain form?)
gold = Counter(w.lower() for g in a for w in words(g) if len(w) <= 2)
out["gold_counts"] = {k: gold[k] for k in ("të", "te", "në", "ne", "që", "qe", "më", "me", "së", "se")}
for name in ("test", "test_short"):
    rows = read_jsonl(Path("models/ft-data-short") / f"{name}.jsonl")
    e = s = w = 0
    kinds = Counter()
    for r in rows:
        for x, y in zip(words(r["gold"]), words(r["noisy"])):
            w += 1
            if x != y:
                e += 1
                if len(x) <= 2:
                    s += 1
                    kinds[f"{y}->{x}"] += 1
    out[name] = {"words": w, "errors": e, "short_errors": s, "top": kinds.most_common(6)}
Path("docs/notes/analysis/out/short_data.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
