"""The LLM study: tests the three hypotheses of the final thesis proposal.

* **H1** - fine-tuned LLMs improve correction accuracy over edit-distance models.
* **H2** - giving the LLM the full sentence beats correcting isolated words.
* **H3** - shorter words are corrected incorrectly more often than longer ones.

Systems compared on identical noisy inputs (column names in ``predictions.csv``):

    none, editdist, full      no correction / edit distance only / rule hybrid
    zs<size>_sentence|_word   base LLM, prompt only (e.g. ``zs1.5b``)
    ft<size>_sentence|_word   LoRA / QLoRA fine-tuned LLM (e.g. ``ft1.5b``, ``ft3b``, ``ft7b``)
    full+ft<size>             rule-based output refined by the fine-tuned LLM

The test sentences are held out from fine-tuning. Scores are computed on five disjoint
folds of the test set; paired tests in :mod:`alb_autocorrect.eval.stats` compare systems
across folds. Each model is evaluated in its own invocation and merged into the existing
``predictions.csv`` (``--merge``), so a new model size never recomputes the others.

    # first model (also computes the rule systems)
    python -m alb_autocorrect.eval.llm_study --test models/ft-data/test.jsonl \
        --label ft1.5b --adapter models/ft-qwen2.5-1.5b --out docs/results/llm_study
    # add another model
    python -m alb_autocorrect.eval.llm_study --test ... --merge --label ft3b \
        --base-model Qwen/Qwen2.5-3B-Instruct --load-in-4bit --adapter models/ft-qwen2.5-3b ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import Config
from ..finetune.data import read_jsonl
from ..tokenize import is_word, words
from .dataset import kfold, read_pairs_csv, replace_words
from .experiments import (CONDITIONS, FoldResult, predict, results_to_frame,
                          write_fold_tables)
from .length_analysis import by_bucket, format_report, short_vs_long, token_records
from .metrics import score_pairs

RULE_SYSTEMS: Dict[str, Optional[Config]] = {k: CONDITIONS[k] for k in ("none", "editdist", "full")}
METRICS = ["word_accuracy", "correction_accuracy", "correction_precision",
           "correction_f1", "detection_f1", "sentence_accuracy"]
SIZE_ORDER = ["0.5b", "1.5b", "3b", "7b"]


def _same_length_or_fallback(noisy: Sequence[str], outs: Sequence[str]) -> Tuple[List[str], int]:
    """Keep an LLM sentence only if it has the same number of words as its input;
    otherwise fall back to the input (counted, so the failure rate is reported)."""
    final, bad = [], 0
    for n, o in zip(noisy, outs):
        if o and len(words(o)) == len(words(n)):
            final.append(o)
        else:
            final.append(n)
            bad += 1
    return final, bad


def predict_sentence_mode(model, noisy: Sequence[str]) -> Tuple[List[str], int]:
    return _same_length_or_fallback(noisy, model.generate("sentence", list(noisy), progress=True))


def predict_isolated(model, noisy: Sequence[str]) -> Tuple[List[str], int]:
    """Correct every word on its own, with no sentence context."""
    vocab = sorted({w for s in noisy for w in words(s)})
    fixed = dict(zip(vocab, model.generate("word", vocab, batch_size=128, progress=True)))
    bad = 0

    def pick(_, word: str) -> str:
        nonlocal bad
        f = fixed.get(word, word)
        if not f or " " in f or not is_word(f):   # unusable output: keep the input word
            bad += 1
            return word
        return f

    return [replace_words(s, pick) for s in noisy], bad


# ------------------------------------------------------------------ statistics

def _labels(columns: Sequence[str], prefix: str) -> List[str]:
    labs = {c.rsplit("_", 1)[0] for c in columns if c.startswith(prefix) and c.endswith(("_sentence", "_word"))}
    return sorted(labs, key=lambda l: (SIZE_ORDER.index(l[len(prefix):]) if l[len(prefix):] in SIZE_ORDER else 99, l))


def comparison_pairs(columns: Sequence[str]):
    """(title, treatment, baseline) triples for the systems actually present."""
    cols = set(columns)
    fts, zss = _labels(columns, "ft"), _labels(columns, "zs")
    h1, h2, scaling = [], [], []
    for l in fts:
        h1 += [
            (f"H1 {l}_sentence vs none (does it help at all?)", f"{l}_sentence", "none"),
            (f"H1 {l}_sentence vs editdist", f"{l}_sentence", "editdist"),
            (f"H1 {l}_sentence vs full (rules)", f"{l}_sentence", "full"),
        ]
        z = "zs" + l[2:]
        if f"{z}_sentence" in cols:
            h1.append((f"H1 {l}_sentence vs {z}_sentence (effect of fine-tuning)", f"{l}_sentence", f"{z}_sentence"))
        if f"full+{l}" in cols:
            h1.append((f"H1 full+{l} vs full (cascade)", f"full+{l}", "full"))
        if f"hyb+{l}" in cols:
            h1.append((f"H1 hyb+{l} vs full (rules + lexicon-gated LLM)", f"hyb+{l}", "full"))
            h1.append((f"H1 hyb+{l} vs editdist", f"hyb+{l}", "editdist"))
        h2.append((f"H2 {l}: sentence vs isolated word", f"{l}_sentence", f"{l}_word"))
    for z in zss:
        h2.append((f"H2 {z}: sentence vs isolated word", f"{z}_sentence", f"{z}_word"))
    for a, b in zip(fts, fts[1:]):
        scaling.append((f"SCALE {b}_sentence vs {a}_sentence (model size)", f"{b}_sentence", f"{a}_sentence"))
    return [(t, a, b) for t, a, b in h1 + h2 + scaling if a in cols and b in cols]


def _score_folds(gold, noisy, preds: Dict[str, List[str]], k: int, seed: int):
    results = []
    for f, (_, test_idx) in enumerate(kfold(list(range(len(gold))), k, seed)):
        g, n = [gold[i] for i in test_idx], [noisy[i] for i in test_idx]
        for name, p in preds.items():
            results.append(FoldResult(f, name, score_pairs(g, n, [p[i] for i in test_idx])))
    return results_to_frame(results)


def _tests_text(frame) -> str:
    from .stats import paired_test

    lines = ["(paired across folds; difference = treatment - baseline)"]
    for title, a, b in comparison_pairs(sorted(set(frame.condition))):
        lines.append("")
        lines.append(f"=== {title} ===")
        for m in METRICS:
            lines.append("   " + paired_test(frame, m, b, a).summary())
    return "\n".join(lines)


def add_hybrids(noisy: Sequence[str], preds: Dict[str, List[str]]) -> None:
    """Derive ``hyb+<label>`` = rule output, plus the LLM's changes where the rules
    left a word alone and the new word is in the lexicon (offline; no GPU)."""
    from ..lexicon import get_lexicon
    from .h1_analysis import gated_predictions

    lex = get_lexicon()
    for lab in _labels(list(preds), "ft"):
        key = f"hyb+{lab}"
        if key not in preds:
            preds[key] = gated_predictions(noisy, preds[f"{lab}_sentence"], preds["full"], lex,
                                           "rules_then_llm_gate")


def finalize(out: Path, gold: List[str], noisy: List[str], preds: Dict[str, List[str]],
             fallbacks: Dict[str, int], k: int = 5, seed: int = 7) -> None:
    """Score every system, run all tests, write tables and figures into ``out``."""
    import pandas as pd

    add_hybrids(noisy, preds)
    frame = _score_folds(gold, noisy, preds, k, seed)
    write_fold_tables(frame, out)
    pd.DataFrame({"gold": gold, "noisy": noisy, **preds}).to_csv(out / "predictions.csv", index=False)
    (out / "fallbacks.json").write_text(json.dumps(
        {"n_sentences": len(gold), "llm_outputs_rejected_or_unchanged": fallbacks}, indent=2))
    (out / "tests_h1_h2.txt").write_text(_tests_text(frame), encoding="utf-8")

    h3_lines, tables = [], []
    for sysname, p in preds.items():
        if sysname == "none":
            continue
        recs = token_records(gold, noisy, p)
        h3_lines.append(format_report(sysname, short_vs_long(recs)))
        bt = by_bucket(recs)
        bt.insert(0, "system", sysname)
        tables.append(bt)
    h3 = pd.concat(tables)
    h3.to_csv(out / "h3_by_length.csv", index=False)
    (out / "tests_h3.txt").write_text("\n\n".join(h3_lines), encoding="utf-8")
    try:
        from .plots import length_curves, metrics_by_condition

        order = list(preds)
        f2 = frame.copy()
        f2["condition"] = pd.Categorical(f2["condition"], order, ordered=True)
        metrics_by_condition(f2.sort_values(["fold", "condition"]).astype({"condition": str}),
                             out / "metrics_by_condition.png")
        length_curves(h3, out / "h3_error_by_length.png")
    except Exception as e:  # noqa: BLE001 - plots are optional
        print("plot skipped:", e)


# ------------------------------------------------------------------ driver

def run_dataset(
    name: str,
    gold: List[str],
    noisy: List[str],
    out_dir: Path,
    label: str,
    base_model: str,
    adapter: Optional[Path],
    load_in_4bit: bool = False,
    cascade: bool = True,
    merge: bool = False,
    k: int = 5,
    seed: int = 7,
) -> None:
    """Evaluate one LLM (``label``) and merge it with any earlier results."""
    import gc

    import pandas as pd

    out = out_dir / name
    pred_file = out / "predictions.csv"
    fb_file = out / "fallbacks.json"
    preds: Dict[str, List[str]] = {}
    fallbacks: Dict[str, int] = {}

    if merge and pred_file.exists():
        old = pd.read_csv(pred_file, keep_default_na=False)
        if old["gold"].tolist() != gold:
            raise SystemExit("saved predictions were made on a different test set")
        preds = {c: old[c].astype(str).tolist() for c in old.columns if c not in ("gold", "noisy")}
        if fb_file.exists():
            fallbacks = json.loads(fb_file.read_text())["llm_outputs_rejected_or_unchanged"]
    else:
        for sysname, cfg in RULE_SYSTEMS.items():
            print(f"[{name}] rules: {sysname}", flush=True)
            preds[sysname] = predict(noisy, cfg)

    if label:
        import torch

        from ..finetune.infer import LlmCorrector

        model = LlmCorrector(base_model, adapter=adapter, load_in_4bit=load_in_4bit)
        print(f"[{name}] {label}: sentence mode", flush=True)
        preds[f"{label}_sentence"], fallbacks[f"{label}_sentence"] = predict_sentence_mode(model, noisy)
        print(f"[{name}] {label}: isolated-word mode", flush=True)
        preds[f"{label}_word"], fallbacks[f"{label}_word"] = predict_isolated(model, noisy)
        if cascade and adapter is not None:
            print(f"[{name}] cascade: rules -> {label}", flush=True)
            preds[f"full+{label}"], fallbacks[f"full+{label}"] = predict_sentence_mode(model, preds["full"])
        del model
        gc.collect()
        torch.cuda.empty_cache()

    finalize(out, gold, noisy, preds, fallbacks, k, seed)
    print(f"[{name}] done -> {out}", flush=True)


def relabel(out_dir: Path, mapping: Dict[str, str], k: int = 5, seed: int = 7) -> None:
    """Rename system columns in saved predictions (e.g. ``ft`` -> ``ft1.5b``) and re-score."""
    import pandas as pd

    for sub in sorted(p for p in out_dir.iterdir() if (p / "predictions.csv").exists()):
        df = pd.read_csv(sub / "predictions.csv", keep_default_na=False)
        ren = {}
        for c in df.columns:
            for old, new in mapping.items():
                if c == old or c.startswith(old + "_") or c == f"full+{old}":
                    ren[c] = c.replace(old, new, 1) if c != f"full+{old}" else f"full+{new}"
                    break
        df = df.rename(columns=ren)
        gold, noisy = df["gold"].tolist(), df["noisy"].tolist()
        preds = {c: df[c].astype(str).tolist() for c in df.columns if c not in ("gold", "noisy")}
        fb = json.loads((sub / "fallbacks.json").read_text())["llm_outputs_rejected_or_unchanged"]
        fb = {ren.get(c, c): v for c, v in fb.items()}
        finalize(sub, gold, noisy, preds, fb, k, seed)
        print("relabelled + re-scored", sub, ren)


def retest(out_dir: Path) -> None:
    """Re-run the paired tests from saved ``fold_results.csv`` files."""
    import pandas as pd

    for sub in sorted(p for p in out_dir.iterdir() if (p / "fold_results.csv").exists()):
        frame = pd.read_csv(sub / "fold_results.csv")
        (sub / "tests_h1_h2.txt").write_text(_tests_text(frame), encoding="utf-8")
        print("re-tested", sub)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, help="test.jsonl from finetune.data (held-out synthetic)")
    ap.add_argument("--curated", type=Path, help="curated (correct, misspelled) CSV")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="", help="system prefix for the LLM, e.g. ft3b or zs3b")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", type=Path, help="LoRA adapter directory (omit for prompt-only)")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--no-cascade", action="store_true")
    ap.add_argument("--merge", action="store_true", help="add to existing predictions.csv")
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--retest-only", action="store_true")
    ap.add_argument("--relabel", help='rename systems, e.g. "ft=ft1.5b,zs=zs1.5b"')
    a = ap.parse_args(argv)

    if a.retest_only:
        retest(a.out)
        return 0
    if a.relabel:
        relabel(a.out, dict(p.split("=") for p in a.relabel.split(",")), a.folds, a.seed)
        return 0
    kw = {"label": a.label, "base_model": a.base_model, "adapter": a.adapter,
          "load_in_4bit": a.load_in_4bit, "cascade": not a.no_cascade, "merge": a.merge,
          "k": a.folds, "seed": a.seed}
    if a.test:
        rows = read_jsonl(a.test)
        if a.max_test:
            rows = rows[: a.max_test]
        run_dataset("synthetic", [r["gold"] for r in rows], [r["noisy"] for r in rows], a.out, **kw)
    if a.curated:
        pairs = read_pairs_csv(a.curated)
        run_dataset("curated", [p.correct for p in pairs], [p.noisy for p in pairs], a.out, **kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
