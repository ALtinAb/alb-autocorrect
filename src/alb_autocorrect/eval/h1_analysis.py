"""Why does a system lose (or win) against edit distance? - error anatomy for H1.

Works on the ``predictions.csv`` written by :mod:`alb_autocorrect.eval.llm_study`
(columns ``gold``, ``noisy`` and one column per system) and needs no GPU.

For a system it answers:

1. **Outcome mix** – every token is exactly one of: untouched & fine, fixed,
   missed (error left unchanged), mis-corrected (error changed to a wrong word),
   damaged (correct word broken).
2. **Where the precision goes** – wrong changes = mis-corrections + damage.
3. **What kind of mistakes** – diacritic-only, one-letter, longer edits; proper-noun
   look-alikes (capitalised words); words absent from the lexicon (rare / names).
4. **Complementarity** – errors fixed by the LLM but not by the rules and vice versa,
   and the ceiling of an ideal combination.
5. **Sentence-level view** – share of clean sentences left untouched.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..channel import deaccent, weighted_edit_distance
from ..lexicon import Lexicon, get_lexicon
from ..morphology import is_plausible_form
from ..tokenize import words
from .dataset import replace_words
from .length_analysis import TokenRecord, length_vs_frequency, token_records
from .metrics import score_pairs


def _outcome(r: TokenRecord) -> str:
    if not r.is_error:
        return "untouched_ok" if r.ok else "damaged"
    if r.ok:
        return "fixed"
    return "missed" if not r.changed else "miscorrected"


def outcome_mix(records: Sequence[TokenRecord]) -> Dict[str, int]:
    c = collections.Counter(_outcome(r) for r in records)
    for k in ("untouched_ok", "fixed", "missed", "miscorrected", "damaged"):
        c.setdefault(k, 0)
    return dict(c)


def precision_breakdown(mix: Dict[str, int]) -> Dict[str, float]:
    """Share of the *wrong* changes that is damage vs failed corrections."""
    wrong = mix["miscorrected"] + mix["damaged"]
    changed = mix["fixed"] + wrong
    return {
        "changes_made": changed,
        "correct_changes": mix["fixed"],
        "wrong_changes": wrong,
        "precision": mix["fixed"] / changed if changed else float("nan"),
        "share_of_wrong_that_is_damage": mix["damaged"] / wrong if wrong else float("nan"),
        "damage_rate_on_correct_tokens": mix["damaged"] / max(mix["damaged"] + mix["untouched_ok"], 1),
        "fix_rate_on_errors": mix["fixed"] / max(mix["fixed"] + mix["missed"] + mix["miscorrected"], 1),
    }


def mistake_kind(r: TokenRecord) -> str:
    """Coarse description of how a wrong output differs from the gold word."""
    gold, pred = r.gold.lower(), r.pred.lower()
    if deaccent(gold) == deaccent(pred):
        return "diacritic placement only"
    d = weighted_edit_distance(gold, pred)
    if len(pred) > len(gold) + 1 and pred.startswith(gold[: max(3, len(gold) - 1)]):
        return "added an ending / lengthened"
    if len(pred) < len(gold) - 1 and gold.startswith(pred[: max(3, len(pred) - 1)]):
        return "cut an ending / shortened"
    if d <= 1.7:
        return "one-letter difference"
    if d <= 3.2:
        return "two-letter difference"
    return "unrelated word"


def kinds(records: Sequence[TokenRecord], which: str):
    pick = {
        "damaged": lambda r: not r.is_error and not r.ok,
        "miscorrected": lambda r: r.is_error and r.changed and not r.ok,
    }[which]
    return collections.Counter(mistake_kind(r) for r in records if pick(r))


def rarity_split(records: Sequence[TokenRecord], lex: Lexicon):
    """Damage / miss rates for gold words that are frequent, rare or unknown."""
    def band(r: TokenRecord) -> str:
        f = lex.score(r.gold.lower())
        return "not in lexicon" if f == 0 else "rare (<200)" if f < 200 else "frequent"

    out: Dict[str, Dict[str, float]] = {}
    for b in ("frequent", "rare (<200)", "not in lexicon"):
        rs = [r for r in records if band(r) == b]
        ok_tokens = [r for r in rs if not r.is_error]
        errs = [r for r in rs if r.is_error]
        out[b] = {
            "n_tokens": len(rs),
            "damage_rate": sum(not r.ok for r in ok_tokens) / max(len(ok_tokens), 1),
            "n_errors": len(errs),
            "error_fix_rate": sum(r.ok for r in errs) / max(len(errs), 1),
        }
    return out


def capitalised_split(records: Sequence[TokenRecord]):
    out = {}
    for name, cap in (("capitalised", True), ("lower-case", False)):
        rs = [r for r in records if r.gold[:1].isupper() == cap]
        ok_tokens = [r for r in rs if not r.is_error]
        out[name] = {
            "n_tokens": len(rs),
            "damage_rate": sum(not r.ok for r in ok_tokens) / max(len(ok_tokens), 1),
        }
    return out


def complementarity(a: Sequence[TokenRecord], b: Sequence[TokenRecord]) -> Dict[str, int]:
    """Error tokens fixed by system A only / B only / both / neither (aligned records)."""
    res = collections.Counter()
    for x, y in zip(a, b):
        if not x.is_error:
            continue
        res[("A" if x.ok else "-") + ("B" if y.ok else "-")] += 1
    return {"both": res["AB"], "only_A": res["A-"], "only_B": res["-B"], "neither": res["--"]}


def clean_sentence_stability(gold: Sequence[str], noisy: Sequence[str], pred: Sequence[str]) -> Dict[str, float]:
    """Of the sentences that had no injected error, how many came back unchanged?"""
    clean = [i for i, (g, n) in enumerate(zip(gold, noisy)) if words(g) == words(n)]
    same = sum(words(pred[i]) == words(gold[i]) for i in clean)
    return {"n_clean_sentences": len(clean), "left_intact": same / max(len(clean), 1)}


# --------------------------------------------------------------------------
# error types, lexicon-gated variants, test-leakage check
# --------------------------------------------------------------------------

def error_type(gold: str, noisy: str) -> str:
    """Classify how ``noisy`` was derived from ``gold`` (injection error types)."""
    g, n = gold.lower(), noisy.lower()
    if deaccent(g) == deaccent(n):
        return "diacritic"
    if len(g) == len(n):
        diff = [i for i in range(len(g)) if g[i] != n[i]]
        if len(diff) == 2 and diff[1] == diff[0] + 1 and g[diff[0]] == n[diff[1]] and g[diff[1]] == n[diff[0]]:
            return "transpose"
        if len(diff) == 1:
            return "substitute/keyboard"
        return "other"
    if len(n) == len(g) - 1 and any(g[:i] + g[i + 1:] == n for i in range(len(g))):
        return "delete"
    if len(n) == len(g) + 1 and any(n[:i] + n[i + 1:] == g for i in range(len(n))):
        return "insert"
    return "other"


def fix_rate_by_error_type(records: Sequence[TokenRecord]) -> Dict[str, Dict[str, float]]:
    buckets: Dict[str, List[TokenRecord]] = collections.defaultdict(list)
    for r in records:
        if r.is_error:
            buckets[error_type(r.gold, r.noisy)].append(r)
    return {
        k: {"n": len(v), "fix_rate": sum(x.ok for x in v) / len(v)}
        for k, v in sorted(buckets.items(), key=lambda kv: -len(kv[1]))
    }


def gated_predictions(
    noisy: Sequence[str], llm: Sequence[str], rules: Sequence[str], lex: Lexicon, mode: str
) -> List[str]:
    """Offline hybrids built from saved outputs (no GPU needed).

    * ``lexicon_gate`` - keep an LLM change only if the new word is in the lexicon
      (otherwise revert that word to the input).
    * ``rules_then_llm_gate`` - start from the rule output; where the rules left a
      word unchanged accept the LLM's change only if it lands in the lexicon.
    * ``rules_then_llm_morph_gate`` - the same, but a regular inflection of a
      lexicon word (:func:`~alb_autocorrect.morphology.is_plausible_form`) passes too.
    """
    rules_first = mode != "lexicon_gate"
    if mode == "rules_then_llm_morph_gate":
        def known(w: str) -> bool:
            return is_plausible_form(w, lex)
    else:
        def known(w: str) -> bool:
            return lex.contains(w.lower())

    out: List[str] = []
    for n, l, r in zip(noisy, llm, rules):
        nw, lw, rw = words(n), words(str(l)), words(r)
        if len(lw) != len(nw) or len(rw) != len(nw):
            out.append(r if rules_first else n)
            continue

        def pick(i: int, w: str, lw=lw, rw=rw) -> str:
            llm_w, rule_w = lw[i], rw[i]
            if not rules_first:
                return llm_w if (llm_w == w or known(llm_w)) else w
            if rule_w != w:                      # rules already changed this word
                return rule_w
            return llm_w if (llm_w != w and known(llm_w)) else w

        out.append(replace_words(n, pick))
    return out


def leakage_check(gold_sentences: Sequence[str], lex: Lexicon, min_count: int = 4) -> Dict[str, float]:
    """How many test tokens depend on the test sentences themselves for being in the
    lexicon? (The lexicon was built from the same Wikipedia dump.)"""
    cnt = collections.Counter(w.lower() for s in gold_sentences for w in words(s))
    total = sum(cnt.values())
    dependent = sum(c for w, c in cnt.items() if lex.score(w) and lex.score(w) - c < min_count)
    in_lex = sum(c for w, c in cnt.items() if lex.score(w))
    return {
        "test_tokens": total,
        "share_in_lexicon": in_lex / total,
        "share_in_lexicon_only_thanks_to_test_sentences": dependent / total,
    }


def analyse(pred_csv: Path, systems: Sequence[str], baselines: Sequence[str] = ("editdist", "full"),
            lexicon: Optional[Lexicon] = None) -> str:
    """Full text report for the given systems (columns of ``predictions.csv``)."""
    import pandas as pd

    df = pd.read_csv(pred_csv)
    gold, noisy = df["gold"].tolist(), df["noisy"].tolist()
    lex = lexicon or get_lexicon()
    preds = {s: df[s].astype(str).tolist() for s in dict.fromkeys([*systems, *baselines])}
    recs = {s: token_records(gold, noisy, p) for s, p in preds.items()}
    lines: List[str] = []

    def rounded(table: Dict[str, Dict[str, float]]) -> str:
        return str({k: {a: round(b, 3) for a, b in v.items()} for k, v in table.items()})

    lines.append("1. OUTCOME MIX (tokens)")
    lines.append(f"{'system':14}{'ok':>8}{'fixed':>8}{'missed':>8}{'miscorr':>9}{'damaged':>9}"
                 f"{'precision':>11}{'dmg%corr':>10}{'fix%err':>9}{'wrong=dmg%':>12}")
    for s, r in recs.items():
        m = outcome_mix(r)
        p = precision_breakdown(m)
        lines.append(f"{s:14}{m['untouched_ok']:>8}{m['fixed']:>8}{m['missed']:>8}{m['miscorrected']:>9}"
                     f"{m['damaged']:>9}{p['precision']:>11.3f}{100*p['damage_rate_on_correct_tokens']:>9.2f}%"
                     f"{100*p['fix_rate_on_errors']:>8.1f}%{100*p['share_of_wrong_that_is_damage']:>11.1f}%")

    for s in list(systems) + [b for b in baselines if b not in systems]:
        r = recs[s]
        lines.append(f"\n2. {s}: KIND OF MISTAKE")
        for which in ("damaged", "miscorrected"):
            c = kinds(r, which)
            tot = sum(c.values()) or 1
            lines.append(f"  {which} ({tot}): " + "; ".join(f"{k} {100*v/tot:.0f}%" for k, v in c.most_common()))
        lines.append("  by word rarity: " + rounded(rarity_split(r, lex)))
        lines.append("  by capitalisation: " + rounded(capitalised_split(r)))
        lines.append("  error-free sentences: " + str(clean_sentence_stability(gold, noisy, preds[s])))

    lines.append("\n3. COMPLEMENTARITY on misspelled tokens (A = system, B = rules `full`)")
    for s in systems:
        c = complementarity(recs[s], recs["full"])
        n_err = sum(c.values())
        union = (c["both"] + c["only_A"] + c["only_B"]) / max(n_err, 1)
        lines.append(f"  {s}: " + str(c) + f"  -> oracle union fixes {100*union:.1f}% of errors")
    lines.append("\n4. FIX RATE BY INJECTED ERROR TYPE (share of misspelled tokens restored)")
    ref_types = fix_rate_by_error_type(recs["full"])
    types = list(ref_types.keys())
    lines.append(f"{'system':14}" + "".join(f"{t[:14]:>16}" for t in types))
    lines.append(f"{'(n errors)':14}" + "".join(f"{ref_types[t]['n']:>16}" for t in types))
    for s_, r in recs.items():
        fr = fix_rate_by_error_type(r)
        lines.append(f"{s_:14}" + "".join(
            f"{100*fr[t]['fix_rate']:>15.1f}%" if t in fr else f"{'-':>16}" for t in types))

    lines.append("\n5. OFFLINE HYBRIDS: LLM changes accepted only if the new word is in the lexicon")

    def scores_line(pred: Sequence[str]) -> str:
        sc = score_pairs(gold, noisy, pred)
        return (f"word_acc {sc.word_accuracy:.4f}  corr_precision {sc.correction_precision:.3f}  "
                f"det_recall {sc.detection_recall:.3f}  corr_acc {sc.correction_accuracy:.3f}")

    lines.append("  reference `full` (rules): " + scores_line(preds["full"]))
    for s_ in systems:
        for mode in ("lexicon_gate", "rules_then_llm_gate", "rules_then_llm_morph_gate"):
            gp = gated_predictions(noisy, preds[s_], preds["full"], lex, mode)
            lines.append(f"  {s_:12} {mode:26} " + scores_line(gp))

    lines.append("\n6. TEST-LEAKAGE CHECK (the rule lexicon was built from the same Wikipedia dump)")
    lines.append("  " + str({k: round(v, 4) for k, v in leakage_check(gold, lex).items()}))

    lines.append("\n7. LENGTH OR FREQUENCY? odds ratios for a misspelled word staying wrong (H3)")
    for s_, r in recs.items():
        lf = length_vs_frequency(r, lex.score)
        both = lf["length + frequency"]
        lines.append(
            f"  {s_:14} length alone: x{lf['length only']['per letter']['odds_ratio']:.3f} per letter"
            f" | with frequency: x{both['per letter']['odds_ratio']:.3f} per letter"
            f" (p={both['per letter']['p']:.3g}), x{both['per tenfold frequency']['odds_ratio']:.3f}"
            f" per tenfold frequency (p={both['per tenfold frequency']['p']:.3g})")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    text = analyse(a.predictions, a.systems)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
