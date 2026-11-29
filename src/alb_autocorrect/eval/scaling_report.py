"""Markdown summary table across all systems / model sizes (regenerated after each run).

Reads ``fold_results.csv`` and ``predictions.csv`` from ``<dir>/<dataset>/`` and writes
``<dir>/scaling.md``: one table per dataset with fold-mean metrics plus the two
diagnostics that explain H1 - the share of misspelled words restored (``fix %``) and
the share of already-correct words broken (``damage %``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from .h1_analysis import outcome_mix, precision_breakdown
from .length_analysis import token_records
from .llm_study import SIZE_ORDER


def _order(cols: List[str]) -> List[str]:
    """Rule systems first, then prompt-only, then fine-tuned; each by model size."""
    def key(c: str):
        base = {"none": 0, "editdist": 1, "full": 2}.get(c)
        if base is not None:
            return (base, 0, 0, c)
        lab = c.split("_")[0].replace("full+", "").replace("hyb+", "")
        size = lab[2:]
        sz = SIZE_ORDER.index(size) if size in SIZE_ORDER else 9
        kind = 0 if lab.startswith("zs") else 1
        suffix = 0 if c.endswith("_sentence") else 1 if c.endswith("_word") else 2 if c.startswith("full+") else 3
        return (3 + kind, sz, suffix, c)
    return sorted(cols, key=key)


def table_for(ds_dir: Path) -> str:
    import pandas as pd

    fold = pd.read_csv(ds_dir / "fold_results.csv")
    pred = pd.read_csv(ds_dir / "predictions.csv", keep_default_na=False)
    gold, noisy = pred["gold"].tolist(), pred["noisy"].tolist()
    means = fold.groupby("condition")[["word_accuracy", "correction_precision", "detection_recall",
                                       "correction_accuracy"]].mean()
    rows = ["| system | word acc | corr. precision | det. recall | corr. accuracy | fix % | damage % |",
            "|---|---|---|---|---|---|---|"]
    for c in _order(list(means.index)):
        m = means.loc[c]
        if c == "none":
            fix = dmg = "–"
        else:
            mix = outcome_mix(token_records(gold, noisy, pred[c].astype(str).tolist()))
            pb = precision_breakdown(mix)
            fix, dmg = f"{100*pb['fix_rate_on_errors']:.1f}", f"{100*pb['damage_rate_on_correct_tokens']:.2f}"
        rows.append(f"| {c} | {m.word_accuracy:.4f} | {m.correction_precision:.3f} | "
                    f"{m.detection_recall:.3f} | {m.correction_accuracy:.3f} | {fix} | {dmg} |")
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path("docs/results/llm_study"))
    a = ap.parse_args(argv)
    parts = ["# Systems and model sizes (fold means)\n",
             "`fix %` = misspelled words restored; `damage %` = already-correct words broken.\n"]
    for ds in sorted(p for p in a.dir.iterdir() if (p / "fold_results.csv").exists()):
        parts += [f"\n## {ds.name}\n", table_for(ds)]
    (a.dir / "scaling.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print((a.dir / "scaling.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
