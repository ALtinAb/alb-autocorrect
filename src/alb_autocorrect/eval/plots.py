"""Result figures for the thesis (matplotlib, no seaborn)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

_METRIC_LABELS = {
    "word_accuracy": "Word accuracy",
    "detection_f1": "Detection F1",
    "correction_accuracy": "Correction accuracy",
    "correction_precision": "Correction precision",
}
_CONDITION_ORDER = ["none", "editdist", "freq", "full", "full_llm"]
_CONDITION_LABELS = {
    "none": "No correction",
    "editdist": "Edit distance",
    "freq": "+ frequency",
    "full": "+ morphology",
    "full_llm": "+ LLM (7B, prompted)",
}


def _save(fig, out_path: Path) -> Path:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def metrics_by_condition(frame, out_path: Path, metrics: Sequence[str] = ()) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    metrics = list(metrics) or ["word_accuracy", "detection_f1", "correction_accuracy",
                                "correction_precision"]
    present = set(frame.condition)
    conditions = [c for c in _CONDITION_ORDER if c in present]
    conditions += [c for c in dict.fromkeys(frame.condition) if c not in conditions]
    means = frame.groupby("condition")[metrics].mean()
    sds = frame.groupby("condition")[metrics].std()

    x = np.arange(len(metrics))
    width = 0.8 / max(len(conditions), 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, cond in enumerate(conditions):
        ax.bar(
            x + i * width,
            [means.loc[cond, m] for m in metrics],
            width,
            yerr=[sds.loc[cond, m] for m in metrics],
            capsize=3,
            label=_CONDITION_LABELS.get(cond, cond),
        )
    ax.set_xticks(x + width * (len(conditions) - 1) / 2)
    ax.set_xticklabels([_METRIC_LABELS.get(m, m) for m in metrics], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score (mean +/- SD across folds)")
    ax.set_title("Correction quality by method")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, out_path)


def length_curves(table, out_path: Path, systems: Sequence[str] = ()) -> Path:
    """H3 figure: miscorrection and damage rate by word-length bucket, per system.

    ``table`` is the concatenation of ``length_analysis.by_bucket`` outputs with
    a leading ``system`` column.
    """
    import matplotlib.pyplot as plt

    names = list(systems) or list(dict.fromkeys(table.system))
    buckets = list(dict.fromkeys(table.bucket))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, col, title in (
        (axes[0], "miscorrection_rate", "Misspelled words left wrong"),
        (axes[1], "damage_rate", "Correct words broken"),
    ):
        for s in names:
            sub = table[table.system == s].set_index("bucket").reindex(buckets)
            ax.plot(buckets, sub[col], marker="o", label=s)
        ax.set_title(title)
        ax.set_xlabel("word length (letters)")
        ax.set_ylabel("rate")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    return _save(fig, out_path)
