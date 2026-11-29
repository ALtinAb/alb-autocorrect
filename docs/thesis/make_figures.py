"""Figures for the thesis (run from the repository root with the venv active):

    python docs/thesis/make_figures.py

Writes the PNG figures in docs/thesis/figures/ from the saved results
(figures/seeu_logo.png is the faculty logo and is not generated).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "docs" / "results" / "llm_study"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN, GREY, RED = "#1F4E79", "#C55A11", "#2E7D32", "#666666", "#B71C1C"


def box(ax, x, y, w, h, text, fc="#EAF1F8", ec=BLUE, size=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color=GREY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color=color, lw=1.3))


def architecture():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    box(ax, 0.1, 2.35, 1.3, 0.9, "Noisy\nAlbanian text", fc="#FFFFFF", ec=GREY, bold=True)
    # rule arm
    ax.text(3.9, 5.25, "Rule-based arm (CPU)", ha="center", fontsize=10, color=BLUE, fontweight="bold")
    box(ax, 1.9, 4.05, 1.5, 0.8, "normalise +\ntokenise")
    box(ax, 3.7, 4.05, 1.7, 0.8, "candidates\n(diacritics, edit\ndistance, morphology)", size=8)
    box(ax, 5.7, 4.05, 1.7, 0.8, "noisy-channel\nranking\n(frequency lexicon)", size=8)
    # llm arm
    ax.text(3.9, 2.0, "LLM arm (GPU)", ha="center", fontsize=10, color=ORANGE, fontweight="bold")
    box(ax, 1.9, 0.75, 1.5, 0.9, "prompt\nsentence mode /\nword mode", fc="#FDF1E7", ec=ORANGE, size=8)
    box(ax, 3.7, 0.75, 2.2, 0.9, "Qwen2.5 1.5B / 3B / 7B\n+ LoRA / QLoRA adapter", fc="#FDF1E7", ec=ORANGE, size=8)
    box(ax, 6.2, 0.75, 1.2, 0.9, "greedy\ndecoding", fc="#FDF1E7", ec=ORANGE, size=8)
    # combination
    box(ax, 7.9, 2.15, 1.9, 1.3, "lexicon-gated\nhybrid\n(accept an LLM edit only\nif the new word is in\nthe lexicon)", fc="#E8F5E9", ec=GREEN, size=8)
    box(ax, 8.1, 0.2, 1.5, 0.6, "Corrected text", fc="#FFFFFF", ec=GREY, bold=True, size=9)
    arrow(ax, 1.4, 3.0, 1.9, 4.4)
    arrow(ax, 1.4, 2.75, 1.9, 1.3, ORANGE)
    arrow(ax, 3.4, 4.45, 3.7, 4.45)
    arrow(ax, 5.4, 4.45, 5.7, 4.45)
    arrow(ax, 7.4, 4.45, 8.85, 3.45, BLUE)
    arrow(ax, 3.4, 1.2, 3.7, 1.2, ORANGE)
    arrow(ax, 5.9, 1.2, 6.2, 1.2, ORANGE)
    arrow(ax, 7.4, 1.2, 8.3, 2.15, ORANGE)
    arrow(ax, 8.85, 2.15, 8.85, 0.8, GREEN)
    ax.text(5.0, 3.1, "rules-only output  ·  LLM-only output  ·  rules → LLM cascade  ·  hybrid are all\nevaluated on identical held-out sentences",
            ha="center", va="center", fontsize=8.5, color=GREY, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", dpi=200)
    plt.close(fig)


def scaling():
    fold = pd.read_csv(RES / "synthetic" / "fold_results.csv")
    m = fold.groupby("condition")["word_accuracy"].agg(["mean", "std"])
    sizes = ["1.5B", "3B", "7B"]
    keys = ["1.5b", "3b", "7b"]
    ft = [m.loc[f"ft{k}_sentence", "mean"] for k in keys]
    fts = [m.loc[f"ft{k}_sentence", "std"] for k in keys]
    hy = [m.loc[f"hyb+ft{k}", "mean"] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    x = range(3)
    ax.axhline(m.loc["editdist", "mean"], color=GREY, ls="--", lw=1.3)
    ax.text(0.5, m.loc["editdist", "mean"] - 0.0034, "edit distance", ha="center", color=GREY, fontsize=8.5)
    ax.axhline(m.loc["full", "mean"], color=BLUE, ls="--", lw=1.3)
    ax.text(1.5, m.loc["full", "mean"] + 0.0006, "rules (full)", ha="center", color=BLUE, fontsize=8.5)
    ax.axhline(m.loc["none", "mean"], color="#999999", ls=":", lw=1)
    ax.text(0.55, m.loc["none", "mean"] - 0.0034, "no correction", ha="center", color="#777777", fontsize=8.5)
    ax.errorbar(x, ft, yerr=fts, marker="o", color=ORANGE, lw=2, capsize=3, label="fine-tuned LLM alone")
    ax.plot(x, hy, marker="s", color=GREEN, lw=2, label="rules + lexicon-gated LLM")
    ax.set_xticks(list(x))
    ax.set_xticklabels(sizes)
    ax.set_ylabel("word accuracy (synthetic test set)")
    ax.set_xlabel("Qwen2.5 model size")
    ax.set_ylim(0.920, 0.975)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("H1: accuracy vs model size", fontsize=10)

    ax = axes[1]
    # token-level fix / damage from the saved predictions
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from alb_autocorrect.eval.h1_analysis import outcome_mix, precision_breakdown
    from alb_autocorrect.eval.length_analysis import token_records

    pred = pd.read_csv(RES / "synthetic" / "predictions.csv", keep_default_na=False)
    g, n = pred["gold"].tolist(), pred["noisy"].tolist()

    def rates(col):
        pb = precision_breakdown(outcome_mix(token_records(g, n, pred[col].astype(str).tolist())))
        return 100 * pb["fix_rate_on_errors"], 100 * pb["damage_rate_on_correct_tokens"]

    labels = ["1.5B", "3B", "7B", "edit\ndistance", "rules"]
    cols = ["ft1.5b_sentence", "ft3b_sentence", "ft7b_sentence", "editdist", "full"]
    fix, dmg = zip(*[rates(c) for c in cols])
    xs = range(len(cols))
    w = 0.38
    colours = [ORANGE, ORANGE, ORANGE, GREY, BLUE]
    ax.bar([i - w / 2 for i in xs], fix, w, color=colours, label="misspelled words restored (%)")
    ax.bar([i + w / 2 for i in xs], [d * 10 for d in dmg], w, color=colours, alpha=0.45, hatch="//",
           label="correct words broken (% × 10)")
    for i, (f, d) in enumerate(zip(fix, dmg)):
        ax.text(i - w / 2, f + 1, f"{f:.0f}", ha="center", fontsize=8)
        ax.text(i + w / 2, d * 10 + 1, f"{d:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 80)
    ax.set_title("Why: restored errors vs. damage to correct words", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "scaling.png", dpi=200)
    plt.close(fig)


def h3_length():
    d = pd.read_csv(RES / "synthetic" / "h3_by_length.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in [(axes[0], "miscorrection_rate", "misspelled words left wrong"),
                           (axes[1], "damage_rate", "already-correct words broken")]:
        for sysname, c, lab in [("ft1.5b_sentence", "#F4B183", "1.5B"), ("ft3b_sentence", "#ED7D31", "3B"),
                                ("ft7b_sentence", RED, "7B")]:
            s = d[d.system == sysname]
            ax.plot(s.bucket, 100 * s[col], marker="o", color=c, label=lab)
        s = d[d.system == "editdist"]
        ax.plot(s.bucket, 100 * s[col], marker="s", color=GREY, ls="--", label="edit distance")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("word length (letters)")
        ax.set_ylabel("% of tokens")
    axes[0].legend(fontsize=8)
    fig.suptitle("H3: error rate by word length (synthetic test set)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "h3_length.png", dpi=200)
    plt.close(fig)




def _token_tables():
    """(fix %, damage %, outcome mix, fix % by error type) per system, from the saved predictions."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from alb_autocorrect.eval.h1_analysis import fix_rate_by_error_type, outcome_mix
    from alb_autocorrect.eval.length_analysis import token_records

    pred = pd.read_csv(RES / "synthetic" / "predictions.csv", keep_default_na=False)
    g, n = pred["gold"].tolist(), pred["noisy"].tolist()
    out = {}
    for col in ["editdist", "full", "ft1.5b_sentence", "ft3b_sentence", "ft7b_sentence", "hyb+ft7b"]:
        recs = token_records(g, n, pred[col].astype(str).tolist())
        out[col] = (outcome_mix(recs), fix_rate_by_error_type(recs))
    return out


SYSTEM_LABELS = {"editdist": "edit\ndistance", "full": "rules", "ft1.5b_sentence": "LLM\n1.5B",
                 "ft3b_sentence": "LLM\n3B", "ft7b_sentence": "LLM\n7B", "hyb+ft7b": "hybrid\n(7B)"}
SYSTEM_COLOURS = {"editdist": GREY, "full": BLUE, "ft1.5b_sentence": "#F4B183", "ft3b_sentence": "#ED7D31",
                  "ft7b_sentence": ORANGE, "hyb+ft7b": GREEN}


def training_loss():
    d = pd.read_csv(RES / "training_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for lab, c in (("1.5B", "#F4B183"), ("3B", "#ED7D31"), ("7B", RED)):
        tr = d[(d.model == lab) & (d.split == "train")]
        axes[0].plot(tr.step, tr.loss.rolling(8, min_periods=1).mean(), color=c, label=lab)
        dv = d[(d.model == lab) & (d.split == "dev")]
        axes[1].plot(dv.step, dv.loss, marker="o", ms=4, color=c, label=lab)
    axes[0].set_title("training loss (moving average of 80 steps)", fontsize=10)
    axes[1].set_title("development loss", fontsize=10)
    for ax in axes:
        ax.set_xlabel("optimiser step")
        ax.set_ylabel("cross-entropy on answer tokens")
        ax.set_ylim(0.08, 0.45)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, title="Qwen2.5")
    fig.tight_layout()
    fig.savefig(OUT / "training_loss.png", dpi=200)
    plt.close(fig)


def error_types(tables):
    types = ["diacritic", "substitute/keyboard", "transpose", "insert", "delete"]
    systems = ["editdist", "full", "ft1.5b_sentence", "ft3b_sentence", "ft7b_sentence", "hyb+ft7b"]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    w = 0.135
    for k, s in enumerate(systems):
        vals = [100 * tables[s][1][t]["fix_rate"] for t in types]
        ax.bar([i + (k - 2.5) * w for i in range(len(types))], vals, w, color=SYSTEM_COLOURS[s],
               label=SYSTEM_LABELS[s].replace("\n", " "))
    n = tables["full"][1]
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([f"{t}\n(n = {n[t]['n']})" for t in types])
    ax.set_ylabel("misspelled words restored (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "error_types.png", dpi=200)
    plt.close(fig)


def outcomes(tables):
    systems = ["editdist", "full", "ft1.5b_sentence", "ft3b_sentence", "ft7b_sentence", "hyb+ft7b"]
    parts = [("fixed", GREEN, "error fixed"), ("missed", "#BDBDBD", "error missed (left unchanged)"),
             ("miscorrected", ORANGE, "error changed to a wrong word"), ("damaged", RED, "correct word broken")]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    left = [0] * len(systems)
    for key, colour, lab in parts:
        vals = [tables[s][0][key] for s in systems]
        ax.barh(range(len(systems)), vals, left=left, color=colour, label=lab)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v > 90:
                ax.text(l + v / 2, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if key != "missed" else "black")
        left = [a + b for a, b in zip(left, vals)]
    ax.axvline(2000, color="black", lw=1, ls=":")
    
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels([SYSTEM_LABELS[s].replace("\n", " ") for s in systems])
    ax.invert_yaxis()
    ax.set_xlabel("word tokens (synthetic test set; dotted line = the 2,000 injected errors)")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "outcomes.png", dpi=200)
    plt.close(fig)


def two_sets():
    systems = ["none", "editdist", "full", "ft1.5b_sentence", "ft3b_sentence", "ft7b_sentence", "hyb+ft7b"]
    labels = ["no\ncorrection"] + [SYSTEM_LABELS[s] for s in systems[1:]]
    colours = ["#BDBDBD"] + [SYSTEM_COLOURS[s] for s in systems[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, ds, lim, title in ((axes[0], "synthetic", (0.90, 0.98), "synthetic test set (1,500 sentences)"),
                               (axes[1], "curated", (0.45, 0.95), "curated set (112 sentence pairs)")):
        fold = pd.read_csv(RES / ds / "fold_results.csv")
        m = fold.groupby("condition")["word_accuracy"].agg(["mean", "std"])
        ax.bar(range(len(systems)), [m.loc[s, "mean"] for s in systems], yerr=[m.loc[s, "std"] for s in systems],
               color=colours, capsize=3)
        for i, s in enumerate(systems):
            ax.text(i, m.loc[s, "mean"] + m.loc[s, "std"] + (lim[1] - lim[0]) * 0.012, f"{m.loc[s, 'mean']:.3f}",
                    ha="center", fontsize=8)
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(*lim)
        ax.set_ylabel("word accuracy (mean ± SD over folds)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "two_sets.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------- diagrams

def _canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


LIGHT_BLUE, LIGHT_ORANGE, LIGHT_GREEN, LIGHT_GREY = "#EAF1F8", "#FDF1E7", "#E8F5E9", "#F2F2F2"


def noisy_channel():
    fig, ax = _canvas(10, 2.5)
    box(ax, 0.2, 0.9, 1.9, 0.9, "intended word  w\n(e.g.  është)", fc="#FFFFFF", ec=GREY)
    box(ax, 2.9, 0.75, 2.1, 1.2, "noisy channel\n(typing)\nP(x | w)", fc=LIGHT_ORANGE, ec=ORANGE)
    box(ax, 5.8, 0.9, 1.7, 0.9, "typed word  x\n(e.g.  eshte)", fc="#FFFFFF", ec=GREY)
    box(ax, 8.1, 0.75, 1.75, 1.2, "decoder\nargmax over w of\nP(w) · P(x | w)", fc=LIGHT_BLUE, ec=BLUE, size=8.5)
    arrow(ax, 2.1, 1.35, 2.9, 1.35)
    arrow(ax, 5.0, 1.35, 5.8, 1.35)
    arrow(ax, 7.5, 1.35, 8.1, 1.35)
    ax.text(3.95, 0.35, "error model: edit operations and their costs", ha="center", fontsize=8.5, color=ORANGE)
    ax.text(8.95, 0.35, "language model: word frequency", ha="center", fontsize=8.5, color=BLUE)
    ax.text(8.95, 2.2, "output: most probable intended word", ha="center", fontsize=8.5, color=GREY)
    _save(fig, "noisy_channel.png")


def lora_diagram():
    fig, ax = _canvas(9, 3.6)
    box(ax, 0.3, 1.4, 1.3, 0.8, "input  h", fc="#FFFFFF", ec=GREY)
    box(ax, 3.0, 2.2, 2.6, 1.0, "pre-trained weights  W₀\n(frozen; 16-bit or 4-bit)", fc=LIGHT_GREY, ec=GREY)
    box(ax, 2.6, 0.4, 1.4, 0.9, "A\n(r × k)", fc=LIGHT_ORANGE, ec=ORANGE)
    box(ax, 4.6, 0.4, 1.4, 0.9, "B\n(d × r)", fc=LIGHT_ORANGE, ec=ORANGE)
    box(ax, 7.2, 1.4, 1.6, 0.8, "output\nW₀h + (α/r)·BAh", fc="#FFFFFF", ec=GREY, size=8.5)
    arrow(ax, 1.6, 1.95, 3.0, 2.6)
    arrow(ax, 1.6, 1.65, 2.6, 0.9, ORANGE)
    arrow(ax, 4.0, 0.85, 4.6, 0.85, ORANGE)
    arrow(ax, 5.6, 2.6, 7.2, 1.95)
    arrow(ax, 6.0, 0.9, 7.2, 1.65, ORANGE)
    ax.text(4.3, 0.1, "trainable low-rank update (rank r = 16): about 1 % of the parameters", ha="center",
            fontsize=8.5, color=ORANGE)
    ax.text(4.3, 3.35, "not updated during fine-tuning", ha="center", fontsize=8.5, color=GREY)
    _save(fig, "lora.png")


def rule_flow():
    fig, ax = _canvas(10, 6.3)
    box(ax, 0.2, 5.35, 2.0, 0.7, "typed word", fc="#FFFFFF", ec=GREY, bold=True)
    box(ax, 3.2, 5.35, 3.4, 0.7, "generate candidates in the lexicon:\ndiacritic variants · edits 1–2 · inflections", size=8)
    box(ax, 3.2, 4.05, 3.4, 0.9, "is the word suspicious?\n(not in the lexicon, or a plain form with\na far more frequent accented twin)", size=7.5)
    box(ax, 3.2, 2.85, 3.4, 0.8, "is an accented twin at least\ntwice as frequent?", size=8)
    box(ax, 3.2, 1.65, 3.4, 0.8, "at least 4 letters, and not a regular\ninflection of a known stem?", size=8)
    box(ax, 3.2, 0.3, 3.4, 0.95, "best candidate: distance ≤ 1.6,\nfrequency ≥ 3, keeps diacritics,\nahead of the runner-up by ≥ 2.0?", size=8)
    box(ax, 7.4, 2.85, 2.4, 0.8, "restore diacritics\n(une → unë)", fc=LIGHT_GREEN, ec=GREEN, size=8.5)
    box(ax, 7.4, 0.38, 2.4, 0.8, "apply the candidate\n(prefereuar → preferuar)", fc=LIGHT_GREEN, ec=GREEN, size=8.5)
    box(ax, 0.2, 0.3, 2.0, 4.65, "keep the word\nas typed", fc=LIGHT_GREY, ec=GREY, size=9, bold=True)
    arrow(ax, 2.2, 5.7, 3.2, 5.7)
    arrow(ax, 4.9, 5.35, 4.9, 4.95)
    arrow(ax, 4.9, 4.05, 4.9, 3.65)
    arrow(ax, 4.9, 2.85, 4.9, 2.45)
    arrow(ax, 4.9, 1.65, 4.9, 1.25)
    arrow(ax, 6.6, 3.25, 7.4, 3.25, GREEN)
    arrow(ax, 6.6, 0.78, 7.4, 0.78, GREEN)
    for y in (4.5, 2.05, 0.78):
        arrow(ax, 3.2, y, 2.2, y)
    for (x, y, t, c) in [(5.05, 3.78, "yes", GREY), (5.05, 2.58, "no", GREY), (5.05, 1.38, "yes", GREY),
                         (6.85, 3.38, "yes", GREEN), (6.85, 0.91, "yes", GREEN),
                         (2.6, 4.63, "no", GREY), (2.6, 2.18, "no", GREY), (2.6, 0.91, "no", GREY)]:
        ax.text(x, y, t, fontsize=8, color=c)
    _save(fig, "rule_flow.png")


def data_flow():
    fig, ax = _canvas(10, 4.6)
    box(ax, 0.2, 3.4, 1.9, 0.9, "Albanian Wikipedia\n(299 MB of text)", fc="#FFFFFF", ec=GREY, bold=True, size=8.5)
    box(ax, 2.8, 3.4, 2.0, 0.9, "word counts →\n60,000-word lexicon", size=8.5)
    box(ax, 2.8, 2.0, 2.0, 0.9, "every 40th clean\nsentence, shuffled", size=8.5)
    box(ax, 5.5, 3.3, 1.7, 0.7, "14,000 training", fc=LIGHT_ORANGE, ec=ORANGE, size=8.5)
    box(ax, 5.5, 2.25, 1.7, 0.7, "300 development", fc=LIGHT_ORANGE, ec=ORANGE, size=8.5)
    box(ax, 5.5, 1.2, 1.7, 0.7, "1,500 test", fc=LIGHT_GREEN, ec=GREEN, size=8.5)
    box(ax, 7.9, 2.75, 1.95, 1.25, "error injection,\nrate 5–35 % →\n55,997 sentence- and\nword-mode examples", fc=LIGHT_ORANGE, ec=ORANGE, size=8)
    box(ax, 7.9, 1.05, 1.95, 1.0, "error injection,\nrate 15 %, done once →\nfixed noisy test set", fc=LIGHT_GREEN, ec=GREEN, size=8)
    box(ax, 0.2, 0.3, 2.6, 0.9, "112 hand-written pairs\n(everyday sentences)", fc=LIGHT_GREEN, ec=GREEN, size=8.5)
    box(ax, 5.5, 0.2, 4.35, 0.6, "evaluation of every system on identical input", fc="#FFFFFF", ec=GREY, size=8.5, bold=True)
    arrow(ax, 2.1, 3.85, 2.8, 3.85)
    arrow(ax, 1.5, 3.4, 2.8, 2.6)
    for y in (3.65, 2.6, 1.55):
        arrow(ax, 4.8, 2.45, 5.5, y)
    arrow(ax, 7.2, 3.65, 7.9, 3.5, ORANGE)
    arrow(ax, 7.2, 2.6, 7.9, 3.1, ORANGE)
    arrow(ax, 7.2, 1.55, 7.9, 1.55, GREEN)
    arrow(ax, 8.9, 1.05, 8.9, 0.8, GREEN)
    arrow(ax, 2.8, 0.6, 5.5, 0.5, GREEN)
    ax.text(3.8, 1.55, "disjoint split", fontsize=8, color=GREY, ha="center", style="italic")
    _save(fig, "data_flow.png")


def outcome_tree():
    fig, ax = _canvas(10, 3.6)
    box(ax, 3.9, 2.7, 2.2, 0.7, "typed word = correct word?", size=8.5)
    box(ax, 1.3, 1.5, 2.3, 0.7, "output = correct word?", size=8.5)
    box(ax, 6.4, 1.5, 2.3, 0.7, "output = correct word?", size=8.5)
    box(ax, 0.1, 0.2, 1.8, 0.7, "correct and\nuntouched", fc=LIGHT_GREY, ec=GREY, size=8.5)
    box(ax, 2.2, 0.2, 1.6, 0.7, "damaged", fc="#FDECEA", ec=RED, size=8.5, bold=True)
    box(ax, 4.3, 0.2, 1.4, 0.7, "fixed", fc=LIGHT_GREEN, ec=GREEN, size=8.5, bold=True)
    box(ax, 6.0, 0.2, 1.6, 0.7, "missed\n(output = typed)", fc=LIGHT_GREY, ec=GREY, size=8)
    box(ax, 7.9, 0.2, 2.0, 0.7, "mis-corrected\n(another wrong word)", fc=LIGHT_ORANGE, ec=ORANGE, size=8)
    arrow(ax, 4.4, 2.7, 2.6, 2.2)
    arrow(ax, 5.6, 2.7, 7.4, 2.2)
    arrow(ax, 1.9, 1.5, 1.1, 0.9)
    arrow(ax, 2.9, 1.5, 3.0, 0.9)
    arrow(ax, 6.9, 1.5, 5.2, 0.9)
    arrow(ax, 7.4, 1.5, 6.9, 0.9)
    arrow(ax, 8.2, 1.5, 8.8, 0.9)
    for (x, y, t) in [(3.0, 2.5, "yes (no error)"), (6.9, 2.5, "no (an error)"), (1.2, 1.2, "yes"), (3.15, 1.2, "no"),
                      (5.75, 1.2, "yes"), (7.45, 1.15, "no"), (8.75, 1.2, "no")]:
        ax.text(x, y, t, fontsize=8, color=GREY, ha="center")
    _save(fig, "outcome_tree.png")


# ----------------------------------------------------------------- further data plots

def letters_and_coverage():
    """Letter frequencies in the lexicon and lexicon coverage of the test sentences."""
    import collections
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from alb_autocorrect.lexicon import get_lexicon
    from alb_autocorrect.tokenize import words

    lex = get_lexicon()
    letters = collections.Counter()
    for w, f in lex.freq.items():
        for ch in w:
            letters[ch] += f
    total = sum(letters.values())
    top = letters.most_common(12)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar([c for c, _ in top], [100 * n / total for _, n in top],
                color=[ORANGE if c in "ëç" else BLUE for c, _ in top])
    axes[0].set_ylabel("share of all letters (%)")
    axes[0].set_title("the twelve most frequent letters in Albanian Wikipedia text", fontsize=10)
    axes[0].grid(axis="y", alpha=0.3)

    rank = {w: i for i, (w, _) in enumerate(sorted(lex.freq.items(), key=lambda kv: -kv[1]), 1)}
    sizes = [100, 300, 1000, 3000, 10000, 20000, 40000, 60000]
    pred = pd.read_csv(RES / "synthetic" / "predictions.csv", keep_default_na=False)
    cur = pd.read_csv(RES / "curated" / "predictions.csv", keep_default_na=False)
    for frame, lab, c in ((pred, "synthetic test set", BLUE), (cur, "curated test set", GREEN)):
        toks = [w.lower() for s in frame["gold"] for w in words(s)]
        axes[1].plot(sizes, [100 * sum(rank.get(w, 10**9) <= n for w in toks) / len(toks) for n in sizes],
                     marker="o", color=c, label=lab)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("lexicon size (most frequent words)")
    axes[1].set_ylabel("running words covered (%)")
    axes[1].set_title("coverage of the test sentences by the lexicon", fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    _save(fig, "letters_coverage.png")


def error_density():
    """Fix rate and fully-correct sentences by number of errors in the sentence."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from alb_autocorrect.eval.length_analysis import token_records
    from alb_autocorrect.tokenize import words

    pred = pd.read_csv(RES / "synthetic" / "predictions.csv", keep_default_na=False)
    g, n = pred["gold"].tolist(), pred["noisy"].tolist()
    nerr = [sum(a != b for a, b in zip(words(x), words(y))) for x, y in zip(g, n)]
    groups = [("0", lambda e: e == 0), ("1", lambda e: e == 1), ("2", lambda e: e == 2), ("3", lambda e: e == 3),
              ("4+", lambda e: e >= 4)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for s in ["editdist", "full", "ft7b_sentence", "hyb+ft7b"]:
        recs = token_records(g, n, pred[s].astype(str).tolist())
        fix, sent = [], []
        for _, cond in groups:
            idx = {i for i, e in enumerate(nerr) if cond(e)}
            r = [x for x in recs if x.sent in idx]
            errs = [x for x in r if x.is_error]
            fix.append(100 * sum(x.ok for x in errs) / len(errs) if errs else float("nan"))
            bad = {x.sent for x in r if not x.ok}
            sent.append(100 * (len(idx) - len(bad)) / len(idx))
        lab = SYSTEM_LABELS[s].replace("\n", " ")
        axes[0].plot([k for k, _ in groups], fix, marker="o", color=SYSTEM_COLOURS[s], label=lab)
        axes[1].plot([k for k, _ in groups], sent, marker="o", color=SYSTEM_COLOURS[s], label=lab)
    axes[0].set_ylabel("misspelled words restored (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("sentences completely correct (%)")
    for ax in axes:
        ax.set_xlabel("misspelled words in the sentence")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    _save(fig, "error_density.png")


def h3_frequency():
    """Misspelled words left wrong, short against long words, within bands of word frequency."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from alb_autocorrect.eval.length_analysis import token_records
    from alb_autocorrect.lexicon import get_lexicon

    lex = get_lexicon()
    pred = pd.read_csv(RES / "synthetic" / "predictions.csv", keep_default_na=False)
    g, n = pred["gold"].tolist(), pred["noisy"].tolist()
    bands = [("10,000\nor more", 10_000, 10**12), ("1,000–9,999", 1_000, 9_999), ("100–999", 100, 999),
             ("under 100 or\nnot in lexicon", 0, 99)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (s, title) in zip(axes, [("ft7b_sentence", "fine-tuned LLM (7B)"), ("full", "rules")]):
        errs = [x for x in token_records(g, n, pred[s].astype(str).tolist()) if x.is_error]
        series = []
        for lab, colour, sel in [("3–4 letters", RED, lambda x: x.length <= 4),
                                 ("5 letters or more", BLUE, lambda x: x.length >= 5)]:
            rates, counts = [], []
            for _, lo, hi in bands:
                xs = [x for x in errs if sel(x) and lo <= lex.score(x.gold.lower()) <= hi]
                rates.append(100 * sum(not x.ok for x in xs) / len(xs))
                counts.append(len(xs))
            ax.plot(range(len(bands)), rates, marker="o", color=colour, label=lab)
            series.append((rates, counts, colour))
        for k, (rates, counts, colour) in enumerate(series):      # label above the upper point, below the lower
            other = series[1 - k][0]
            for i, (r, c) in enumerate(zip(rates, counts)):
                ax.annotate(f"n={c}", (i, r), textcoords="offset points", ha="center", fontsize=7, color=colour,
                            xytext=(0, 6 if r >= other[i] else -12))
        ax.set_xticks(range(len(bands)))
        ax.set_xticklabels([b[0] for b in bands], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("frequency of the correct word in the lexicon")
        ax.set_ylim(0, 108)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("misspelled words left wrong (%)")
    axes[0].legend(fontsize=8, loc="lower right")
    _save(fig, "h3_frequency.png")


def short_retrain():
    """Word accuracy before / after retraining the 1.5B model with errors in 1-2 letter words."""
    import statistics
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from alb_autocorrect.eval.dataset import kfold, replace_words
    from alb_autocorrect.eval.metrics import score_pairs

    always = {"te": "të", "ne": "në", "qe": "që"}       # diagnostic: replace these words without looking at context

    def with_rule(sentence):
        def pick(_, w):
            r = always.get(w.lower())
            return w if r is None else (r.capitalize() if w[:1].isupper() else r)
        return replace_words(sentence, pick)

    def acc(g, n, p):
        return statistics.mean(
            score_pairs([g[i] for i in t], [n[i] for i in t], [p[i] for i in t]).word_accuracy
            for _, t in kfold(list(range(len(g))), 5, 7))

    res = ROOT / "docs" / "results"
    panels = [("original synthetic test set\n(no errors in short words)", res / "llm_short" / "synthetic", RES / "synthetic", (0.90, 0.975)),
              ("synthetic test set with\n320 added short-word errors", res / "llm_short_test" / "synthetic", None, (0.90, 0.975)),
              ("curated test set\n(typed without diacritics)", res / "llm_short" / "curated", RES / "curated", (0.70, 0.96))]
    bars = [("rules", BLUE, "full"), ("LLM 1.5B,\noriginal", "#F4B183", "ft1.5b_sentence"),
            ("LLM 1.5B,\nretrained", ORANGE, "ft1.5b_sw_sentence"), ("hybrid,\noriginal", "#A5D6A7", "hyb+ft1.5b"),
            ("hybrid,\nretrained", GREEN, "hyb+ft1.5b_sw"), ("rules +\nfixed rule", GREY, None)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, (title, new_dir, old_dir, ylim) in zip(axes, panels):
        new = pd.read_csv(new_dir / "predictions.csv", keep_default_na=False)
        old = pd.read_csv(old_dir / "predictions.csv", keep_default_na=False) if old_dir else new
        g, n = new["gold"].tolist(), new["noisy"].tolist()
        vals = []
        for _, _, col in bars:
            if col is None:
                p = [with_rule(s) for s in new["full"].astype(str)]
            else:
                p = (new if col in new.columns else old)[col].astype(str).tolist()
            vals.append(acc(g, n, p))
        ax.bar(range(len(bars)), vals, color=[b[1] for b in bars])
        for i, v in enumerate(vals):
            ax.text(i, v + (ylim[1] - ylim[0]) * 0.012, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars], fontsize=6.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("word accuracy")
    _save(fig, "short_retrain.png")


def context_use():
    """Corrupted versus genuine short words: what the retrained models change (extended synthetic test set)."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from alb_autocorrect.tokenize import words

    pairs = [("te", "të"), ("ne", "në"), ("qe", "që"), ("se", "së"), ("me", "më")]
    target = dict(pairs)
    df = pd.read_csv(ROOT / "docs" / "results" / "llm_short_test" / "synthetic" / "predictions.csv", keep_default_na=False)

    def counts(col):
        c = {w: [0, 0, 0, 0] for w, _ in pairs}          # errors, errors changed, genuine, genuine changed
        for g, n, p in zip(df["gold"], df["noisy"], df[col].astype(str)):
            gw, nw, pw = words(g), words(n), words(p)
            if not (len(gw) == len(nw) == len(pw)):
                continue
            for a, b, x in zip(gw, nw, pw):
                k = b.lower()
                if k not in c:
                    continue
                if a == b:
                    c[k][2] += 1
                    c[k][3] += x != a
                elif a.lower() == target[k]:              # the diacritic was dropped (not a typo in a longer word)
                    c[k][0] += 1
                    c[k][1] += x == a
        return c

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    for ax, (title, label) in zip(axes, (("1.5B model, retrained", "ft1.5b_sw"), ("3B model, retrained", "ft3b_sw"),
                                         ("7B model, retrained", "ft7b_sw"))):
        sent, word = counts(f"{label}_sentence"), counts(f"{label}_word")
        for i, (w, r) in enumerate(pairs):
            e, ec, g, gc = sent[w]
            we, wec, wg, wgc = word[w]
            ax.bar(i - 0.2, 100 * ec / e, 0.38, color=GREEN, label="typed without diacritic: restored" if i == 0 else None)
            ax.bar(i + 0.2, 100 * gc / g, 0.38, color=RED, label="correct plain word: changed" if i == 0 else None)
            ax.text(i - 0.27, max(100 * ec / e, 100 * wec / we) + 4, f"{ec}/{e}", ha="center", fontsize=5.5)
            ax.text(i + 0.27, max(100 * gc / g, 100 * wgc / wg) + 4, f"{gc}/{g}", ha="center", fontsize=5.5)
            ax.plot([i - 0.2, i + 0.2], [100 * wec / we, 100 * wgc / wg], linestyle="none", marker="D", color="black",
                    markeredgecolor="white", markersize=5.5, clip_on=False, zorder=5, label="the same for the isolated word (no sentence)" if i == 0 else None)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([f"{w} / {r}" for w, r in pairs], fontsize=8)
        ax.set_ylim(0, 114)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("% of occurrences changed")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "context_use.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    scaling()
    h3_length()
    training_loss()
    tables = _token_tables()
    error_types(tables)
    outcomes(tables)
    two_sets()
    noisy_channel()
    lora_diagram()
    rule_flow()
    data_flow()
    outcome_tree()
    letters_and_coverage()
    error_density()
    h3_frequency()
    short_retrain()
    context_use()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
