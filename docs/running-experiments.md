# Running the evaluation experiments

The `alb_autocorrect.eval` package produces the numbers for Chapters III–V of
the thesis. Install the extra first:

```powershell
pip install -e ".[eval]"
```

## 1. Build / refresh the lexicon (optional)

```powershell
alb-autocorrect build-lexicon --input-dir corpus_txt --output lexicons/sq_lexicon_wiki60k.tsv --min-count 4 --max-words 60000
```

The wheel already ships a compressed copy as
`src/alb_autocorrect/data/sq_freq.txt.gz`.

## 2. Make the evaluation data

**Synthetic** — inject errors into clean corpus sentences (error model weighted
toward dropped `ë`/`ç`; see `eval/dataset.py`):

```powershell
alb-autocorrect make-errors --input-dir corpus_txt --output docs/results/pairs_synth.csv --error-rate 0.15 --max-sentences 3000 --seed 1
```

**Real** — mine genuine diacritic-drop errors from the Wikipedia corpus:

```powershell
alb-autocorrect harvest --input-dir corpus_txt/wiki --output docs/results/pairs_real.csv --max-pairs 1500
```

> The GitHub Typo Corpus (the usual multilingual real-error source) is no longer
> downloadable — its S3 bucket was removed in 2024. The harvested Wikipedia set
> is real user error data but is skewed to the diacritic error class; the
> synthetic set covers the other error types. State this in Limitations (§5.2).

## 3. Run the hypothesis experiment

Synthetic, 5-fold:

```powershell
alb-autocorrect experiment --input-dir corpus_txt --folds 5 --seed 1 --max-sentences 3000 --error-rate 0.15 --out-dir docs/results/synth
```

On the fixed real pairs:

```powershell
alb-autocorrect experiment --pairs docs/results/pairs_real.csv --folds 5 --out-dir docs/results/real
```

Output: a mean table per condition, the paired H1/H2 tests + ANOVA, and
`fold_results.csv` / `summary.csv` in the `--out-dir`.

### Conditions

| name | meaning | hypothesis |
|---|---|---|
| `none` | no correction | H1 baseline |
| `editdist` | edit distance only, uniform ranking | H1 treatment |
| `freq` | edit distance + frequency ranking | — |
| `full` | edit distance + frequency + morphology | H2 treatment |
| `full_llm` | full + local-LLM second opinion (add `--llm`, needs a downloaded model) | Phase 6 |

### Metrics (`eval/metrics.py`)

- **detection precision / recall / F1** — did we flag the right tokens as errors?
- **correction accuracy** — of the actual errors, how many did we fix?
- **correction precision** — of the changes we made, how many were right?
- **word accuracy**, **sentence accuracy** — exact-match rates vs the gold text.

## 4. Figures

```python
from pathlib import Path
import pandas as pd
from alb_autocorrect.eval import plots

df = pd.read_csv("docs/results/synth/fold_results.csv")
plots.metrics_by_condition(df, Path("docs/results/synth/metrics.png"))
```

## 5. H3 — lexicon comparison

Hold the correction method fixed, swap only the lexicon, compare
`detection_recall`:

```powershell
alb-autocorrect experiment --input-dir corpus_txt/wiki --folds 5 --seed 7 --max-sentences 2500 `
  --lexicons "dict_lemma=lexicons/sq_dict_albanianlanguage.tsv,freqlist=lexicons/sq_lexicon_wiki60k.tsv" `
  --out-dir docs/results/h3
```

See `docs/notes/external-resources.md` for building the dictionary lexicons.
Result (5-fold): the null hypothesis is **rejected** — the corpus frequency
list beats the dictionary word list on detection recall by a large margin
(lemma dict +0.39, full-form Hunspell dict +0.15; both p < 0.0001). Both
coverage of inflected forms *and* frequency signal contribute. Caveat for
§5.2: this corrector's ranking is built around frequency, so it is
disadvantaged on a frequency-free list.
