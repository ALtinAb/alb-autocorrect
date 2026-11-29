# alb-autocorrect

Offline autocorrect for the Albanian language, built with classical NLP
techniques (edit distance + Albanian morphology rules + word-frequency ranking).

This is the software component of the master's thesis *"Development of an
Autocorrect System for the Albanian Language Using NLP Techniques"*
(Altin Abdurahmani, SEEU). See the [`docs/`](docs/) folder for the thesis guide
and `docs/notes/original-brief.md` for the original design brief.

## Status

| Component | State |
|---|---|
| Normalization + tokenization | working |
| Candidate generation (diacritics, edit distance 1-2) | working |
| Candidate ranking / selection (noisy-channel + diacritic restoration) | working, conservative |
| Bundled 60k-word frequency lexicon (Wikipedia + literary corpus) | working |
| Rule-based Albanian morphology (analysis + inflection filter) | working |
| Evaluation framework (error injection, metrics, k-fold, significance tests) | working — see [docs/running-experiments.md](docs/running-experiments.md) |
| H1 / H2 / H3 experiments | run — results in [docs/results/](docs/results/) |
| Packaging (`python -m build`, `twine check` passes) | working |
| Optional local-LLM reranker (`[llm]` extra) | working, opt-in |
| LoRA fine-tuned LLM + H1/H2/H3 study (`[train]` extra) | working — [docs/notes/finetuning.md](docs/notes/finetuning.md), [results](docs/results/llm_study/README.md) |

Headline evaluation numbers (5-fold, synthetic errors on clean Wikipedia text):
word accuracy 0.931 (no correction) → 0.960 (full method); correction precision
0.74. See [docs/results/](docs/results/) and [CHANGELOG.md](CHANGELOG.md).

## Install (development)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -e ".[dev]"
```

## Use

Python:

```python
from alb_autocorrect import correct

correct("Pershendetje, si je?")   # -> "Përshëndetje, si je?"
```

Command line:

```powershell
alb-autocorrect "Pershendetje, si je?"
echo "disa fjale te gabuara" | alb-autocorrect
```

Other subcommands: `build-lexicon`, `make-errors`, `harvest`, `evaluate`,
`experiment`, `download-model` — see
[docs/running-experiments.md](docs/running-experiments.md).

### Optional: local-LLM second opinion

```powershell
pip install "alb-autocorrect[llm]"
# on Windows the CPU wheel comes from a separate index:
#   pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
alb-autocorrect download-model                       # ~1 GB, one time, then offline
alb-autocorrect --llm "Ai eshte shume i mire sot."
```

The LLM (a local GGUF instruction model) only *refines* the rule-based output
and its result is discarded unless it keeps every word and introduces no new
out-of-vocabulary words. Default model: Qwen2.5-1.5B-Instruct (CPU-friendly);
the thesis target is Qwen2.5-7B-Instruct Q4 (`--repo`/`--file`, fits an 8 GB
GPU with `n_gpu_layers`). See [`src/alb_autocorrect/llm.py`](src/alb_autocorrect/llm.py).

## How it works

```
input ─▶ normalize ─▶ tokenize ─▶ generate candidates ─▶ rank / select ─▶ rejoin ─▶ output
                                   (diacritic variants,   (noisy channel:
                                    edit distance 1-2)     log P(word) + log P(typo|word);
                                                           diacritic restoration first,
                                                           conservative fallback)
```

Modules (`src/alb_autocorrect/`): `normalize.py`, `tokenize.py`, `lexicon.py`,
`candidates.py`, `channel.py` (error model), `morphology.py` (rule-based
Albanian inflection), `ranker.py`, `corrector.py`, `config.py`.

The ranker is deliberately conservative — it restores missing `ë`/`ç` and fixes
clear out-of-vocabulary misspellings, but leaves short/common words that need
sentence context alone. Morphology is used to recognise valid inflected forms
so they are not "corrected", and to add correctly spelled inflections to the
candidate pool. Threshold choices are documented in
[docs/notes/ranker-tuning.md](docs/notes/ranker-tuning.md).

Experiment toggles (for the thesis hypotheses), via `Config` or env var:

| `Config` field | env var | off = |
|---|---|---|
| `use_frequency_ranking` | `ALB_AUTOCORRECT_FREQ_RANKING` | rank by edit distance only (H1 baseline) |
| `use_morphology` | `ALB_AUTOCORRECT_MORPHOLOGY` | edit distance without morphological filter (H2) |

## Lexicons

The wheel ships a small built-in Albanian frequency list. To use a larger one,
point `ALB_AUTOCORRECT_LEXICON_PATH` at a TSV file (`word<TAB>count[<TAB>PROPN]`)
or pass `Config(lexicon_path=...)`.

Build one from a text corpus:

```powershell
alb-autocorrect build-lexicon --input-dir corpus_txt --output lexicons/sq_lexicon.tsv --min-count 4
```

## Building / publishing

```powershell
pip install -e ".[dev,eval]"
python -m unittest discover -s tests
python -m build                 # -> dist/*.whl, dist/*.tar.gz
python -m twine check dist/*
# python -m twine upload --repository testpypi dist/*   # when ready
```

The wheel bundles the compressed lexicon (~290 KB) and no model weights.

## License

MIT — see [LICENSE](LICENSE). Bundled lexicon derived from Albanian Wikipedia
(CC BY-SA). See [docs/notes/external-resources.md](docs/notes/external-resources.md)
for third-party data used in evaluation.
