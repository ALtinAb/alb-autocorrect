# Appendices

## Appendix A. Per-fold results

Table: Word accuracy per test fold on the synthetic test set (300 sentences per fold). {#tab:folds}
widths: 28,12,12,12,12,12,12
| System | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
| `none` | 0.9194 | 0.9286 | 0.9271 | 0.9349 | 0.9253 | 0.9271 |
| `editdist` | 0.9520 | 0.9551 | 0.9522 | 0.9592 | 0.9541 | 0.9545 |
| `full` (rules) | 0.9596 | 0.9598 | 0.9580 | 0.9634 | 0.9597 | 0.9601 |
| `ft1.5b` sentence | 0.9240 | 0.9305 | 0.9281 | 0.9353 | 0.9352 | 0.9306 |
| `ft3b` sentence | 0.9423 | 0.9497 | 0.9518 | 0.9522 | 0.9511 | 0.9494 |
| `ft7b` sentence | 0.9537 | 0.9572 | 0.9522 | 0.9547 | 0.9569 | 0.9549 |
| `hyb+ft7b` | 0.9698 | 0.9693 | 0.9654 | 0.9675 | 0.9686 | 0.9681 |

Table: Word accuracy per test fold on the curated test set. {#tab:foldscur}
widths: 28,12,12,12,12,12,12
| System | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
| `none` | 0.6443 | 0.5895 | 0.5000 | 0.5205 | 0.5549 | 0.5618 |
| `editdist` | 0.8763 | 0.8474 | 0.8556 | 0.8304 | 0.8324 | 0.8484 |
| `full` (rules) | 0.8711 | 0.8474 | 0.8611 | 0.8304 | 0.8439 | 0.8508 |
| `ft1.5b` sentence | 0.7629 | 0.7526 | 0.7278 | 0.6842 | 0.7283 | 0.7312 |
| `ft3b` sentence | 0.7990 | 0.7316 | 0.7500 | 0.6784 | 0.7572 | 0.7432 |
| `ft7b` sentence | 0.8093 | 0.7368 | 0.7667 | 0.7018 | 0.7514 | 0.7532 |
| `hyb+ft7b` | 0.8557 | 0.8579 | 0.8722 | 0.8246 | 0.8208 | 0.8462 |

## Appendix B. Paired tests for the main comparisons

Table: Fine-tuned 7B model (sentence mode) minus edit distance, synthetic test set, paired over five folds. {#tab:testft7b}
widths: 26,18,26,10,10,10
| Metric | Difference | 95 % CI (bootstrap) | *t* | *p* | Cohen's *d* |
| Word accuracy | +0.0004 | −0.0022 to +0.0023 | 0.30 | 0.78 | 0.13 |
| Sentence accuracy | +0.0033 | −0.0193 to +0.0267 | 0.26 | 0.81 | 0.12 |
| Correction recall | −0.0274 | −0.0763 to +0.0041 | −1.10 | 0.33 | −0.49 |
| Correction precision | −0.1160 | −0.1354 to −0.0966 | −10.13 | 0.0005 | −4.53 |
| Correction F1 | −0.0642 | −0.1014 to −0.0407 | −3.50 | 0.025 | −1.57 |
| Detection F1 | +0.1058 | +0.0824 to +0.1201 | 9.14 | 0.0008 | 4.09 |

Table: Hybrid of rules and lexicon-gated 7B model minus edit distance, synthetic test set, paired over five folds (post hoc). {#tab:testhyb}
widths: 26,18,26,10,10,10
| Metric | Difference | 95 % CI (bootstrap) | *t* | *p* | Cohen's *d* |
| Word accuracy | +0.0136 | +0.0107 to +0.0162 | 8.92 | 0.0009 | 3.99 |
| Sentence accuracy | +0.1233 | +0.1007 to +0.1460 | 9.34 | 0.0007 | 4.18 |
| Correction recall | +0.1977 | +0.1748 to +0.2165 | 16.17 | 0.0001 | 7.23 |
| Correction precision | +0.0163 | +0.0045 to +0.0281 | 2.37 | 0.077 | 1.06 |
| Correction F1 | +0.1162 | +0.0983 to +0.1276 | 12.86 | 0.0002 | 5.75 |
| Detection F1 | +0.1512 | +0.1320 to +0.1665 | 15.19 | 0.0001 | 6.79 |

The complete output of all paired tests, for every pair of systems and both test sets, is in the repository in `docs/results/llm_study/synthetic/tests_h1_h2.txt` and `docs/results/llm_study/curated/tests_h1_h2.txt`; the word-length tests are in `tests_h3.txt` in the same folders.

## Appendix C. Examples from the curated test set

Table: The first twelve sentence pairs of the curated test set. {#tab:curatedex}
widths: 50,50
| As typed | Correct |
| Pershendetje, si je sot? | Përshëndetje, si je sot? |
| Une jam shume i lodhur kete mbremje. | Unë jam shumë i lodhur këtë mbrëmje. |
| Faleminderit shume per ndihmen tuaj. | Faleminderit shumë për ndihmën tuaj. |
| Ai eshte nje djale i mire dhe i sjellshem. | Ai është një djalë i mirë dhe i sjellshëm. |
| Femijet luajne ne oborrin e shkolles. | Fëmijët luajnë në oborrin e shkollës. |
| Neser do te shkojme ne Tirane me tren. | Nesër do të shkojmë në Tiranë me tren. |
| Gjithcka eshte gati per festen e madhe. | Gjithçka është gati për festën e madhe. |
| Sic e dini, provimi eshte te henen. | Siç e dini, provimi është të hënën. |
| Ceshtja eshte shume e nderlikuar per ne. | Çështja është shumë e ndërlikuar për ne. |
| Ky celes nuk e hap deren e garazhit. | Ky çelës nuk e hap derën e garazhit. |
| Mos u bej qudi nga sjellja e tij. | Mos u bëj çudi nga sjellja e tij. |
| Ai qoi femijet ne kopsht ne mengjes. | Ai çoi fëmijët në kopsht në mëngjes. |

The full set of 112 pairs is in `docs/results/pairs_curated.csv`.

## Appendix D. Error classes and where each arm handles them

Table: Error classes and the component that handles them. {#tab:classes}
widths: 26,34,40
| Class | Example (typed → correct) | Handled by |
| Diacritic omission | eshte → është | rules: diacritic-restoration path; LLM |
| ç written as c or q | cudi → çudi; qudi → çudi | rules: diacritic path or edit distance; LLM |
| Doubled letters | ruga → rruga | rules: edit distance; LLM |
| Transposition | shrkoi → shkroi | rules: Damerau edit distance (if unambiguous); LLM |
| Insertion or deletion | prefereuar → preferuar | rules: edit distance; LLM |
| Keyboard slip | rrigë → rrugë | rules: edit distance; LLM |
| Valid inflected form, not an error | librave, shkollës | rules: morphological filter leaves it unchanged |
| Short ambiguous word | ne mbledhje → në mbledhje | LLM only; the rules leave short words alone |
| Word outside the lexicon | metrologjise → metrologjisë | LLM only |

## Appendix E. Installation and usage

The rule-based corrector needs Python 3.11 or later:

```
python -m venv venv
venv\Scripts\activate
pip install -e ".[dev,eval]"

python -c "from alb_autocorrect import correct; print(correct('Pershendetje, si je?'))"
alb-autocorrect "disa fjale te gabuara"
```

The LLM arm additionally needs an NVIDIA graphics card and a CUDA build of PyTorch:

```
pip install -e ".[train]"
alb-autocorrect make-ft-data
alb-autocorrect finetune --data-dir models/ft-data --out-dir models/ft-qwen2.5-1.5b
alb-autocorrect llm-study --test models/ft-data/test.jsonl \
    --curated docs/results/pairs_curated.csv --label ft1.5b \
    --adapter models/ft-qwen2.5-1.5b --out docs/results/llm_study
python -m alb_autocorrect.eval.h1_analysis \
    --predictions docs/results/llm_study/synthetic/predictions.csv \
    --systems ft1.5b_sentence
python -m alb_autocorrect.eval.scaling_report
python docs/thesis/make_figures.py
```

## Appendix F. Reproducibility

- **Code and results.** The repository contains the source code, the lexicon, the curated test set, the stored outputs of every system for every test sentence (`docs/results/llm_study/*/predictions.csv`), the per-fold scores, the statistical tests and the scripts that produce the tables and figures of this thesis.
- **Experiment log.** `docs/notes/experiment-log.md` records every training run with its configuration, duration and result, including the criteria fixed before the 7B run; `docs/notes/h1-analysis.md` contains the complete error analysis.
- **Random seeds.** Sentence sampling and splitting use seed 13, error injection in the test set seed 14, the division into folds seed 7 and training seed 0 (seeds 1 and 2 for the repeated runs of §4.3.5, whose results are in `docs/results/llm_seeds/`). The retraining runs of §4.3.6 use training seed 0 and seeds 18 to 20 for the short-word errors; their results are in `docs/results/llm_short/` and `docs/results/llm_short_test/`.
- **Not in the repository.** The Wikipedia corpus (about 300 MB) and the trained adapters (71 to 155 MB each) are not stored; they are regenerated by the commands of Appendix E. The base models are downloaded from the Hugging Face Hub.
- **Tests.** The software has 53 automated tests (`python -m unittest discover -s tests`).

> NOTE: Add the final commit hash of the repository and a `pip freeze` listing of the environment used for the reported numbers.
