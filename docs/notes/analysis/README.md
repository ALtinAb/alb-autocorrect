# One-off analysis scripts

Scripts behind the follow-up results in the thesis (sections 4.3.2, 4.3.4, 4.3.5, 4.3.6) and in
`../experiment-log.md`. They read the stored predictions in `docs/results/` and need no GPU.
Run from the repository root with the virtual environment active, e.g.
`python docs/notes/analysis/followup.py`; each prints its result and writes a JSON file to `out/`.

| Script | What |
|---|---|
| `seeds_stats.py`, `seeds_overlap.py` | variation between three training runs of the 1.5B model (`llm_seeds/`) |
| `followup.py`, `followup_robust.py` | H3: word length or word frequency; lexicon gate extended with morphology |
| `short_data_stats.py` | training data without and with errors in 1-2 letter words (needs `models/ft-data*`) |
| `short_stats.py`, `short_words.py`, `short_rule.py` | the retrained model (`llm_short/`, `llm_short_test/`): scores, per-word behaviour, fixed-rule comparator |
| `short_size.py <size>` | the same three analyses for any model size, plus the test for context use (`short_size.py 3b`, `short_size.py 7b`; `short_size.py 3b baseline` for the model trained on the old data only) |
