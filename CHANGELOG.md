# Changelog

## Unreleased

Code clean-up, no behaviour change (verified: identical corrections, data builds,
saved-result regeneration, GPU inference and training smoke runs before/after).
- Removed the `core.py` compatibility shim and the private `_normalize_*` / `_tokenize`
  aliases (import from `candidates`, `lexicon`, `normalize`, `tokenize` instead), plus
  unused helpers (`_prune_by_prefix`, `plots.error_type_breakdown`, `finetune.data.to_chat`,
  `experiments.make_fold_pairs`, `llm_study.predict_rules`).
- Shared helpers replace copies: `tokenize.words`, `eval.dataset.iter_corpus_sentences`
  and `replace_words`, `eval.experiments.predict` / `write_fold_tables`,
  `finetune.infer.load_base_model`, `finetune.prompts.render_prompt`,
  `tools.build_lexicon.write_lexicon`.

Additions (defaults unchanged; `models/ft-data` regenerates byte-identically).
- `make-ft-data --short-diacritics` / `corrupt_sentence(short_rng=...)`: optional dropped
  diacritics in one- and two-letter words (të, në, që ...), drawn from a separate generator so
  that all other errors stay the same; also writes `test_short.jsonl`.
- `eval.length_analysis.length_vs_frequency` and `logistic_regression`: does word length or
  word frequency explain a wrong correction (H3)? Reported in the `h1_analysis` output.
- `eval.h1_analysis.gated_predictions` mode `rules_then_llm_morph_gate`: lexicon gate that
  also accepts regular inflections (evaluated; not better than the plain gate).

## 0.5.0

Aligned with the FINAL thesis proposal (LLMs central; H1 fine-tuned LLM vs edit
distance, H2 sentence vs isolated word, H3 word length).
- `finetune/` package + `[train]` extra: LoRA fine-tuning of Qwen2.5-1.5B-Instruct
  (`make-ft-data`, `finetune`), shared sentence/word prompts, batched inference.
- `eval/llm_study.py` (`llm-study`): none / editdist / rules / prompt-only /
  fine-tuned (sentence + isolated word) / rules->LLM cascade on identical input,
  paired H1/H2 tests, H3 word-length analysis (`eval/length_analysis.py`).
- First results (`docs/results/llm_study/`): H1 not supported with a 1.5B model
  after one epoch (more recall, much lower precision than the rules), H2 supported,
  H3 not supported. Fine-tuning beats prompting the same model by +0.12/+0.20 word
  accuracy.
- Stride sampling in `load_corpus_sentences`; `plots.length_curves`.
- Scaling study: QLoRA (4-bit) fine-tuning of Qwen2.5-3B and 7B (`--load-in-4bit`),
  OOM-safe training loop, `eval/h1_analysis.py` (token-level outcome anatomy, lexicon-gated
  hybrid `hyb+<label>`), `eval/scaling_report.py`, generalised `llm-study` (`--label`,
  `--base-model`, `--adapter`, `--merge`, `--relabel`, `--retest-only`).
- Results at 1.5B / 3B / 7B: LLM alone vs edit distance -0.024 / -0.005 / +0.0004 word accuracy
  (7B = tie, pre-registered criterion not met); damage on correct words 3.2 / 1.4 / 1.3 %;
  hybrid (rules + lexicon-gated LLM) beats edit distance at every size (+0.014 at 7B,
  p = 0.0009). H2 supported at every size; H3 not supported. See `docs/notes/h1-analysis.md`.

## 0.4.1

- LLM reranker: GPU offload works. `LlmConfig.n_gpu_layers` now defaults to `-1`
  (offload all; ignored by a CPU build), `ALB_AUTOCORRECT_LLM_GPU_LAYERS`
  override, and `_prepare_cuda_dlls()` makes a prebuilt CUDA `llama-cpp-python`
  find its runtime on Windows without PATH changes.
- `resolve_model_path()` picks the largest cached GGUF (skips split-shard parts).
- Evaluated Qwen2.5-**7B** (Q4, RTX 3060 Ti): a significant recall/precision
  trade — detection recall +0.07 to +0.09, correction accuracy +0.04 to +0.08,
  precision −0.04 to −0.10; net word accuracy roughly flat. `docs/results/
  {curated,synth}_llm7b/`, `docs/notes/llm-reranker.md`.

## 0.4.0

- **Optional local-LLM reranker** (`llm.py`, `[llm]` extra): a local GGUF
  instruction model as a *safety-gated* second opinion on the rule-based
  correction (keeps every word, no new OOV, small edits only). `download-model`
  CLI command; `--llm` flag on `correct` and `experiment`; `Config.use_llm` /
  `model_path`. A 1.5B model gave no improvement — see
  `docs/notes/llm-reranker.md`; the 7B target is future work.
- `docs/results/pairs_curated.csv` — 112 hand-built error pairs (all error
  classes) as a small exact-gold evaluation set.
- Larger primary experiment (4,000 sentences): H1 d=20.6, H2 d=6.4.
- `python -m alb_autocorrect`; `tests/test_cli.py`, `tests/test_llm.py`.

## 0.3.0

Thesis milestone: working corrector + full evaluation framework.

### Corrector
- **Noisy-channel ranking** (`channel.py`, `ranker.py`): `log P(word) + log P(typo | word)`
  with a diacritic-aware weighted Damerau-Levenshtein distance. Fixes the
  frequency-only ranking that produced confident wrong corrections
  (`une → në`, `mire → me`).
- Two-path selection: diacritic restoration first, then a conservative
  out-of-vocabulary edit-distance path.
- **Rule-based Albanian morphology** (`morphology.py`): recognises valid
  inflected forms so they are not "corrected"; adds correctly spelled
  inflections to the candidate pool.
- Bundled 60k-word frequency lexicon built from the Albanian Wikipedia dump +
  literary corpus (`data/sq_freq.txt.gz`, ~290 KB).
- Handles frequency-free word lists (`Lexicon.is_uniform`).

### Evaluation (`alb_autocorrect.eval`, needs `pip install ".[eval]"`)
- `dataset.py` error-injection model, `metrics.py`, `experiments.py`
  (conditions + k-fold), `stats.py` (t-test / Wilcoxon / ANOVA / bootstrap CI),
  `harvest.py` (real error pairs from the corpus), `plots.py`.

### CLI
- New subcommands: `build-lexicon`, `make-errors`, `harvest`, `evaluate`,
  `experiment`. `alb-autocorrect "text"` still works.

### Packaging
- Split the monolithic `core.py` into focused modules (`core.py` kept as a
  compatibility shim).
- `LICENSE`, `py.typed`, `MANIFEST.in`, classifiers, optional-dependency groups
  (`dev` / `eval` / `llm`).

## 0.1.0

Initial: normalization + tokenization + a first (frequency-only) candidate
ranker; `correct()` and the `alb-autocorrect` CLI.
