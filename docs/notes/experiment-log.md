# Experiment log (LLM study)

Chronological notes for the thesis Methodology / Results chapters. Newest entries at the
bottom. Every number here is reproduced in `docs/results/llm_study/`.

## Context

The **final** thesis proposal ("Building an Albanian Autocorrect System") tests:

- **H1** – fine-tuned LLMs improve correction accuracy over edit-distance models.
- **H2** – sentence context improves LLM correction over isolated words.
- **H3** – shorter words are more likely to be corrected incorrectly in LLM systems.

(An earlier, superseded proposal had different hypotheses; the lexicon/morphology results
from that version are kept as supporting analysis of the rule-based arm.)

## Environment

| item | value |
|---|---|
| GPU | NVIDIA RTX 3060 Ti, 8 GB, driver CUDA 13.1 |
| Python / torch | 3.11 / torch 2.11.0+cu128 |
| transformers / peft / bitsandbytes | 5.19.0 / 0.21.2 / 0.50.2 |
| Disk | C: almost full -> `TEMP`, pip cache, HF cache all on E: (`E:/tmp`, `E:/alb-autocorrect/.hf`) |
| Base models (HF, bf16 safetensors) | Qwen2.5-1.5B / 3B / 7B-Instruct |

## 2026-10-13 – Run 1: Qwen2.5-1.5B-Instruct, LoRA, bf16

**Setup.** `make-ft-data` (14,000 train sentences, 300 dev, 1,500 test; stride 40 over the
Wikipedia dump; seed 13) -> 55,997 train examples (14,000 sentence-mode, 41,997 word-mode;
22 % of sentence examples have no error, 25 % of word examples are misspelled).
LoRA r=16, alpha=32, dropout 0.05, all attention+MLP projections (18.5 M params); AdamW,
lr 2e-4 cosine, 3 % warm-up, effective batch 32, 1 epoch = 1,750 steps, bf16, gradient
checkpointing, loss on answer tokens only.

**Engineering problems solved (worth a paragraph in the thesis).**
1. First attempt ran at ~0.4 k tok/s. Cause: Qwen's 152k vocabulary makes full logits
   (batch x length x vocab, fp32) several GB; together with no gradient checkpointing the
   run oversubscribed the 8 GB GPU and spilled into system memory (peak 16.8 GB allocated).
2. Fix: apply the LM head only to answer positions (`lm_loss`) and use gradient
   checkpointing (it only activates in `model.train()` mode) -> 1.7 k tok/s, 5-6 GB.

**Training.** 49.8 min; dev loss 0.248 (step 150) -> 0.147 (final).

**Result (held-out synthetic, 1,500 sentences; mean of 5 folds).**

| system | word acc | corr. precision | det. recall |
|---|---|---|---|
| none | 0.927 | – | – |
| edit distance | 0.955 | 0.726 | 0.591 |
| rule hybrid (`full`) | 0.960 | 0.766 | 0.641 |
| prompt-only 1.5B (sentence) | 0.815 | 0.041 | 0.337 |
| **fine-tuned 1.5B (sentence)** | **0.931** | **0.406** | **0.714** |
| fine-tuned 1.5B (isolated word) | 0.904 | 0.308 | 0.835 |

Curated set (112 hand-written pairs): none 0.562, edit distance 0.848, rules 0.851,
fine-tuned sentence 0.731, fine-tuned word 0.722, prompt-only 0.527.

**Verdicts.** H1 not supported; H2 supported; H3 not supported (details in
`docs/results/llm_study/README.md`).

**Open question.** *Why* does H1 fail, and does scale fix it? -> Run 2 / Run 3 and the
dedicated analysis in `docs/notes/h1-analysis.md`.

## 2026-10-13 – Run 2: Qwen2.5-3B-Instruct, QLoRA (4-bit NF4)

**Why QLoRA.** 3B in bf16 is 6.2 GB of weights – no room for activations on 8 GB.
NF4 + double quantisation, bf16 compute, embeddings/norms left in bf16 (peft's
`prepare_model_for_kbit_training` is *not* used: it upcasts them to fp32, which does not
fit for 7B).

**Config.** Identical data, prompts, LoRA settings and schedule as Run 1 (only the base
model changes), so differences are attributable to model size. 29.9 M trainable params.
Smoke test: ~1.0 k tok/s -> ~1 h 45 min per epoch.

**Training result.** 1,750 steps, 92.7 min (~0.95 k tok/s), final dev loss **0.1361**
(Run 1, 1.5B: 0.1466). The 3B model's dev loss was below the 1.5B model's at every evaluation step
(step 150: 0.227 vs 0.248; step 900: 0.154 vs 0.165), converging to a lower plateau. Peak GPU memory ~7.4 GB (close to the 8 GB limit).

**Evaluation (4-bit base + unmerged adapter; ~40 min for the fine-tuned model).**
Synthetic test, sentence mode: word accuracy **0.9494** (1.5B: 0.9306; edit distance 0.9545;
rules 0.9601); damage on correct words 3.2 % -> **1.4 %**; fix rate 45.5 % -> 48.4 %;
correction precision 0.406 -> 0.565. Paired vs edit distance: -0.0051 (p = 0.035), i.e.
still significantly below it but the gap shrank five-fold. Hybrid `hyb+ft3b` (rules +
lexicon-gated LLM): word accuracy **0.9669**, +0.0124 over edit distance (p = 0.0005).
Curated: ft3b 0.743 (1.5B 0.731), still 0.105 below edit distance. Prompt-only 3B
(`zs3b_*`) evaluated for the fine-tuning effect. Full analysis: `docs/notes/h1-analysis.md` §8.

**Conclusion of Run 2.** Scale removed the damage problem but not the recall gap; H1 is not
yet supported for the LLM alone, is supported for the hybrid.

## 2026-10-14 – Run 3: Qwen2.5-7B-Instruct, QLoRA (4-bit NF4)

**Config.** Same data/prompts/LoRA/schedule as Runs 1-2, one full epoch (56 k examples).
Effective batch 32 as 8 x 4 (batch 16 does not fit 8 GB at 7B). 40.4 M trainable params.
Smoke test: 484 tok/s -> ~3.6 h per epoch. An out-of-memory guard skips (and counts) any
batch that does not fit instead of crashing the run.

**Pre-registered success criteria (written before the run).**
- H1 (LLM alone): `ft7b_sentence` word accuracy > `editdist` (paired over folds, p < 0.05).
- H1 (hybrid): `hyb+ft7b` word accuracy > `editdist` (already true at 3B).
- Expectation from 1.5B -> 3B: damage keeps falling (<= rules' ~1.3 %); fix rate rises
  toward the rules' ~60 %.

**Pipeline (unattended, `E:/tmp/run7b.sh`):** train -> evaluate `ft7b` (synthetic + curated,
merged into `predictions.csv`) -> anatomy analysis + scaling table -> evaluate prompt-only
`zs7b`. Training log `E:/tmp/train7b.log`, pipeline log `E:/tmp/run7b.log`.

**Training result.** 1,750 steps, 178.6 min (~460 tok/s), **0 skipped (OOM) batches**, final dev loss
**0.1148** (3B 0.1361, 1.5B 0.1466). Pipeline started 00:17, training done 03:16, ft7b evaluation
(4-bit base + unmerged adapter, synthetic + curated) done 06:32 (~3.3 h of inference).

**Result (held-out synthetic, 1,500 sentences, 5 folds), sentence mode.**

| | 1.5B | 3B | **7B** | edit distance | rules |
|---|---|---|---|---|---|
| word accuracy | 0.9306 | 0.9494 | **0.9549** | 0.9545 | 0.9601 |
| correction precision | 0.406 | 0.565 | **0.610** | 0.726 | 0.766 |
| misspelled words restored (fix %) | 45.5 | 48.4 | **54.7** | 57.1 | 61.6 |
| correct words broken (damage %) | 3.20 | 1.40 | **1.29** | 1.53 | 1.28 |
| hybrid `hyb+ft*` word accuracy | 0.9610 | 0.9669 | **0.9681** | | |

Paired over folds: `ft7b_sentence` vs edit distance **+0.0004** word accuracy (p = 0.78,
n.s.) - a statistical tie; vs rules -0.0052 (p = 0.010); vs ft3b +0.0055 (p = 0.047).
Hybrid `hyb+ft7b` vs edit distance **+0.0136** (p = 0.0009); vs rules +0.0080 (p = 0.0017).
Curated (n = 112): ft7b 0.753 (3B 0.743), still -0.095 vs edit distance (p = 0.001); hybrid ties
the rules (-0.0022, p = 0.77).

**Against the pre-registered criteria.**
- H1 (LLM alone, `ft7b_sentence` > `editdist`, p < 0.05): **NOT met** - parity (+0.0004, p = 0.78),
  not superiority. Correction precision (-0.116) and correction F1 (-0.064) remain significantly lower.
- H1 (hybrid): **met** (+0.0136, p = 0.0009).
- Damage <= rules' ~1.3 %: **met** (1.29 %). Fix rate "toward ~60 %": **partly** (54.7 %; rules 61.6 %).

Full discussion: `docs/notes/h1-analysis.md` §9. H2 / H3 re-check at 7B: same document.

**Status:** prompt-only `zs7b` baseline still running (started 06:33); its numbers are added to
`scaling.md` / the README when done.

## 2026-11-11 – Follow-up analyses for the thesis text (no new models)

All computed from the saved predictions; scripts in `docs/thesis/make_figures.py` and the
analysis modules.

**Inference cost** (96 test sentences, sentence mode; rules on one CPU core, LLMs on the
RTX 3060 Ti): `editdist` 59 ms / sentence, `full` 53 ms; `ft1.5b` (bf16) 94 ms batched (32) and
2.1 s one at a time, 3.3 GB peak; `ft3b` (4-bit) 275 ms / 6.5 s, 2.8 GB; `ft7b` (4-bit) 261 ms /
5.6 s, 6.7 GB.

**Design flaw found: no training errors in 1-2 letter words.** `corrupt_sentence` only corrupts
words of >= 3 letters (`min_word_len=3`). The 23,338 misspelled words of the sentence-mode
training examples contain **zero** words of one or two letters, and the synthetic test set has
none either. In the curated set 96 of 396 errors (24 %) are such words (`te`->`të` 54x,
`ne`->`në` 34x, `qe`->`që` 3x ...). `ft7b_sentence` repairs 1 of the 96 (rules: 3, by design).
On the other 300 curated errors: rules 263 (88 %), ft7b 184 (61 %), hyb+ft7b 269 (90 %).
So (a) the LLM never had a chance to show the context advantage on te/të, ne/në; (b) the
curated-set "support" for H3 (short words worse) is produced by these words: without them the
7B model leaves 20 % of misspelled 3-4 letter words wrong vs 45 % of longer ones.
**Recommended next experiment:** regenerate the fine-tuning data with diacritic drops allowed
in 1-2 letter words and retrain (1.5B: ~50 min; 3B: ~95 min), then re-evaluate on the curated set.

**Error density.** The share of errors repaired does not depend on the number of errors in the
sentence (ft7b: 54.1 / 54.6 / 55.4 / 54.7 % for 1 / 2 / 3 / 4+ errors; rules 59.0 / 63.3 / 61.6 /
61.7 %). Fully correct sentences with 4+ errors: rules 7.7 %, ft7b 8.8 %, hyb+ft7b 29.7 %.

**Are failures systematic?** Errors repaired by all three fine-tuned sizes: 678; by at least
one: 1,300; by none: 700 of 2,000. Correct words damaged by all three: 100; by at least one:
1,068 -> damage is mostly unsystematic. Rules and ft7b damage different words (both 74, only
rules 251, only LLM 255).

**Reproducibility caveat (rule-based arm).** `correct()` depends on `PYTHONHASHSEED`:
`candidates.py` truncates a set-derived list (`[:120]`) in the edit-distance-2 path. Across four
seeds 7-18 of 1,500 sentences differ and word accuracy moves by about +-0.0001. Not fixed (the
fix, sorting before truncating, changes outputs and needs the rule systems re-run).

## 2026-11-12 – Seed repeats of the 1.5B model (run-to-run variation)

**Why.** All tests so far are paired over folds of the *test* set; every model was trained once.
The proposal promised multiple runs. Two more trainings of Qwen2.5-1.5B with `--seed 1` and
`--seed 2` (seed = LoRA init, example order, dropout; same data, same hyper-parameters), each
evaluated with `eval.llm_study --label ft1.5b_s{1,2} --no-cascade --out docs/results/llm_seeds`.
Analysis scripts: `docs/notes/analysis/seeds_stats.py`, `seeds_overlap.py`.

| | seed 0 (main) | seed 1 | seed 2 | mean | SD |
|---|---|---|---|---|---|
| training time (min) | 49.8 | 51.1 | 48.2 | | |
| final dev loss | 0.1466 | 0.1465 | 0.1452 | 0.1461 | 0.0008 |
| word acc, sentence mode (fold mean) | 0.9306 | 0.9286 | 0.9296 | 0.9296 | 0.0010 |
| word acc, word mode | 0.9043 | 0.9011 | 0.9023 | 0.9026 | 0.0016 |
| correction precision | 0.406 | 0.396 | 0.402 | 0.402 | 0.005 |
| fix rate (%) | 45.5 | 45.3 | 44.6 | 45.1 | 0.5 |
| damage rate (%) | 3.20 | 3.39 | 3.24 | 3.28 | 0.10 |
| sentence - word (H2) | +0.0263 | +0.0275 | +0.0273 | +0.0270 | 0.0006 |
| hyb word acc | 0.9610 | 0.9606 | 0.9614 | 0.9610 | 0.0004 |
| hyb - editdist (p) | +0.0064 (0.002) | +0.0058 (0.014) | +0.0066 (0.002) | | |
| hyb - full (p) | +0.0009 (0.37) | +0.0005 (0.65) | +0.0012 (0.07) | | |
| curated word acc, sentence mode | 0.731 | 0.732 | 0.726 | 0.730 | 0.003 |
| curated H2 diff (p) | +0.010 (0.59) | +0.027 (0.13) | +0.006 (0.80) | | |
| fallbacks, sentence mode (of 1,500) | 35 | 37 | 41 | | |

**Reading.**
- Every 1.5B conclusion holds in every run (below editdist, p < 0.001; H2 significant, p <= 0.0002;
  hybrid > editdist; hybrid ~ full).
- Run-to-run SD of word accuracy is 0.0010. Size steps: 1.5B->3B +0.0188 (~19 SD), 3B->7B +0.0055
  (~5 SD); ft7b - editdist +0.0004 (< 0.5 SD) -> a retrain could land on either side: it is a tie.
  Caveat: SD measured at 1.5B only; 3B / 7B were trained once.
- Outputs differ more than scores: identical sentence output vs seed 0 for 43 % of sentences
  (95.1 % of words). Errors fixed by 0 / 1 / 2 / 3 runs: 915 / 178 / 192 / 715. Correct words
  damaged by 0 / 1 / 2 / 3 runs: 24,074 / 588 / 331 / 416 -> about half of each run's damage
  (814-862 words) is seed-specific; 46 % of the errors are fixed by no run.
- The rule outputs in `llm_seeds/` come from a new program run (editdist 0.9548 vs 0.9545 in the
  main study): the hash-seed effect described above.

## 2026-11-12 – Run 4: retraining the 1.5B model with errors in one- and two-letter words

**Why.** Follow-up to the design flaw found on 2026-11-11: the training data contained no error
in a word shorter than three letters, and the fine-tuned models repair 1 of the 96 such errors
of the curated set (`te`->`të`, `ne`->`në` ...).

**Change (code).** `corrupt_sentence(..., short_rng=...)`: a word shorter than `min_word_len`
that contains ë / ç loses the diacritic with probability `error_rate x 0.55`, i.e. the
probability at which a longer word receives a diacritic error. The draws come from a separate
generator, and `training_examples` draws such words like clean words, so every other error and
every other example is unchanged. `make-ft-data --short-diacritics` writes the new data and a
second test file. The default is off; `models/ft-data` regenerates byte-identically.

**Data** (`models/ft-data-short`, same 14,000 / 300 / 1,500 sentences, seed 13):

| | original | with short-word errors |
|---|---|---|
| misspelled words in the sentence-mode training examples | 23,338 | 26,955 |
| of these in 1-2 letter words | 0 | 3,617 (`te` 1,863, `ne` 1,011, `qe` 262, `me` 171, `se` 163 ...) |
| errors in longer words that differ between the two sets | - | 0 |
| word-mode examples with a short-word error | 0 | 521 |
| `test.jsonl` | 2,000 errors | identical file |
| `test_short.jsonl` (same errors + short-word errors) | - | 2,320 errors, 320 in short words |

Of the 33,543 short words with ë / ç in the training sentences, 10.8 % are corrupted. The rate
was fixed by the rule above before any model was trained; it was not tuned on the curated set.

**Run.** `finetune.train --data-dir models/ft-data-short --out-dir models/ft-qwen2.5-1.5b-short
--seed 0` (all hyper-parameters as in Run 1), label `ft1.5b_sw`. Evaluation A: original test set
+ curated set -> `docs/results/llm_short/`. Evaluation B: `test_short.jsonl`, old and new model
-> `docs/results/llm_short_test/`.

**Baseline for the comparison** (three runs of the old model, seeds 0 / 1 / 2):
curated word accuracy 0.731 / 0.732 / 0.726 (SD 0.003); short-word errors repaired 1 / 1 / 1 of
96; other curated errors repaired 179 / 182 / 171 of 300; correct 1-2 letter words damaged
2 / 3 / 2 of 167 (curated) and 19 / 23 / 18 of 7,577 (synthetic); synthetic word accuracy
0.9306 / 0.9286 / 0.9296 (SD 0.0010). Hybrid, curated: 0.846 / 0.845 / 0.850; `full` 0.851.

**Expectations, written while the model was training (before any result):**
1. Curated set: the new model repairs a large share of the 96 short-word errors (the old one 1),
   and its curated word accuracy is above the old runs by much more than their spread
   (criterion: more than +0.010 = 3 SD above 0.730).
2. Original synthetic test set (contains no short-word errors): no loss. Criterion: word
   accuracy not below 0.9266 (lowest old run minus 2 SD). Risk to watch: the model starts to
   rewrite genuine `te` / `ne` / `me` / `se`, i.e. more damage on correct short words.
3. `test_short`: the new model repairs most of the 320 short-word errors, the old one almost none.
4. Open question, no prediction: whether the hybrid built on the new model exceeds the
   rule-based corrector on the curated set (the rules protect the short function words and
   repair 3 of the 96).

Caveat fixed in advance: the flaw was found by inspecting the curated set, so a gain on the
curated set is post hoc with respect to that set; `test_short` and the original test set are the
checks that are independent of it. One training run (seed 0).

## 2026-11-12 – Two offline follow-ups (no GPU; from the stored predictions)

Both are post hoc / exploratory. Code: `eval.length_analysis.length_vs_frequency` and
`logistic_regression` (IRLS, cluster-robust SE by sentence), `eval.h1_analysis.gated_predictions`
mode `rules_then_llm_morph_gate`; both appear in the `h1_analysis` report (sections 5 and 7).

### A. H3: word length or word frequency?

Short words are the frequent ones: median lexicon frequency of the gold word of the 2,000
synthetic errors is 101,688 (3-4 letters), 3,675 (5-6), 848 (7-8), 540 (9+); Spearman(length,
log10 freq) = -0.63. Logistic regression of "misspelled word is wrong after correction":

| system | length only, OR / letter | + frequency: OR / letter | OR / tenfold frequency |
|---|---|---|---|
| editdist | 0.80 (0.76-0.83) | 0.67 (0.63-0.71) | 0.65 (0.60-0.71) |
| full | 0.82 (0.78-0.85) | 0.67 (0.63-0.71) | 0.61 (0.56-0.66) |
| ft1.5b | 1.16 (1.11-1.20) | 0.90 (0.85-0.94) | 0.44 (0.39-0.49) |
| ft3b | 1.14 (1.10-1.18) | 0.89 (0.84-0.93) | 0.44 (0.40-0.50) |
| ft7b | 1.11 (1.07-1.15) | 0.85 (0.81-0.90), p = 4e-10 | 0.43 (0.39-0.48) |
| hyb+ft7b | 0.99 (0.95-1.03) | 0.65 (0.61-0.70) | 0.32 (0.28-0.36) |

**Sign reversal for the LLMs (Simpson's paradox):** unadjusted, longer = worse; at equal
frequency, longer = better, i.e. SHORT words are harder - the direction H3 predicted.
Robustness (ft7b, OR per letter): + logf^2 0.81; + diacritic-error and capitalised flags 0.82;
lower-case in-lexicon words only 0.83; diacritic errors only 0.85; other errors only 0.86.
Mantel-Haenszel short (3-4) vs long within frequency deciles: OR 2.0 (1.5-2.8) for ft7b, 1.7
(ft3b), 1.8 (ft1.5b); crude OR 0.39. By band (ft7b, % left wrong, short / long): >= 10,000:
15.5 (n=406) / 20.6 (248); 1,000-9,999: 69.6 (79) / 48.1 (553); 100-999: 85.2 (27) / 60.4 (422);
< 100 or OOV: 83.3 (12) / 72.3 (253).
Damage of correct words: longer = more damage with and without frequency (ft7b 1.24 -> 1.18 per
letter). Curated set (300 errors in words >= 3 letters, ft7b): length alone 1.23 per letter;
with frequency 0.92 (0.80-1.06, n.s.), frequency 0.33.
**Verdict on H3 unchanged as stated (unconditional claim not supported); new nuance: the
predicted effect exists at equal frequency.** Figure `h3_frequency.png`.

### B. Lexicon gate extended with morphology

Hybrid variant: accept an LLM edit if the new word is in the lexicon OR `is_plausible_form`
(regular inflection of a lexicon word).

| size | lexicon gate | + morphology | diff (paired folds) | fixed | damaged |
|---|---|---|---|---|---|
| 1.5B | 0.9610 | 0.9565 | -0.0045 (p < 0.001) | 1482 -> 1491 | 552 -> 684 |
| 3B | 0.9669 | 0.9649 | -0.0020 (p = 0.003) | 1507 -> 1517 | 414 -> 479 |
| 7B | 0.9681 | 0.9668 | -0.0013 (p = 0.002) | 1541 -> 1552 | 414 -> 461 |

**Negative result.** LLM edits on words the rules left alone (7B): 751, of which 345 right. The
lexicon gate passes 310 right + 156 wrong, blocks 35 right + 250 wrong. Morphology rescues 11 of
the 35 but admits 64 of the 250 (`habitatëve`, `automjetëve`, `biznesë`: stem + plausible
ending is exactly what the LLM's non-words look like). Curated: no difference (0.846 / 0.845).
So the strict gate costs only ~10 % of the correct edits; the "future work" item was replaced.

## 2026-11-12 – Run 4 - results (1.5B retrained with errors in one- and two-letter words)

First attempt was killed at step ~750 by a restart of the computer (08:49); rerun 11:14-12:03
(48.6 min, final dev loss 0.1496 on the new dev set; not comparable with 0.1466 on the old one),
evaluations until 12:29. Label `ft1.5b_sw`. Results: `docs/results/llm_short/` (original test set
+ curated), `docs/results/llm_short_test/` (test set with 320 added short-word errors).

Word accuracy (fold mean); in brackets short-word errors repaired:

| system | original synthetic | synthetic + 320 short errors | curated (96 short errors) |
|---|---|---|---|
| full (rules, this program run) | 0.9601 | 0.9485 (0) | 0.853 (3) |
| ft1.5b (old data; seeds 0/1/2: 0.9306/0.9286/0.9296) | 0.9306 | 0.9188 (0) | 0.731 (1) |
| ft1.5b_sw | 0.9255 | 0.9238 (282) | 0.817 (89) |
| hyb+ft1.5b | 0.9610 | 0.9494 (0) | 0.846 (4) |
| hyb+ft1.5b_sw | 0.9564 | 0.9549 (282) | 0.923 (92) |
| full + fixed rule te->të, ne->në, qe->që (diagnostic) | 0.9576 | 0.9564 (287) | 0.940 (94) |

Paired over folds: curated ft1.5b_sw - ft1.5b +0.086 (p = 0.003); hyb+ft1.5b_sw - full +0.070
(p = 0.003), sentence accuracy 0.562 vs 0.268, 363 / 396 errors repaired. Original synthetic:
ft1.5b_sw - ft1.5b -0.0051 (p = 0.016); hyb_sw - hyb -0.0046 (p = 0.010); hyb_sw - full -0.0038
(p = 0.011). Synthetic + short: ft_sw - ft +0.0049 (p = 0.013); hyb_sw - full +0.0064 (p = 0.002).
Hybrid_sw vs the fixed-rule comparator: -0.0012 (p = 0.11), -0.0015 (p = 0.13), -0.017 (p = 0.08).

**Against the expectations written before the results:**
1. Curated gain: MET (89 / 96 short errors, +0.086 >> +0.010).
2. No loss on the original test set: NOT MET (0.9255 < 0.9266). The risk named in advance
   materialised: genuine `te` 42/42 -> `të`, `ne` 20/21 -> `në`, `qe` 6/6, `se` 21/112 -> `së`,
   `me` 15/378 -> `më` (damage on correct 1-2 letter words 124 vs ~20). Curated: all 12 genuine
   `ne` ("we") -> `në`.
3. test_short: MET (282 / 320 vs 0 / 320).
4. Hybrid vs rules on curated: yes, significantly better (first LLM-based system to beat the rules
   there; the 1.5B hybrid 0.923 is far above the 7B hybrid of the main study, 0.846).

**What the model learned.** Share of plain forms in the training input that are corrupted:
te 81 %, ne 87 %, qe 77 %, se 13 %, me 5 %. The model replaces where the share is high, hardly
where it is low, in sentence mode and in word mode alike (word mode: te 42/42, ne 21/21, qe 6/6,
me 0, se 0) -> a learned prior, no use of context. A context-free rule on top of `full` does as
well or better on all three sets. So: (a) the curated-set weakness of the LLM arm was a
training-data artefact, (b) the fix is not evidence of context use at 1.5B, (c) the right
treatment of te / ne depends on whether the text was typed with diacritics.
H3 on curated with the retrained model: misspelled short words wrong 11.9 % vs long 43.2 %
(OR 0.18) - the curated "exception" is gone.

**Not done:** 3B / 7B with the new data (95 / 180 min), more seeds, other short-word error rates.
Analysis scripts: `short_stats.py`, `short_words.py`, `short_rule.py` (see docs/notes/analysis/).

## 2026-11-12 – Run 5: the 3B model retrained with errors in one- and two-letter words

**Question.** Run 4 showed that the 1.5B model learns an unconditional replacement of `te`, `ne`,
`qe`. Does a model twice the size learn to keep the genuine ones, i.e. to use the sentence?

**Run.** Same data as Run 4 (`models/ft-data-short`, unchanged), same settings as Run 2 (QLoRA,
4-bit NF4, batch 16 x 2, 1 epoch, seed 0): `finetune.train --data-dir models/ft-data-short
--out-dir models/ft-qwen2.5-3b-short --base-model Qwen/Qwen2.5-3B-Instruct --load-in-4bit`.
Label `ft3b_sw`. Evaluation A (original test set + curated) merged into `docs/results/llm_short/`,
evaluation B (`test_short.jsonl`, new and old 3B model) merged into `docs/results/llm_short_test/`.
Pipeline `E:/tmp/th/run_short3b.sh`, started 16:19. Analysis: `docs/notes/analysis/short_size.py 3b`.

**Baseline (old 3B model, one run; `short_size.py 3b baseline`):** synthetic word accuracy 0.9494,
hybrid 0.9669; curated 0.743, hybrid 0.843 (`full` 0.851); short-word errors repaired 1 / 96
(curated); correct 1-2 letter words damaged 7 / 7,577 (synthetic), 3 / 167 (curated); genuine
`te` / `ne` / `qe` changed 0 / 69 (synthetic), genuine `ne` 0 / 12 (curated). The context-free rule
on top of `full`: 0.9576 synthetic, 0.938 curated.

**Expectations and criteria, written at 16:21, two minutes after training started (no result of any kind):**
1. Curated set: most of the 96 short-word errors repaired; word accuracy above 0.743 by more than
   0.010. Expected to be met, as at 1.5B.
2. Original synthetic test set: no loss. Criterion: not below 0.9474 (0.9494 minus 2 run-SD; the
   SD of 0.0010 was measured at 1.5B only). At 1.5B this was not met.
3. `test_short`: most of the 320 short-word errors repaired, the old model almost none.
4. **Context use (the new question).** Criterion fixed in advance: in sentence mode on
   `test_short` the model leaves at least half of the 69 genuine `te` / `ne` / `qe` unchanged
   while repairing at least 80 % of the corrupted ones; per word, Fisher's exact test of
   "changed" against "was an error". Control: word mode has no context and must not pass
   (the inputs are identical strings). Second check: the 12 genuine `ne` ("we") of the curated set.
   A context-free policy has (share of errors changed) - (share of genuine changed) = 0.
   My prediction: partial at best. The training input contains 428 genuine `te` and 168
   genuine `ne` that must be kept, against 1,863 and 1,011 that must be changed, so there is a
   signal to learn, but 1.5B ignored it completely (1 of 69 kept).
5. Hybrid: on the curated set above `full` (as at 1.5B). Comparators without context: `full` +
   fixed rule, and the old hybrid `hyb+ft3b` + fixed rule (fairer on synthetic text, where the
   3B hybrid is already 0.007 above `full`). If the model uses context, `hyb+ft3b_sw` should beat
   `hyb+ft3b` + rule on the original synthetic set; if it only learned the majority form, the two
   are equal.

## 2026-11-12 – Run 5 - results (3B retrained with errors in one- and two-letter words)

Training 16:19-18:12 (111.9 min, Run 2 took 92.7 min; the cause of the difference is not known, possibly other use of the computer; 0 skipped
batches; final dev loss 0.1403 on the new dev set, not comparable with 0.1361 on the old one),
evaluations until 19:37. Label `ft3b_sw`, adapter `models/ft-qwen2.5-3b-short`. Predictions merged
into `docs/results/llm_short/` and `docs/results/llm_short_test/` (the latter now also holds the
old `ft3b` on `test_short`). Numbers: `python docs/notes/analysis/short_size.py 3b`.

Word accuracy (fold mean); in brackets short-word errors repaired:

| system | original synthetic | synthetic + 320 short errors | curated (96 short errors) |
|---|---|---|---|
| full (rules, new program run) | 0.9601 | 0.9485 (0) | 0.853 (3) |
| ft3b (old data) | 0.9494 | 0.9379 (3) | 0.743 (1) |
| ft3b_sw | 0.9476 | 0.9463 (290) | 0.835 (87) |
| hyb+ft3b | 0.9669 | 0.9553 (3) | 0.843 (3) |
| hyb+ft3b_sw | 0.9649 | 0.9638 (290) | 0.928 (89) |
| full + fixed rule te/ne/qe | 0.9576 | 0.9564 (287) | 0.940 (94) |
| hyb+ft3b (old) + fixed rule | 0.9644 | 0.9632 (287) | 0.930 (94) |

Paired over folds. Curated: ft3b_sw - ft3b +0.092 (p = 0.0004); ft3b_sw - full -0.018 (p = 0.18);
hyb_sw - full +0.075 (p = 0.0009), sentence accuracy 0.545 vs 0.268, 359 / 396 errors repaired;
hyb+ft3b_sw - hyb+ft1.5b_sw +0.005 (p = 0.41). Original synthetic: ft3b_sw - ft3b -0.0018
(p = 0.098); hyb_sw - hyb -0.0020 (p = 0.049); hyb_sw - full +0.0047 (p = 0.031). Synthetic +
short: ft_sw - ft +0.0084 (p = 0.0002); hyb_sw - full +0.0153 (p = 0.0003). Retrained hybrid vs
old hybrid + fixed rule: +0.0005 (p = 0.32), +0.0006 (p = 0.44), -0.002 (p = 0.18); vs full +
fixed rule: +0.0073 (p = 0.002), +0.0073 (p = 0.003), -0.012 (p = 0.0495).
For 1.5B the comparator "old hybrid + fixed rule" (computed now): 0.9584 / 0.9573 / 0.932;
hyb+ft1.5b_sw minus it: -0.0021 (p = 0.025), -0.0024 (p = 0.018), -0.009 (p = 0.087).

**Against the expectations written before the results:**
1. Curated gain: MET (87 / 96 short errors, +0.092).
2. No loss on the original test set: MET, narrowly (0.9476 >= 0.9474; difference to the old model
   not significant). Damage on correct 1-2 letter words 80 / 7,577 (old 3B: 7; 1.5B_sw: 124).
3. test_short: MET (290 / 320 vs 3 / 320).
4. Context use for te / ne / qe: **NOT MET.** Sentence mode on `test_short`: genuine `te` 40/42
   changed, `ne` 21/21, `qe` 6/6 -> 2 of 69 kept (1.5B: 1 of 69), misspelled ones repaired
   276 / 287 (96 %). Fisher per word p = 0.68 / 1.00 / 0.53. Word mode 69 / 69 changed. Curated:
   all 12 genuine `ne` -> `në`. Prediction "partial at best" was too optimistic: no context use
   for these three words at 3B either.
5. Hybrid above `full` on curated: MET. Not better than the context-free comparators (above).

**Not planned, found when looking at the per-word table (exploratory):** `se` / `së` is decided
from the sentence. ft3b_sw restores 13 / 18 corrupted `se` and changes 2 / 112 genuine `se`
(Fisher p = 3e-12); in word mode 0 / 18 and 0 / 112. 1.5B_sw: 9 / 18 vs 21 / 112 (p = 0.007).
`me` / `më`: 1 / 15 vs 3 / 378 (n.s.). Plain `se` is genuine in 87 % of the training input, plain
`te` / `ne` are errors in 81 % / 87 %. Reading: the model can use the sentence for a two-letter
word; where always replacing is right four times out of five it learned the default instead
(one epoch, 428 / 168 counter-examples). Not tested: a lower error share for `te` / `ne`,
more epochs, 7B, more seeds.
H3 on curated with ft3b_sw: misspelled short words wrong 18.2 % vs long 40.0 % (OR 0.34).

**Thesis:** §4.3.6 extended (Table "3B ... trained without and with errors", figure
`context_use.png`), wording updated in the abstract, 4.2.2, chapters 5 and 6, Appendix F.

## 2026-11-13 – Run 6: the 7B model retrained with errors in one- and two-letter words

**Why.** The H1 verdict rests on the 7B model, and its curated result (0.753) is held down by the
same training-data gap. Run 6 gives the number without the gap and completes the 1.5B / 3B / 7B
series for §4.3.6.

**Run.** Same data as Runs 4 and 5 (`models/ft-data-short`), settings of Run 3 (QLoRA 4-bit,
batch 8 x 4, 1 epoch, seed 0), adapter `models/ft-qwen2.5-7b-short`, label `ft7b_sw`. Pipeline
`E:/tmp/th/run_short7b.sh`: training 11:23-14:19 (174.1 min, 0 skipped batches, final dev loss
0.1236 on the new dev set; old run 0.1148 on the old one), evaluations until 20:59 (about 2.2 h
each). Predictions merged into `docs/results/llm_short/` and `docs/results/llm_short_test/`.
Analysis: `python docs/notes/analysis/short_size.py 7b`.

**Criteria. NOTE on timing:** this log entry was written after the results. What was fixed before
the run, in the working session of 13 Nov (before training started): "the same criteria as for
3B" (Run 5, points 1-5), and the prediction "curated about 0.84-0.85 for the LLM alone, about
0.93 for the hybrid; the model will most likely still replace every te and ne". The numeric limit
for the original test set was not written down beforehand; applying the rule of Runs 4 and 5
(old score minus 2 run-SD) gives 0.9549 - 0.0020 = 0.9529.

Word accuracy (fold mean); in brackets short-word errors repaired:

| system | original synthetic | synthetic + 320 short errors | curated (96 short errors) |
|---|---|---|---|
| editdist (new program run) | 0.9548 | 0.9431 (0) | 0.850 (3) |
| full (rules, new program run) | 0.9601 | 0.9485 (0) | 0.853 (3) |
| ft7b (old data) | 0.9549 | 0.9431 (2) | 0.753 (1) |
| ft7b_sw | 0.9515 | 0.9503 (298) | 0.834 (83) |
| hyb+ft7b | 0.9681 | 0.9563 (2) | 0.846 (3) |
| hyb+ft7b_sw | 0.9658 | 0.9649 (298) | 0.927 (85) |
| full + fixed rule te/ne/qe | 0.9576 | 0.9564 (287) | 0.940 (94) |
| hyb+ft7b (old) + fixed rule | 0.9656 | 0.9642 (287) | 0.933 (94) |

Paired over folds. Curated: ft7b_sw - ft7b +0.081 (p = 0.002); ft7b_sw - full -0.019 (p = 0.011);
ft7b_sw - editdist -0.015 (p = 0.018); ft7b_sw - ft3b_sw -0.001 (p = 0.97); hyb_sw - full +0.074
(p = 0.002), sentence accuracy 0.562 vs 0.268, 356 / 396 errors repaired; hyb+ft7b_sw -
hyb+ft3b_sw -0.001 (p = 0.92). Original synthetic: ft7b_sw - ft7b -0.0034 (p = 0.047); ft7b_sw -
editdist -0.0033 (p = 0.11); hyb_sw - hyb -0.0023 (p = 0.08); hyb_sw - full +0.0056 (p = 0.019);
ft7b_sw - ft3b_sw +0.0039 (p = 0.051). Synthetic + short: ft_sw - ft +0.0073 (p = 0.0006);
ft7b_sw - editdist +0.0072 (p = 0.010); ft7b_sw - full +0.0019 (p = 0.21); hyb_sw - full +0.0164
(p = 0.0002). Retrained hybrid vs old hybrid + fixed rule: +0.0001 (p = 0.83), +0.0006
(p = 0.24), -0.006 (p = 0.51).

**Against the criteria:**
1. Curated gain: MET (83 / 96 short errors, +0.081). Prediction 0.84-0.85 slightly too high (0.834).
2. No loss on the original test set: NOT MET (0.9515 < 0.9529; -0.0034, p = 0.047). Damage on
   correct 1-2 letter words 75 / 7,577 (old 7B: 3), of which 63 are te / ne / qe.
3. test_short: MET (298 / 320 vs 2 / 320).
4. Context use for te / ne / qe: NOT MET. Genuine `te` 37/42 changed, `ne` 20/21, `qe` 6/6 ->
   6 of 69 kept (3B: 2, 1.5B: 1); misspelled repaired 277 / 287. Fisher per word: te p = 0.039
   (not significant after correction for three words), ne 0.33, qe 0.53. Word mode 69 / 69.
   Curated: 11 of 12 genuine `ne` -> `në`.
5. Hybrid above `full` on curated: MET; equal to the context-free comparator.

**Exploratory (as in Run 5):** `se`: 13 / 18 restored vs 3 / 112 genuine changed (p = 2e-11);
`me`: 8 / 15 vs 7 / 378 (p = 3e-9; 3B: 1 / 15 vs 3 / 378). Word mode: 0 for both. So context use
grows with size for the words whose plain form is mostly genuine, not for te / ne / qe.
H3 on curated with ft7b_sw: short 15.3 % wrong vs long 44.1 % (OR 0.23).

**Reading for H1.** With the training-data gap closed the 7B LLM alone is still below edit
distance on the curated set (-0.015, p = 0.018; main study -0.095) and no longer level with it
on the original synthetic set (-0.0033, n.s.). On curated, model size gives nothing beyond 3B
(0.817 / 0.835 / 0.834). The three retrained hybrids are indistinguishable on curated
(0.923 / 0.928 / 0.927). Verdict on H1 unchanged.

**Thesis:** §4.3.6 extended (7B table, third panel in `context_use.png`), wording updated in
the abstract, 4.2.2, chapters 5 and 6.

