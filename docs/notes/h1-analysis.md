# Why H1 failed (1.5B) — and does scale fix it? (answer: §9)

**H1:** *if fine-tuned LLMs are applied, overall spelling-correction accuracy improves
significantly compared with edit-distance-based models.*

Raw material: `docs/results/llm_study/*/h1_error_anatomy.txt` (regenerate with
`python -m alb_autocorrect.eval.h1_analysis --predictions .../predictions.csv --systems ...`).
All numbers are for the held-out **synthetic** set (1,500 sentences, 27,409 word tokens,
2,000 injected errors) unless a "curated" figure is quoted.

## 1. The result being explained

Qwen2.5-1.5B + LoRA, one epoch, sentence mode (`ft1.5b_sentence`):

| | word acc | corr. precision | det. recall | corr. accuracy |
|---|---|---|---|---|
| edit distance | 0.9545 | 0.726 | 0.591 | 0.572 |
| rules (`full`) | 0.9601 | 0.766 | 0.641 | 0.616 |
| **fine-tuned 1.5B** | **0.9306** | **0.406** | **0.714** | **0.456** |

Significantly worse than edit distance on word accuracy (−0.024, p = 0.0001) and precision;
better only on detection recall.

## 2. Outcome anatomy (every token falls in exactly one cell)

| system | correct, untouched | fixed | **missed** | **mis-corrected** | **damaged** |
|---|---|---|---|---|---|
| edit distance | 25,019 | 1,143 | 818 | 39 | 390 |
| rules (`full`) | 25,084 | 1,231 | 720 | 49 | 325 |
| fine-tuned 1.5B, sentence | 24,595 | 910 | 573 | 517 | **814** |
| fine-tuned 1.5B, word | 23,763 | 1,023 | 332 | 645 | **1,646** |
| prompt-only 1.5B | 22,183 | 162 | 1,323 | 515 | 3,226 |

Reading it:

- **The rules almost never make a wrong guess on a real error** (39–49 mis-corrections);
  their errors are *misses* (they stay silent) — a safe failure. The LLM turns 517 of its
  attempts into *wrong* words.
- **Damage:** the LLM breaks 3.2 % of the words that were already correct (rules 1.3–1.5 %).
  Those 814 damaged words are **61 % of all its wrong changes**; it is mainly a
  *false-alarm* problem, not a failure to find the right fix.
- Fix rate on misspelled tokens: LLM 45.5 %, rules 57–62 %.

Both halves of precision (false alarms and failed fixes) are worse than the rules, and
recall of *attempts* is higher — the model is more willing to edit, and edits more wrongly.

## 3. Cause 1 – no "is this a real word?" check

Damage rate on already-correct words, by how frequent the word is in the lexicon:

| word class | tokens | LLM damage | rules damage |
|---|---|---|---|
| frequent (>= 200 occurrences) | 21,101 | **2.2 %** | 0.3 % |
| rare (< 200) | 2,113 | **9.7 %** | 1.2 % |
| not in lexicon (names, foreign words) | 4,195 | 5.3 % | 6.0–7.7 % |

The rules protect every lexicon word by construction (a known word is never touched). The
LLM must *recall* from its weights whether `përballen` is valid; for rare words it
"normalises" them toward a pattern it prefers (`përballen -> përballën`, `biznese ->
biznesë`, `fansave -> fanave`). Even frequent words are broken 7x as often as by the rules.
Damage is mostly small edits: 41 % one-letter changes, 31 % moved/added diacritics, 18 %
two-letter changes. Capitalised words (names) are damaged slightly more (4.3 % vs 3.0 %).
Only 60 % of error-free sentences come back untouched (rules: 79–81 %).

## 4. Cause 2 – it fixes fewer errors of every kind

Share of misspelled tokens restored, by injected error type:

| error type (n) | edit distance | rules | **fine-tuned 1.5B** |
|---|---|---|---|
| diacritic dropped (626) | 83.7 % | 83.7 % | **66.9 %** |
| substitution / keyboard (657) | 50.8 % | 58.4 % | **32.4 %** |
| deletion (301) | 23.3 % | 28.2 % | 26.6 % |
| insertion (268) | 50.4 % | 54.5 % | 48.5 % |
| transposition (148) | 54.1 % | 62.2 % | 45.9 % |

Even on the error the model was *most* trained on (missing ë/ç, 55 % of the training errors)
it is 17 points behind a rule that simply tries the accented variants and checks the
lexicon. By frequency band, the LLM restores 51 % of errors in frequent words and only 24 %
in rare ones (rules: 66 % and 77 %) — again lexical knowledge, not "language
understanding".

## 5. What the LLM does better

- **Words outside the lexicon:** rules fix 0 % of misspelled names / rare strings (they
  refuse to guess); the LLM fixes 18 %.
- **Complementarity:** LLM-only fixes 297 errors the rules miss; rules-only fix 618 the LLM
  misses; an oracle choosing the better of the two would restore **76.4 %** of errors (rules
  alone 61.6 %).
- **Rules -> LLM cascade** (`full+ft1.5b`): fixes 74.0 % of errors (best of all) but damages
  4.1 % of correct words (precision 0.53).
- **Offline hybrid with a lexicon gate** (accept an LLM edit only if it lands on a lexicon
  word; computed from saved outputs): rules + gated LLM reaches word accuracy **0.9610**
  vs 0.9601 for the rules alone, with detection recall 0.80 and correction accuracy 0.74
  (rules: 0.64 / 0.62) at lower precision (0.69 vs 0.77). The difference in word accuracy is
  tiny; the gain is recall.

### Formal test of the hybrid (`hyb+ft1.5b`, post-hoc)

`hyb+ft1.5b` = the rule output, plus the LLM's edit wherever the rules left a word alone
*and* the new word is in the lexicon. It is derived offline from the saved outputs and was
defined after looking at the 1.5B results (post-hoc); it is pre-specified for the 3B/7B runs.
Paired over the 5 folds:

| comparison | metric | difference | p | d |
|---|---|---|---|---|
| hybrid vs **edit distance**, synthetic | word accuracy | +0.0064 | 0.002 | 3.2 |
| | correction accuracy | +0.169 | < 0.001 | 9.1 |
| | correction F1 | +0.073 | 0.0001 | 6.8 |
| | correction precision | -0.041 | 0.007 | -2.3 |
| hybrid vs **rules (`full`)**, synthetic | word accuracy | +0.0009 | 0.37 (n.s.) | 0.45 |
| | correction F1 | +0.030 | 0.004 | 2.7 |
| hybrid vs edit distance, curated | word accuracy | -0.0022 | 0.68 (n.s.) | -0.2 |

So H1 holds in the *hybrid* sense (rules + fine-tuned LLM beat plain edit distance on
synthetic data, mostly through recall) but not for the fine-tuned LLM *alone*.

## 6. Is the comparison unfair to the LLM?

- **Favourable to the rules:** the test sentences come from the same Wikipedia dump as the
  rule lexicon (84.7 % of test tokens are lexicon words); the synthetic errors come from
  the generator the rules were developed against. *Not* a test-leakage problem (the lexicon
  keeps only the 60 k most frequent words, so no test word is in it only because of the
  test sentences).
- **Unfavourable to the LLM:** one epoch, LoRA r = 16, a 1.5 B model whose zero-shot
  Albanian is poor (word accuracy 0.815 prompt-only, i.e. worse than no correction),
  one training run. Training loss was still falling (dev loss 0.248 -> 0.147; only 0.0001
  gain over the last 250 steps, so it had largely converged *for this capacity*).
- **Out-of-distribution check:** on the hand-written 112 pairs the ordering is the same
  (fine-tuned 0.731 vs rules 0.851 word accuracy; damage 5.3 % vs 1.0 %), so it is not just
  an artefact of the synthetic generator.

## 7. Diagnosis

H1 fails for the 1.5B model because **(a) it rewrites correct words** (no lexical
verification, 61 % of its wrong changes) and **(b) it restores fewer errors than a lexicon
lookup, for every error type**, because a 1.5B model has not memorised the Albanian
vocabulary well enough to tell valid rare words from misspellings. Its genuine advantage is
recall on words the lexicon lacks.

Predictions to test with larger models (same data, prompts, schedule):

1. Damage rate falls with scale (more vocabulary knowledge) — if it drops below ~1.5 %
   and fix rate rises above ~60 %, H1 passes.
2. Diacritic restoration (the biggest class) should improve most.
3. Gap to the rules on rare words narrows but does not close (the lexicon is exact).

## 8. Scaling: Qwen2.5-3B (QLoRA, same data / prompts / schedule)

Synthetic test set, sentence mode:

| | 1.5B (bf16 LoRA) | **3B (4-bit QLoRA)** | edit distance | rules (`full`) |
|---|---|---|---|---|
| word accuracy | 0.9306 | **0.9494** | 0.9545 | 0.9601 |
| correction precision | 0.406 | **0.565** | 0.727 | 0.766 |
| detection recall | 0.714 | 0.679 | 0.591 | 0.641 |
| misspelled words restored (fix %) | 45.5 | **48.4** | 57.1 | 61.6 |
| correct words broken (damage %) | 3.20 | **1.40** | 1.53 | 1.28 |
| error-free sentences left intact | 60 % | **82 %** | 79 % | 81 % |
| final dev loss | 0.1466 | 0.1361 | | |

What changed with scale:

- **The damage problem is gone.** Breakage of correct words fell from 3.2 % to 1.4 % —
  the level of the rule systems — and 82 % of error-free sentences now come back
  untouched. By word class: frequent words 2.2 % -> 0.8 %, rare 9.7 % -> 4.7 %, outside
  the lexicon 5.3 % -> 2.8 %.
- **The recall problem is not.** The share of misspelled words restored only rose from
  45.5 % to 48.4 %, still 9-13 points below a lexicon lookup, and for every error type the
  3B model is still behind the rules (diacritics 68.8 % vs 83.7 %, substitutions 37.6 %
  vs 58.4 %, transpositions 43.9 % vs 62.2 %).
- **Paired tests (5 folds, synthetic):** 3B vs 1.5B word accuracy +0.0188 (p = 0.0001),
  correction F1 +0.093 (p = 0.0009). 3B alone vs **edit distance**: word accuracy
  **-0.0051 (p = 0.035)** — still significantly *below* it, but the gap shrank five-fold
  (1.5B: -0.0239). vs the rules: -0.0107 (p = 0.005).
- **So H1 is still not supported for the LLM alone at 3B, but it is now close**, and the
  remaining difference comes from recall, not from rewriting correct text.
- **The hybrid passes.** `hyb+ft3b` (rules + lexicon-gated LLM edits): word accuracy
  **0.9669**, +0.0124 over edit distance (p = 0.0005) and +0.0068 over the full rule
  system (p = 0.0015); correction F1 +0.109 / +0.066. The rules -> LLM cascade
  `full+ft3b` restores 76.3 % of errors (highest recall yet) with word accuracy 0.9613.
- **Curated set (out-of-distribution, n = 112):** the 3B model is only slightly better than
  the 1.5B (0.743 vs 0.731, n.s.) and remains 0.105 below edit distance (p = 0.002);
  damage 3.1 % vs the rules' 1.0 %. Error *density* does not explain this (the LLM's fix
  rate is ~45 % at every density in both sets), so it reflects the shift from Wikipedia
  vocabulary to everyday sentences, which the fine-tuning data did not cover. The
  hybrid ties the rules there (p = 0.11).
- **H2 at 3B:** sentence beats isolated word on synthetic (+0.0112 word accuracy,
  p = 0.001); on curated the difference is -0.021 (n.s.), i.e. no evidence either way.

Interpretation: scale buys *caution* (knowing when not to edit) faster than it buys
*knowledge* (what the right word is). The remaining recall gap is lexical: rules look the
candidate up in a 60 k-word list; the LLM must recall the exact Albanian spelling.

## 9. Scaling: Qwen2.5-7B (QLoRA, same data / prompts / schedule)

Pre-registered before the run (experiment-log, Run 3): H1 for the LLM alone passes if
`ft7b_sentence` word accuracy > edit distance with paired p < 0.05; the hybrid is expected to
keep passing. Training: 178.6 min, 0 skipped batches, final dev loss 0.1148.

### 9.1 Result (synthetic test set, sentence mode)

| | 1.5B | 3B | **7B** | edit distance | rules (`full`) |
|---|---|---|---|---|---|
| word accuracy | 0.9306 | 0.9494 | **0.9549** | 0.9545 | 0.9601 |
| correction precision | 0.406 | 0.565 | **0.610** | 0.727 | 0.766 |
| detection recall | 0.714 | 0.679 | **0.726** | 0.591 | 0.641 |
| misspelled words restored (fix %) | 45.5 | 48.4 | **54.7** | 57.1 | 61.6 |
| correct words broken (damage %) | 3.20 | 1.40 | **1.29** | 1.53 | 1.28 |
| error-free sentences left intact | 60 % | 82 % | **82 %** | 79 % | 81 % |
| final dev loss | 0.1466 | 0.1361 | 0.1148 | | |

Paired tests over the 5 folds:

| comparison | word accuracy | p | correction F1 |
|---|---|---|---|
| 7B vs **edit distance** | **+0.0004** | **0.78 (n.s.)** | -0.064 (p = 0.025) |
| 7B vs rules | -0.0052 | 0.010 | -0.107 (p = 0.003) |
| 7B vs 3B | +0.0055 | 0.047 | +0.054 (p = 0.045) |
| `hyb+ft7b` vs **edit distance** | **+0.0136** | **0.0009** | +0.116 (p = 0.0002) |
| `hyb+ft7b` vs rules | +0.0080 | 0.0017 | +0.073 (p = 0.0005) |
| `full+ft7b` (cascade) vs rules | +0.0034 | 0.041 | +0.039 (p = 0.008) |

**Verdict against the pre-registered criterion.** H1 for the fine-tuned LLM *alone* is **not
supported** (it needs a significant *win*; we got a *tie*): the 7B model reaches accuracy parity
with plain edit distance (0.9549 vs 0.9545) but is still significantly worse on correction
precision (-0.116) and correction F1 (-0.064), and is below the full rule system. H1 for the
**hybrid is supported**, and the margin grew with scale (+0.0064 -> +0.0124 -> +0.0136).

### 9.2 What scale did, across 1.5B -> 3B -> 7B

- **Damage:** 3.20 % -> 1.40 % -> 1.29 %. The "rewrites correct words" problem was solved at 3B;
  7B adds little (frequent words 0.8 % -> 0.7 %, rare 4.7 % -> 3.9 %). It is now on par with the
  rules (1.28 %) and *below* edit distance (1.53 %).
- **Recall of fixes:** 45.5 % -> 48.4 % -> 54.7 %. This is where 7B helps: +6.3 points over 3B
  (3B added only +2.9 over 1.5B). Per-type gains over 3B: substitutions 37.6 -> 44.6 %,
  insertions 48.5 -> 60.8 %, transpositions 43.9 -> 52.7 %, diacritics 68.8 -> 73.3 %.
- **Still behind a lexicon lookup on most types:** diacritic 73.3 % vs 83.7 % (rules),
  substitution 44.6 vs 58.4, transposition 52.7 vs 62.2; the LLM is ahead on deletion
  (33.6 vs 28.2) and insertion (60.8 vs 54.5). On rare words it restores 33 % vs the rules' 77 %;
  on frequent words 61 % vs 66 %.
- **Extrapolation, with care:** the gap to the rules in fix rate shrank 16 -> 13 -> 7 points. A
  model beyond 7B (or longer training) may close it, but we have three points on one data set and
  a single seed; this is an observation, not a law.

### 9.3 Why the LLM alone still does not *beat* edit distance

Edit distance and the 7B model make opposite kinds of mistakes (2,000 injected errors,
27,409 tokens):

| | fixed | missed | wrongly corrected | damaged |
|---|---|---|---|---|
| edit distance | 1,143 | 818 | 39 | 390 |
| rules | 1,231 | 720 | 49 | 325 |
| **ft7b sentence** | 1,094 | 544 | 362 | 329 |

The 7B model *misses* fewer errors (544 vs 818) but turns 362 of its attempts into a wrong word
(edit distance: 39). Of its 691 wrong changes, 329 are damage and 362 are wrong guesses; that
offsets the extra detections, and word accuracy nets out equal. The cost shows up in
*precision* (0.61 vs 0.73): when the LLM changes a word it is right 61 % of the time; the
lexicon-based systems are right 73-77 %.

The root cause is the same as at 1.5B: no hard "this string is a real word" constraint. Evidence
is the lexicon-gate experiment (post-hoc; section 5 of `h1_error_anatomy.txt`): keeping only
those 7B edits whose output is a lexicon word lifts the LLM *alone* to word accuracy **0.9602**
and correction precision 0.806 (above the rules' 0.767), at a cost of recall (0.58).
Combining with the rules (hybrid) gives 0.9681. So precision is largely a *verification*
problem, which a 60k-word lookup solves cheaply, rather than a *knowledge* problem that more
parameters must solve.

### 9.4 H2 and H3 at 7B

- **H2 (sentence > isolated word): supported on synthetic, again.** Word accuracy +0.0130
  (p = 0.0004), correction F1 +0.055 (p = 0.0006); the effect is a little larger than at 3B
  (+0.0112). The isolated-word model has the *higher* fix rate (56.2 % vs 54.7 %) but damages
  twice as many correct words (2.83 % vs 1.29 %): without a sentence the model cannot tell a
  misspelling from a valid rare word. On the curated set the difference is -0.010 (n.s., n = 112):
  no evidence either way.
- **H3 (shorter words are corrected wrongly more often): not supported on synthetic.** For
  misspelled tokens, miscorrection is *lower* for short words (28.8 %) than long (51.2 %);
  OR 0.39. Damage to correct words is also lower for short words (0.5 % vs 2.1 %). The same
  pattern holds at 3B (33.0 % vs 58.2 %), so it is not a scale artefact. On the curated set the
  direction reverses for misspelled words (short 63.1 % vs long 45.5 %, OR 2.04, p = 0.0005;
  Spearman rho = -0.25), but not for changed or already-correct words. A plausible (untested)
  explanation for the disagreement is error mix: the synthetic generator injects mostly
  single-character noise, for which short words have few plausible neighbours, while real
  everyday errors in short words are more ambiguous. Word length is confounded with error type;
  the thesis should state this as a limitation.

### 9.5 Answer: does H1 pass at 7B?

| formulation | 1.5B | 3B | 7B |
|---|---|---|---|
| fine-tuned LLM alone > edit distance (pre-registered) | no (-0.024, p = 0.0001) | no (-0.005, p = 0.035) | **no, a tie (+0.0004, p = 0.78)** |
| fine-tuned LLM alone > rules | no | no | no (-0.005, p = 0.010) |
| hybrid (rules + lexicon-gated LLM) > edit distance | yes (+0.006) | yes (+0.012) | **yes (+0.014, p = 0.0009)** |
| any formulation, curated set (n = 112) | no | no | no (LLM alone -0.095; hybrid ties) |

So H1 as written ("fine-tuned LLMs improve accuracy compared with edit-distance models") is
**partly supported**: scaling from 1.5B to 7B takes the LLM from clearly worse to equal on word
accuracy, and an LLM *combined* with a lexicon check is significantly better; but a stand-alone
fine-tuned LLM does not beat the edit-distance baseline, and does not on the
out-of-distribution everyday-sentence set at any size.

### 9.6 Threats and caveats specific to this result

- The hybrid was defined *after* seeing the 1.5B results (post-hoc) and applied unchanged at
  3B and 7B; the stand-alone verdict does not depend on it.
- One training run per size (no seed repeats), one epoch; the 5 folds are test-set partitions, not
  independent training runs, so the p-values test generalisation over sentences, not over runs.
- The rules share the Wikipedia lexicon with the test sentences, which favours them (the lexicon
  holds only the 60k most frequent words, so there is no test-set leak).
- 3B and 7B are trained and evaluated with a 4-bit base model, the 1.5B with bf16: a small,
  uncontrolled difference between sizes.
- The curated set has only 112 pairs.
