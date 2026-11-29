# 4. Implementation and Results

This chapter describes the system as it was built (§4.1), the experimental set-up and the cost of training and running the models (§4.2), and the results for the three hypotheses together with the supporting analyses (§4.3).

## 4.1. System Architecture of the Hybrid Model

### 4.1.1. Overview

The system has two arms that read the same text ([#fig:arch]). The **rule-based arm** runs on an ordinary processor and needs only the 60,000-word lexicon. The **LLM arm** is a Qwen2.5 model with a LoRA or QLoRA adapter and needs a graphics card. Their outputs can be used alone, chained, or merged by the lexicon gate described in §3.2.4.

![Architecture of the system: the rule-based arm, the LLM arm and their combination.](architecture.png){#fig:arch width=540}

Both arms obey one contract: the output has exactly as many words as the input, in the same order. This contract is what allows the outputs of different systems to be merged word by word in the hybrid and compared word by word in the evaluation. The rule-based arm satisfies it by construction, because it replaces words one at a time. The LLM arm satisfies it through the fallback rule of §3.2.3, which discards any output with a different number of words.

### 4.1.2. Software components

The software is a single Python package, `alb-autocorrect`, released under the MIT licence. [#tab:modules] lists its parts. The package is organised so that the heavy dependencies are optional: installing the package alone gives the rule-based corrector, which depends on one small library; the evaluation framework and the fine-tuning code are installed as extras and are imported only when they are used.

Table: Components of the software. {#tab:modules}
widths: 30,70
| Component | Responsibility |
| `normalize`, `tokenize` | Unicode normalisation, spacing and quotes; tokenisation into words, numbers and punctuation |
| `lexicon` | loading the frequency lexicon; lookup of words and counts |
| `channel` | weighted Damerau–Levenshtein distance and the error model |
| `candidates` | candidate generation: diacritic variants, edit distance 1 and 2, morphological variants |
| `morphology` | rule-based analysis and generation of Albanian inflected forms |
| `ranker`, `corrector` | noisy-channel scoring, conservative selection, the correction pipeline |
| `finetune` | construction of the training data, the two prompts, LoRA / QLoRA training, batched inference |
| `eval` | error injection, metrics, folds, statistical tests, plots; the LLM study, the outcome analysis and the word-length analysis |
| `tools` | building a lexicon from a corpus or a dictionary |
| `cli` | the command-line interface |

The rule-based corrector is used from Python or from the command line:

```
>>> from alb_autocorrect import correct
>>> correct("Pershendetje, si je?")
'Përshëndetje, si je?'

$ alb-autocorrect "une jam ne shtepi"
unë jam ne shtëpi
```

The experiments are driven by three further commands, which build the fine-tuning data, train an adapter and evaluate a model against all other systems:

```
$ alb-autocorrect make-ft-data
$ alb-autocorrect finetune --base-model Qwen/Qwen2.5-7B-Instruct --load-in-4bit \
      --batch-size 8 --grad-accum 4 --out-dir models/ft-qwen2.5-7b
$ alb-autocorrect llm-study --test models/ft-data/test.jsonl \
      --curated docs/results/pairs_curated.csv --merge --label ft7b \
      --base-model Qwen/Qwen2.5-7B-Instruct --load-in-4bit \
      --adapter models/ft-qwen2.5-7b --out docs/results/llm_study
```

### 4.1.3. The evaluation pipeline

The evaluation is organised around a table of stored predictions. For each test set there is one file with one row per sentence and one column per system: the correct sentence, the noisy sentence, and the output of every system. Evaluating a new model adds columns to this file and leaves the others untouched. All scores, statistical tests, analyses and figures are then computed from the file. This design has three advantages. Every system is guaranteed to have seen identical input. A new model never requires the earlier, expensive runs to be repeated. And every number in this chapter can be recomputed, and checked, on a computer without a graphics card. The software is covered by 53 automated tests.

## 4.2. Experimental Setup and Testing Procedures

### 4.2.1. Procedure

The experiments were carried out in the following order.

1. The frequency lexicon was built from the corpora (§3.1.2).
2. The training, development and test sets were generated once, with fixed random seeds (§3.1.4).
3. The rule-based conditions (`none`, `editdist`, `full`) were run on both test sets.
4. For each of the three model sizes, the unmodified model was evaluated in sentence mode and in word mode (the prompt-only conditions).
5. For each size, an adapter was trained for one epoch and the fine-tuned model was evaluated in sentence mode, in word mode and in the cascade after the rules.
6. The hybrids were computed from the stored outputs.
7. All metrics were computed per fold, and the paired tests, the outcome analysis and the word-length analysis were run.

The models were trained in order of size. The results of each size were analysed before the next was trained, and the criteria for the 7B model were fixed in advance (§3.3.4).

### 4.2.2. Training runs

[#tab:training] summarises the three fine-tuning runs and [#fig:loss] shows their loss curves. Each run performed 1,750 optimiser steps over the same 55,997 examples. The loss on the development set falls steadily and has flattened by the end of the epoch for all three models; the larger the model, the lower the loss it reaches (0.147, 0.136 and 0.115). No batch had to be skipped for lack of memory. Two further runs of the 1.5B model with other random seeds, of 51 and 48 minutes, are reported in §4.3.5, and one run of each of the three models on extended training data, of 49, 112 and 174 minutes, in §4.3.6.

Table: The three fine-tuning runs. {#tab:training}
widths: 22,16,16,15,15,16
| Model | Method | Trainable parameters | Training time | Throughput (tokens/s) | Final development loss |
| Qwen2.5-1.5B | LoRA, bfloat16 | 18.5 M | 50 min | 1,650 | 0.1466 |
| Qwen2.5-3B | QLoRA, 4-bit | 29.9 M | 93 min | 950 | 0.1361 |
| Qwen2.5-7B | QLoRA, 4-bit | 40.4 M | 179 min | 460 | 0.1148 |

![Training loss (left) and development loss (right) of the three fine-tuning runs.](training_loss.png){#fig:loss width=600}

### 4.2.3. Fitting the training into 8 GB

Training a language model on a graphics card with 8 GB of memory required two measures beyond LoRA itself, and the experience is worth recording for others who work on consumer hardware.

The first attempt to train the 1.5B model processed only about 400 tokens per second. The cause was the size of the output layer. Qwen's vocabulary has about 152,000 entries, so the scores the model computes for the next token (one value per vocabulary entry, for every position of every sequence in the batch) occupy several gigabytes. Together with the intermediate values kept for back-propagation this exceeded the memory of the card. On Windows the graphics driver does not report an error in this situation; it silently moves part of the data to the main memory of the computer, and training continues at a fraction of its normal speed.

Two changes solved the problem. The output layer is applied only at the positions of the answer, the only positions that contribute to the loss (§3.2.3), which reduces the number of score vectors to a fraction. And *gradient checkpointing* is enabled, which recomputes intermediate values during back-propagation instead of storing them. Throughput rose fourfold to about 1,650 tokens per second, and the same two measures, combined with 4-bit quantisation, made it possible to train the 7B model within 8 GB.

### 4.2.4. Cost of running the systems

[#tab:speed] compares the cost of the systems at inference time on the same 96 test sentences. The rule-based corrector needs about 55 milliseconds per sentence on one processor core and no special hardware. The fine-tuned LLMs need a graphics card; when sentences are processed in batches of 32 they take 0.1 to 0.3 seconds per sentence, but when sentences arrive one at a time, as they would in an interactive application, they take 2 to 6.5 seconds each. The 3B model is no faster than the 7B model here because both run in 4-bit precision, which saves memory at the price of speed.

Table: Cost of inference (96 test sentences, 1,769 words; author's measurement). {#tab:speed}
widths: 24,18,19,20,19
| System | Hardware | Per sentence, batch of 32 | Per sentence, one at a time | Peak graphics memory |
| `editdist` | processor | 59 ms | 59 ms | – |
| `full` (rules) | processor | 53 ms | 53 ms | – |
| `ft1.5b` | graphics card, bfloat16 | 94 ms | 2.1 s | 3.3 GB |
| `ft3b` | graphics card, 4-bit | 275 ms | 6.5 s | 2.8 GB |
| `ft7b` | graphics card, 4-bit | 261 ms | 5.6 s | 6.7 GB |

## 4.3. Results and Comparative Analysis

### 4.3.1. Overview

[#tab:synth] gives the results of all main systems on the synthetic test set and [#tab:curated] on the curated set; [#fig:twosets] shows the word accuracy of the main systems on both. All values are means over the five folds.

Table: Results on the synthetic test set (1,500 sentences, 2,000 errors). {#tab:synth}
widths: 24,10,10,11,11,11,11,12
| System | Word acc. | Sent. acc. | Detect. F1 | Corr. recall | Corr. precision | Corr. F1 | Fix % / damage % |
| `none` | 0.9271 | 0.306 | – | – | – | – | – |
| `editdist` | 0.9545 | 0.458 | 0.661 | 0.572 | 0.726 | 0.640 | 57.1 / 1.53 |
| `full` (rules) | 0.9601 | 0.500 | 0.710 | 0.616 | 0.766 | 0.682 | 61.6 / 1.28 |
| `zs1.5b` sentence | 0.8152 | 0.125 | 0.228 | 0.080 | 0.041 | 0.055 | 8.1 / 12.70 |
| `zs3b` sentence | 0.8601 | 0.117 | 0.269 | 0.087 | 0.066 | 0.075 | 8.7 / 7.90 |
| `zs7b` sentence | 0.8922 | 0.116 | 0.376 | 0.148 | 0.148 | 0.147 | 14.8 / 4.92 |
| `ft1.5b` sentence | 0.9306 | 0.303 | 0.672 | 0.456 | 0.406 | 0.429 | 45.5 / 3.20 |
| `ft3b` sentence | 0.9494 | 0.423 | 0.731 | 0.485 | 0.565 | 0.522 | 48.4 / 1.40 |
| `ft7b` sentence | 0.9549 | 0.461 | 0.767 | 0.545 | 0.610 | 0.575 | 54.7 / 1.29 |
| `ft1.5b` word | 0.9043 | 0.217 | 0.627 | 0.512 | 0.308 | 0.385 | 51.1 / 6.48 |
| `ft3b` word | 0.9383 | 0.363 | 0.716 | 0.530 | 0.463 | 0.494 | 53.0 / 2.96 |
| `ft7b` word | 0.9419 | 0.371 | 0.739 | 0.561 | 0.485 | 0.520 | 56.2 / 2.83 |
| `full+ft7b` (cascade) | 0.9635 | 0.539 | 0.815 | 0.782 | 0.670 | 0.722 | 78.3 / 2.23 |
| `hyb+ft1.5b` (post hoc) | 0.9610 | 0.508 | 0.772 | 0.741 | 0.686 | 0.712 | 74.1 / 2.17 |
| `hyb+ft3b` (post hoc) | 0.9669 | 0.563 | 0.799 | 0.753 | 0.744 | 0.748 | 75.3 / 1.63 |
| `hyb+ft7b` (post hoc) | 0.9681 | 0.581 | 0.813 | 0.770 | 0.743 | 0.756 | 77.0 / 1.63 |

![Word accuracy of the main systems on the two test sets (error bars: standard deviation over the five folds).](two_sets.png){#fig:twosets width=600}

Table: Results on the curated test set (112 sentence pairs, 396 errors). {#tab:curated}
widths: 24,11,11,12,13,13,16
| System | Word acc. | Sent. acc. | Corr. recall | Corr. precision | Corr. F1 | Fix % / damage % |
| `none` | 0.562 | 0.000 | – | – | – | – |
| `editdist` | 0.848 | 0.241 | 0.665 | 0.949 | 0.782 | 66.7 / 0.98 |
| `full` (rules) | 0.851 | 0.268 | 0.670 | 0.949 | 0.785 | 67.2 / 0.98 |
| `zs7b` sentence | 0.635 | 0.036 | 0.306 | 0.480 | 0.372 | 30.6 / 10.74 |
| `ft1.5b` sentence | 0.731 | 0.044 | 0.455 | 0.681 | 0.544 | 45.5 / 5.27 |
| `ft3b` sentence | 0.743 | 0.062 | 0.455 | 0.763 | 0.568 | 45.5 / 3.12 |
| `ft7b` sentence | 0.753 | 0.098 | 0.466 | 0.806 | 0.590 | 46.7 / 2.34 |
| `ft7b` word | 0.763 | 0.098 | 0.510 | 0.754 | 0.607 | 51.0 / 3.91 |
| `full+ft7b` (cascade) | 0.847 | 0.277 | 0.680 | 0.895 | 0.773 | 68.2 / 2.34 |
| `hyb+ft7b` (post hoc) | 0.846 | 0.260 | 0.685 | 0.901 | 0.778 | 68.7 / 2.93 |

Four observations can be made before the hypotheses are examined one by one.

- **The rule-based systems are strong.** The full rule-based corrector raises word accuracy on the synthetic set from 0.927 to 0.960 and makes half of all sentences completely correct; on the curated set it raises word accuracy from 0.562 to 0.851. Its corrections are precise: 77 % of its changes on the synthetic set and 95 % on the curated set are right.
- **Prompting alone does not work.** Without fine-tuning, all three LLMs make the text *worse* than it was: their word accuracy on the synthetic set is below that of doing nothing.
- **Fine-tuning and size both help the LLM.** The fine-tuned models improve steadily with size, from 0.931 to 0.955, and the largest reaches the level of the edit-distance baseline.
- **The combinations are best on synthetic data.** The lexicon-gated hybrid reaches 0.968 and corrects 58 % of all sentences completely. On the curated set no system of the main study exceeds the rules; §4.3.6 shows that this changes when the training data include errors in very short words.

**Discarded outputs.** [#tab:fallback] shows how often an LLM output had to be discarded because it did not have the same number of words as the input. The unmodified models fail this basic requirement for 12 % to 38 % of the sentences: they add explanations, translate, or merge and split words. After fine-tuning the problem almost disappears, and it shrinks further with model size, to 9 sentences in 1,500 for the 7B model.

Table: LLM outputs discarded because the number of words changed (sentence mode, 1,500 synthetic sentences). {#tab:fallback}
widths: 34,22,22,22
| Condition | 1.5B | 3B | 7B |
| Prompt only | 566 (37.7 %) | 345 (23.0 %) | 177 (11.8 %) |
| Fine-tuned | 35 (2.3 %) | 20 (1.3 %) | 9 (0.6 %) |

### 4.3.2. H1: fine-tuned LLM versus edit distance

**The main comparison.** [#fig:scaling] and [#tab:h1] show the central result. The word accuracy of the fine-tuned LLM rises with the size of the model. The 1.5B model is significantly worse than the edit-distance baseline (−0.0239). The 3B model is still significantly worse, but the gap is five times smaller (−0.0051). The 7B model is level with the baseline: 0.9549 against 0.9545, a difference of +0.0004 with a 95 % confidence interval from −0.0022 to +0.0023 (*p* = 0.78).

![Left: word accuracy on the synthetic test set against model size (error bars: standard deviation over folds). Right: share of misspelled words restored and share of correct words broken.](scaling.png){#fig:scaling width=600}

Table: H1 across model sizes: differences in word accuracy, paired over the five folds. {#tab:h1}
widths: 37,21,21,21
| Comparison | 1.5B | 3B | 7B |
| Fine-tuned LLM − edit distance (synthetic) | −0.0239 (*p* = 0.0001) | −0.0051 (*p* = 0.035) | +0.0004 (*p* = 0.78) |
| Fine-tuned LLM − rules (synthetic) | −0.0295 (*p* < 0.001) | −0.0107 (*p* = 0.005) | −0.0052 (*p* = 0.010) |
| Hybrid − edit distance (synthetic, post hoc) | +0.0064 (*p* = 0.002) | +0.0124 (*p* = 0.0005) | +0.0136 (*p* = 0.0009) |
| Hybrid − rules (synthetic, post hoc) | +0.0009 (*p* = 0.37) | +0.0068 (*p* = 0.0015) | +0.0080 (*p* = 0.0017) |
| Fine-tuned LLM − edit distance (curated) | −0.117 (*p* = 0.0002) | −0.105 (*p* = 0.002) | −0.095 (*p* = 0.001) |
| Hybrid − edit distance (curated, post hoc) | −0.002 (*p* = 0.68) | −0.005 (*p* = 0.29) | −0.002 (*p* = 0.77) |

Parity in word accuracy does not mean that the two systems behave alike. On the measures that describe the corrections themselves the 7B model and the baseline differ significantly, in opposite directions. The LLM *detects* more errors: its detection F1 is higher by 0.106 (*p* = 0.0008). But its corrections are less *precise*: its correction precision is 0.610 against 0.726 (−0.116, *p* = 0.0005) and its correction F1 is lower by 0.064 (*p* = 0.025). The 7B model also remains below the full rule-based corrector in word accuracy (−0.0052, *p* = 0.010).

On the curated set the result is unambiguous. The fine-tuned LLMs are about 0.10 below the edit-distance baseline at every size, and the improvement from 1.5B to 7B is small (0.731 to 0.753).

**The effect of fine-tuning.** [#tab:ftvszs] separates the contribution of fine-tuning from that of model size. Fine-tuning adds between 0.06 and 0.12 in word accuracy on the synthetic set and between 0.12 and 0.20 on the curated set; every one of these differences is significant (*p* < 0.01). The gain is largest for the smallest model. Fine-tuning changes the behaviour of the model fundamentally: the unmodified 7B model damages 4.9 % of the correct words and fixes 15 % of the errors, the fine-tuned one damages 1.3 % and fixes 55 %.

Table: Effect of fine-tuning: word accuracy of the same model without and with fine-tuning (sentence mode). {#tab:ftvszs}
widths: 22,13,13,13,13,13,13
| Model | Synthetic, prompt only | Synthetic, fine-tuned | Gain | Curated, prompt only | Curated, fine-tuned | Gain |
| 1.5B | 0.815 | 0.931 | +0.115 | 0.527 | 0.731 | +0.204 |
| 3B | 0.860 | 0.949 | +0.089 | 0.558 | 0.743 | +0.185 |
| 7B | 0.892 | 0.955 | +0.063 | 0.635 | 0.753 | +0.119 |

**Why the LLM alone does not win: outcomes.** [#fig:outcomes] and [#tab:outcomes] divide the words of the synthetic test set into the outcomes defined in §3.3.2. They show two separate weaknesses of the LLM and what happens to each as the model grows.

![What each system does with the 2,000 misspelled words (fixed, missed or changed to a wrong word) and how many correct words it breaks.](outcomes.png){#fig:outcomes width=600}

Table: Outcomes per word on the synthetic test set (27,409 words: 25,409 correct, 2,000 misspelled). {#tab:outcomes}
widths: 22,16,12,12,14,12,12
| System | Correct and untouched | Fixed | Missed | Mis-corrected | Damaged | Wrong changes that are damage |
| `editdist` | 25,019 | 1,143 | 818 | 39 | 390 | 91 % |
| `full` (rules) | 25,084 | 1,231 | 720 | 49 | 325 | 87 % |
| `ft1.5b` sentence | 24,595 | 910 | 573 | 517 | 814 | 61 % |
| `ft3b` sentence | 25,054 | 968 | 643 | 389 | 355 | 48 % |
| `ft7b` sentence | 25,080 | 1,094 | 544 | 362 | 329 | 48 % |
| `hyb+ft7b` | 24,995 | 1,541 | 343 | 116 | 414 | 78 % |

*Damage.* The 1.5B model changes 814 words that were correct, 3.2 % of all correct words and more than twice as many as the rules. These damaged words make up 61 % of its wrong changes. With the 3B model the damage falls to 355 words (1.4 %) and with the 7B model to 329 (1.29 %), the same level as the full rule-based corrector (1.28 %) and below the baseline (1.53 %). The first weakness is thus removed by scale, and almost entirely in the step from 1.5B to 3B.

*Wrong guesses.* The rule-based systems rarely turn an error into another wrong word: 39 and 49 times in 2,000. Their typical failure is to *miss* an error, which is a safe failure because the text is no worse than before. The LLMs behave differently. The 7B model misses fewer errors than the baseline (544 against 818), but it turns 362 errors into other wrong words. This second weakness shrinks only slowly with scale (517, 389, 362).

*Fix rate.* The share of errors that are fully repaired rises from 45.5 % to 48.4 % to 54.7 %, but stays below the baseline (57.1 %) and the rules (61.6 %).

**Why the LLM alone does not win: error types and word frequency.** [#fig:errtypes] and [#tab:errtypes2] show the fix rate separately for each type of injected error. For the most frequent real error, the omitted diacritic, the rules restore 84 % and the 7B model 73 %, although more than half of the training errors were of this type. The rules solve this case by looking up which accented variant exists; the model has to recall it. The LLM is ahead of the rules only for insertions and deletions at 7B. The combination of both is far ahead of either for every type.

![Share of misspelled words restored, by type of injected error.](error_types.png){#fig:errtypes width=600}

Table: Share of misspelled words restored (%), by type of injected error (synthetic test set). {#tab:errtypes2}
widths: 26,15,15,15,14,15
| System | Diacritic (626) | Substitution (657) | Transposition (148) | Insertion (268) | Deletion (301) |
| `editdist` | 83.7 | 50.8 | 54.1 | 50.4 | 23.3 |
| `full` (rules) | 83.7 | 58.4 | 62.2 | 54.5 | 28.2 |
| `ft1.5b` sentence | 66.9 | 32.4 | 45.9 | 48.5 | 26.6 |
| `ft3b` sentence | 68.8 | 37.6 | 43.9 | 48.5 | 31.6 |
| `ft7b` sentence | 73.3 | 44.6 | 52.7 | 60.8 | 33.6 |
| `full+ft7b` (cascade) | 93.1 | 76.7 | 81.8 | 77.6 | 50.2 |
| `hyb+ft7b` | 90.9 | 75.5 | 80.4 | 76.1 | 50.8 |

[#tab:rarity] divides the words by their frequency in the lexicon. It shows where each approach is strong. For words that are in the lexicon, frequent or rare, the rules are much better: they almost never damage them (0.3 % and 1.2 %) and they restore two thirds to three quarters of the errors. The LLM handles frequent words reasonably well but is weak on rare ones: the 7B model damages 3.9 % of the correct rare words and restores only 33 % of the misspelled ones. For words *outside* the lexicon (names, foreign words, rare inflected forms) the picture is reversed. The rules can never restore such a word, because the correct form is not among their candidates, and they damage 6 % of the correct ones by “correcting” them to a similar lexicon word. The LLM restores 23 % of the misspelled ones and damages only half as many.

Table: Damage rate and fix rate by frequency of the correct word in the lexicon (synthetic test set). {#tab:rarity}
widths: 22,13,13,13,13,13,13
| System | Frequent words: damage | Frequent: fixed | Rare words (< 200): damage | Rare: fixed | Not in lexicon: damage | Not in lexicon: fixed |
| Number of words / errors | 21,101 | 1,621 | 2,113 | 219 | 4,195 | 160 |
| `editdist` | 0.3 % | 60.0 % | 1.2 % | 77.6 % | 7.7 % | 0 % |
| `full` (rules) | 0.3 % | 65.6 % | 1.2 % | 76.7 % | 6.0 % | 0 % |
| `ft1.5b` sentence | 2.2 % | 51.1 % | 9.7 % | 24.2 % | 5.3 % | 18.1 % |
| `ft3b` sentence | 0.8 % | 54.2 % | 4.7 % | 26.5 % | 2.8 % | 20.0 % |
| `ft7b` sentence | 0.7 % | 60.8 % | 3.9 % | 32.9 % | 3.1 % | 23.1 % |
| `hyb+ft7b` | 0.5 % | 84.2 % | 2.3 % | 80.4 % | 6.5 % | 0 % |

The two tables point to the same explanation. The LLM lacks a reliable test of whether a string is an Albanian word. Where the rules consult the lexicon, the model must rely on what it has absorbed about Albanian spelling, and for rare words that is not enough: it “normalises” valid words towards more familiar patterns (*habitateve* → *habitatëve*) and completes misspelled words to strings that look Albanian but are not words (*kliatike* → *kriatike* instead of *klimatike*).

**Are the failures systematic?** [#tab:agreement] asks whether the three fine-tuned models fail on the same words. For the repairs the answer is largely yes: 678 errors are repaired by all three models, and 700 errors, more than a third, are repaired by none of them, whatever the size. These are the errors that this training recipe does not reach. For the damage the answer is no. Altogether 1,068 different correct words are damaged by at least one of the three models, but only 100 by all three. Most of the damage is therefore not a consistent misconception about particular words but unsystematic noise, which fits the observation that it falls so quickly with model size. The rules and the 7B model also damage different words: 74 words are damaged by both, 251 only by the rules and 255 only by the LLM.

Table: Overlap between the three fine-tuned models (sentence mode, synthetic test set). {#tab:agreement}
widths: 40,20,20,20
| | By all three models | By at least one | By none |
| Errors repaired (of 2,000) | 678 | 1,300 | 700 |
| Correct words damaged (of 25,409) | 100 | 1,068 | 24,341 |

Capitalised words, most of which are names, are harder for every system: the 7B model damages 2.2 % of them against 1.1 % of the lower-case words, and the rules 3.0 % against 1.0 %.

**Does the number of errors in a sentence matter?** A sentence with several errors gives a language model less reliable context. [#fig:density] shows, however, that the share of errors repaired hardly depends on how many errors the sentence contains, for the LLM as for the rules: the 7B model repairs 54–55 % of the errors whether the sentence has one error or four. The right-hand panel shows the consequence for whole sentences. With every additional error the chance that a sentence comes out completely correct falls steeply for the single systems; of the sentences with four or more errors only 8–9 % are fully corrected by the rules or by the LLM, but 30 % by the hybrid.

![Share of errors repaired (left) and share of sentences that are completely correct after correction (right), by the number of misspelled words in the sentence (synthetic test set).](error_density.png){#fig:density width=600}

**The two arms are complementary.** [#tab:compl] compares, error by error, what the fine-tuned LLM and the rule-based corrector repair. At 7B, 734 errors are repaired by both, 497 only by the rules and 360 only by the LLM. A system that always chose the better of the two outputs would repair 79.5 % of the errors, compared with 61.6 % for the rules and 54.7 % for the LLM. The errors that only the LLM repairs are of the kinds the rules cannot reach: short words, words outside the lexicon and errors that need the sentence to be resolved.

Table: Errors repaired by the fine-tuned LLM and by the rules (2,000 errors, synthetic test set). {#tab:compl}
widths: 20,16,16,16,16,16
| Model | Both | Only the LLM | Only the rules | Neither | Either (upper bound) |
| 1.5B | 613 | 297 | 618 | 472 | 76.4 % |
| 3B | 650 | 318 | 581 | 451 | 77.5 % |
| 7B | 734 | 360 | 497 | 409 | 79.5 % |

**The lexicon gate and the hybrid.** If the weakness of the LLM is verification, a lexicon lookup should remove much of it. This was tested in two steps. First, the output of the LLM alone was filtered: an edit was kept only if the new word is in the lexicon. For the 7B model this raises correction precision from 0.610 to 0.806, above that of the rules (0.766), and word accuracy from 0.9549 to 0.9602, at the price of a lower detection recall (0.58). Second, the gated edits were added to the output of the rules, which gives the hybrid of §3.2.4. The hybrid reaches a word accuracy of 0.9681 with the 7B model. It is significantly better than the edit-distance baseline (+0.0136, 95 % confidence interval +0.0107 to +0.0162, *p* = 0.0009) and than the full rule-based corrector (+0.0080, *p* = 0.0017); its correction F1 exceeds that of the baseline by 0.116 and its sentence accuracy by 0.123. The margin over the baseline grows with the size of the model: +0.0064, +0.0124, +0.0136. As [#tab:outcomes] shows, the hybrid repairs 1,541 of the 2,000 errors, 310 more than the rules, while damaging 89 more correct words.

The gate has two costs, both visible in [#tab:rarity]. It cannot accept a correct LLM edit whose result is not in the lexicon, so the hybrid, like the rules, repairs no word outside the lexicon. And it accepts a wrong LLM edit whenever the result happens to be a real word.

**Can morphology make the gate less strict?** The first cost suggests a refinement: accept an LLM edit also when the new word is not in the lexicon but is a regular inflection of a lexicon word, as recognised by the morphological component of §3.2.2. This variant was computed from the stored outputs. It makes the hybrid slightly but significantly *worse* at every model size ([#tab:morphgate]). [#tab:gateedits] shows why. On the words that the rules leave unchanged, the 7B model proposes 751 edits, of which 345 are correct. The lexicon check accepts 310 of the correct edits and rejects 35; it rejects 250 of the 406 wrong ones. Of the 35 correct edits that are lost, morphology recovers 11, but it also admits 64 of the wrong edits that the lexicon had stopped. The reason is that the non-words an LLM invents are typically an existing stem with a plausible ending (*habitatëve*, *automjetëve*), which is exactly what a rule-based morphological analyser accepts. The strict lexicon check therefore costs little, about one correct edit in ten, and relaxing it by rule does not pay. On the curated set the two variants do not differ (0.846 and 0.845 with the 7B model).

Table: The hybrid with a lexicon check and with a lexicon-or-morphology check (synthetic test set; word accuracy, differences paired over folds). {#tab:morphgate}
widths: 14,18,18,22,14,14
| Model | Lexicon check | Lexicon or morphology | Difference | Errors repaired | Correct words damaged |
| 1.5B | 0.9610 | 0.9565 | −0.0045 (*p* < 0.001) | 1,482 → 1,491 | 552 → 684 |
| 3B | 0.9669 | 0.9649 | −0.0020 (*p* = 0.003) | 1,507 → 1,517 | 414 → 479 |
| 7B | 0.9681 | 0.9668 | −0.0013 (*p* = 0.002) | 1,541 → 1,552 | 414 → 461 |

Table: What the lexicon check does with the edits that the LLM proposes on words the rules left unchanged (synthetic test set). {#tab:gateedits}
widths: 12,14,15,15,15,15,14
| Model | Edits proposed | Correct, accepted | Correct, rejected | Wrong, accepted | Wrong, rejected | Rejected edits admitted by morphology (correct / wrong) |
| 1.5B | 1,204 | 251 | 29 | 304 | 620 | 9 / 160 |
| 3B | 743 | 276 | 31 | 143 | 293 | 10 / 90 |
| 7B | 751 | 310 | 35 | 156 | 250 | 11 / 64 |

On the curated set the hybrid does not improve on the rules (0.846 against 0.851, *p* = 0.54).

**Why the LLM is weak on the curated set.** The curated sentences are typed without any diacritics, so many of their errors are in the very short function words: 96 of the 396 errors are in words of one or two letters, above all *te* for *të* (54 times) and *ne* for *në* (34 times). [#tab:shortcur] shows what the systems do with them. The rules repair 3 of the 96, as expected, since they protect these words by design. The fine-tuned 7B model repairs exactly one. This is the case in which sentence context was expected to give the LLM its clearest advantage, and it gives none. The explanation lies in the training data: as noted in §3.1.4, the error model never corrupts words shorter than three letters, so the models were never shown such an error and learned to leave one- and two-letter words untouched. These 96 errors are a quarter of all errors in the curated set and are out of reach for every system in this study. On the remaining 300 errors the rules repair 88 %, the 7B model 61 % and the hybrid 90 %; the LLM alone is thus behind the rules on the longer words of everyday sentences as well, as it is on the synthetic set. §4.3.6 reports what happens when the model is trained again with such errors.

Table: Errors repaired in the curated set, by length of the word (396 errors). {#tab:shortcur}
widths: 34,22,22,22
| System | 1–2 letters (96 errors) | 3 letters or more (300 errors) | All (396) |
| `full` (rules) | 3 (3 %) | 263 (88 %) | 266 (67 %) |
| `ft7b` sentence | 1 (1 %) | 184 (61 %) | 185 (47 %) |
| `hyb+ft7b` | 3 (3 %) | 269 (90 %) | 272 (69 %) |

**Examples.** [#tab:examples] illustrates these findings with sentences from the synthetic test set. Rows 1–4 show errors that only the LLM repairs: short function words, which the rules do not attempt, a word outside the lexicon, and a case in which the rules choose a wrong but similar word. Rows 5–7 show the opposite: the LLM leaves an error or invents a non-word where the lexicon lookup succeeds. Rows 8–9 show the LLM damaging correct words, a name and a rare inflected form. Rows 10–11 show the rules damaging words that are not in their lexicon. Row 12 shows the gate working as intended, and row 13 its failure: the LLM replaces a correct but rare word by a frequent one, and the gate lets the change pass because the result is a real word.

Table: Examples from the synthetic test set (7B model, sentence mode). {#tab:examples}
widths: 4,30,14,14,14,24
| | Context (as typed) | Correct word | Rules | LLM | Comment |
| 1 | kërcënohet **çga** humbja | nga | çga ✗ | nga ✓ | short word: not attempted by the rules |
| 2 | Qytetet e **aj** kryesore | saj | aj ✗ | saj ✓ | short word; context needed |
| 3 | konceptin e **metrologjise** industriale | metrologjisë | metrologjise ✗ | metrologjisë ✓ | word not in the lexicon; the hybrid also fails |
| 4 | Programi i **cipi** fitohet | cili | çipi ✗ | cili ✓ | the rules restore a diacritic to a wrong word |
| 5 | Mbi **shumen** e sakte | shumën | shumën ✓ | shumen ✗ | LLM misses an omitted diacritic |
| 6 | midis jetës dhe **vdkjes** | vdekjes | vdekjes ✓ | vakjes ✗ | LLM invents a non-word |
| 7 | ndryshimet **kliatike** | klimatike | klimatike ✓ | kriatike ✗ | LLM invents a non-word |
| 8 | u zgjodh Blazhe **Koneski** | Koneski | Koneski ✓ | Konëska ✗ | LLM damages a name |
| 9 | copësimi i **habitateve** | habitateve | habitateve ✓ | habitatëve ✗ | LLM damages a rare inflected form |
| 10 | Mickey dhe **Minnie** Mouse | Minnie | Winnie ✗ | Minnie ✓ | rules damage a foreign name |
| 11 | ka mjatf **mimikë** dhe | mimikë | kimikë ✗ | mimikë ✓ | rules damage a word missing from the lexicon |
| 12 | mbetet një **simçbol** i | simbol | simçbol ✗ | simbol ✓ | hybrid accepts the verified LLM edit ✓ |
| 13 | janë qyteti **oaz** i Azraqut | oaz | oaz ✓ | pas ✗ | hybrid accepts a wrong edit that is a real word ✗ |

### 4.3.3. H2: sentence context versus isolated words

For H2 the same fine-tuned model corrects the same test sentences twice: once seeing each whole sentence, and once seeing every word on its own. [#tab:h2] gives the differences.

Table: H2: fine-tuned model in sentence mode minus the same model in word mode (synthetic test set, paired over folds). {#tab:h2}
widths: 28,24,24,24
| Metric | 1.5B | 3B | 7B |
| Word accuracy | +0.0263 (*p* = 0.0001) | +0.0112 (*p* = 0.001) | +0.0130 (*p* = 0.0004) |
| Correction precision | +0.098 (*p* = 0.0004) | +0.103 (*p* = 0.002) | +0.125 (*p* = 0.0001) |
| Correction recall | −0.056 (*p* = 0.008) | −0.045 (*p* = 0.016) | −0.017 (*p* = 0.08) |
| Correction F1 | +0.045 (*p* = 0.010) | +0.028 (*p* = 0.07) | +0.055 (*p* = 0.0006) |
| Damage rate (sentence / word) | 3.2 % / 6.5 % | 1.4 % / 3.0 % | 1.3 % / 2.8 % |
| Word accuracy, curated set | +0.010 (*p* = 0.59) | −0.021 (*p* = 0.27) | −0.010 (*p* = 0.36) |
| Word accuracy, prompt only, synthetic | +0.283 | +0.354 | +0.161 |

On the synthetic set, sentence context gives a significantly higher word accuracy at every model size (+0.026, +0.011 and +0.013). The gain comes from precision, not from recall. In word mode the model actually repairs slightly *more* errors, but it damages about twice as many correct words (2.8 % against 1.3 % for the 7B model). Without a sentence, the model has no evidence that a rare word is intentional. The breakdown by word frequency confirms this: in word mode the 7B model damages 9.3 % of the rare lexicon words, against 3.9 % in sentence mode. Context therefore works mainly as a brake: it tells the model when *not* to edit.

For the unmodified models the effect of context is much larger (+0.16 to +0.35), because a model that is asked to “correct” a single word without any training on the task changes almost half of them.

On the curated set the difference between the two modes is small and not significant in either direction. With 112 sentences the test has little power, so this result neither confirms nor contradicts the finding on the synthetic set.

### 4.3.4. H3: word length

[#fig:h3] and [#tab:h3buckets] show how often words of different lengths end up wrong. No errors were injected into words of one or two letters (§3.1.3), so for misspelled words the shortest class is three to four letters.

![Share of misspelled words that are wrong after correction (left) and share of correct words that are damaged (right), by word length, on the synthetic test set.](h3_length.png){#fig:h3 width=600}

Table: Share of misspelled words that are wrong after correction, by length of the correct word (synthetic test set). {#tab:h3buckets}
widths: 28,18,18,18,18
| System | 3–4 letters (524) | 5–6 letters (583) | 7–8 letters (442) | 9 or more (451) |
| `editdist` | 66.2 % | 43.7 % | 30.1 % | 27.1 % |
| `full` (rules) | 59.4 % | 37.2 % | 28.3 % | 25.7 % |
| `ft1.5b` sentence | 36.1 % | 56.8 % | 68.3 % | 59.4 % |
| `ft3b` sentence | 33.0 % | 55.6 % | 65.8 % | 54.1 % |
| `ft7b` sentence | 28.8 % | 48.2 % | 61.8 % | 44.6 % |
| `hyb+ft7b` | 24.4 % | 23.3 % | 23.1 % | 20.6 % |

For the fine-tuned LLMs the pattern is the reverse of what H3 predicts. Misspelled words of three or four letters are the *least* likely to remain wrong (29 % for the 7B model), and words of seven or eight letters the most likely (62 %). [#tab:h3tests] gives the formal tests for the 7B model with the three definitions of §3.3.3. On the synthetic set all three show short words failing less often than long words, with odds ratios between 0.23 and 0.45, and the failure rate rises with word length (Spearman ρ = +0.16). The 1.5B and 3B models show the same pattern, so it is not an effect of model size.

Table: H3 tests for the fine-tuned 7B model in sentence mode: short (≤ 4 letters) against long (≥ 5 letters) words. {#tab:h3tests}
widths: 30,13,13,22,22
| Outcome | Short | Long | Odds ratio (95 % CI) | *p* |
| *Synthetic test set* | | | | |
| Misspelled word wrong after correction | 28.8 % | 51.2 % | 0.39 (0.31–0.48) | < 10⁻¹⁷ |
| Changed word is wrong | 26.0 % | 43.7 % | 0.45 (0.36–0.57) | < 10⁻¹¹ |
| Correct word damaged | 0.5 % | 2.1 % | 0.23 (0.17–0.30) | < 10⁻²⁸ |
| *Curated test set* | | | | |
| Misspelled word wrong after correction | 63.1 % | 45.5 % | 2.04 (1.36–3.06) | 0.0005 |
| Changed word is wrong | 12.2 % | 22.1 % | 0.51 (0.23–1.10) | 0.07 |
| Correct word damaged | 1.9 % | 2.9 % | 0.66 (0.22–1.97) | 0.47 |

The curated set gives a different answer for one of the three definitions. There, misspelled short words remain wrong significantly *more* often than long ones (63 % against 46 %), at all three model sizes. For changed words and for correct words the direction is the same as on the synthetic set.

Two further observations help to interpret these results. First, the rule-based systems show exactly the pattern that H3 describes: they leave 59–66 % of the misspelled three- and four-letter words wrong but only about 26 % of the longest words ([#tab:h3buckets]). This follows from their design, since they do not attempt a general correction of words shorter than four letters and refuse to touch the ambiguous short function words. The LLM and the rules thus have opposite strengths with respect to length, and their combination is the only system that is equally good at all lengths (21–24 %). Second, word length is not independent of other properties. Short words are mostly frequent function words; long words are more often rare, inflected or names. The analysis by word frequency in §4.3.2 suggests that frequency, not length as such, drives the failures of the LLM. The disagreement between the two test sets has a concrete cause, identified in §4.3.2: more than half of the misspelled short words of the curated set (96 of 176) are one- and two-letter words such as *te* and *ne*, which were never corrupted in the training data and which the model leaves untouched. In the synthetic test set such errors do not occur. If these words are set aside, the 7B model leaves 20 % of the misspelled three- and four-letter words of the curated set wrong, against 46 % of the longer words, the same direction as on the synthetic set.

**Length or frequency?** The comparison of short and long words mixes two properties, because short words are also the frequent ones. Among the 2,000 misspelled words of the synthetic test set, the median corpus frequency of the correct word is 101,688 for words of three or four letters and 540 for words of nine letters or more; length and the logarithm of frequency are strongly and negatively correlated (Spearman ρ = −0.63). To separate the two, a logistic regression was fitted to the misspelled words, with “the word is wrong after correction” as the outcome. One model contains only the length of the word; a second contains the length and the logarithm of the frequency of the correct word in the lexicon. [#tab:lenfreq] reports the results as odds ratios: a value above 1 means that the property makes a wrong result more likely. The confidence intervals take into account that words from the same sentence are not independent.

Table: Odds ratios for a misspelled word remaining wrong, from logistic regressions on length alone and on length together with word frequency (synthetic test set, 2,000 misspelled words; 95 % confidence intervals in brackets). {#tab:lenfreq}
widths: 22,26,26,26
| System | Length alone: per additional letter | With frequency: per additional letter | With frequency: per tenfold frequency |
| `editdist` | 0.80 (0.76–0.83) | 0.67 (0.63–0.71) | 0.65 (0.60–0.71) |
| `full` (rules) | 0.82 (0.78–0.85) | 0.67 (0.63–0.71) | 0.61 (0.56–0.66) |
| `ft1.5b` sentence | 1.16 (1.11–1.20) | 0.90 (0.85–0.94) | 0.44 (0.39–0.49) |
| `ft3b` sentence | 1.14 (1.10–1.18) | 0.89 (0.84–0.93) | 0.44 (0.40–0.50) |
| `ft7b` sentence | 1.11 (1.07–1.15) | 0.85 (0.81–0.90) | 0.43 (0.39–0.48) |
| `hyb+ft7b` | 0.99 (0.95–1.03) | 0.65 (0.61–0.70) | 0.32 (0.28–0.36) |

With length alone the regression repeats what the tables above showed: for the fine-tuned 7B model every additional letter raises the odds that a misspelled word stays wrong by 11 %. Once frequency is in the model the sign of the length effect reverses. A word that is ten times more frequent has less than half the odds of staying wrong (0.43), and *at equal frequency* every additional letter lowers the odds by 15 % (odds ratio 0.85, *p* < 10⁻⁹). The same reversal appears at 1.5B and 3B. In other words, the fine-tuned LLM corrects short words more successfully only because short words are frequent words; compared with long words that are equally frequent, short words are harder for it. This is the pattern known as Simpson's paradox.

[#fig:h3freq] shows the same result without a statistical model. In the highest frequency band, which contains 406 of the 524 short misspelled words, short and long words fail about equally often with the 7B model (16 % and 21 %). In every lower band short words fail more often: 70 % against 48 % for words with a frequency between 1,000 and 9,999, and 85 % against 60 % for words between 100 and 999. The number of short words in the lower bands is small (79, 27 and 12), so the individual percentages are uncertain, but a comparison of short and long words within ten frequency classes (Mantel–Haenszel) gives a combined odds ratio of 2.0 for short against long (95 % interval 1.5 to 2.8), where the unadjusted odds ratio is 0.39.

![Share of misspelled words left wrong, for short and long words within bands of word frequency (synthetic test set; n = number of misspelled words).](h3_frequency.png){#fig:h3freq width=600}

The reversal is robust to the form of the model. The odds ratio per letter for the 7B model stays between 0.81 and 0.86 when a squared frequency term, the type of the error (missing diacritic or other) and capitalisation are added, when the analysis is restricted to lower-case words that are in the lexicon, and when diacritic errors and other errors are analysed separately.

Three further points complete the picture. For the rule-based systems length helps in both models: longer words are restored more often, and still more clearly at equal frequency (0.67 per letter). For words that were correct in the input the result is different: a longer word is more likely to be damaged by the 7B model whether or not frequency is taken into account (odds ratio 1.24 per letter alone, 1.18 with frequency). And in the curated set, among the 300 errors in words of three letters or more, length has no measurable effect of its own once frequency is included (0.92 per letter, 95 % interval 0.80 to 1.06), while frequency has a strong one (0.33 per tenfold frequency).

This analysis was not planned in the proposal and was carried out after the main results were known. It is observational: short and long words of equal frequency may differ in other respects, for instance in the share of abbreviations and foreign words, and the frequencies come from the same Wikipedia text from which the test sentences were drawn.

### 4.3.5. Robustness to the training seed

The tests reported so far divide the *test* set into folds; each model was trained once. They cannot show how much a result would change if the same model were trained again. To measure this, the training of the 1.5B model was repeated twice with other random seeds (1 and 2; the main study used 0). The seed determines the initial values of the LoRA matrices, the order in which the training examples are presented and the dropout masks. The training data, the hyper-parameters and the test sets were identical in all three runs. The smallest model was chosen because one run takes 50 minutes; repeating the 7B run twice would have taken six hours.

[#tab:seeds] gives the results. The three runs reach nearly the same development loss (0.1466, 0.1465 and 0.1452) and nearly the same scores. Word accuracy in sentence mode lies between 0.9286 and 0.9306, with a standard deviation of 0.0010. The share of errors repaired varies by less than one percentage point and the share of correct words damaged by 0.2 points.

Table: Three training runs of the 1.5B model with different random seeds (synthetic test set; sentence mode unless stated). {#tab:seeds}
widths: 34,14,14,14,12,12
| Measure | Run 1 (seed 0) | Run 2 (seed 1) | Run 3 (seed 2) | Mean | SD |
| Final development loss | 0.1466 | 0.1465 | 0.1452 | 0.1461 | 0.0008 |
| Word accuracy, sentence mode | 0.9306 | 0.9286 | 0.9296 | 0.9296 | 0.0010 |
| Word accuracy, word mode | 0.9043 | 0.9011 | 0.9023 | 0.9026 | 0.0016 |
| Correction precision | 0.406 | 0.396 | 0.402 | 0.402 | 0.005 |
| Errors repaired | 45.5 % | 45.3 % | 44.6 % | 45.1 % | 0.5 |
| Correct words damaged | 3.20 % | 3.39 % | 3.24 % | 3.28 % | 0.10 |
| Difference to `editdist` (H1) | −0.0239 | −0.0259 | −0.0249 | −0.0249 | 0.0010 |
| Sentence mode − word mode (H2) | +0.0263 | +0.0275 | +0.0273 | +0.0270 | 0.0006 |
| Word accuracy of the hybrid | 0.9610 | 0.9606 | 0.9614 | 0.9610 | 0.0004 |
| Word accuracy, curated set | 0.731 | 0.732 | 0.726 | 0.730 | 0.003 |

The conclusions drawn for the 1.5B model hold in every run. Each of the three models is significantly below the edit-distance baseline (*p* < 0.001 in each paired test) and each is significantly better in sentence mode than in word mode (*p* ≤ 0.0002). The hybrid built on each of them is significantly above the edit-distance baseline (+0.0064, +0.0058 and +0.0066; *p* = 0.002, 0.014 and 0.002) and is not significantly different from the rule-based corrector (+0.0009, +0.0005 and +0.0012). On the curated set the difference between the two modes is not significant in any run (+0.010, +0.027 and +0.006), and its size changes fourfold from run to run: the curated set is too small to decide H2.

The variation between runs gives a scale for the differences between model sizes reported in §4.3.2. The step from the 1.5B to the 3B model (+0.0188) is almost twenty times the standard deviation between runs, and the step from 3B to 7B (+0.0055) about five times. The difference between the fine-tuned 7B model and the edit-distance baseline (+0.0004), in contrast, is less than half of it. Retraining the model could therefore move that result to either side of the baseline, which supports reading it as a tie. This comparison assumes that the larger models vary between runs about as much as the smallest one, which was not measured.

Similar scores do not mean identical behaviour. [#tab:seedagree] compares the outputs of the three runs word by word. The second and third run produce exactly the same sentence as the first for only 43 % of the test sentences, although 95 % of the individual words agree. Of the 2,000 errors, 715 are repaired by all three runs and 915 by none; the remaining 370 are repaired by one or two runs. Each run repairs about 900 errors, so roughly four out of five repairs are common to all runs. The damage is less stable: each run damages between 814 and 862 correct words, but only 416 words are damaged by all three, and 1,335 by at least one.

Table: Agreement between the three training runs of the 1.5B model on individual words (synthetic test set, sentence mode). {#tab:seedagree}
widths: 40,15,15,15,15
| Number of runs | 0 | 1 | 2 | 3 |
| Misspelled words (2,000) repaired by … runs | 915 | 178 | 192 | 715 |
| Correct words (25,409) damaged by … runs | 24,074 | 588 | 331 | 416 |

Two things follow. First, about half of the damage done by a small fine-tuned model is not tied to particular words: it changes with the random seed, which fits the description of the model as lacking a reliable test for whether a word is correct (§4.3.2). Second, the errors that no run repairs (46 % of all errors) are a stable property of the model size and the training data, not an accident of one training run.

The rule-based outputs used for the hybrids of runs 2 and 3 come from a new program run and differ from those of the main study in the fourth decimal place, for the reason given in §5.2.

### 4.3.6. Retraining with errors in very short words

§4.3.2 traced the weakness of the fine-tuned models on everyday sentences partly to the training data, which contained no error in a word of one or two letters. To test this explanation the 1.5B model, and afterwards the 3B and the 7B model, were trained again on data that include such errors.

**Data.** The error generator was extended by one rule: a word of one or two letters that contains ë or ç loses the diacritic with the probability at which a longer word receives a diacritic error (the error rate of the sentence multiplied by 0.55). The rule was fixed before any model was trained and was not tuned on the curated set. The new training set consists of the same 14,000 sentences and the same 55,997 examples as the original one. Every error in a word of three letters or more is identical in the two sets; the only difference is 3,617 additional errors in short words (*te* for *të* 1,863 times, *ne* for *në* 1,011 times, then *qe*, *me* and *se*), which affect 10.8 % of the short words with a diacritic. A difference between the two models can therefore be attributed to these errors alone. All hyper-parameters and the random seed were those of the first 1.5B run; training took 49 minutes.

**Evaluation.** The retrained model was evaluated on three test sets: the original synthetic test set, which contains no error in a short word; the same 1,500 sentences with the same 2,000 errors plus 320 short-word errors generated by the new rule; and the curated set. The expectations were written into the experiment log while the model was training: a large gain on the curated set, no loss on the original test set (word accuracy not below 0.9266, the lowest of the three runs of §4.3.5 minus two standard deviations), and repair of most short-word errors in the extended test set.

[#fig:shortretrain] and [#tab:shortretrain] give the results. The table shows the word accuracy as the mean of five folds and, in brackets, the number of short-word errors that a system repairs.

![Word accuracy before and after retraining the 1.5B model with errors in one- and two-letter words, on three test sets. “Rules + fixed rule” is the rule-based corrector followed by the unconditional replacement of *te*, *ne* and *qe*.](short_retrain.png){#fig:shortretrain width=620}

Table: The 1.5B model trained without and with errors in one- and two-letter words. {#tab:shortretrain}
widths: 31,23,23,23
| System | Original synthetic test set | Synthetic set with 320 short-word errors | Curated set (96 short-word errors) |
| `full` (rules) | 0.9601 | 0.9485 (0) | 0.853 (3) |
| LLM, original training data | 0.9306 | 0.9188 (0) | 0.731 (1) |
| LLM, retrained | 0.9255 | 0.9238 (282) | 0.817 (89) |
| Hybrid, original training data | 0.9610 | 0.9494 (0) | 0.846 (4) |
| Hybrid, retrained | 0.9564 | 0.9549 (282) | 0.923 (92) |
| Rules + fixed rule (*te*, *ne*, *qe*) | 0.9576 | 0.9564 (287) | 0.940 (94) |

**The diagnosis is confirmed.** The retrained model repairs 89 of the 96 short-word errors of the curated set, where each of the three original runs repaired one, and 282 of the 320 in the extended synthetic set. Its word accuracy on the curated set rises from 0.731 to 0.817 (+0.086, *p* = 0.003), far outside the variation between training runs (standard deviation 0.003). The failure of the fine-tuned models on *te* and *ne* was thus a consequence of the training data and not a limit of the model.

**The hybrid now exceeds the rules on everyday sentences.** With the retrained model the hybrid reaches a word accuracy of 0.923 on the curated set, against 0.853 for the rule-based corrector (+0.070, *p* = 0.003). It repairs 363 of the 396 errors (92 %) and makes 56 % of the sentences completely correct, against 27 % for the rules. It is the first system with an LLM component in this study that is better than the rules on the curated set, and the hybrid built on the small retrained model is well above the hybrid built on the original 7B model (0.846). The fine-tuned LLM alone remains below the rules (0.817 against 0.853).

**The gain has a price.** On the original test set, in which the short words are spelled correctly, the retrained model is *less* accurate than the original one: 0.9255 against 0.9306 (−0.0051, *p* = 0.016), below all three original runs and below the threshold fixed in advance. The hybrid loses as well (0.9564 against 0.9610, *p* = 0.010) and falls below the rules. [#tab:shortwords] shows the reason; its second column counts the misspelled occurrences in the extended synthetic test set, its third column the correct occurrences in the original one. The retrained model changes *every* occurrence of the genuine word *te* into *të*, 20 of the 21 occurrences of *ne* and all six of *qe*, and a smaller share of *se* and *me*. In the curated set it changes all twelve correct occurrences of *ne* (“we”) into *në*.

Table: What the retrained 1.5B model does with five short words (sentence mode). {#tab:shortwords}
widths: 22,26,26,26
| Word | Typed without diacritic, repaired | Correct plain word, wrongly changed | Share of the plain form that is an error in the training data |
| *te* / *të* | 163 of 177 | 42 of 42 | 81 % |
| *ne* / *në* | 94 of 95 | 20 of 21 | 87 % |
| *qe* / *që* | 13 of 15 | 6 of 6 | 77 % |
| *se* / *së* | 9 of 18 | 21 of 112 | 13 % |
| *me* / *më* | 3 of 15 | 15 of 378 | 5 % |

**The model has learned the more probable form, not the use of context.** The last column of [#tab:shortwords] gives, for each plain form, the share of its occurrences in the training input that are corrupted forms of the word with a diacritic. Where this share is high (*te*, *ne*, *qe*) the model replaces the word practically always, whether it sees the sentence or the isolated word; where it is low (*me*, *se*) it replaces it rarely. The sentence, which distinguishes *ne shkojmë* (“we go”) from *në shkollë* (“at school”) for a human reader, plays almost no role in the decision. This was checked with a comparator that uses no context at all: the rule-based corrector followed by a fixed rule that replaces *te*, *ne* and *qe* by *të*, *në* and *që* wherever they occur. On all three test sets this comparator is at least as accurate as the hybrid with the retrained LLM (last row of [#tab:shortretrain]); the differences between the two are not significant (*p* = 0.11, 0.13 and 0.08).

**The same experiment with the 3B model.** The 1.5B run left one question open: does a larger model learn to keep the genuine *te* and *ne*, for which the training data contain 428 and 168 examples? The 3B model was therefore trained on the same data with the settings of its first run (QLoRA, seed 0; 112 minutes). Before any result was known, a criterion for the use of context was written into the experiment log. In sentence mode on the extended test set the model should leave at least half of the 69 genuine occurrences of *te*, *ne* and *qe* unchanged and repair at least 80 % of the misspelled ones. A system that ignores the sentence cannot meet both conditions, because a misspelled *te* and a genuine *te* are the same string. [#tab:shortretrain3b] gives the accuracies in the layout of [#tab:shortretrain], and [#fig:contextuse] the behaviour on the individual words.

Table: The 3B model trained without and with errors in one- and two-letter words. {#tab:shortretrain3b}
widths: 31,23,23,23
| System | Original synthetic test set | Synthetic set with 320 short-word errors | Curated set (96 short-word errors) |
| `full` (rules) | 0.9601 | 0.9485 (0) | 0.853 (3) |
| LLM, original training data | 0.9494 | 0.9379 (3) | 0.743 (1) |
| LLM, retrained | 0.9476 | 0.9463 (290) | 0.835 (87) |
| Hybrid, original training data | 0.9669 | 0.9553 (3) | 0.843 (3) |
| Hybrid, retrained | 0.9649 | 0.9638 (290) | 0.928 (89) |
| Rules + fixed rule (*te*, *ne*, *qe*) | 0.9576 | 0.9564 (287) | 0.940 (94) |
| Hybrid, original training data + fixed rule | 0.9644 | 0.9632 (287) | 0.930 (94) |

*Accuracy.* The pattern of the 1.5B model repeats at a higher level. The retrained 3B model repairs 87 of the 96 short-word errors of the curated set and 290 of the 320 in the extended synthetic set. Its word accuracy on the curated set rises from 0.743 to 0.835 (+0.092, *p* < 0.001); the remaining distance to the rules (0.853) is not significant (*p* = 0.18), which on 112 sentences is weak evidence and not a proof of equality. The hybrid reaches 0.928 against 0.853 for the rules (+0.075, *p* < 0.001), repairs 359 of the 396 errors and makes 55 % of the sentences completely correct. It does not differ from the retrained 1.5B hybrid (0.923, *p* = 0.41). On the original test set the loss is smaller than at 1.5B: the retrained model reaches 0.9476 against 0.9494 (−0.0018, *p* = 0.10), just inside the limit of 0.9474 fixed in advance, and the hybrid 0.9649 against 0.9669 (−0.0020, *p* = 0.049), still above the rules (+0.0047, *p* = 0.031). On the extended test set the retrained hybrid is the most accurate system of this section (0.9638, +0.0153 over the rules, *p* < 0.001).

![What the three retrained models do with five short words in the extended synthetic test set: share of the misspelled occurrences that are restored (green) and of the correct occurrences that are changed (red), in sentence mode. The diamonds give the same shares when the model sees the isolated word.](context_use.png){#fig:contextuse width=620}

*Context.* The criterion is not met. The retrained 3B model changes 40 of the 42 genuine *te*, all 21 genuine *ne* and all six genuine *qe*; it keeps two of 69, where the 1.5B model kept one. It repairs 276 of the 287 misspelled ones (96 %). For none of the three words does the share that is changed differ between misspelled and genuine occurrences (Fisher's exact test, *p* = 0.68, 1.00 and 0.53), and in the curated set all twelve correct occurrences of *ne* are again turned into *në*. Doubling the size of the model did not change its treatment of these words. The smaller loss on the original test set has another source: the 3B model changes only three of the 378 genuine *me* and two of the 112 genuine *se*, where the 1.5B model changed 15 and 21. In total it damages 80 correct one- and two-letter words instead of 124, and 67 of the 80 are *te*, *ne* and *qe*.

*An exception: se and së.* The word *se* behaves differently, as [#fig:contextuse] shows. The retrained 3B model restores 13 of the 18 occurrences of *se* that stand for *së* and changes only two of the 112 genuine ones (*p* < 0.001). Given the isolated word, it changes none of either kind. For this word the decision is taken from the sentence. The 1.5B model shows the same effect in weaker form (9 of 18 against 21 of 112, *p* = 0.007). What separates *se* from *te* and *ne* is the direction of the prior. Plain *se* is a genuine word in 87 % of its occurrences in the training input, so a model cannot repair it by default and has to consult the sentence. Plain *te* and *ne* are errors in 81 % and 87 % of their occurrences, so replacing them always is right four times out of five, and neither model learned the exceptions in one epoch. This comparison was not planned and rests on 18 errors. It shows that a fine-tuned model of this size can use the sentence for a two-letter word, and it suggests that the share of errors in the training data decides whether it does.

*Comparison with a rule that uses no context.* On synthetic text the 3B hybrid is 0.007 more accurate than the rules for reasons that have nothing to do with short words, so the fair comparator here is the original 3B hybrid followed by the fixed rule (last row of [#tab:shortretrain3b]). The retrained hybrid cannot be distinguished from it on any of the three sets (+0.0005, *p* = 0.32; +0.0006, *p* = 0.44; −0.002, *p* = 0.18). For the 1.5B model the corresponding comparator is slightly better than the retrained hybrid on the two synthetic sets (by 0.002, *p* = 0.03 and 0.02). What retraining adds to the hybrid is therefore what three fixed replacements add.

**The same experiment with the 7B model.** The verdict on H1 rests on the 7B model, so it was retrained as well, on the same data and with the settings of its first run (QLoRA, batch 8 × 4, seed 0; 174 minutes). The criteria of the 3B run were applied unchanged. The limit for the original test set, computed by the same rule, is 0.9529. [#tab:shortretrain7b] gives the accuracies, and the right panel of [#fig:contextuse] the behaviour on the individual words.

Table: The 7B model trained without and with errors in one- and two-letter words. {#tab:shortretrain7b}
widths: 31,23,23,23
| System | Original synthetic test set | Synthetic set with 320 short-word errors | Curated set (96 short-word errors) |
| `full` (rules) | 0.9601 | 0.9485 (0) | 0.853 (3) |
| LLM, original training data | 0.9549 | 0.9431 (2) | 0.753 (1) |
| LLM, retrained | 0.9515 | 0.9503 (298) | 0.834 (83) |
| Hybrid, original training data | 0.9681 | 0.9563 (2) | 0.846 (3) |
| Hybrid, retrained | 0.9658 | 0.9649 (298) | 0.927 (85) |
| Rules + fixed rule (*te*, *ne*, *qe*) | 0.9576 | 0.9564 (287) | 0.940 (94) |
| Hybrid, original training data + fixed rule | 0.9656 | 0.9642 (287) | 0.933 (94) |

*Accuracy.* On the curated set the retrained 7B model repairs 83 of the 96 short-word errors and rises from 0.753 to 0.834 (+0.081, *p* = 0.002). This is the value of the retrained 3B model (0.835, *p* = 0.97 for the difference): on everyday sentences the larger model brings nothing more. The retrained 7B model remains below the rules (−0.019, *p* = 0.011) and below the edit-distance baseline (0.850; −0.015, *p* = 0.018). The gap to the baseline, which was 0.095 in the main study, has shrunk to 0.015 but has not closed. The hybrid reaches 0.927 against 0.853 for the rules (+0.074, *p* = 0.002), repairs 356 of the 396 errors and makes 56 % of the sentences completely correct; the three retrained hybrids (0.923, 0.928 and 0.927) cannot be told apart. On the original test set the retrained model loses 0.0034 (0.9515 against 0.9549, *p* = 0.047) and falls below the limit of 0.9529. The hybrid falls from 0.9681 to 0.9658 (*p* = 0.08) and stays above the rules (+0.0056, *p* = 0.019). On the extended test set the retrained hybrid is the most accurate system of this section (0.9649, +0.0164 over the rules, *p* < 0.001), and the retrained LLM alone is more accurate than edit distance (0.9503 against 0.9431, *p* = 0.010). The last comparison favours the LLM by construction, because the 320 added errors are of the kind the model was trained on and are in words that the rule-based systems are built not to touch.

*Context.* The criterion is again not met. The retrained 7B model changes 37 of the 42 genuine *te*, 20 of the 21 genuine *ne* and all six genuine *qe*. It keeps six of 69, against two for the 3B and one for the 1.5B model, and repairs 277 of the 287 misspelled ones (97 %). For *te* the share that is changed is somewhat lower for genuine occurrences than for misspelled ones (88 % against 97 %, Fisher's exact test *p* = 0.04), which does not remain significant when the three words are tested together and is at most a first sign of a distinction. In the curated set eleven of the twelve correct occurrences of *ne* are turned into *në*. Where the 7B model does use the sentence is again the words whose plain form is usually correct. It restores 13 of 18 misspelled *se* and changes three of 112 genuine ones, and for *me* and *më*, which the smaller models hardly touched, it restores eight of 15 and changes seven of 378 (*p* < 0.001 for both words). Given the isolated word it changes none of these. With model size the use of context thus spreads to a second word of this kind, but not to *te*, *ne* and *qe*.

*Comparison with a rule that uses no context.* The retrained 7B hybrid cannot be distinguished from the original 7B hybrid followed by the fixed rule on any of the three sets (+0.0001, *p* = 0.83; +0.0006, *p* = 0.24; −0.006, *p* = 0.51).

**Interpretation.** Three conclusions follow. First, the low scores of the fine-tuned models on the curated set in §4.3.1 were partly an artefact of the training data; with suitable data the hybrid is clearly better than the rules there. Second, this improvement is not evidence that the LLM uses sentence context for short words. At all three model sizes the model reproduces, for *te*, *ne* and *qe*, a prior that three lines of rules reproduce equally well; only for *se*, and at 7B for *me*, where the prior points the other way, does the sentence change the decision. Whether longer training or a smaller share of such errors in the training data would change this was not tested. Third, the best treatment of the short function words depends on how a text was typed. In text written without diacritics, replacing them is right far more often than wrong; in text written with diacritics the same replacement destroys correct words. The rule-based corrector protects these words, and the original training data implicitly did the same; both choices suit carefully typed text and fail on the informal text for which an autocorrect system is mostly used.

With the retrained models the exception noted in §4.3.4 disappears: in the curated set misspelled short words now remain wrong less often than long ones (12 % against 43 % for the 1.5B model, 18 % against 40 % for the 3B model and 15 % against 44 % for the 7B model), as on the synthetic set.

The results rest on one training run for each of the three models. The improvement on the curated set is post hoc with respect to that set, because the gap in the training data was found by inspecting it; the extended synthetic test set, where the retrained hybrid exceeds the rules by +0.0064 (*p* = 0.002) with the 1.5B model, by +0.0153 with the 3B model and by +0.0164 with the 7B model (*p* < 0.001 for both), is the independent check. The rule-based numbers in this section come from a new program run and differ in the third decimal place from those of [#tab:curated], for the reason given in §5.2.

### 4.3.7. Supporting analyses of the rule-based arm (S1–S3)

The rule-based arm was developed and evaluated before the LLM study, on a larger sample of 4,000 synthetic sentences with five folds, against three narrower hypotheses. They are reported here because they show that the baseline of H1 is a strong one, and because they document what each component of the rule-based corrector contributes.

Table: Rule-based conditions on 4,000 synthetic sentences (five folds). {#tab:s12}
widths: 16,14,14,14,14,14,14
| Condition | Word acc. | Sent. acc. | Detect. precision | Detect. recall | Corr. recall | Corr. precision |
| `none` | 0.932 | 0.313 | – | – | – | – |
| `editdist` | 0.955 | 0.476 | 0.731 | 0.583 | 0.555 | 0.696 |
| `freq` (+ frequency) | 0.957 | 0.497 | 0.734 | 0.650 | 0.612 | 0.691 |
| `full` (+ morphology) | 0.960 | 0.513 | 0.775 | 0.622 | 0.591 | 0.736 |

**S1: edit distance against no correction.** Edit-distance correction raises word accuracy from 0.932 to 0.955 (+0.023, 95 % confidence interval 0.022 to 0.024, *p* < 0.001). On the curated set it raises it from 0.562 to 0.848 (*p* = 0.0002). The hypothesis is supported.

**S2: morphology and frequency ranking.** Adding frequency ranking and morphology raises correction precision from 0.696 to 0.736 (+0.039, *p* = 0.0001). The intermediate condition shows the role of each component: frequency ranking adds recall (0.58 to 0.65) at unchanged precision, and morphology then trades a little recall for precision by protecting valid inflected forms. The hypothesis is supported on data with mixed error types. On the curated and harvested sets, which consist almost entirely of omitted diacritics, the three conditions do not differ, because the diacritic-restoration path resolves these errors before frequency ranking or morphology come into play.

**S3: the type of lexicon.** With the correction method held fixed, three lexicons were compared ([#tab:s3]). The corpus frequency list built for this thesis gives a far higher detection recall than a dictionary of lemmas and than the much larger list of base forms from the Hunspell dictionary (*p* < 0.001 for both). Both dictionary conditions score *below* the word accuracy of doing nothing (0.932): a word list without inflected forms and without frequencies makes the corrector treat valid words as errors. The null hypothesis that the type of lexicon does not matter is rejected.

Table: The same corrector with three different lexicons (4,000 synthetic sentences). {#tab:s3}
widths: 40,15,15,15,15
| Lexicon | Entries | Word acc. | Detect. recall | Corr. recall |
| Lemma dictionary | 36,324 | 0.907 | 0.247 | 0.194 |
| Hunspell base forms (sq_AL) | 212,446 | 0.918 | 0.489 | 0.445 |
| Corpus frequency list (this thesis) | 60,000 | 0.960 | 0.638 | 0.611 |

### 4.3.8. An earlier experiment: the LLM as a prompted reranker

Before the fine-tuning experiments, a local Qwen2.5 model was tried as a prompted second opinion on the output of the rule-based corrector: the model was asked to correct the sentence, and its answer was accepted only if it kept the number of words, stayed close to the rule-based output and introduced no word from outside the lexicon. With a 1.5B model this had no effect. With a 7B model it raised recall and lowered precision significantly (word accuracy +0.019 on the curated set, *p* = 0.098; −0.006 on the synthetic set, *p* = 0.002). The experiment anticipated two findings of the main study: an LLM that has not been fine-tuned changes too many words, and a lexicon check on its edits is necessary.

> NOTE: The numbers of §4.3.1–4.3.4 were generated from the saved results in docs/results/llm_study/ (tests_h1_h2.txt, tests_h3.txt, scaling.md), those of §4.3.5 from docs/results/llm_seeds/, those of §4.3.6 from docs/results/llm_short/ and llm_short_test/. The values in §4.3.7 and §4.3.8 come from the earlier runs in docs/results/{synth, curated, h3, h3_hunspell, synth_llm7b, curated_llm7b}. Re-check all of them before submission.
