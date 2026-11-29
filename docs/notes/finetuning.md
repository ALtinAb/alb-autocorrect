# LoRA fine-tuning and the LLM study (H1, H2, H3)

The final thesis proposal tests three hypotheses about LLM-based autocorrect:

| | Hypothesis | How it is tested here |
|---|---|---|
| **H1** | Fine-tuned LLMs improve correction accuracy over edit-distance models | `ft1.5b_sentence` vs `editdist` (and vs the rule-based hybrid `full`, and vs the prompt-only `zs1.5b_sentence`) |
| **H2** | Giving the LLM sentence context beats isolated words | same model, `*_sentence` vs `*_word`, identical test words |
| **H3** | Shorter words are corrected incorrectly more often than longer words | token-level analysis of the LLM outputs by word length |

## Pipeline

```
alb-autocorrect make-ft-data        # strided Wikipedia sample -> models/ft-data/{train,dev,test}.jsonl
alb-autocorrect finetune --data-dir models/ft-data --out-dir models/ft-qwen2.5-1.5b
alb-autocorrect llm-study --test models/ft-data/test.jsonl --curated docs/results/pairs_curated.csv \
    --adapter models/ft-qwen2.5-1.5b --out docs/results/llm_study
```

Requires the `[train]` extra and a CUDA build of PyTorch (`pip install torch --index-url
https://download.pytorch.org/whl/cu128`).

## Design decisions

- **Base model:** Qwen2.5-1.5B-Instruct. LoRA (r=16, alpha=32, all attention + MLP
  projections, 18.5 M trainable parameters) in bfloat16 fits an 8 GB RTX 3060 Ti.
- **Data:** 14,000 training sentences from the Albanian Wikipedia (sampled with a stride
  across the whole dump), each corrupted with the project's error model at a random rate
  of 5-35 %. Each sentence gives one *sentence-mode* example and up to three *word-mode*
  examples (one misspelled word + clean words), 55,997 examples in total. ~22 % of the
  sentence examples contain no error, so the model learns to leave correct text alone.
- **One model, two modes (H2):** the same fine-tuned model is trained on both formats, so
  evaluating it on isolated words is not penalised by a train/test format mismatch.
- **Identical prompts for prompt-only and fine-tuned arms**, so the difference between
  `zs_*` and `ft_*` is due to fine-tuning only.
- **Held-out test set:** 1,500 sentences never used for training (verified: zero overlap),
  corrupted once with a fixed seed so every system sees identical input. The 112-pair
  curated set (hand-written errors) is a second, out-of-distribution test.
- **Loss on the answer only, LM head only on those positions.** Qwen's 152k-token
  vocabulary makes full-sequence logits several GB; materialising them oversubscribed
  VRAM (spilling into system memory) and cut throughput to ~0.4k tok/s. Computing the head
  only for answer tokens plus gradient checkpointing gives ~1.7k tok/s.
- **Safety net, reported not hidden:** if an LLM sentence output has a different number
  of words than its input it is discarded (the input is kept) and counted in
  `fallbacks.json`.

## Statistics

Scores are computed on five disjoint folds of the test set and systems are compared with
paired t-tests (plus Wilcoxon, Cohen's d, bootstrap CI). The model is fine-tuned **once**;
the folds therefore capture test-set sampling variability, not training variability.
H3 uses a chi-square / Fisher test on token counts with a sentence-level cluster bootstrap
for the rate difference (tokens from one sentence are not independent).

## Caveats (state these in the thesis)

1. The synthetic test errors come from the same error model as the training errors
   (in-distribution). The curated set is the out-of-distribution check.
2. The rule-based lexicon and the base LLM were both built from / pre-trained on text that
   includes Wikipedia, which the test sentences also come from.
3. One fine-tuning run, one seed, one model size.
4. H3 is confounded by error type: the mix of error types differs by word length.

## Results (first run: Qwen2.5-1.5B, 1 epoch)

See `docs/results/llm_study/README.md` for the tables. In short: **H1 not supported** (the
fine-tuned 1.5B model is worse than edit distance on accuracy and precision, but has higher
recall and is far better than the prompt-only model), **H2 supported**, **H3 not supported**
(long words, not short ones, are the problem for the fine-tuned model on Wikipedia text).

Training: 1,750 steps, 49.8 min, dev loss 0.2481 -> 0.1466. The adapter is not committed
(74 MB, `models/` is git-ignored); regenerate with the commands above.

Update: the 3B and 7B QLoRA runs (same data and schedule; `--load-in-4bit`, batch 8 x 4 for
7B) are done - the LLM alone reaches parity with edit distance at 7B (+0.0004 word accuracy,
p = 0.78) and the lexicon-gated hybrid beats it at every size. See
`docs/notes/h1-analysis.md` and `docs/results/llm_study/README.md`.

Ideas still not run: more epochs or a higher LoRA rank; a shorter system prompt (it is ~45 %
of all training tokens); training data with a realistic share of proper nouns and rare
words; a lexicon-constrained decoder (the analysis points to word verification as the missing
piece); repeated seeds for confidence intervals across training runs.
