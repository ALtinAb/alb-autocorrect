# Ranker threshold tuning

The ranker's decision thresholds (`src/alb_autocorrect/ranker.py`) were set by
hand during Phase 1, then checked with a small grid search against the
evaluation set (1000 held-out Wikipedia sentences, synthetic errors at rate
0.15). Raw output: `ranker-tuning-sweep.txt`.

## What the sweep showed

| knob | swept | finding |
|---|---|---|
| `_APPLY_MARGIN` | 1.2 – 3.0 | lowering it trades precision for recall; word accuracy is flat within ~0.1 pp from 1.2 to 3.0. Kept **2.0** (leans to precision, matching the H2 emphasis). |
| `_MAX_APPLY_DISTANCE` | 1.3 – 2.0 | **1.3 is much too tight** (recall 0.34 vs 0.61) - most single real-letter typos are distance ~1.5. 1.6 and 2.0 are within noise. Kept **1.6**. |
| `_DIACRITIC_OBSERVED_FREQ_CEIL` | 8k – 100k | 8k hurts (0.9556); ≥ 20k is flat. Kept **20000**. |
| `_DIACRITIC_DOMINANCE` | 1.5 – 4.0 | 4.0 nudged aggregate precision up ~0.8 pp in the sweep, but that is within one fold's SD (~0.8 pp) and, tried directly, it **stopped restoring common real cases** (`pershendetje → përshëndetje`, `pune → punë` — twin dominance there is 2.6–3.4x). Reverted; kept **2.0**. |

## Operating point

Best word accuracy in the sweep: 0.9598 (`margin=1.2, dist=1.6`).
Shipped default: 0.9590. The difference is within one fold's standard
deviation (~0.008), so the defaults were left unchanged rather than
re-running every experiment. The corrector is deliberately at a
**precision-leaning** operating point.
