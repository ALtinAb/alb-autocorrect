"""LoRA fine-tuning of a small instruction LLM for Albanian spelling correction.

Heavy dependencies (torch, transformers, peft) are imported lazily, so merely
importing :mod:`alb_autocorrect` never needs them. Install with
``pip install -e ".[train]"``.

    prompts.py   the two prompt templates (sentence mode / isolated-word mode)
    data.py      build train / dev / test splits with synthetic errors
    train.py     LoRA training loop
    infer.py     batched greedy inference (base model or base + adapter)
"""
