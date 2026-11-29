"""LoRA fine-tuning loop (plain PyTorch + PEFT; no Trainer / TRL dependency).

Designed for an 8 GB consumer GPU: the base model stays frozen in bfloat16, only
low-rank adapters are trained, and the loss is computed on the assistant reply
only (prompt tokens are masked).

    python -m alb_autocorrect.finetune.train --data-dir models/ft-data \
        --out-dir models/ft-qwen2.5-1.5b
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence

from .data import read_jsonl
from .infer import load_base_model
from .prompts import render_prompt

DEFAULT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode_example(tok, example: Dict, max_len: int):
    """Token ids + labels (prompt masked with -100) for one example."""
    prompt = render_prompt(tok, example["mode"], example["input"])
    full = prompt + example["output"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return f_ids, labels


def make_batches(encoded: Sequence, batch_size: int, rng: random.Random):
    """Length-bucketed random batches (less padding, still shuffled)."""
    idx = list(range(len(encoded)))
    rng.shuffle(idx)
    chunk = batch_size * 64
    batches: List[List[int]] = []
    for i in range(0, len(idx), chunk):
        part = sorted(idx[i : i + chunk], key=lambda j: len(encoded[j][0]))
        batches.extend(part[k : k + batch_size] for k in range(0, len(part), batch_size))
    rng.shuffle(batches)
    return batches


def collate(encoded, batch, pad_id: int, device):
    import torch

    L = max(len(encoded[j][0]) for j in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for r, j in enumerate(batch):
        x, y = encoded[j]
        ids[r, : len(x)] = torch.tensor(x)
        lab[r, : len(y)] = torch.tensor(y)
        att[r, : len(x)] = 1
    return ids.to(device), att.to(device), lab.to(device)


def lm_loss(model, ids, att, lab):
    """Cross-entropy on the assistant tokens only.

    Qwen's vocabulary is ~152k tokens, so materialising logits for every position
    (the default ``labels=`` path) costs gigabytes and cripples an 8 GB GPU. We run
    the transformer body, keep only the hidden states whose *next* token is a
    label, and apply the LM head to those few positions.
    """
    import torch.nn.functional as F

    inner = model.base_model.model            # the Qwen2ForCausalLM under PEFT
    hidden = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    keep = tgt != -100
    logits = inner.lm_head(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), tgt[keep]), int(keep.sum())


def evaluate_loss(model, encoded, pad_id, device, batch_size=16, limit=600) -> float:
    import torch

    model.eval()
    rng = random.Random(0)
    sub = encoded[:limit]
    tot, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in make_batches(sub, batch_size, rng):
            ids, att, lab = collate(sub, b, pad_id, device)
            loss, ntok = lm_loss(model, ids, att, lab)
            tot += float(loss) * ntok
            n += ntok
    model.train()
    return tot / max(n, 1)


def train(
    data_dir: Path,
    out_dir: Path,
    base_model: str = DEFAULT_BASE,
    epochs: float = 1.0,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 2e-4,
    max_len: int = 320,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    grad_ckpt: bool = True,
    load_in_4bit: bool = False,
    max_steps: int = 0,
    max_train_examples: int = 0,
    eval_every: int = 150,
    log_every: int = 10,
    seed: int = 0,
) -> Dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_rows = read_jsonl(data_dir / "train.jsonl")
    if max_train_examples:
        train_rows = train_rows[:max_train_examples]
    dev_rows = read_jsonl(data_dir / "dev.jsonl")
    enc_train = [e for e in (encode_example(tok, r, max_len) for r in train_rows) if e]
    enc_dev = [e for e in (encode_example(tok, r, max_len) for r in dev_rows) if e]
    print(f"train examples {len(enc_train)}/{len(train_rows)}  dev {len(enc_dev)}", flush=True)

    # QLoRA (4-bit): embeddings / norms stay bf16 - we skip peft's
    # prepare_model_for_kbit_training, which would upcast them to fp32 and blow
    # the 8 GB budget on 7B models.
    model = load_base_model(base_model, load_in_4bit)
    if not load_in_4bit:
        model = model.to(device)
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    rng = random.Random(seed)
    steps_per_epoch = math.ceil(len(enc_train) / (batch_size * grad_accum))
    total_steps = max_steps or int(steps_per_epoch * epochs)
    warm = max(1, int(0.03 * total_steps))

    def lr_at(step: int) -> float:
        if step < warm:
            return lr * (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    log: List[Dict] = []
    model.train()
    step, micro, t0, tok_seen, skipped = 0, 0, time.time(), 0, 0
    run_loss, run_n = 0.0, 0
    done = False
    while not done:
        for batch in make_batches(enc_train, batch_size, rng):
            ids, att, lab = collate(enc_train, batch, tok.pad_token_id, device)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = lm_loss(model, ids, att, lab)
                (loss / grad_accum).backward()
            except torch.OutOfMemoryError:
                # a rare long batch on an 8 GB card: drop this accumulation group
                # instead of losing hours of training
                skipped += 1
                opt.zero_grad(set_to_none=True)
                del ids, att, lab
                torch.cuda.empty_cache()
                micro = (micro // grad_accum) * grad_accum
                print(f"  OOM - skipped a batch ({skipped} so far)", flush=True)
                continue
            run_loss += float(loss.detach())
            run_n += 1
            tok_seen += int(att.sum())
            micro += 1
            if micro % grad_accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                el = time.time() - t0
                rec = {"step": step, "loss": run_loss / run_n, "lr": lr_at(step),
                       "tok_per_s": tok_seen / el, "elapsed_s": el}
                log.append(rec)
                print(f"step {step}/{total_steps} loss {rec['loss']:.4f} "
                      f"lr {rec['lr']:.2e} {rec['tok_per_s']:.0f} tok/s "
                      f"{el/60:.1f} min", flush=True)
                run_loss, run_n = 0.0, 0
            if step % eval_every == 0 or step == total_steps:
                dl = evaluate_loss(model, enc_dev, tok.pad_token_id, device)
                log.append({"step": step, "dev_loss": dl})
                print(f"  dev loss {dl:.4f}", flush=True)
                model.save_pretrained(out_dir)
            if step >= total_steps:
                done = True
                break

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    meta = {
        "base_model": base_model, "load_in_4bit": load_in_4bit, "epochs": epochs, "batch_size": batch_size,
        "grad_accum": grad_accum, "lr": lr, "lora_r": lora_r, "lora_alpha": lora_alpha,
        "train_examples": len(enc_train), "steps": step, "oom_skipped_batches": skipped,
        "minutes": (time.time() - t0) / 60, "log": log,
    }
    (out_dir / "training_log.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-model", default=DEFAULT_BASE)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="disable gradient checkpointing (needs far more VRAM)")
    ap.add_argument("--load-in-4bit", action="store_true", help="QLoRA (needed for 3B/7B on 8 GB)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train-examples", type=int, default=0,
                    help="use only the first N training examples (0 = all)")
    a = ap.parse_args(argv)
    train(a.data_dir, a.out_dir, base_model=a.base_model, epochs=a.epochs,
          batch_size=a.batch_size, grad_accum=a.grad_accum, lr=a.lr,
          max_steps=a.max_steps, grad_ckpt=not a.no_grad_ckpt, seed=a.seed,
          load_in_4bit=a.load_in_4bit, max_train_examples=a.max_train_examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
