"""Batched greedy inference for the spelling-correction LLM.

One class serves both experimental arms: with ``adapter=None`` it is the
prompt-only base model; with a LoRA adapter it is the fine-tuned model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .prompts import render_prompt


def load_base_model(base_model: str, load_in_4bit: bool = False):
    """The base model in bfloat16 (left on the CPU), or - with ``load_in_4bit`` - as
    NF4 4-bit weights on GPU 0 (QLoRA; needed for 3B / 7B on an 8 GB card)."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs.update(
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
    return AutoModelForCausalLM.from_pretrained(base_model, **kwargs)


class LlmCorrector:
    def __init__(
        self,
        base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter: Optional[Path] = None,
        device: str = "cuda",
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(base_model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        model = load_base_model(base_model, load_in_4bit)
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter))
            if not load_in_4bit:               # an adapter cannot be merged into 4-bit weights
                model = model.merge_and_unload()
        if not load_in_4bit:                   # 4-bit models are already on the GPU
            model = model.to(device)
        self.model = model.eval()
        self.label = f"{Path(base_model).name}" + (f"+{Path(adapter).name}" if adapter else "")

    def _generate_batch(self, prompts: List[str], max_new_tokens: int) -> List[str]:
        torch = self.torch
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tok.pad_token_id,
            )
        new = out[:, enc["input_ids"].shape[1]:]
        texts = self.tok.batch_decode(new, skip_special_tokens=True)
        return [t.strip().splitlines()[0].strip() if t.strip() else "" for t in texts]

    def generate(
        self,
        mode: str,
        texts: Sequence[str],
        batch_size: int = 32,
        progress: bool = False,
    ) -> List[str]:
        """Correct each text in ``mode`` ("sentence" or "word"); duplicates are
        computed once."""
        uniq = list(dict.fromkeys(texts))
        prompts = {t: render_prompt(self.tok, mode, t) for t in uniq}
        n_tok = {t: len(self.tok(t, add_special_tokens=False)["input_ids"]) for t in uniq}
        order = sorted(uniq, key=lambda t: n_tok[t])
        result: Dict[str, str] = {}
        for i in range(0, len(order), batch_size):
            chunk = order[i : i + batch_size]
            budget = int(1.6 * max(n_tok[t] for t in chunk)) + 8
            outs = self._generate_batch([prompts[t] for t in chunk], budget)
            result.update(zip(chunk, outs))
            if progress and (i // batch_size) % 10 == 0:
                print(f"  {mode}: {i + len(chunk)}/{len(order)}", flush=True)
        return [result[t] for t in texts]
