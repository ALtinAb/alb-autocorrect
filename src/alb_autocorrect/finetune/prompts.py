"""Prompt templates shared by zero-shot prompting and fine-tuning.

The *same* prompts are used for the prompt-only arm and the fine-tuned arm, so
any difference between them is due to fine-tuning and nothing else.

Two modes support hypothesis H2 (sentence context vs isolated words):

* ``sentence`` - the model sees the whole (possibly misspelled) sentence.
* ``word``     - the model sees one word with no surrounding context.
"""

from __future__ import annotations

from typing import Dict, List

SENTENCE_SYSTEM = (
    "You are an Albanian spelling corrector. Fix spelling mistakes and restore "
    "missing diacritics (ë, ç). Keep every word and the word order. Reply with "
    "the corrected sentence only."
)

WORD_SYSTEM = (
    "You are an Albanian spelling corrector. The user gives one Albanian word "
    "that may be misspelled or missing diacritics (ë, ç). Reply with the "
    "corrected word only. If it is already correct, repeat it unchanged."
)

_SYSTEMS = {"sentence": SENTENCE_SYSTEM, "word": WORD_SYSTEM}


def messages(mode: str, text: str) -> List[Dict[str, str]]:
    """Chat messages (system + user) for ``mode`` in {"sentence", "word"}."""
    if mode not in _SYSTEMS:
        raise ValueError(f"unknown mode: {mode!r}")
    return [
        {"role": "system", "content": _SYSTEMS[mode]},
        {"role": "user", "content": text},
    ]


def render_prompt(tok, mode: str, text: str) -> str:
    """The chat-template string that ends where the model's reply starts."""
    return tok.apply_chat_template(messages(mode, text), tokenize=False, add_generation_prompt=True)
