"""The correction pipeline: the public :func:`correct` entry point.

Pipeline stages:
    normalize -> tokenize -> generate candidates -> select -> re-join
"""

from __future__ import annotations

from typing import List, Optional

from .candidates import generate_candidates
from .config import Config
from .lexicon import get_lexicon
from .normalize import normalize, normalize_spacing_punctuation, normalize_whitespace
from .ranker import choose_best_candidate
from .tokenize import is_punct, is_word, tokenize


def _rejoin(tokens: List[str]) -> str:
    """Join tokens with single spaces, attaching punctuation to the previous token."""
    return "".join(
        tok if i == 0 or is_punct(tok) else " " + tok for i, tok in enumerate(tokens)
    )


def correct(text: str, *, config: Optional[Config] = None) -> str:
    """Correct Albanian ``text`` offline and return the corrected string.

    The correction is conservative: only out-of-vocabulary words that have a
    clearly better in-vocabulary candidate are changed. Normalization (Unicode,
    whitespace, punctuation spacing) is always applied.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    if text == "":
        return ""

    out = normalize(text)

    tokens = tokenize(out)
    if not tokens:
        return out

    cfg = config or Config.from_env()
    lex = get_lexicon(cfg)

    corrected: List[str] = []
    for tok in tokens:
        if is_word(tok):
            cands = generate_candidates(
                tok,
                lexicon=lex,
                max_edit_distance=2,
                max_candidates=40,
                use_morphology=cfg.use_morphology,
            )
            chosen = choose_best_candidate(tok, cands, lex, cfg)
            corrected.append(chosen if chosen else tok)
        else:
            corrected.append(tok)

    final = _rejoin(corrected)
    final = normalize_spacing_punctuation(normalize_whitespace(final))

    if cfg.use_llm:
        final = _llm_refine(final, cfg, lex)

    return final


_LLM_RERANKER = {}


def _llm_refine(text: str, cfg: Config, lexicon) -> str:
    """Guarded local-LLM second opinion (no-op if the LLM is unavailable)."""
    try:
        from .llm import LlmConfig, LlmReranker

        key = str(cfg.model_path)
        rr = _LLM_RERANKER.get(key)
        if rr is None:
            rr = LlmReranker(LlmConfig(model_path=cfg.model_path))
            _LLM_RERANKER[key] = rr
        return rr.refine(text, lexicon)
    except Exception:  # noqa: BLE001 - the LLM must never break correction
        return text
