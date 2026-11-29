from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Config:
    """
    Runtime configuration for alb-autocorrect.

    lexicon_path:
        Optional path to a TSV/whitespace file:
          word<TAB|space>count[<TAB|space>TAG]
        Supported TAG:
          - PROPN  (proper noun; allow title-casing when enabled)

    titlecase_proper_nouns:
        If True, corrections that are tagged PROPN may be title-cased (e.g., "tiranë" -> "Tiranë")
        even if the original was lowercase.

    use_morphology:
        If True, use the rule-based Albanian morphology module to (a) skip
        correction of words that are valid inflected forms of a known stem and
        (b) enrich the candidate pool with correctly spelled inflections.
        Turning it off gives the "edit distance only" condition for hypothesis
        H2.

    use_frequency_ranking:
        If True (default), rank candidates by the noisy-channel score
        (word frequency x edit probability). If False, rank by edit distance
        alone - the baseline condition for hypothesis H1.

    use_llm:
        If True, pass the rule-based correction through a local GGUF language
        model as a guarded second opinion (see alb_autocorrect.llm). Requires
        the ``llm`` extra and a downloaded model. Off by default.

    model_path:
        Explicit path to a GGUF model file for ``use_llm``. Falls back to
        ALB_AUTOCORRECT_MODEL_PATH, then the download cache.
    """
    lexicon_path: Optional[Path] = None
    titlecase_proper_nouns: bool = False
    use_morphology: bool = True
    use_frequency_ranking: bool = True
    use_llm: bool = False
    model_path: Optional[Path] = None

    @staticmethod
    def _flag(name: str, default: bool) -> bool:
        import os

        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            return default
        return raw in {"1", "true", "yes", "on"}

    @staticmethod
    def from_env() -> "Config":
        import os

        p = os.environ.get("ALB_AUTOCORRECT_LEXICON_PATH")
        mp = os.environ.get("ALB_AUTOCORRECT_MODEL_PATH")
        return Config(
            lexicon_path=Path(p) if p else None,
            model_path=Path(mp) if mp else None,
            titlecase_proper_nouns=Config._flag("ALB_AUTOCORRECT_TITLECASE_PROPN", False),
            use_morphology=Config._flag("ALB_AUTOCORRECT_MORPHOLOGY", True),
            use_frequency_ranking=Config._flag("ALB_AUTOCORRECT_FREQ_RANKING", True),
            use_llm=Config._flag("ALB_AUTOCORRECT_LLM", False),
        )

