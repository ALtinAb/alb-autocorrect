"""Phase 6 tests: the LLM safety gate (no model needed)."""

import tempfile
import unittest
from pathlib import Path

from alb_autocorrect.lexicon import load_lexicon_from_path
from alb_autocorrect.llm import _is_safe, resolve_model_path


def _lex(td: str):
    p = Path(td) / "l.tsv"
    p.write_text("\n".join(f"{w}\t{c}" for w, c in [
        ("është", 500), ("shumë", 500), ("mirë", 400), ("këtu", 300),
        ("aty", 200), ("përshëndetje", 100), ("libër", 100), ("nesër", 100),
    ]) + "\n", encoding="utf-8")
    return load_lexicon_from_path(p)


class TestLlmSafetyGate(unittest.TestCase):
    def test_accepts_diacritic_only_fix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lex = _lex(td)
            self.assertTrue(_is_safe("Ai eshte ketu", "Ai është këtu", lex))

    def test_rejects_word_count_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lex = _lex(td)
            self.assertFalse(_is_safe("Ai është këtu", "Ai është këtu sot", lex))

    def test_rejects_rephrase_to_oov(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lex = _lex(td)
            # "banon" is not in the lexicon -> unsafe substitution
            self.assertFalse(_is_safe("Ai është këtu", "Ai banon këtu", lex))

    def test_rejects_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(_is_safe("Ai është këtu", "", _lex(td)))

    def test_rejects_distant_word_swap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lex = _lex(td)
            # "këtu" -> "aty": both known but a rephrase, not a spelling fix
            self.assertFalse(_is_safe("Ai është këtu", "Ai është aty", lex))

    def test_rejects_misplaced_diacritic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lex = _lex(td)
            # "neser" -> "nësër": deaccent-equal but not a real word (correct is
            # "nesër"). A weak model does exactly this.
            self.assertFalse(_is_safe("Do vij neser", "Do vij nësër", lex))
            self.assertTrue(_is_safe("Do vij neser", "Do vij nesër", lex))


class TestModelResolution(unittest.TestCase):
    def test_no_model_returns_none_or_path(self) -> None:
        r = resolve_model_path(Path("/definitely/not/here.gguf"))
        self.assertTrue(r is None or r.suffix == ".gguf")

    def test_prepare_cuda_dlls_never_raises(self) -> None:
        from alb_autocorrect.llm import _prepare_cuda_dlls

        _prepare_cuda_dlls()  # no CUDA / non-Windows -> silent no-op

    def test_gpu_layers_env_override(self) -> None:
        import os

        from alb_autocorrect.llm import LlmConfig

        os.environ["ALB_AUTOCORRECT_LLM_GPU_LAYERS"] = "0"
        try:
            self.assertEqual(LlmConfig().n_gpu_layers, 0)
        finally:
            os.environ.pop("ALB_AUTOCORRECT_LLM_GPU_LAYERS", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
