import os
import tempfile
from pathlib import Path
import unittest

from alb_autocorrect import Config, correct
from alb_autocorrect.candidates import generate_candidates
from alb_autocorrect.lexicon import load_default_lexicon


class TestStep22(unittest.TestCase):
    def test_basic_spacing(self) -> None:
        self.assertEqual(correct("Sot ,si je?"), "Sot, si je?")

    def test_diacritic_candidate(self) -> None:
        lex = load_default_lexicon()
        cands = generate_candidates("shume", lexicon=lex, max_edit_distance=1)
        self.assertIn("shumë", cands)

    def test_conservative_apply_builtin(self) -> None:
        self.assertEqual(correct("Pershendetje, si je?"), "Përshëndetje, si je?")

    def test_user_lexicon_lowercase_default(self) -> None:
        # Without PROPN titlecasing, lowercase stays lowercase.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lex.tsv"
            p.write_text("tiranë\t999999\nsot\t999999\n", encoding="utf-8")
            cfg = Config(lexicon_path=p)
            self.assertEqual(correct("Sot tirane", config=cfg), "Sot tiranë")

    def test_user_lexicon_propn_titlecase(self) -> None:
        # If tagged PROPN and enabled, we title-case.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lex.tsv"
            p.write_text("tiranë\t999999\tPROPN\nsot\t999999\n", encoding="utf-8")
            cfg = Config(lexicon_path=p, titlecase_proper_nouns=True)
            self.assertEqual(correct("Sot tirane", config=cfg), "Sot Tiranë")

    def test_user_lexicon_via_env_propn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lex.tsv"
            p.write_text("tiranë\t999999\tPROPN\nsot\t999999\n", encoding="utf-8")

            os.environ["ALB_AUTOCORRECT_LEXICON_PATH"] = str(p)
            os.environ["ALB_AUTOCORRECT_TITLECASE_PROPN"] = "1"
            try:
                self.assertEqual(correct("Sot tirane"), "Sot Tiranë")
            finally:
                os.environ.pop("ALB_AUTOCORRECT_LEXICON_PATH", None)
                os.environ.pop("ALB_AUTOCORRECT_TITLECASE_PROPN", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
