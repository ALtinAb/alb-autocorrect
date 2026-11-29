"""Phase 2 tests: rule-based Albanian morphology and its effect on correction."""

import unittest

from alb_autocorrect import Config, correct
from alb_autocorrect.lexicon import load_default_lexicon
from alb_autocorrect import morphology as morph


class TestAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.lex = load_default_lexicon()

    def test_definite_and_case_endings_segment_to_known_stem(self) -> None:
        # "libra" is a common lexicon word; its oblique/definite forms should
        # analyse back to it.
        for form in ["librave", "librat"]:
            analyses = morph.analyze(form, self.lex)
            self.assertTrue(
                any(a.stem == "libra" for a in analyses),
                f"{form}: {analyses}",
            )

    def test_is_plausible_form_accepts_regular_inflection(self) -> None:
        self.assertTrue(morph.is_plausible_form("librave", self.lex))

    def test_is_plausible_form_rejects_gibberish(self) -> None:
        self.assertFalse(morph.is_plausible_form("asdfgh", self.lex))
        self.assertFalse(morph.is_plausible_form("xkcd", self.lex))


class TestMorphologyInCorrection(unittest.TestCase):
    def test_valid_inflected_oov_form_is_not_mangled(self) -> None:
        # An in-vocabulary-stem inflection must survive correction untouched
        # when morphology is on.
        cfg = Config(use_morphology=True)
        for w in ["librave", "librat"]:
            self.assertEqual(correct(w, config=cfg), w, w)

    def test_morphology_can_be_disabled_for_experiments(self) -> None:
        # Both settings must still produce a string and keep diacritic fixes.
        self.assertEqual(
            correct("une", config=Config(use_morphology=False)), "unë"
        )
        self.assertEqual(
            correct("une", config=Config(use_morphology=True)), "unë"
        )

    def test_frequency_ranking_toggle(self) -> None:
        # H1 baseline flag must be accepted and still return a string.
        out = correct("Pershendetje", config=Config(use_frequency_ranking=False))
        self.assertIsInstance(out, str)


if __name__ == "__main__":
    unittest.main(verbosity=2)
