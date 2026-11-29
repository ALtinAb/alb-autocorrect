"""Phase 1 regression tests: noisy-channel ranking and diacritic restoration.

These lock in the fix for the pre-Phase-1 bug where frequency-only ranking
produced confident wrong corrections (``une`` -> ``në``, ``mire`` -> ``me``).
They run against the bundled default lexicon.
"""

import unittest

from alb_autocorrect import correct
from alb_autocorrect.channel import (
    deaccent,
    is_diacritic_restoration,
    weighted_edit_distance,
)


class TestDiacriticRestoration(unittest.TestCase):
    def test_uncommon_deaccented_words_are_restored(self) -> None:
        for wrong, right in [
            ("une", "unë"),
            ("eshte", "është"),
            ("pune", "punë"),
            ("neser", "nesër"),
            ("shume", "shumë"),
            ("mire", "mirë"),
        ]:
            self.assertEqual(correct(wrong), right, wrong)

    def test_oov_c_cedilla_is_restored(self) -> None:
        self.assertEqual(correct("cudi"), "çudi")

    def test_sentence_of_deaccented_words(self) -> None:
        self.assertEqual(
            correct("Pershendetje, une kam shume libra."),
            "Përshëndetje, unë kam shumë libra.",
        )

    def test_capitalisation_is_preserved(self) -> None:
        self.assertEqual(correct("Femijet luajne."), "Fëmijët luajnë.")


class TestConservatism(unittest.TestCase):
    def test_common_diacritic_free_words_untouched(self) -> None:
        for w in ["se", "te", "ne", "me", "dhe", "do", "libra", "nga", "por"]:
            self.assertEqual(correct(w), w, w)

    def test_correct_text_is_left_alone(self) -> None:
        for s in [
            "Ai është këtu.",
            "Kjo është një fjali e saktë pa gabime.",
            "Unë jam mirë dhe ti je mirë.",
        ]:
            self.assertEqual(correct(s), s, s)

    def test_single_characters_never_corrected(self) -> None:
        self.assertEqual(correct("a e i u o"), "a e i u o")

    def test_no_confident_wrong_correction(self) -> None:
        # the canonical regression: must NOT become "në"
        self.assertEqual(correct("une"), "unë")
        # must NOT drop the inflection to a base form
        self.assertNotIn(correct("karrocierin"), {"karrocieri", "karrocier"})


class TestChannelHelpers(unittest.TestCase):
    def test_deaccent(self) -> None:
        self.assertEqual(deaccent("çudirë"), "cudire")

    def test_is_diacritic_restoration(self) -> None:
        self.assertTrue(is_diacritic_restoration("une", "unë"))
        self.assertFalse(is_diacritic_restoration("une", "në"))

    def test_diacritic_edit_is_cheap(self) -> None:
        self.assertLess(
            weighted_edit_distance("shume", "shumë"),
            weighted_edit_distance("shume", "shqip"),
        )
        self.assertLessEqual(weighted_edit_distance("une", "unë"), 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
