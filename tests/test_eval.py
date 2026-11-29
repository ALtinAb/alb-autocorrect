"""Phase 3 tests: the evaluation framework."""

import random
import tempfile
import unittest
from pathlib import Path

from alb_autocorrect.eval.dataset import (
    Pair,
    corrupt_sentence,
    kfold,
    make_synthetic_pairs,
    read_pairs_csv,
    write_pairs_csv,
)
from alb_autocorrect.eval.metrics import score_pairs


class TestCorruption(unittest.TestCase):
    def test_token_count_is_preserved(self) -> None:
        rng = random.Random(0)
        s = "Fëmijët luajnë në oborr me shokët e tyre çdo ditë sot."
        for _ in range(50):
            noisy, changed = corrupt_sentence(s, rng, error_rate=0.5)
            self.assertEqual(len(noisy.split()), len(s.split()))

    def test_diacritic_is_the_common_error(self) -> None:
        rng = random.Random(1)
        s = "Kjo është një fjali shumë e gjatë me çdo lloj fjale të mundshme këtu."
        deacc = strip = 0
        for _ in range(200):
            noisy, changed = corrupt_sentence(s, rng, error_rate=0.3)
            for i in changed:
                o, n = s.split()[i], noisy.split()[i]
                if o.replace("ë", "e").replace("ç", "c") == n:
                    deacc += 1
                strip += 1
        self.assertGreater(deacc / max(strip, 1), 0.35)


class TestMetrics(unittest.TestCase):
    def test_perfect_correction(self) -> None:
        gold = ["Ai është këtu."]
        noisy = ["Ai eshte ketu."]
        pred = ["Ai është këtu."]
        s = score_pairs(gold, noisy, pred)
        self.assertEqual(s.detection_recall, 1.0)
        self.assertEqual(s.correction_accuracy, 1.0)
        self.assertEqual(s.word_accuracy, 1.0)

    def test_no_correction_baseline(self) -> None:
        gold = ["Ai është këtu."]
        noisy = ["Ai eshte ketu."]
        s = score_pairs(gold, noisy, list(noisy))
        self.assertEqual(s.n_flagged, 0)
        self.assertEqual(s.correction_accuracy, 0.0)
        self.assertAlmostEqual(s.word_accuracy, 1 / 3)

    def test_false_positive_hurts_precision(self) -> None:
        gold = ["Ai është këtu."]
        noisy = ["Ai është këtu."]
        pred = ["Ai është aty."]  # changed a correct word
        s = score_pairs(gold, noisy, pred)
        self.assertEqual(s.n_errors, 0)
        self.assertEqual(s.detection_precision, 0.0)


class TestPlumbing(unittest.TestCase):
    def test_csv_roundtrip(self) -> None:
        pairs = [Pair("Ai është këtu.", "Ai eshte ketu.", "synthetic")]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pairs.csv"
            write_pairs_csv(p, pairs)
            back = read_pairs_csv(p)
        self.assertEqual(back[0].correct, pairs[0].correct)
        self.assertEqual(back[0].noisy, pairs[0].noisy)

    def test_kfold_partitions(self) -> None:
        items = list(range(37))
        folds = kfold(items, 5, seed=0)
        self.assertEqual(len(folds), 5)
        test_union = sorted(x for _, test in folds for x in test)
        self.assertEqual(test_union, items)

    def test_make_synthetic_pairs_smoke(self) -> None:
        sents = ["Kjo është një fjali provë me disa fjalë të ndryshme këtu sot."]
        pairs = make_synthetic_pairs(sents, random.Random(0), error_rate=0.5)
        self.assertEqual(len(pairs), 1)


class TestUniformLexicon(unittest.TestCase):
    """H3: a plain word list (no frequencies) must still drive corrections."""

    def _dict_config(self, td: str):
        from alb_autocorrect import Config

        p = Path(td) / "dict.tsv"
        p.write_text(
            "\n".join(f"{w}\t1" for w in
                      ["unë", "është", "shumë", "mirë", "libër", "çudi",
                       "fëmijë", "jam", "kam", "dhe"]) + "\n",
            encoding="utf-8",
        )
        return Config(lexicon_path=p)

    def test_is_uniform_flag(self) -> None:
        from alb_autocorrect.lexicon import load_lexicon_from_path

        with tempfile.TemporaryDirectory() as td:
            cfg = self._dict_config(td)
            lex = load_lexicon_from_path(cfg.lexicon_path)
            self.assertTrue(lex.is_uniform)

    def test_dictionary_lexicon_still_restores_diacritics(self) -> None:
        from alb_autocorrect import correct

        with tempfile.TemporaryDirectory() as td:
            cfg = self._dict_config(td)
            self.assertEqual(correct("une", config=cfg), "unë")
            self.assertEqual(correct("cudi", config=cfg), "çudi")


if __name__ == "__main__":
    unittest.main(verbosity=2)
