"""Fine-tuning data builder, prompts and the H2/H3 helpers (no GPU / torch needed)."""

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from alb_autocorrect.eval.dataset import corrupt_sentence
from alb_autocorrect.eval.h1_analysis import gated_predictions
from alb_autocorrect.eval.length_analysis import (
    TokenRecord,
    bucket_label,
    by_bucket,
    length_vs_frequency,
    logistic_regression,
    short_vs_long,
    token_records,
)
from alb_autocorrect.lexicon import Lexicon
from alb_autocorrect.eval.llm_study import _same_length_or_fallback
from alb_autocorrect.finetune.data import (
    SplitSizes,
    build_dataset,
    read_jsonl,
    training_examples,
)
from alb_autocorrect.finetune.prompts import messages
from alb_autocorrect.tokenize import words as tokenize_words


class TestPrompts(unittest.TestCase):
    def test_modes(self) -> None:
        for mode in ("sentence", "word"):
            m = messages(mode, "shume")
            self.assertEqual([x["role"] for x in m], ["system", "user"])
            self.assertEqual(m[1]["content"], "shume")

    def test_unknown_mode(self) -> None:
        with self.assertRaises(ValueError):
            messages("paragraph", "x")


class TestTrainingExamples(unittest.TestCase):
    def test_sentence_and_word_examples(self) -> None:
        gold = "Fëmijët luajnë në oborr me shokët e tyre çdo ditë të javës."
        ex = training_examples(gold, random.Random(0))
        self.assertEqual(ex[0]["mode"], "sentence")
        self.assertEqual(ex[0]["output"], gold)
        words = [e for e in ex if e["mode"] == "word"]
        self.assertTrue(1 <= len(words) <= 3)
        for w in words:
            self.assertNotIn(" ", w["output"])        # one word in, one word out

    def test_short_word_diacritics_are_optional_and_separate(self) -> None:
        gold = "Ai tha që të vijë në shtëpi me të dhe të rrijë në oborr."
        plain = [corrupt_sentence(gold, random.Random(s), error_rate=0.3)[0] for s in range(40)]
        short = [corrupt_sentence(gold, random.Random(s), error_rate=0.3, short_rng=random.Random(100 + s))[0]
                 for s in range(40)]
        changed = 0
        for p, s in zip(plain, short):
            pw, sw = tokenize_words(p), tokenize_words(s)
            self.assertEqual(len(pw), len(sw))
            for a, b in zip(pw, sw):
                if a != b:                           # only short words differ, only by the diacritic
                    changed += 1
                    self.assertIn((a, b), {("të", "te"), ("në", "ne"), ("që", "qe")})
        self.assertGreater(changed, 0)
        for p in plain:                              # default: short words are never corrupted
            for g, n in zip(tokenize_words(gold), tokenize_words(p)):
                if len(g) <= 2:
                    self.assertEqual(g, n)


class TestBuildDataset(unittest.TestCase):
    def test_splits_are_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / "c.txt"
            words = ["shkollë", "çdo", "ditë", "nënë", "vëllai", "fëmijë", "pyetje", "përgjigje"]
            rng = random.Random(1)
            lines = []
            for i in range(400):
                body = " ".join(rng.choice(words) for _ in range(9))
                lines.append(f"Kjo {body} është fjalia numër {'abcdefghij'[i % 10]}{'klmnopqrst'[i // 10 % 10]}{'uvwxyzabcd'[i // 100]}.")
            corpus.write_text(" ".join(lines), encoding="utf-8")
            out = Path(td) / "out"
            counts = build_dataset([corpus], out, SplitSizes(train=40, dev=5, test=10), seed=3, stride=1)
            self.assertEqual(counts["test_sentences"], 10)
            test = read_jsonl(out / "test.jsonl")
            train = read_jsonl(out / "train.jsonl")
            test_gold = {r["gold"] for r in test}
            train_gold = {r["output"] for r in train if r["mode"] == "sentence"}
            self.assertFalse(test_gold & train_gold)
            self.assertTrue((out / "manifest.json").exists())
            self.assertEqual(json.loads((out / "manifest.json").read_text())["stride"], 1)


class TestLengthAnalysis(unittest.TestCase):
    def test_bucket_label(self) -> None:
        self.assertEqual(bucket_label(2), "1-2")
        self.assertEqual(bucket_label(4), "3-4")
        self.assertEqual(bucket_label(12), "9+")

    def test_token_records_alignment(self) -> None:
        rec = token_records(["ai është këtu"], ["ai eshte ketu"], ["ai është ketu"])
        self.assertEqual(len(rec), 3)
        self.assertTrue(rec[1].is_error and rec[1].ok)
        self.assertTrue(rec[2].is_error and not rec[2].ok)

    def test_short_words_worse_is_detected(self) -> None:
        recs = []
        # 40 short misspelled words, 90% left wrong; 40 long ones, 10% left wrong
        for i in range(40):
            wrong = i % 10 != 0
            recs.append(TokenRecord(i, 3, "abc", "abd", "abx" if wrong else "abc"))
        for i in range(40):
            wrong = i % 10 == 0
            recs.append(TokenRecord(100 + i, 9, "abcdefghi", "abcdefghx", "zzzzzzzzz" if wrong else "abcdefghi"))
        res = short_vs_long(recs, short_max=4)
        r = res["miscorrection (misspelled tokens)"]
        self.assertGreater(r["rate_short"], r["rate_long"])
        self.assertLess(r["p"], 0.001)
        self.assertGreater(r["odds_ratio"], 1)
        self.assertEqual(len(by_bucket(recs)), 5)

    def test_logistic_regression_recovers_slope(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=4000)
        y = (rng.random(4000) < 1 / (1 + np.exp(-(0.5 + 1.2 * x)))).astype(int)
        fit = logistic_regression(x[:, None], y, groups=np.arange(4000) // 4)
        self.assertAlmostEqual(fit["coef"][1], 1.2, delta=0.15)
        self.assertLess(fit["p"][1], 1e-6)

    def test_length_vs_frequency_separates_the_two(self) -> None:
        # failure depends on frequency only; short words are the frequent ones
        rng = np.random.default_rng(1)
        freq, recs = {}, []
        for i in range(3000):
            length = int(rng.integers(3, 11))
            f = int(10 ** max(0.0, 6 - 0.5 * length + rng.normal(0, 0.8)))
            word = f"w{i}".ljust(length, "x")
            freq[word] = f
            wrong = rng.random() < 1 / (1 + np.exp(-(2.0 - 0.9 * np.log10(f + 1))))
            recs.append(TokenRecord(i, length, word, word + "?", "zzz" if wrong else word))
        res = length_vs_frequency(recs, lambda w: freq.get(w, 0))
        self.assertGreater(res["length only"]["per letter"]["odds_ratio"], 1.1)      # confounded
        both = res["length + frequency"]
        self.assertLess(both["per tenfold frequency"]["odds_ratio"], 0.6)
        self.assertGreater(both["per letter"]["p"], 0.01)                            # no effect of its own

    def test_morphology_gate_accepts_regular_inflection(self) -> None:
        lex = Lexicon({"shtëpi": 50, "një": 100}, set())
        noisy, llm, rules = ["nje shtepive"], ["një shtëpive"], ["nje shtepive"]
        self.assertEqual(gated_predictions(noisy, llm, rules, lex, "rules_then_llm_gate"), ["një shtepive"])
        self.assertEqual(gated_predictions(noisy, llm, rules, lex, "rules_then_llm_morph_gate"), ["një shtëpive"])

    def test_fallback_when_word_count_changes(self) -> None:
        outs, bad = _same_length_or_fallback(["ai eshte aty", "ai eshte aty"],
                                             ["Ai është aty", "Ai është"])
        self.assertEqual(outs, ["Ai është aty", "ai eshte aty"])
        self.assertEqual(bad, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
