"""Smoke tests for the command-line interface."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from alb_autocorrect.cli import main


def _run(args) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(args)
    return code, buf.getvalue()


class TestCli(unittest.TestCase):
    def test_bare_text_is_corrected(self) -> None:
        code, out = _run(["Pershendetje"])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "Përshëndetje")

    def test_explicit_correct_subcommand(self) -> None:
        code, out = _run(["correct", "une"])
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "unë")

    def test_make_errors_and_evaluate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / "c"
            corpus.mkdir()
            (corpus / "a.txt").write_text(
                "Fëmijët luajnë në oborr me shokët e tyre çdo ditë të javës. "
                "Kjo është një fjali tjetër shumë e gjatë me disa fjalë të tjera. ",
                encoding="utf-8",
            )
            pairs = Path(td) / "pairs.csv"
            code, _ = _run([
                "make-errors", "--input-dir", str(corpus),
                "--output", str(pairs), "--error-rate", "0.5", "--seed", "0",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(pairs.exists())

            code, out = _run(["evaluate", "--pairs", str(pairs)])
            self.assertEqual(code, 0)
            self.assertIn("word_accuracy", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
