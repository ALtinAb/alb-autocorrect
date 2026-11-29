"""Build a plain word-list lexicon (``word<TAB>1``) from a dictionary source.

Used for the H3 experiment (dictionary word list vs corpus frequency list).
Two supported inputs:

* ``--albanianlanguage words.csv`` - the ``words.csv`` from the MIT-licensed
  ``albanianlanguage`` PyPI package (headwords of the Albanian dictionary).
* ``--hunspell sq_AL.dic`` - the Hunspell/MySpell ``sq_AL`` dictionary
  (GPL; ISO-8859-1). Base words only; affixes are not expanded here.

Neither source file is redistributed with this project - see
``docs/notes/external-resources.md``.
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from pathlib import Path

from .build_lexicon import ALB_ALPHABET, write_lexicon


def _ok(w: str) -> bool:
    return 2 <= len(w) <= 35 and all(c in ALB_ALPHABET for c in w)


def from_albanianlanguage(path: Path) -> set[str]:
    out: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            w = unicodedata.normalize("NFC", row["word"].strip().lower())
            if _ok(w):
                out.add(w)
    return out


def from_hunspell(path: Path) -> set[str]:
    raw = path.read_bytes().decode("iso-8859-1").splitlines()[1:]
    out: set[str] = set()
    for line in raw:
        w = unicodedata.normalize("NFC", line.split("/")[0].strip().lower())
        if _ok(w):
            out.add(w)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--albanianlanguage", type=Path)
    ap.add_argument("--hunspell", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    if args.albanianlanguage:
        words = from_albanianlanguage(args.albanianlanguage)
    elif args.hunspell:
        words = from_hunspell(args.hunspell)
    else:
        ap.error("give --albanianlanguage or --hunspell")

    write_lexicon([(w, 1) for w in sorted(words)], args.output)
    print(f"wrote {args.output} ({len(words):,} words)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
