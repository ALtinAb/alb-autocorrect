"""Command-line interface.

    alb-autocorrect "text"                 correct a string (or stdin)
    alb-autocorrect correct "text"         same, explicit
    alb-autocorrect build-lexicon ...      build a frequency lexicon from a corpus
    alb-autocorrect make-errors ...        write a synthetic (correct,misspelled) CSV
    alb-autocorrect harvest ...            mine real diacritic-error pairs from a corpus
    alb-autocorrect evaluate ...           score a corrector run on a pairs CSV
    alb-autocorrect experiment ...         run the k-fold hypothesis experiment
    alb-autocorrect make-ft-data ...       build LoRA fine-tuning splits
    alb-autocorrect finetune ...           LoRA fine-tune a small Qwen model
    alb-autocorrect llm-study ...          test H1/H2/H3 with the fine-tuned LLM
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import sys
from pathlib import Path
from typing import List, Set, Tuple

from .corrector import correct


def _txt_files(input_dir: str) -> List[Path]:
    return sorted(Path(input_dir).rglob("*.txt"))


# --- correct ---------------------------------------------------------

def _cmd_correct(args: argparse.Namespace) -> int:
    from .config import Config

    raw = args.text if args.text is not None else sys.stdin.read()
    cfg = Config.from_env()
    if getattr(args, "llm", False):
        cfg = dataclasses.replace(cfg, use_llm=True)
    try:
        print(correct(raw, config=cfg))
    except Exception as e:  # noqa: BLE001
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_download_model(args: argparse.Namespace) -> int:
    from .llm import DEFAULT_MODEL_FILE, DEFAULT_MODEL_REPO, download_model

    path = download_model(args.repo or DEFAULT_MODEL_REPO,
                          args.file or DEFAULT_MODEL_FILE)
    print(f"model ready: {path}")
    print(f"set ALB_AUTOCORRECT_MODEL_PATH={path}  (or it is found automatically)",
          file=sys.stderr)
    return 0


# --- build-lexicon --------------------------------------------------

def _cmd_build_lexicon(args: argparse.Namespace) -> int:
    from .tools.build_lexicon import build, write_lexicon

    items = build(Path(args.input_dir), args.min_count, args.max_words)
    out = Path(args.output)
    write_lexicon(items, out)
    print(f"wrote {out} ({len(items):,} entries)", file=sys.stderr)
    return 0


# --- make-errors --------------------------------------------------

def _cmd_make_errors(args: argparse.Namespace) -> int:
    from .eval.dataset import (
        load_corpus_sentences,
        make_synthetic_pairs,
        write_pairs_csv,
    )

    sents = load_corpus_sentences(
        _txt_files(args.input_dir), require_diacritics=not args.allow_no_diacritics,
        max_sentences=args.max_sentences,
    )
    rng = random.Random(args.seed)
    pairs = make_synthetic_pairs(sents, rng, error_rate=args.error_rate)
    write_pairs_csv(Path(args.output), pairs)
    print(f"wrote {args.output} ({len(pairs):,} pairs from {len(sents):,} sentences)",
          file=sys.stderr)
    return 0


# --- harvest ----------------------------------------------------

def _cmd_harvest(args: argparse.Namespace) -> int:
    from .eval.dataset import write_pairs_csv
    from .eval.harvest import harvest_pairs
    from .lexicon import get_lexicon

    pairs = harvest_pairs(_txt_files(args.input_dir), get_lexicon(), max_pairs=args.max_pairs)
    write_pairs_csv(Path(args.output), pairs)
    print(f"wrote {args.output} ({len(pairs):,} real pairs)", file=sys.stderr)
    return 0


# --- evaluate --------------------------------------------------

def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .config import Config
    from .eval.dataset import read_pairs_csv
    from .eval.experiments import run_on_pairs

    pairs = read_pairs_csv(Path(args.pairs))
    cfg = Config(
        use_morphology=not args.no_morphology,
        use_frequency_ranking=not args.no_frequency,
    )
    scores = run_on_pairs(pairs, None if args.no_correction else cfg)
    for k, v in scores.as_dict().items():
        print(f"{k:24} {v:.4f}" if isinstance(v, float) else f"{k:24} {v}")
    return 0


# --- experiment ----------------------------------------------

def _cmd_experiment(args: argparse.Namespace) -> int:
    from .eval.dataset import load_corpus_sentences, read_pairs_csv
    from .eval import stats as st
    from .eval.experiments import (
        CONDITIONS,
        LLM_CONDITION,
        results_to_frame,
        run_experiment,
        run_lexicon_experiment,
        run_on_real_pairs,
        save_results,
        summarise,
    )

    def log(m: str) -> None:
        print(m, file=sys.stderr)

    def corpus_sentences():
        return load_corpus_sentences(_txt_files(args.input_dir), max_sentences=args.max_sentences)

    common = {"k": args.folds, "seed": args.seed, "progress": log}
    conds = {**CONDITIONS, **(LLM_CONDITION if args.llm else {})}
    if args.lexicons:
        lex = {}
        for item in args.lexicons.split(","):
            name, _, path = item.partition("=")
            lex[name.strip()] = Path(path.strip())
        results = run_lexicon_experiment(corpus_sentences(), lex, error_rate=args.error_rate, **common)
    elif args.pairs:
        results = run_on_real_pairs(read_pairs_csv(Path(args.pairs)), conditions=conds, **common)
    else:
        results = run_experiment(corpus_sentences(), error_rate=args.error_rate,
                                 conditions=conds, **common)

    frame = results_to_frame(results)
    cond_names = list(dict.fromkeys(frame.condition))
    print()
    print(summarise(results).to_string())
    print()
    if args.lexicons and len(cond_names) == 2:
        print("H3 (null: lexicon type does not change detection recall)")
        print("   " + st.h3(frame, cond_names[0], cond_names[1]).summary())
        print("   " + st.paired_test(frame, "word_accuracy", cond_names[0], cond_names[1]).summary())
    else:
        print("\n".join(st.report(frame, cond_names)))
    if args.out_dir:
        path = save_results(results, Path(args.out_dir))
        print(f"\nsaved: {path}", file=sys.stderr)
    return 0


# --- fine-tuning / LLM study --------------------------------------

def _cmd_make_ft_data(args: argparse.Namespace) -> int:
    from .finetune.data import SplitSizes, build_dataset

    counts = build_dataset(
        [Path(args.corpus)], Path(args.out_dir),
        SplitSizes(args.train, args.dev, args.test), seed=args.seed, stride=args.stride,
        short_diacritics=args.short_diacritics,
    )
    print(counts)
    return 0


def _cmd_finetune(args: argparse.Namespace) -> int:
    from .finetune.train import main as train_main

    return train_main(args.rest)


def _cmd_llm_study(args: argparse.Namespace) -> int:
    from .eval.llm_study import main as study_main

    return study_main(args.rest)


# --- parser ---------------------------------------------------

def _build_parser() -> Tuple[argparse.ArgumentParser, Set[str]]:
    """The parser and the names of its subcommands."""
    p = argparse.ArgumentParser(prog="alb-autocorrect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command")

    c = sub.add_parser("correct", help="correct a string or stdin")
    c.add_argument("text", nargs="?")
    c.add_argument("--llm", action="store_true", help="add the local-LLM second opinion")
    c.set_defaults(func=_cmd_correct)

    dm = sub.add_parser("download-model", help="download a GGUF model for --llm (one time)")
    dm.add_argument("--repo", help="Hugging Face repo id (default: Qwen2.5-1.5B-Instruct-GGUF)")
    dm.add_argument("--file", help="GGUF filename in that repo")
    dm.set_defaults(func=_cmd_download_model)

    b = sub.add_parser("build-lexicon", help="build a frequency lexicon")
    b.add_argument("--input-dir", required=True)
    b.add_argument("--output", required=True)
    b.add_argument("--min-count", type=int, default=3)
    b.add_argument("--max-words", type=int, default=0)
    b.set_defaults(func=_cmd_build_lexicon)

    m = sub.add_parser("make-errors", help="write a synthetic (correct,misspelled) CSV")
    m.add_argument("--input-dir", required=True)
    m.add_argument("--output", required=True)
    m.add_argument("--error-rate", type=float, default=0.15)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--max-sentences", type=int, default=0)
    m.add_argument("--allow-no-diacritics", action="store_true")
    m.set_defaults(func=_cmd_make_errors)

    h = sub.add_parser("harvest", help="mine real diacritic-error pairs from a corpus")
    h.add_argument("--input-dir", required=True)
    h.add_argument("--output", required=True)
    h.add_argument("--max-pairs", type=int, default=2000)
    h.set_defaults(func=_cmd_harvest)

    e = sub.add_parser("evaluate", help="score a corrector run on a pairs CSV")
    e.add_argument("--pairs", required=True)
    e.add_argument("--no-correction", action="store_true")
    e.add_argument("--no-morphology", action="store_true")
    e.add_argument("--no-frequency", action="store_true")
    e.set_defaults(func=_cmd_evaluate)

    x = sub.add_parser("experiment", help="run the k-fold hypothesis experiment")
    x.add_argument("--input-dir", default="corpus_txt")
    x.add_argument("--pairs", help="use a fixed pairs CSV instead of synthetic errors")
    x.add_argument("--lexicons", help='H3: "name=path.tsv,name=path.tsv" - swap lexicon, hold method fixed')
    x.add_argument("--folds", type=int, default=5)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--error-rate", type=float, default=0.15)
    x.add_argument("--max-sentences", type=int, default=2000)
    x.add_argument("--llm", action="store_true", help="also run the full+LLM condition")
    x.add_argument("--out-dir")
    x.set_defaults(func=_cmd_experiment)

    f = sub.add_parser("make-ft-data", help="build fine-tuning train/dev/test splits")
    f.add_argument("--corpus", default="corpus_txt/wiki/albanian_corpus.txt")
    f.add_argument("--out-dir", default="models/ft-data")
    f.add_argument("--train", type=int, default=14000)
    f.add_argument("--dev", type=int, default=300)
    f.add_argument("--test", type=int, default=1500)
    f.add_argument("--stride", type=int, default=40)
    f.add_argument("--seed", type=int, default=13)
    f.add_argument("--short-diacritics", action="store_true",
                   help="also drop ë/ç in 1-2 letter words (të, në ...) in train/dev; adds test_short.jsonl")
    f.set_defaults(func=_cmd_make_ft_data)

    t = sub.add_parser("finetune", help="LoRA fine-tune a Qwen model (needs the [train] extra)")
    t.add_argument("rest", nargs=argparse.REMAINDER, help="options of finetune.train")
    t.set_defaults(func=_cmd_finetune)

    ls = sub.add_parser("llm-study", help="run the H1/H2/H3 LLM study (needs the [train] extra)")
    ls.add_argument("rest", nargs=argparse.REMAINDER, help="options of eval.llm_study")
    ls.set_defaults(func=_cmd_llm_study)

    return p, set(sub.choices)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser, subcommands = _build_parser()
    if argv and argv[0] not in subcommands and not argv[0].startswith("-"):
        argv = ["correct", *argv]   # bare text: `alb-autocorrect "tekst"`
    elif not argv:
        argv = ["correct"]

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
