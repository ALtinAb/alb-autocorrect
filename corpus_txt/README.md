# corpus_txt

Text corpora used to build frequency lexicons and evaluation sets.

| Path | Contents | Notes |
|---|---|---|
| `books/` | 3 Albanian literary works (translated novels), ~91k tokens | Copyright: translations still in copyright. Used locally for frequency counts only; **do not redistribute the raw text**. For a releasable corpus use the Wikipedia-derived data. |
| `wiki/albanian_corpus.txt` | Albanian Wikipedia plain-text dump, ~300 MB | **Not stored in git** (size). CC BY-SA 3.0 / GFDL. See "Regenerating" below. |
| `test.txt` | 4 hand-written sentences | Smoke-test fixture. |

## Regenerating the Wikipedia corpus

1. Download the latest `sqwiki-latest-pages-articles.xml.bz2` from
   <https://dumps.wikimedia.org/sqwiki/>.
2. Extract plain text (e.g. `wikiextractor` or `wikiextractor`-style tooling)
   into `wiki/albanian_corpus.txt`.
3. Build a lexicon:
   `python -m alb_autocorrect.tools.build_lexicon --input-dir corpus_txt/wiki --output lexicons/sq_wiki.tsv --min-count 3`
