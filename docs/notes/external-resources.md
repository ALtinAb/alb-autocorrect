# External resources (not bundled)

These are used to *inform* or *evaluate* the project but are not shipped inside
the `alb-autocorrect` wheel (licensing, or size).

## Hunspell / MySpell `sq_AL` dictionary — reference for morphology

- Source: L. Kelmendi, *Albanian dictionary* v1.2 (2009). Mirror:
  <https://github.com/elastic/hunspell/tree/master/dicts/sq_AL>
  (original: `http://www.shkenca.org/`).
- License: **GPL-2.0-or-later** — copyleft, incompatible with this project's MIT
  wheel, so it is **not redistributed here**.
- Use in this project: the affix file (`sq_AL.aff`) was read as a cross-check
  when writing `src/alb_autocorrect/morphology.py`. Grammatical paradigms and
  the `REP` confusion list are facts, not copyrightable expression; the code is
  original. Kelmendi's dictionary is cited in the thesis.
- `sq_AL.dic` (~229k words) is a good candidate for the H3 "curated dictionary"
  lexicon source (loaded at runtime by the user, still under GPL).

## GitHub Typo Corpus — real misspelling pairs (Phase 3)

- <https://github.com/mhagiwara/github-typo-corpus> — 350k+ edits, 15+ languages.
- Filter for `lang == "sq"` to get real Albanian typo -> correction pairs.

## Albanian Wikipedia dump — corpus (Phase 1/3)

- <https://dumps.wikimedia.org/sqwiki/> — CC BY-SA 3.0 / GFDL. Current snapshot:
  <https://dumps.wikimedia.org/sqwiki/20260501/> (Wikimedia refreshes monthly;
  any later dump works as a drop-in for `build-lexicon`).
- Already used to build `src/alb_autocorrect/data/sq_freq.txt.gz`. See
  `corpus_txt/README.md` for regeneration.

## Related Albanian NLP work (literature, not used as code/data)

- Shehu, V., & Kryeziu, L. (2023). *Pre-training MLM using BERT for the
  Albanian language*. SEEU Review, 18(1). <https://doi.org/10.2478/seeur-2023-0035>
  — masked-LM pre-training for Albanian, published in SEEU's own journal;
  general-purpose, not spelling-correction. Cited in Lit. Review §2.2 and as a
  future-work base model (§6.2).
- Hu, Y., Jing, X., Ko, Y., & Rayz, J. T. (2021). *Misspelling correction with
  pre-trained contextual language model*. <https://arxiv.org/abs/2101.03204> —
  ranks edit-distance candidates with BERT instead of raw frequency; same
  hybrid structure as this thesis. Cited in §2.1.
- Visoka, K. (n.d.). *Qwen3-Embedding-4B-Shqip* [model].
  <https://huggingface.co/Kushtrim/Qwen3-Embedding-4B-Shqip> — a Qwen3
  embedding model LoRA-fine-tuned for Albanian semantic search on ~156k
  newspaper passage pairs. Not a spelling corrector, but concrete evidence
  that LoRA-fine-tuning a small Qwen model for an Albanian-specific task is
  practical — the basis of the "fine-tune rather than prompt" future-work item
  (§6.2) for the Phase 6 LLM layer.
- Hunspell project homepage: <https://hunspell.github.io/> — the live home of
  the Hunspell engine that ships `sq_AL` (Kelmendi, 2009, above); no Albanian-
  or Kadriu-specific content on the page itself.

None of the six links supplied by the candidate is authored by Prof. Arbana
Kadriu; her own cited work remains Kadriu (2013), the NLTK tagger paper already
in the Application bibliography.

## Prof. Arbana Kadriu's other Albanian-NLP work (found via Google Scholar)

Her Scholar profile (scholar.google.com/citations?user=ge2jXhgAAAAJ) lists 45
works / 256 citations. Beyond Kadriu (2013), already cited, the directly
relevant ones (added to thesis §2.4 and References) are:

| Paper | Year | Venue | Topic |
|---|---|---|---|
| Kadriu & Abazi, "A comparison of algorithms for text classification of Albanian news articles" | 2017 | conference (venue unconfirmed) | Albanian text classification |
| Kadriu, Abazi & Abazi, "Albanian text classification: Bag of words model and word analogies" | 2019 | Business Systems Research | Albanian text representation |
| Misini, Kadriu & Canhasi, "A survey on authorship analysis tasks and techniques" | 2022 | venue unconfirmed | authorship analysis |
| Misini, Kadriu & Canhasi, "Albanian authorship attribution model" | 2023 | MECO 2023 | Albanian authorship attribution |
| Misini, Canhasi, Kadriu & Fetahi, "Automatic authorship attribution in Albanian texts" | 2024 | PLOS ONE | Albanian authorship attribution |
| Misini, Kadriu & Canhasi, "Authorship classification techniques: bridging textual domains and languages" | 2024 | venue unconfirmed | cross-lingual authorship |
| Rista & Kadriu, "Automatic speech recognition: a comprehensive survey" | 2020 | venue unconfirmed | ASR survey |
| Rista & Kadriu, "CASR: a corpus for Albanian speech recognition" | 2021 | MIPRO 2021 | Albanian ASR corpus |
| Rista & Kadriu, "A model for Albanian speech recognition using end-to-end deep learning techniques" | 2022 | Interdisciplinary J. of Research and Development | Albanian ASR |

**⚠ Excluded — retracted:** Rista & Kadriu, "Designing an ASR Corpus for the
Albanian Language" (MDPI *Engineering Proceedings*, 2023) was **retracted by
the publisher**. Do not cite it; the non-retracted CASR (MIPRO 2021) paper
above covers the same corpus-building ground.

Several venues above (marked "unconfirmed") couldn't be verified — ResearchGate
and Scholar blocked automated fetches. Before submission, pull the exact
venue/DOI for each from Prof. Kadriu's CV
(seeu.edu.mk/en/~a.kadriu/Arbana-Kadriu-SEEU-CV.pdf) or her Scholar profile.

## H3 lexicon sources (dictionary word list vs corpus frequency list)

The `ErkanCelik96/albanianlanguage` repo named in the thesis Application is
**gone (404)**. Substitutes used:

| H3 lexicon | source | licence | built with |
|---|---|---|---|
| `lexicons/sq_dict_albanianlanguage.tsv` (36k headwords) | `words.csv` from the `albanianlanguage` PyPI package (F. Qosja) — headwords of the Albanian dictionary | MIT | `python -m alb_autocorrect.tools.build_dict_lexicon --albanianlanguage words.csv --output lexicons/sq_dict_albanianlanguage.tsv` |
| `lexicons/sq_hunspell.tsv` (212k words) | Hunspell `sq_AL.dic` base words | GPL — **not committed**, rebuild locally | `python -m alb_autocorrect.tools.build_dict_lexicon --hunspell sq_AL.dic --output lexicons/sq_hunspell.tsv` |
| `lexicons/sq_lexicon_wiki60k.tsv` (60k) | Albanian Wikipedia + literary corpus, with frequencies | CC BY-SA (source) | `alb-autocorrect build-lexicon --input-dir corpus_txt --output ... --min-count 4 --max-words 60000` |

`albanianlanguage` package: `pip download albanianlanguage --no-deps`, unpack,
the file is `albanianlanguage/data/words.csv`.

Also available but unused: <https://github.com/its0x08/albanian-wordlist> —
inspected: it's a security/hashcat wordlist (names + public wordlists + crack
rules, Unlicense), not a curated linguistic dictionary, so `albanianlanguage`
was the better fit for the "dictionary" arm of H3.
