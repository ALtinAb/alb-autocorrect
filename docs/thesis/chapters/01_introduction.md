# 1. Introduction

Writing aids such as spell checkers and autocorrect are an almost invisible part of everyday digital communication. A person who types a message in English, German or Spanish is corrected silently, dozens of times a day, by software that has been refined for decades. For speakers of Albanian the situation is different: the tools that exist are few, they are rarely evaluated, and most of them do not handle the features that make written Albanian difficult. This thesis designs, builds and evaluates an autocorrect system for Albanian, and uses it to ask a question that has become central in language technology: do Large Language Models (LLMs) correct text better than the classical methods they are replacing?

## 1.1. Context and Importance

Albanian is spoken by roughly seven million people in Albania, Kosovo, North Macedonia, Montenegro and a large diaspora. In computational terms it is a *low-resource* language: annotated corpora, lexical databases and pre-trained models are scarce compared with the major European languages [@kastrati2022]. Surveys of the field describe a small number of taggers, stemmers and task-specific corpora, most of them created by individual research groups, and very few maintained tools that an ordinary user or developer can install.

Two properties of the language make spelling correction particularly relevant. The first is orthographic. Standard Albanian uses two letters that are not part of the basic Latin alphabet, **ë** and **ç**. They are not decorative: *ë* is one of the most frequent letters of the language. In the 34 million word tokens of the Albanian Wikipedia that underlie the lexicon built for this thesis, ë accounts for 7.9 % of all letters, and 38.7 % of all running words contain ë or ç (author's measurement, §2.3). On mobile keyboards, in chat applications and on social media these letters are routinely dropped: people write *une* for *unë* (“I”), *eshte* for *është* (“is”) or *cudi* for *çudi* (“wonder”). The practice is so common that it reaches edited text too: the diacritic-free form *eshte* occurs more than six thousand times in the Albanian Wikipedia. Dropping the diacritics is not harmless. Many pairs of words differ only in these letters (*pare* “money” and *parë* “seen, first”; *ne* “we” and *në* “in”), so the reader has to restore them from context, and software that processes the text performs worse. Hoxha and Baxhaku report a considerable drop in the accuracy of Albanian language identification on documents that lack ë and ç [@hoxha2019].

The second property is morphological. Albanian is heavily inflected. A noun changes its form for number, case and definiteness, and the definite article is a suffix (*shkollë* “school”, *shkolla* “the school”, *shkollës* “of the school”); a verb changes for person, number, tense and mood. One dictionary entry therefore corresponds to many written forms. A naive spell checker that knows only a fixed list of words will flag, and “correct”, perfectly valid inflected forms, which is worse than not correcting at all.

At the same time the technology available for the task has changed. The transformer architecture [@vaswani2017] made it practical to train very large neural language models on web-scale text, and such models can now be instructed in plain language to perform tasks they were never explicitly trained for [@brown2020]. A model that reads a whole sentence can, in principle, decide whether *te* is a correctly spelled preposition or a mistyped *të*, which no method that looks at a single word can do. Whether this advantage survives in a language the model saw little of during pre-training, and whether it justifies the cost of fine-tuning and running a model with billions of parameters, is an open empirical question for Albanian.

Building good writing tools is also an act of language maintenance. When people can write their language correctly and comfortably on the platforms where communication now happens, the language stays present in those spaces. For a language with a small digital footprint this gives the work a social and cultural dimension beyond its technical contribution.

> NOTE: Add two or three concrete motivating examples you have seen yourself (social media, student writing) with the correct form beside them, and one sentence on the size of the Albanian-speaking online population with a citation.

## 1.2. Problem Statement

There is currently no openly available, quantitatively evaluated and easily installable autocorrect system for Albanian. Existing resources (a Hunspell dictionary, part-of-speech taggers, a rule-based stemmer, and corpora for named-entity recognition, sentiment analysis and topic modelling; see §2.5) address neighbouring problems. None provides a correction engine with a reported accuracy, and none evaluates LLMs for the task.

The problem addressed in this thesis can be stated precisely. Given a short Albanian text that may contain spelling errors (predominantly omitted or misplaced ë and ç, but also ordinary typing errors such as swapped, missing, extra or wrong letters), produce a corrected version of the text, word by word and sentence by sentence, **without corrupting words that were already correct**. The last condition matters as much as the first. A writing aid that silently changes correct words destroys the user's trust; a confident wrong “correction” is worse than a missed error. The evaluation in this thesis therefore reports not only how many errors a system repairs but also how many correct words it damages.

Two sub-problems follow from the current state of the technology:

- Is a fine-tuned LLM a better corrector than the classical edit-distance approach, and what explains the difference between them?
- How should the two approaches be combined in one system?

## 1.3. Objectives of the Thesis

The main aim, taken from the approved thesis proposal, is to design, implement and evaluate a hybrid autocorrect system for the Albanian language that combines Large Language Models with traditional NLP techniques. The aim is broken into five objectives:

- **O1.** Develop a scalable prototype that detects and corrects misspelled words in Albanian texts by integrating edit distance, morphological analysis and LLM-based suggestions.
- **O2.** Address the linguistic challenges of Albanian: its rich morphology, its orthography and the lack of large annotated datasets.
- **O3.** Compare rule-based methods (edit distance, morphological filters, frequency-based ranking) with LLM-enhanced methods in terms of accuracy, precision, recall and F1 score.
- **O4.** Create a reusable dataset and evaluation framework for Albanian spelling correction.
- **O5.** Demonstrate the broader applicability of the hybrid approach to other low-resource languages.

### Research Significance

The work is relevant on three levels. Academically, it is, to the author's knowledge, the first controlled comparison of classical and LLM-based spelling correction for Albanian, and it reports negative as well as positive findings: it shows at what model size a fine-tuned LLM stops damaging correct text, and why it still restores fewer errors than a dictionary lookup. Practically, it produces an installable open-source library and a set of evaluation tools that other researchers and developers can reuse. Socially, it contributes to the inclusion of Albanian in modern language technology, where smaller languages are easily left behind [@joshi2020].

## 1.4. Research Hypotheses and Questions

### Hypotheses

The three hypotheses are those of the approved proposal.

- **H1.** If fine-tuned Large Language Models are applied to the autocorrect system, then the overall accuracy of spelling correction will significantly improve compared with edit-distance–based models. This hypothesis examines whether learning from examples gives a model a measurable advantage over a method that only compares strings.
- **H2.** If sentence-level context is provided to the LLM, then correction performance will be significantly higher than when correcting isolated words. This hypothesis isolates the contribution of context, the property that distinguishes a language model from a word-level corrector.
- **H3.** Shorter words are more likely to be corrected incorrectly than longer words in LLM-based autocorrect systems. This hypothesis tests a common intuition: a short word has many close neighbours (*ne*, *në*, *nga*, *një*), so a single wrong letter leaves little evidence of what was intended.

### Research Questions

Each hypothesis answers a research question, summarised in [#tab:rq] together with the experimental factor that is varied and the outcome that is measured.

Table: Research questions, hypotheses and experimental variables. {#tab:rq}
widths: 8,34,30,28
| ID | Research question | Independent variable | Dependent variable |
| RQ1 / H1 | Does a fine-tuned LLM correct Albanian spelling more accurately than an edit-distance model? | Correction method (edit distance, fine-tuned LLM, their combination); model size as a secondary factor | Word accuracy (primary); precision, recall and F1 of correction |
| RQ2 / H2 | Does sentence context improve the corrections of an LLM? | Input unit given to the LLM (whole sentence or isolated word) | Word accuracy, correction F1, damage to correct words |
| RQ3 / H3 | Are short words corrected incorrectly more often than long words? | Word length (short: up to four letters; long: five or more) | Rate of incorrect corrections, three definitions (§3.3) |

The rule-based arm of the system, which serves as the baseline for H1, is itself a contribution of the thesis. Three narrower hypotheses about it, formulated in an earlier version of the proposal (edit distance against no correction; the effect of morphology and frequency ranking; the effect of the type of lexicon), are retained as **supporting analyses S1–S3** in Chapter 4. They establish that the baseline is a strong one; they are not the main claims of the thesis.

## 1.5. Scope and Delimitations

The thesis covers word- and sentence-level spelling correction of standard written Albanian: restoration of diacritics and correction of single and double typing errors. It covers fine-tuning and prompting of open-weight LLMs of up to seven billion parameters on one consumer graphics card, a reusable evaluation framework, and an installable rule-based library with a command-line tool.

It does not cover grammar or syntax correction, punctuation and capitalisation beyond basic normalisation, the Gheg dialect, real-time prediction while typing, models larger than seven billion parameters, or commercial LLM services. These limits are deliberate. Spelling correction can be evaluated objectively, token by token, against a known correct text, which is what makes a controlled comparison possible; grammar correction admits several acceptable answers and would need human judges.

## 1.6. Contributions

The thesis makes the following contributions, each developed in the chapters that follow:

- an open, evaluated Albanian autocorrect system with a rule-based arm and an LLM arm (Chapters 3 and 4);
- a controlled comparison of edit distance, a rule-based hybrid, prompted LLMs and fine-tuned LLMs of three sizes on identical data (§4.3);
- an error analysis that explains *why* the fine-tuned LLM falls short of a lexicon-based corrector and at which model size each weakness disappears (§4.3.2);
- a hybrid of rules and a lexicon-gated LLM that is significantly more accurate than either arm on the synthetic test set (§4.3.2);
- a reusable evaluation framework: an error-injection model, a curated test set, token-level outcome analysis and word-length analysis (§3.3).

## 1.7. Thesis Outline

Chapter 2 reviews the literature on autocorrect systems, on NLP for low-resource languages, on morphological and rule-based methods and on Large Language Models in spelling and grammar correction, and identifies the gap in Albanian language tools. Chapter 3 describes the data, the algorithms and the evaluation design. Chapter 4 presents the architecture of the system, the experimental set-up and the results, including the scaling study from 1.5 to 7 billion parameters. Chapter 5 evaluates the hypotheses, states the limitations and compares rule-based and LLM-based correction. Chapter 6 summarises the contributions and gives recommendations for further research.
