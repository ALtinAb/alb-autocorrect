# 3. Methodology

The study follows a quantitative experimental design. Every hypothesis is tested by varying one factor while the data and the evaluation procedure are held fixed, and every system corrects exactly the same input sentences, so that differences between systems are paired and can be attributed to the method. This chapter describes the data (§3.1), the algorithms (§3.2) and the evaluation metrics, statistical tests and tools (§3.3).

## 3.1. Dataset Collection and Corpus Design

### 3.1.1. Design requirements

The data had to serve three purposes: to supply the lexical knowledge of the rule-based arm, to train the LLM arm, and to evaluate both arms fairly. This led to four requirements.

- **Known ground truth.** Each test sentence needs a correct version against which every word of a system's output can be compared automatically.
- **Realistic error mix.** The errors should be dominated by omitted ë and ç, as in real Albanian text, but must also contain ordinary typing errors, otherwise only diacritic restoration would be tested.
- **Clean separation.** Sentences used to train the LLMs must not appear in the test set.
- **An out-of-distribution check.** Because the training errors are artificial, at least one test set must come from a different source than the training data.

No public corpus of Albanian spelling errors satisfied these requirements (§2.5), so the data sets were built for this thesis. [#fig:dataflow] shows how they are derived and [#tab:datasets] gives an overview.

![Construction of the data sets.](data_flow.png){#fig:dataflow width=560}

Table: Data sets built for the thesis. {#tab:datasets}
widths: 22,30,22,26
| Data set | Content | Size | Used for |
| Frequency lexicon | word forms with corpus counts | 60,000 words | rule-based arm; lexicon gate of the hybrid |
| Fine-tuning set | synthetic (noisy, correct) examples in sentence and word mode | 55,997 examples from 14,000 sentences | training the LLMs |
| Development set | as above, from 300 further sentences | 1,200 examples | monitoring the loss |
| Synthetic test set | held-out sentences with injected errors | 1,500 sentences, 27,409 words, 2,000 errors | H1, H2, H3 (primary) |
| Curated test set | hand-written sentence pairs | 112 pairs, 908 words, 396 errors | out-of-distribution check |
| Harvested pairs | real errors mined from Wikipedia | about 2,000 pairs | supporting analyses only |

### 3.1.2. Text corpora and the frequency lexicon

The main text source is the plain-text dump of the Albanian Wikipedia (about 299 MB) [@wikidump]; three Albanian literary works (about 91,000 word tokens) were added to broaden the vocabulary. The text is normalised to Unicode form NFC, MediaWiki markup is removed, a short list of English function words that leak in from quotations and interface text is filtered out, and all words are lower-cased. A word is kept if it occurs at least four times, consists only of letters of the Albanian alphabet, contains a vowel and has no implausibly long run of consonants. The 60,000 most frequent words form the lexicon, which occupies about 290 KB when compressed and is distributed with the software. The literary texts are under copyright and were used only for counting; the released lexicon is derived from Wikipedia.

The lexicon contains 33.7 million word tokens. Its coverage follows the familiar pattern of natural language ([#tab:coverage]): the thousand most frequent words account for half of all running words of the held-out test sentences, but the gain from each further ten thousand words becomes small, and 15.3 % of the running words remain outside even the full lexicon. These are names, foreign words, rare words and regular inflected forms.

Table: Share of the running words of the test sentences covered by the most frequent lexicon words (author's measurement). {#tab:coverage}
widths: 40,30,30
| Lexicon size (most frequent words) | Synthetic test set | Curated test set |
| 1,000 | 51.5 % | 52.6 % |
| 5,000 | 66.2 % | 70.8 % |
| 10,000 | 72.4 % | 77.6 % |
| 20,000 | 78.1 % | 83.4 % |
| 40,000 | 82.6 % | 88.2 % |
| 60,000 (full lexicon) | 84.7 % | 88.9 % |

### 3.1.3. Error data for evaluation

**Synthetic test set (primary).** Correct sentences are taken from Wikipedia and corrupted by a probabilistic error model. A sentence qualifies if it has between 30 and 200 characters, contains no digits or markup characters, contains at least one ë or ç, and has no stray single letters. Each word of at least three letters is then corrupted with probability 0.15. The type of error is drawn from the distribution in [#tab:errmodel], which is weighted towards diacritic omission. Corruption never splits or merges words, so the correct, the noisy and the corrected sentence always have the same number of words and can be compared position by position.

Table: Error model used to corrupt correct text. {#tab:errmodel}
widths: 20,14,38,28
| Error type | Weight | Operation | Example |
| diacritic | 0.55 | replace one ë by e or one ç by c | është → eshtë |
| keyboard | 0.15 | replace a letter by a neighbouring key | rrugë → rrigë |
| delete | 0.10 | remove one letter | kullota → kulota |
| insert | 0.08 | insert a random letter | letër → letnër |
| substitute | 0.07 | replace a letter by a random letter | kundër → mundër |
| transpose | 0.05 | swap two adjacent letters | greke → gerke |

The resulting test set is described in [#tab:teststats]. Two properties deserve a comment. First, the observed share of diacritic errors (31 %) is lower than the weight of 0.55 in the error model, because a diacritic error can only be applied to a word that contains ë or ç; when the drawn word has none, nothing happens and the word stays correct. The effective error rate is therefore 7.3 % of all words rather than 15 %. Second, 459 of the 1,500 sentences (31 %) received no error at all. These clean sentences are kept on purpose: they measure how often a system changes text that needed no correction.

Table: Statistics of the two test sets (author's measurement). {#tab:teststats}
widths: 44,28,28
| Quantity | Synthetic | Curated |
| Sentences | 1,500 | 112 |
| Word tokens | 27,409 | 908 |
| Words per sentence (mean) | 18.3 | 8.1 |
| Misspelled words | 2,000 (7.3 %) | 396 (43.6 %) |
| Sentences without any error | 459 (30.6 %) | 0 |
| Words of at most four letters | 47.8 % | 53.3 % |
| Capitalised words | 16.3 % | 12.7 % |
| Errors: diacritic | 626 (31.3 %) | 347 (87.6 %) |
| Errors: substitution (incl. keyboard) | 657 (32.9 %) | 3 |
| Errors: deletion | 301 (15.1 %) | 10 |
| Errors: insertion | 268 (13.4 %) | 2 |
| Errors: transposition | 148 (7.4 %) | 27 |
| Errors: several edits in one word | – | 7 |

**Curated test set (out-of-distribution).** 112 sentence pairs were written by hand for this thesis in everyday, conversational Albanian, the register in which autocorrect is actually used, for example *Pershendetje, si je?* → *Përshëndetje, si je?* Each pair consists of a sentence as it might be typed and its correct form. As [#tab:teststats] shows, this set differs sharply from the synthetic one: the sentences are short, every sentence contains errors, almost half of all words are misspelled, and 88 % of the errors are omitted diacritics. It represents text typed entirely without ë and ç, the hardest and most common real case, and it shares neither its vocabulary nor its error generator with the training data.

> NOTE: The curated pairs were drafted with AI assistance during development. As a native speaker, review every pair (naturalness of the sentence, correctness of the reference), correct or replace weak ones, and describe truthfully in this paragraph how the set was produced. If you change the pairs, re-run the evaluation.

**Harvested pairs.** About 2,000 pairs of real errors were mined from Wikipedia itself: sentences containing a diacritic-free word whose accented twin is at least twenty times more frequent were paired with their repaired version. These are genuine human errors, but almost all are of the diacritic class and the method only finds errors that the rules can already fix. The set is used in the supporting analyses of the rule-based arm (§4.3.6) and not for the LLM comparison.

### 3.1.4. Fine-tuning data

Sentences for training are sampled evenly over the whole Wikipedia dump by taking every fortieth qualifying sentence, so that the sample is not dominated by the first articles of the file. After removal of duplicates the sentences are shuffled with a fixed random seed and divided into three **disjoint** parts: 1,500 for testing, 300 for development and 14,000 for training.

Each training sentence produces up to four examples of two kinds:

- one **sentence-mode** example: the corrupted sentence as input and the original sentence as the expected output. The error rate is drawn anew for every sentence from the range 5–35 %, so that the model sees both lightly and heavily corrupted text;
- up to three **word-mode** examples: a single word as input and its correct form as output, one of them a misspelled word (if the sentence has one) and the others correct words.

In total this gives 55,997 examples: 14,000 in sentence mode and 41,997 in word mode. In 22 % of the sentence examples and 75 % of the word examples the input contains no error and the expected output is identical to the input. These examples teach the model the most important behaviour of a corrector: to leave correct text alone. The listing below shows three examples in the format in which they are stored.

```
{"mode": "sentence",
 "input":  "Shlollën fillore e kreu në vendlindje, të mesmen në Prizren, ...",
 "output": "Shkollën fillore e kreu në vendlindje, të mesmen në Prizren, ..."}
{"mode": "word", "input": "kulota", "output": "kullota"}
{"mode": "word", "input": "një",    "output": "një"}
```

One property of the error model turned out to matter for the results and is stated here explicitly. Errors are injected only into words of at least three letters, a rule adopted to avoid turning one-letter words into noise. As a consequence the training data contain 23,338 misspelled words but **not a single misspelled word of one or two letters**. The fine-tuned models were therefore never shown that *te* can stand for *të* or *ne* for *në*, the most frequent real-world errors of all. The effect of this design decision is analysed in §4.3.2 and discussed as a limitation in §5.2. For a follow-up experiment (§4.3.6) the generator was given an option that also drops the diacritic of one- and two-letter words, with the probability at which a longer word receives a diacritic error; the main study does not use it.

The 1,500 test sentences are corrupted once, at the fixed rate of 0.15, and stored; every system reads the same file. Because the training errors and the errors of the synthetic test set are produced by the same generator (applied to different sentences), the synthetic test set measures performance *in distribution*. The curated set is the check on how far the result carries over to a different kind of text.

## 3.2. Algorithm Implementation

Four kinds of systems are implemented: the edit-distance baseline, the rule-based hybrid of edit distance, frequency and morphology, the LLM (prompted or fine-tuned), and combinations of the rule-based and the LLM arm.

### 3.2.1. Baseline: edit distance

The baseline, called `editdist` in the experiments, uses the tokeniser, the candidate generator and the weighted edit distance of the full rule-based corrector described next, but ranks candidates by distance alone and has no morphological component. It is therefore a stronger baseline than plain Levenshtein distance: it knows that a missing ë or ç is a cheap edit, and it has the same 60,000-word lexicon. This choice was deliberate. H1 asks whether an LLM improves on edit-distance models, and a weak baseline would make the hypothesis easy to confirm for the wrong reason.

### 3.2.2. Rule-based hybrid: edit distance, frequency and morphology

The full rule-based corrector, called `full`, processes a text in five stages: normalisation, tokenisation, candidate generation, ranking and selection, and re-assembly.

**Normalisation and tokenisation.** The text is brought into a canonical Unicode form, typographic quotes are replaced by plain ones, and spacing around punctuation is regularised. A tokeniser based on Unicode character classes splits the text into words, numbers and punctuation marks, so that ë and ç are treated as ordinary letters. Only word tokens are passed to the corrector.

**Candidate generation.** For each word, candidate corrections are collected from three sources, and only candidates that are in the lexicon are kept:

- *diacritic variants*: every spelling obtained by exchanging e/ë and c/ç at any position (for *eshte*: *ështe*, *eshtë*, *është*, …);
- *edit-distance neighbours*: every string one Damerau–Levenshtein operation away and, if that yields fewer than three candidates, a pruned set of strings two operations away;
- *morphological variants*: correctly spelled inflected forms of the stems that the morphological analysis proposes for the word.

Diacritic variants are always kept; the other candidates are limited to the forty most frequent.

**Weighted edit distance.** The distance *d(x, w)* between the typed word *x* and a candidate *w* is a Damerau–Levenshtein distance with the operation costs of [#tab:costs]. Exchanging e and ë, or c and ç, costs 0.10, a small fraction of an ordinary edit. The typed form *eshte* is thus at distance 0.2 from *është* and *mire* at distance 0.1 from *mirë*, whereas *shkoll* is at distance 1.4 from *shkollë* (one inserted letter) and *shrkoi* at distance 1.1 from *shkroi* (one transposition).

Table: Operation costs of the weighted edit distance. {#tab:costs}
widths: 40,20,40
| Operation | Cost | Rationale |
| e ↔ ë, c ↔ ç | 0.10 | the dominant error in Albanian text |
| transposition of adjacent letters | 1.10 | a frequent slip of the fingers |
| insertion of a letter | 1.40 | |
| substitution of a letter | 1.60 | |
| deletion of a letter | 1.60 | |

**Noisy-channel ranking.** Candidates are scored by the noisy-channel objective of §2.1 in logarithmic form:

$$ score(w) = log P(w) + log P(x | w) = log((f(w) + 1) / (N + V)) − k · d(x, w) $$

where *f(w)* is the frequency of the candidate in the lexicon, *N* the number of word tokens and *V* the number of word types in the lexicon (add-one smoothing), and *k* = 2.3 a constant that converts distance into a log-probability. In the baseline condition the first term is dropped.

**Selection.** The corrector is deliberately conservative: when in doubt, it leaves the word as typed ([#fig:ruleflow]). A word is considered for correction only if it is not in the lexicon, or if it is a diacritic-free word of modest frequency that has a much more frequent accented twin. Two paths follow.

- *Diacritic restoration.* If a candidate differs from the typed word only by added diacritics and is at least twice as frequent, it is chosen. This restores *une* → *unë* and *eshte* → *është* even though the plain forms occur in the lexicon. Eleven very short function words that are valid without diacritics (*se, te, ne, me, qe, pe, ke, de, ce, je, le*) are never touched, because nothing short of the sentence can tell whether *te* was intended or is a mistyped *të*.
- *General correction.* Otherwise the best-scoring candidate is applied only if (a) the word has at least four letters, (b) the candidate is within a weighted distance of 1.6, i.e. one ordinary edit, (c) it occurs at least three times in the corpus, (d) it does not remove a diacritic, and (e) it is ahead of the runner-up by at least 2.0 log units, roughly a factor of seven in probability.

![Decision procedure of the rule-based corrector for one word.](rule_flow.png){#fig:ruleflow width=540}

The thresholds were first set by hand on example sentences and then checked with a grid search on synthetic data; the hand-set values were kept because no alternative gave a consistent improvement.

**Morphology.** The morphological component encodes the regular paradigms of §2.3 as tables: 30 nominal endings (definite article, plural and oblique cases), 36 verbal endings, 15 productive prefixes and four stem mutations that occur before plural endings (*k → q*, *g → gj*, *ll → j*, *k → ç*). Given a word, it searches for a split into a stem and an ending such that the stem is a known lexicon word. It is used in two ways. As a *filter*, it protects valid forms: if an unknown word can be analysed as a regular inflection of a known stem, it is left unchanged, however close it may be to some other lexicon word. As a *generator*, it adds correctly spelled inflections to the candidate set, and it allows a correction that merely adds an ending only if the ending is a valid one (*shkoll* → *shkollë* is admissible, a random lengthening is not). The paradigm tables were cross-checked against the Hunspell affix file for Albanian [@kelmendi2009] and published descriptions of Albanian morphology [@kote2019; @sadiku2012].

**Worked examples.** [#tab:worked] shows what the corrector does with seven typed words; all scores are actual output of the system. The first three are corrected. The others illustrate the conservative design. For *shkoll* three inflected forms of the same word compete and none is clearly ahead, so the word is left as typed; the baseline without morphology discards these forms and “corrects” the word to the unrelated *shkall*. For *shrkoi* the right candidate is first but its margin over *shkoi* is below the threshold. *universitett* is accepted by the morphological filter as stem plus ending, which shows the price of the filter: it also protects some misspellings that happen to look like inflections.

Table: The rule-based corrector at work (actual scores of the system). {#tab:worked}
widths: 16,34,18,32
| Typed word | Best candidates: frequency, distance, score | Output | Reason |
| eshte | është: 341,333, 0.2, −5.05 | **është** | diacritic twin 56 times more frequent |
| cudi | çudi: 120, 0.1, −12.77; rudi: 321, 1.6, −15.24 | **çudi** | diacritic restoration |
| prefereuar | preferuar: 954, 1.6, −14.15 | **preferuar** | one candidate, within distance |
| shkoll | shkolla: 9,325, 1.4, −11.41; shkollë: 6,073, 1.4, −11.84 | shkoll (unchanged) | margin 0.43 < 2.0: no confident winner |
| shrkoi | shkroi: 3,948, 1.1, −11.58; shkoi: 2,889, 1.6, −13.05 | shrkoi (unchanged) | margin 1.47 < 2.0 |
| universitett | universitetit: 4,754, 1.4, −12.09 | universitett (unchanged) | analysed as *universitet* + *t* |
| librave | (in lexicon) | librave | known word |

Applied to a whole sentence, the rule-based corrector turns *Une jam ne shkoll dhe po mesoj gjuhen shqipe* into *Unë jam ne shkoll dhe po mësoj gjuhën shqipe*. Three words are repaired; *shkoll* is left for the reason given above; and *ne*, which should be *në* (“in”), is not touched because it is one of the protected short words. This sentence shows in miniature what the rules can and cannot do, and why sentence context, the subject of H2, is expected to matter.

### 3.2.3. LLM arm: prompting and fine-tuning

**Models.** Three instruction-tuned models of the Qwen2.5 family are used: Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct [@qwen2024]. Model size is the only difference between the three fine-tuned systems; data, prompts, adapter configuration and training schedule are identical.

**Prompts.** A chat-style model receives a *system* message that states its task and a *user* message with the input, and replies with an *assistant* message. Two prompts are used, one for each condition of H2:

```
[sentence mode] system:
You are an Albanian spelling corrector. Fix spelling mistakes and restore
missing diacritics (ë, ç). Keep every word and the word order. Reply with
the corrected sentence only.

[word mode] system:
You are an Albanian spelling corrector. The user gives one Albanian word
that may be misspelled or missing diacritics (ë, ç). Reply with the
corrected word only. If it is already correct, repeat it unchanged.
```

The model does not see these messages as separate objects. They are joined into one sequence of tokens by the chat template of the model family, in which special tokens mark the beginning and the end of each message. For Qwen2.5 a complete sentence-mode input looks as follows; the model continues the text after the last line, and generation stops when it produces the end-of-message token.

```
<|im_start|>system
You are an Albanian spelling corrector. Fix spelling mistakes and restore
missing diacritics (ë, ç). Keep every word and the word order. Reply with
the corrected sentence only.<|im_end|>
<|im_start|>user
Une jam ne shkoll dhe po mesoj gjuhen shqipe.<|im_end|>
<|im_start|>assistant
```

In *sentence mode* the user message is the whole noisy sentence. In *word mode* the model receives one word at a time, with no surrounding text, and its answers are re-assembled into the sentence. The same two prompts are used for the *prompt-only* condition, in which the unmodified model is asked to correct, and for the *fine-tuned* condition, so that the two differ in nothing but the training.

**Training objective.** Fine-tuning minimises the usual language-modelling loss, the cross-entropy of the next token, but only over the tokens of the expected answer. For an example with prompt tokens *p₁ … pₘ* and answer tokens *a₁ … aₙ* the loss is

$$ L = − (1/n) Σᵢ log P(aᵢ | p₁ … pₘ, a₁ … aᵢ₋₁) $$

The tokens of the prompt are excluded, so the model is not trained to reproduce the instruction or the noisy input.

**Adapter and optimisation.** The models are adapted with LoRA [@hu2022lora]. The low-rank matrices are attached to all attention projections and all feed-forward projections of every layer. The 1.5B model is trained in 16-bit (bfloat16) precision; the 3B and 7B models are trained with QLoRA [@dettmers2023], i.e. with the frozen base model in 4-bit NF4 precision with double quantisation, because their 16-bit weights alone would not fit in 8 GB. [#tab:hyper] lists the settings, which are the same for all three sizes except where stated.

Table: Fine-tuning configuration. {#tab:hyper}
widths: 36,64
| Setting | Value |
| LoRA rank, scaling factor, dropout | *r* = 16, *α* = 32, 0.05 |
| Adapted matrices | query, key, value and output projections of attention; the three projections of the feed-forward block |
| Trainable parameters | 18.5 million (1.5B), 29.9 million (3B), 40.4 million (7B) |
| Base model precision | bfloat16 (1.5B); 4-bit NF4 with double quantisation, bfloat16 computation (3B, 7B) |
| Optimiser | AdamW [@loshchilov2019], no weight decay, gradient clipping at norm 1.0 |
| Learning rate | 2·10⁻⁴, linear warm-up over the first 3 % of steps, cosine decay to zero |
| Batch size | 32 examples per optimiser step (16 × 2 accumulated; 8 × 4 for 7B) |
| Length of training | one pass over the 55,997 examples = 1,750 optimiser steps |
| Maximum sequence length | 320 tokens |
| Other | gradient checkpointing; loss on answer tokens only; random seed 0 |

**Inference.** At test time the model generates greedily, always choosing the most probable next token, so that the output is deterministic. Inputs are sorted by length and processed in batches of 32. The model may generate at most 1.6 times the number of input tokens plus eight, which is enough for any correct answer and stops runaway output.

**Alignment and fallback.** A generative model can return a sentence with more or fewer words than its input. Such an output cannot be scored word by word and, more importantly, cannot be trusted as a correction. The rule applied is strict: if the number of words in the output differs from the input, the output is discarded and the input sentence is kept unchanged. In word mode an answer is discarded if it is empty or is not a single word. The number of discarded outputs is recorded for every system (§4.3.1).

### 3.2.4. Combining the two arms

Two combinations are evaluated.

- **Cascade** (`full+ft`): the rule-based corrector runs first and the fine-tuned LLM then corrects its output in sentence mode.
- **Lexicon-gated hybrid** (`hyb+ft`): the output of the rule-based corrector is taken as the starting point. Wherever the rules left a word unchanged, the word proposed by the LLM is accepted if, and only if, it is in the lexicon. The procedure is given below.

```
for each word position i of the sentence:
    if rules[i] != input[i]:                 # the rules corrected this word
        output[i] = rules[i]
    else if llm[i] != input[i] and llm[i] is in the lexicon:
        output[i] = llm[i]                   # accept a verified LLM edit
    else:
        output[i] = input[i]                 # keep the word as typed
```

The hybrid needs no additional model run; it is computed from the stored outputs of the two arms. It must be stated clearly that the hybrid was designed *after* the results of the 1.5B model had been analysed, in response to the weaknesses that analysis revealed (§4.3.2). It was then applied without change to the 3B and 7B models. Results for the hybrid are therefore exploratory for 1.5B and a pre-specified check for the larger models, and they are labelled as post hoc throughout.

### 3.2.5. Experimental conditions

[#tab:conditions] lists all systems that are compared. The names are those used in the result files.

Table: Experimental conditions. {#tab:conditions}
widths: 26,44,30
| Condition | Method | Used for |
| `none` | no correction; the input is returned | reference point |
| `editdist` | edit distance only | baseline of H1 |
| `full` | edit distance + frequency ranking + morphology | strong rule-based baseline |
| `zs1.5b`, `zs3b`, `zs7b` (sentence / word) | LLM without fine-tuning, prompted | effect of fine-tuning; H2 |
| `ft1.5b`, `ft3b`, `ft7b`, sentence mode | fine-tuned LLM, whole sentence | H1, H3 |
| `ft1.5b`, `ft3b`, `ft7b`, word mode | fine-tuned LLM, isolated words | H2 |
| `full+ft…` | rules followed by the fine-tuned LLM | combination |
| `hyb+ft…` | rules plus lexicon-gated LLM edits | combination (post hoc) |

## 3.3. Evaluation Metrics and Tools

### 3.3.1. Token-level metrics

Because every system preserves the number of words, each word position can be classified by comparing three strings: the correct word (*gold*), the typed word (*noisy*) and the system's word (*output*). A position is an **error** if noisy ≠ gold; it is **changed** by the system if output ≠ noisy; and it is **right** if output = gold. The metrics required by the proposal are defined from these counts ([#tab:metrics]).

Table: Evaluation metrics. {#tab:metrics}
widths: 26,40,34
| Metric | Definition | What it measures |
| Word accuracy | right positions ÷ all positions | overall quality of the output text (primary measure for H1) |
| Sentence accuracy | sentences with every word right ÷ sentences | how often a sentence needs no further editing |
| Detection precision | changed errors ÷ changed positions | whether the system touches only what is wrong |
| Detection recall | changed errors ÷ errors | whether the system notices the errors |
| Correction accuracy (recall) | errors made right ÷ errors | share of the errors that are repaired |
| Correction precision | errors made right ÷ changed positions | share of the changes that are correct |
| Detection F1, correction F1 | harmonic mean of the respective precision and recall | balance of the two |

Word accuracy alone can mislead: in the synthetic test set 92.7 % of the words are correct before any system touches them, so a system that does nothing already scores 0.927. The precision and recall of the corrections show what the system actually did.

*A small illustration.* Suppose the correct sentence is *Unë jam në shkollë çdo ditë*, the typed sentence *Une jam ne shkollë cdo dite* (four errors), and a system returns *Unë jam ne shkolle çdo ditë*. The system changed four positions; three of them (*Unë*, *çdo*, *ditë*) are errors made right, and one (*shkolle*) is a correct word that it broke. One error (*ne*) was missed. Detection precision and recall are both 3/4, correction accuracy and correction precision are both 3/4, and word accuracy is 4/6, although 2/6 of the words were already correct at the start.

### 3.3.2. Outcome analysis

To explain *why* two systems differ, every word is assigned to exactly one of five outcomes:

- **correct and untouched**: a correct word left as it was;
- **fixed**: an error turned into the correct word;
- **missed**: an error left unchanged;
- **mis-corrected**: an error changed into another wrong word;
- **damaged**: a correct word changed into a wrong one.

[#fig:outcometree] shows how the outcome follows from two comparisons.

![The five possible outcomes for a word.](outcome_tree.png){#fig:outcometree width=540}

Two summary rates follow. The **fix rate** is the share of errors that were fixed. The **damage rate** is the share of correct words that were damaged. A system can lose accuracy by fixing too little or by damaging too much, and the two call for different remedies. The same analysis is repeated for sub-groups of words: by type of injected error, by frequency of the word (frequent, rare or absent from the lexicon) and by word length.

### 3.3.3. Measures for H3

For the word-length hypothesis a word is **short** if its correct form has at most four letters and **long** otherwise; results are also reported for finer length classes (1–2, 3–4, 5–6, 7–8, 9 or more letters). Because “corrected incorrectly” can be understood in more than one way, three definitions are evaluated:

- among **misspelled** words: the share that is wrong after correction (missed or mis-corrected);
- among words the system **changed**: the share for which the new word is wrong;
- among **correct** words: the share that the system damaged.

The difference between short and long words is tested with a χ² test on the 2 × 2 table of counts (Fisher's exact test when a cell is small) and reported as an odds ratio with a 95 % confidence interval. Because words of one sentence are not independent, the confidence interval of the difference in rates is obtained by a bootstrap that resamples whole sentences. The trend over all lengths is summarised by Spearman's rank correlation between length and failure.

Short words are, on average, much more frequent than long words, so a difference between short and long words may reflect frequency and not length. To separate the two, a logistic regression of the outcome “the misspelled word is wrong after correction” is fitted on the length of the word and on the base-10 logarithm of the frequency of the correct word in the lexicon (0 for words outside the lexicon). The coefficients are reported as odds ratios per additional letter and per tenfold increase in frequency, with standard errors that are robust to the clustering of words in sentences. As a check that does not depend on the form of the model, short and long words are also compared within ten classes of equal frequency and the results combined into a Mantel–Haenszel odds ratio. This analysis was added after the main results were known and is exploratory.

### 3.3.4. Statistical testing

The 1,500 test sentences are divided at random into five disjoint folds of 300 sentences, and all metrics are computed for each fold. Two systems are compared on a metric with a paired *t*-test over the five folds,

$$ t = d̄ / (s_d / √n),   n = 5 $$

where *d̄* is the mean and *s_d* the standard deviation of the five per-fold differences. Since five values are too few to verify normality, the Wilcoxon signed-rank test [@wilcoxon1945] is computed alongside, as recommended for NLP experiments [@dror2018]. The effect size is reported as Cohen's *d* for paired data, *d̄ / s_d* [@cohen1988], and a 95 % confidence interval for the mean difference is obtained from 10,000 bootstrap resamples [@efron1993]. The significance level is α = 0.05.

Two cautions apply to the interpretation. First, the folds partition the *test* set; the models are trained once. The tests therefore describe how reliably a difference holds across test sentences, not across training runs. The variation between training runs was examined separately by repeating the training of one model with other random seeds (§4.3.5). Second, with five folds a *t*-test has only four degrees of freedom and little power, and Cohen's *d* can become very large when the folds agree closely. For this reason every *p*-value is accompanied by the size of the difference and its confidence interval, and conclusions are drawn only where these agree.

**Pre-registered criteria.** Before the 7B model was trained, the criteria for H1 were written into the experiment log and committed to version control: H1 for the LLM alone would count as supported if the word accuracy of `ft7b` in sentence mode exceeded that of `editdist` with *p* < 0.05; the hybrid was expected to exceed edit distance as it had with the smaller models; the damage rate was expected to fall to the level of the rules and the fix rate to rise towards theirs. §5.1 reports the outcome against these criteria.

### 3.3.5. Tools and environment

All software is written in Python. The rule-based corrector depends only on the `regex` package. The evaluation framework uses NumPy, SciPy, pandas and Matplotlib. Fine-tuning and inference use PyTorch [@paszke2019], the Hugging Face Transformers library [@wolf2020], the PEFT library for LoRA and the bitsandbytes library for 4-bit quantisation. [#tab:env] lists the versions and the hardware. All training and all LLM inference ran on a single consumer graphics card.

Table: Hardware and software environment. {#tab:env}
widths: 30,70
| Component | Version |
| Processor, memory | AMD Ryzen 7 5800X, 32 GB RAM |
| Graphics card | NVIDIA GeForce RTX 3060 Ti, 8 GB |
| Operating system | Windows 11 |
| Python | 3.11 |
| PyTorch | 2.11.0 (CUDA 12.8) |
| Transformers / PEFT / bitsandbytes | 5.19.0 / 0.21.2 / 0.50.2 |
| NumPy, SciPy, pandas, Matplotlib | current releases at the time of the experiments |

**Reproducibility.** Random seeds are fixed for sentence sampling, error injection, the split into folds and training. Every run, with its configuration and its result, is recorded in an experiment log kept in the repository; the outputs of every system for every test sentence are stored, so that all tables and figures of Chapter 4 can be regenerated without a graphics card. One source of variation remains and is reported as a limitation (§5.2): the rule-based corrector truncates a candidate list whose order depends on Python's randomised string hashing, so that its output differs in about 1 % of the sentences between program runs, which moves its word accuracy by about ±0.0001.

> NOTE: Check the hardware line against your machine. If the hash-ordering issue is fixed before submission (sort the candidates before truncating, then re-run the rule systems), delete the last sentence and the corresponding limitation.
