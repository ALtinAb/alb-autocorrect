# 5. Discussion

This chapter interprets the results. It evaluates the three hypotheses and answers the research questions (§5.1), states the limitations of the study (§5.2), and draws together what the comparison shows about rule-based and LLM-based correction (§5.3).

## 5.1. Hypotheses Evaluation

[#tab:verdicts] summarises the verdicts; the sections below discuss each hypothesis in turn.

Table: Summary of the verdicts on the three hypotheses. {#tab:verdicts}
widths: 28,26,46
| Hypothesis | Verdict | Key evidence (synthetic test set, 7B model, unless stated) |
| H1: a fine-tuned LLM is more accurate than edit distance | Not supported for the LLM alone; supported for the LLM combined with a lexicon check (post hoc) | LLM alone: word accuracy 0.9549 against 0.9545 (*p* = 0.78), correction precision 0.61 against 0.73. Hybrid: 0.9681 against 0.9545 (*p* = 0.0009). In the main study no variant beats the baseline on the curated set; with training data that include errors in very short words the hybrid does (§4.3.6). |
| H2: sentence context beats isolated words | Supported on the synthetic set; no evidence either way on the curated set | +0.0130 word accuracy (*p* = 0.0004); the same direction at 1.5B and 3B; damage rate 1.3 % against 2.8 %. |
| H3: short words are corrected incorrectly more often | Not supported as stated; the predicted effect appears when words of equal frequency are compared (exploratory) | Short words fail less often than long words on the synthetic set (28.8 % against 51.2 %). At equal word frequency each additional letter lowers the odds of failure (odds ratio 0.85). |

### H1: fine-tuned LLMs improve accuracy compared with edit-distance models

The criterion fixed before the 7B model was trained was that its word accuracy in sentence mode should exceed that of the edit-distance baseline with *p* < 0.05. This criterion was **not met**. The two systems are statistically indistinguishable in word accuracy, and the LLM is significantly worse in the precision of its corrections. On the hand-written everyday sentences every fine-tuned model is far below the baseline, and the 7B model stays below it, by a much smaller margin, when the gap in its training data is closed (−0.015, *p* = 0.018; §4.3.6). In the strict sense in which it was pre-registered, H1 is therefore not supported.

Three qualifications are needed to read this verdict correctly.

*The trend with model size is strong and regular.* The gap to the baseline shrinks from −0.024 to −0.005 to +0.0004 as the model grows from 1.5 to 3 to 7 billion parameters. The weakness that dominated the smallest model, the rewriting of correct words, has disappeared by 3B. The remaining weakness, a lower rate of successful repairs, narrows as well: the distance to the rule-based corrector in the share of errors repaired falls from 16 points to 13 to 7. It is plausible that a still larger model, or longer training, would cross the line; but three model sizes, one data set and one training run per size do not justify an extrapolation, and this thesis does not make one. The repeated training of the smallest model (§4.3.5) points the same way: word accuracy varies between training runs with a standard deviation of 0.0010, more than twice the margin of +0.0004 by which the 7B model exceeds the baseline.

*The comparator is strong.* The baseline is not plain Levenshtein distance. It uses a diacritic-aware error model and a 60,000-word lexicon built from the same kind of text as the test sentences (§3.2.1). A weaker baseline would have been beaten; the supporting analysis S3 shows, for instance, that the same corrector with a dictionary of lemmas scores below doing nothing at all. The comparison made here is the one that matters in practice: an LLM against the best classical system that can be built with modest effort.

*The combined system is significantly better.* If H1 is read as a statement about autocorrect systems that *use* fine-tuned LLMs, as its wording in the proposal (“if fine-tuned LLMs are applied to the autocorrect system”) permits, the evidence is positive: rules plus lexicon-gated LLM edits exceed the edit-distance baseline by +0.0136 in word accuracy and by +0.116 in correction F1 on the synthetic set, at every model size, and they also exceed the full rule-based corrector. This reading has to be qualified in turn, since the hybrid was designed after the first results were known and, in the main study, does not improve on the rules on the curated set. The follow-up experiment of §4.3.6 removes the second reservation in part. When the training data include errors in one- and two-letter words, the hybrid is significantly more accurate than the rules on the curated set as well (0.923 against 0.853 with the 1.5B model, 0.928 with the 3B model and 0.927 with the 7B model). The same experiment shows, however, that at all three sizes the model contributes little there beyond a fixed replacement of three words, and that it pays for the gain with errors on text whose short words were typed correctly.

The honest summary is that H1 is **partly supported**: scale takes a fine-tuned LLM from clearly worse than an edit-distance model to its equal, and an LLM combined with a lexicon check is better than either; but a stand-alone fine-tuned LLM of up to seven billion parameters does not beat a well-built edit-distance corrector for Albanian.

The error analysis explains the result. A lexicon-based corrector and an LLM fail in different ways. The former fails by staying silent; the latter by acting wrongly. The LLM has learned *when* an edit is needed, as its higher detection scores show, and at 3B and above it has learned when one is not. What it has not learned reliably is the exact spelling of the less frequent Albanian words, and it has no mechanism that tells it when it does not know. A look-up in a word list supplies precisely this missing piece, which is why a gate as simple as “accept the edit only if the result is a word” raises the precision of the 7B model from 0.61 to 0.81.

### H2: sentence-level context improves the LLM's corrections

H2 is **supported** on the synthetic test set. At every model size the fine-tuned model is significantly more accurate when it sees the sentence than when it sees isolated words, and the effect is large relative to the variation between folds. The mechanism was not the one expected. The expectation behind H2 was that context would help the model to *find the right word*, for example to choose between *pare* and *parë*. The data show instead that context helps the model to *leave words alone*: in word mode it repairs slightly more errors but damages about twice as many correct words. A rare word in isolation looks like a misspelling of a common one; inside a sentence it does not.

The curated set gives no significant difference in either direction. It is small, and it consists of text in which nearly half the words are misspelled, so that the “context” is itself corrupted. H2 therefore rests on the synthetic set, and the conclusion should be limited accordingly: sentence context improves LLM correction of text with a moderate density of errors.

### H3: shorter words are corrected incorrectly more often

H3 is **not supported**. On the synthetic set short words are corrected incorrectly *less* often than long words, by all three definitions and at all three model sizes. Only one measurement points in the predicted direction: in the curated set, misspelled short words remain wrong more often than misspelled long words.

The results suggest why the intuition behind H3 fails for an LLM. The intuition is correct for methods that compare strings: a short word has many neighbours within one edit, and the rule-based systems of this study do fail far more often on short words. A language model, however, does not choose among neighbouring strings. It predicts likely words, and short Albanian words are overwhelmingly frequent function words that the model has seen an enormous number of times. Its failures concentrate instead on long words, which are rare, inflected or foreign.

The regression of §4.3.4 separates the two properties and qualifies this picture. Frequency is the stronger predictor: a word that is ten times more frequent has less than half the odds of remaining wrong. But length has an effect of its own, and it points in the direction that H3 predicted. Among words of equal frequency, each additional letter lowers the odds that the 7B model leaves a misspelled word wrong by 15 %, and within classes of equal frequency the odds of failure are about twice as high for short words as for long ones. The intuition behind H3 is therefore not wrong for an LLM. A single typing error removes a larger share of the information in a short word, and the model, like the rules, has less to go on. In running text this disadvantage is hidden, because the short words that actually occur are overwhelmingly the most frequent words of the language, which the model knows best. Both statements are true at once: a user of the system will see short words corrected more reliably than long ones, and a short word is nevertheless harder to correct than a long word that is equally common. For words that were correct in the input, no such reversal occurs: longer words are damaged more often with and without the adjustment.

H3 as formulated in the proposal is a statement about short and long words as they occur, without a condition on frequency, and in that form it remains unsupported. The conditional result is exploratory: it comes from an analysis that was added after the main results were known, and it rests on observational data in which short and long words of equal frequency may differ in other ways.

The exception in the curated set has a specific cause and does not rescue the hypothesis. It is produced by the one- and two-letter words *te* and *ne* typed for *të* and *në*. The fine-tuned models repair one of 96 such errors, because the training data, by a decision of the experimental design, contained no errors in words that short (§4.3.2). The failure on these words therefore says more about the training data than about the ability of an LLM to correct short words; once they are set aside, short words fare better than long ones in the curated set too. The retraining experiment of §4.3.6 confirms this reading: the three models trained with such errors repair 89, 87 and 83 of the 96, and misspelled short words then remain wrong less often than long ones in the curated set as well (12 % against 43 % at 1.5B, 18 % against 40 % at 3B, 15 % against 44 % at 7B).

### Answers to the research questions

**RQ1. Does a fine-tuned LLM correct Albanian spelling more accurately than an edit-distance model?** Not on its own. A fine-tuned 7B model equals a strong edit-distance model in word accuracy on synthetic data, is less precise, and is clearly worse on everyday sentences. Combined with a lexicon check it is significantly more accurate than the edit-distance model on synthetic data, and, when the training data cover errors in very short words, on everyday sentences too.

**RQ2. Does sentence context improve the corrections of an LLM?** Yes, on text with a moderate error density, mainly by preventing the model from changing correct words.

**RQ3. Are short words corrected incorrectly more often than long words?** Not as they occur in text. For the fine-tuned LLM the opposite holds on synthetic data, because short words are frequent words; the hypothesis describes the behaviour of the rule-based systems. Among words of equal frequency, however, shorter words are corrected incorrectly more often by the LLM as well.

## 5.2. Limitations

The limitations are grouped by the kind of validity they threaten.

### Statistical conclusions

- **One training run per model size in the main comparison.** The five folds divide the test set. The *p*-values therefore express how consistently a difference holds across test sentences, not how much a result would vary if the model were trained again. The proposal promised cross-validation and multiple runs; this is met only in part, by three runs of the smallest model (§4.3.5), whose word accuracy has a standard deviation of 0.0010. The 3B and 7B models were trained once, and their variation between runs is unknown. Small differences, such as the one between the 3B and 7B models (+0.0055, *p* = 0.047), should be read with this in mind.
- **Few folds.** With five folds the tests have little power, and effect sizes can be inflated when the folds happen to agree. The conclusions of this thesis rest on differences that are large relative to their confidence intervals.
- **Many comparisons.** A large number of systems and metrics are compared without correction for multiple testing. The pre-registered criterion for H1 protects the main conclusion; the remaining comparisons are descriptive.
- **Non-deterministic rule output.** The rule-based corrector truncates a list of candidates whose order depends on Python's randomised hashing. Its output differs in about 1 % of the sentences from one program run to the next, and its word accuracy varies by about ±0.0001. This is far smaller than any effect reported, but it means the rule-based numbers cannot be reproduced to the last digit.

### Internal validity

- **A post-hoc hybrid.** The lexicon-gated hybrid was designed after the 1.5B results had been analysed. It was applied unchanged to the larger models, and it is reported separately from the pre-registered comparison, but its advantage should be regarded as exploratory until it is confirmed on new data.
- **No errors in very short words in the training data.** The error model corrupts only words of three or more letters. The fine-tuned models consequently never learned to restore the diacritic in *te*, *ne*, *qe* and similar words, which account for a quarter of the errors in the curated set (§4.3.2). This is a weakness of the experimental design, not of LLMs as such: it removes exactly the case in which sentence context should help most, and it depressed the results of the LLM arm on everyday sentences. The follow-up experiment of §4.3.6 measures the effect: with such errors in the training data the word accuracy on the curated set rises from 0.731 to 0.817 (1.5B), from 0.743 to 0.835 (3B) and from 0.753 to 0.834 (7B), and that of the hybrid from about 0.845 to 0.923, 0.928 and 0.927. The results of the main study on the curated set therefore understate what the models can achieve by about 0.08. Each retrained model was trained once, and none of them learned to keep the genuine *te* and *ne*.
- **Different numerical precision.** The 3B and 7B models were trained and run in 4-bit precision, the 1.5B model in 16-bit precision. Part of the difference between sizes could in principle be an effect of quantisation, although quantisation would be expected to lower, not raise, the scores of the larger models.
- **Limited training.** Each model was trained for one epoch, with one LoRA rank and one learning rate. The system prompt accounts for a large share of the tokens of each training example. Longer training, a higher rank or tuned hyper-parameters might raise the fix rate; this was not tested.
- **Output format of the prompted models.** Outputs with a changed number of words were discarded. For the prompt-only models this affects 12–38 % of the sentences, so their scores understate what careful prompt design, examples in the prompt or constrained decoding could achieve. The prompt-only condition is a reference point, not an optimised baseline.

### External validity

- **Synthetic errors.** The main test set contains artificial errors from a fixed error model, and the same model produced the training data. The curated set, the only out-of-distribution check, tells a less favourable story for the LLMs. The advantage of the hybrid on synthetic data should not be assumed to hold for real writing until it is confirmed on a corpus of real errors.
- **An advantage for the rules.** The lexicon of the rule-based arm was built from the same Wikipedia dump as the test sentences. No test word is in the lexicon *only* because of the test sentences (the lexicon keeps the 60,000 most frequent words of a corpus of 34 million), but the rules are tuned to this vocabulary, whereas the LLM was pre-trained on other text.
- **A small curated set.** The curated set has 112 sentence pairs from a single source. It is dominated by omitted diacritics and is too small for fine-grained analysis.
- **One model family and one language variety.** Only Qwen2.5 models of up to seven billion parameters were studied, and only standard Albanian. The results may not transfer to other model families, to much larger or commercial models, or to the Gheg dialect.

### Construct validity

- **Word accuracy rewards doing nothing.** Because 93 % of the words are correct to begin with, word accuracy changes little even when the corrections differ greatly. H1 is stated in terms of accuracy and was tested as stated, but the precision and recall of the corrections describe the systems better.
- **Exact match.** A correction counts as right only if it equals the reference exactly. A system that turns *shkoll* into *shkolla* when the reference has *shkollë* is counted as wrong although its output is a valid word.
- **No human evaluation.** The study does not measure how useful or how irritating the corrections are for a person who is writing.
- **Rule-based morphology.** Only regular paradigms are encoded. Irregular forms, derivation and compounding are not covered, and the morphological filter protects some misspellings that happen to look like inflected forms (§3.2.2).

## 5.3. Comparative Insights: Rule-Based versus LLM-Based Corrections

### Two different kinds of corrector

[#tab:compare] places the two approaches side by side. The figures are those of the full rule-based corrector and of the fine-tuned 7B model in sentence mode.

Table: Rule-based and LLM-based correction compared. {#tab:compare}
widths: 26,37,37
| Aspect | Rule-based corrector | Fine-tuned LLM (7B) |
| Word accuracy, synthetic set | 0.9601 | 0.9549 |
| Word accuracy, curated set | 0.851 | 0.753 |
| Correction precision | 0.766 | 0.610 |
| Detection recall | 0.641 | 0.726 |
| Typical failure | stays silent: 720 errors missed | acts wrongly: 362 errors changed to wrong words, 329 correct words damaged |
| Words in the lexicon | protected; two thirds of errors repaired | frequent words handled well, rare words poorly |
| Words outside the lexicon | never repaired; 6 % damaged | 23 % repaired; 3 % damaged |
| Short words | not attempted (59 % remain wrong) | handled best (29 % remain wrong) |
| Use of context | none | whole sentence |
| Knowledge required | a frequency lexicon; hand-written rules | training examples; a pre-trained model |
| Hardware and speed | any processor; about 55 ms per sentence | graphics card with 8 GB; 0.3 s per sentence in batches, 5.6 s singly |
| Size | 290 KB lexicon | 7.6 billion parameters (about 5.5 GB in 4-bit precision) |
| Development effort | hand-written rules and hand-tuned thresholds | three hours of training once the data exist |
| Transparency | every change can be explained by a rule and a score | no explanation of a change |

The rule-based corrector is a *precise but narrow* system. Its knowledge is explicit and exact: a word is either in the lexicon or not, and a candidate is either within the permitted distance or not. It therefore almost never makes a wrong change to a word it knows, and its decisions can be inspected, as [#tab:worked] showed. Its limits are equally clear. It cannot use the sentence, it leaves short ambiguous words untouched, and it has nothing to offer for a word that is not in its lexicon.

The fine-tuned LLM is a *broad but unreliable* system. It attempts every kind of error, uses the sentence, and can repair words it has never been told about. But its knowledge of Albanian spelling is statistical and incomplete, and it cannot tell what it knows from what it guesses.

### Why the combination works

These profiles are complementary, and the complementarity is measurable: an ideal choice between the two outputs would repair 79.5 % of the errors, against 61.6 % and 54.7 % for the two systems separately (§4.3.2). The lexicon-gated hybrid realises most of this potential (77.0 %) with a rule of three lines, because it assigns to each component the decision it is good at. The rules decide about words they know. The LLM proposes repairs where the rules are silent. And the lexicon, not the LLM, decides whether a proposal is acceptable.

This arrangement inverts a common assumption. It is often expected that an LLM will make dictionaries and hand-written rules obsolete. For a language that is rare in the model's training data the results suggest the opposite division of labour: the explicit resource acts as the *verifier* of the learned model. This agrees with the finding of Hu et al. that a classical candidate generator combined with a contextual model outperforms either alone [@hu2021], and with the general argument in the low-resource literature that linguistic knowledge and learned models complement each other when data are scarce [@hedderich2021].

### Practical recommendations

Three recommendations follow for anyone who wants to deploy Albanian autocorrect today.

- **Start with the rules.** The rule-based corrector alone raises word accuracy on everyday sentences from 0.56 to 0.85, runs on any device in milliseconds and makes very few wrong changes. For an interactive keyboard or editor it is the appropriate first choice. On the curated set only one kind of system improved on it, the hybrid with a model trained on errors in very short words (§4.3.6, at all three model sizes), and a fixed rule for the words *te*, *ne* and *qe* improved on it by as much.
- **Add an LLM only with a lexicon gate, and only where a graphics card and a delay are acceptable.** A fine-tuned LLM used alone lowers precision. Used behind a gate it adds recall, in particular for short words. The cost is substantial: seconds rather than milliseconds per sentence when sentences are processed singly. It suits batch correction of documents better than correction while typing.
- **Do not use a prompted LLM without fine-tuning.** With the models examined here it makes Albanian text worse.

### Meeting the objectives

[#tab:objectives] relates the results to the five objectives of §1.3.

Table: The objectives of the thesis and how they were met. {#tab:objectives}
widths: 34,46,20
| Objective | Evidence | Status |
| O1. A prototype that integrates edit distance, morphological analysis and LLM-based suggestions | the `alb-autocorrect` package with a rule-based arm, an LLM arm and a lexicon-gated hybrid (§4.1) | met |
| O2. Address the linguistic challenges of Albanian | diacritic-aware error model, protected function words, rule-based morphology (§3.2.2); measurements of ë and ç (§2.3) | met for spelling; dialects not covered |
| O3. Compare rule-based and LLM-enhanced methods by accuracy, precision, recall and F1 | [#tab:synth], [#tab:curated], [#tab:h1] and the paired tests of Appendix B | met |
| O4. A reusable data set and evaluation framework | error model, fine-tuning data builder, curated set, stored predictions, outcome and word-length analyses (§3.1, §3.3) | met; a corpus of real errors is still missing |
| O5. Applicability to other low-resource languages | the method needs only a Wikipedia-derived lexicon and synthetic errors (below) | argued, not demonstrated on a second language |

### Ethical and practical considerations

Three aspects beyond accuracy deserve mention. The first is **privacy**. An autocorrect system sees everything a person writes. Both arms of the system built here run entirely on the user's own computer: the rule-based corrector needs no network connection at all, and the LLMs are open-weight models run locally. No text leaves the device, which would not be the case if a commercial LLM service were used for the same purpose.

The second is the **norm that the system enforces**. A corrector trained on Wikipedia and built around the standard orthography will “correct” Gheg forms, colloquial spellings and deliberate stylistic choices towards the standard. For a tool that changes text automatically this is a real cost to some users, and it is a further reason for the conservative design of the rule-based arm and for showing suggestions instead of applying changes silently wherever the interface allows it.

The third is **cost and access**. The rule-based corrector runs on any device, including old telephones. The LLM arm needs a graphics card that many users do not have, takes seconds per sentence, and consumes far more energy for a gain that, in this study, was confined to synthetic data. Language technology for a small language community should not depend on hardware that most of its members cannot afford, which is a practical argument for keeping a light rule-based system as the default.

### Transfer to other languages

Nothing in the approach is specific to Albanian except the data. The rule-based arm needs a frequency lexicon, which can be built from Wikipedia for any language that has one, a table of the diacritic confusions of the language, and optionally a few dozen inflectional endings. The LLM arm needs correct sentences and an error model that imitates how the language is mistyped. Languages in which diacritics are routinely omitted in informal writing, such as Romanian, Czech, Turkish or Vietnamese, are direct candidates, and diacritic restoration has been studied for many of them [@naplava2018]. The finding most likely to transfer is the methodological one: for a language that is rare in the pre-training data, an LLM-based corrector should be evaluated for the damage it does to correct text, and it should be paired with a lexicon.

> NOTE: If you can find a published accuracy figure for LLM-based spelling correction in another low-resource language on a comparable task, cite it here and compare one number; it would strengthen §5.3.
