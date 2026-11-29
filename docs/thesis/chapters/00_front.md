# Abstract

Albanian is a morphologically rich but digitally under-resourced language, and a large share of written Albanian omits the letters ë and ç, which changes or destroys the meaning of words. No open, quantitatively evaluated Albanian autocorrect system existed. This thesis builds one and asks whether large language models (LLMs) improve on classical natural language processing (NLP) methods for this task.

Two arms are implemented and compared on identical held-out data. The rule-based arm combines a diacritic-aware Damerau–Levenshtein edit distance, noisy-channel frequency ranking over a 60,000-word lexicon built from the Albanian Wikipedia, and a rule-based model of Albanian morphology. The LLM arm fine-tunes Qwen2.5-Instruct models with 1.5, 3 and 7 billion parameters using LoRA and QLoRA on 56,000 synthetic (error, correction) examples, on a single consumer GPU with 8 GB of memory, in a sentence mode and an isolated-word mode, and compares them with the same models prompted without fine-tuning. A hybrid accepts an edit proposed by the LLM only when the new word is in the lexicon. Evaluation uses 1,500 held-out Wikipedia sentences with injected errors and a hand-built set of 112 sentence pairs, with accuracy, precision, recall and F1, five test folds and paired significance tests.

**H1** (a fine-tuned LLM is more accurate than edit distance) is **not supported for the LLM alone**: word accuracy rises with model size from clearly below edit distance (1.5B, −0.024) to parity (7B, 0.9549 against 0.9545, *p* = 0.78), while correction precision stays lower (0.61 against 0.73). The hybrid is significantly more accurate than edit distance (0.9681, +0.0136, *p* < 0.001), although it was defined after the first results had been seen. On the hand-built set no LLM variant of the main study beat edit distance; a follow-up experiment traced part of this to the training data, which contained no errors in one- and two-letter words. A 1.5B model retrained with such errors repairs 89 of the 96 errors of this kind, and the hybrid built on it exceeds the rule-based corrector on the hand-built set (0.923 against 0.853, *p* = 0.003), although it does so by replacing the short words regardless of context; retrained 3B and 7B models behave in the same way (0.928 and 0.927), and the retrained 7B model alone remains slightly below edit distance there (−0.015, *p* = 0.018). **H2** (sentence context beats isolated words) is **supported** at every model size on the synthetic data (+0.013 word accuracy for 7B, *p* < 0.001). **H3** (short words are corrected wrongly more often) is **not supported** as stated: on the synthetic data short words are corrected wrongly less often than long ones (29 % against 51 % for 7B). An exploratory analysis attributes this to word frequency; among equally frequent words, shorter ones are corrected wrongly more often. Error analysis traces the remaining gap to verification rather than language knowledge: the fine-tuned models restore fewer misspellings than a lexicon lookup and turn many attempted fixes into wrong words, a weakness that a simple lexicon check largely removes.

**Keywords:** Albanian, autocorrect, spelling correction, Large Language Models, fine-tuning, LoRA, low-resource Natural Language Processing, edit distance, morphology

> NOTE: The example thesis from the faculty has an English abstract only. Ask Prof. Kadriu whether Albanian and Macedonian abstracts are required; if so, translate this page (200–300 words each). Re-check every number against docs/results/llm_study/ before submitting.

# Declaration of Originality

I certify that I am the original author of this work. The copyright is transferred to the University for educational and research purposes.

> NOTE: This is the wording used in the faculty example. If an AI assistant was used for the code or for drafting text, check the programme's rules, state the use honestly here or in the acknowledgements, and rewrite the draft in your own words.

# Acknowledgements

> NOTE: One short paragraph (about 120 words): thank your mentor Prof. Dr. Arbana Kadriu, the faculty, and family and colleagues. The faculty example has no acknowledgements page, so this page is optional.

# List of Abbreviations

widths: 18,82
| Abbreviation | Meaning |
| AdamW | Adam optimiser with decoupled weight decay |
| BERT | Bidirectional Encoder Representations from Transformers |
| BPE | Byte-pair encoding (sub-word tokenisation) |
| CI | Confidence interval |
| CPU / GPU | Central / graphics processing unit |
| F1 | Harmonic mean of precision and recall |
| GEC | Grammatical error correction |
| GPT | Generative Pre-trained Transformer |
| LLM | Large Language Model |
| LoRA | Low-Rank Adaptation |
| NFC | Unicode Normalisation Form C |
| NLP | Natural Language Processing |
| OOV | Out-of-vocabulary (word not in the lexicon) |
| OR | Odds ratio |
| QLoRA | Quantised Low-Rank Adaptation (4-bit base model) |
| RNN / LSTM | Recurrent neural network / long short-term memory |
| SD | Standard deviation |
| SEEU | South East European University |
