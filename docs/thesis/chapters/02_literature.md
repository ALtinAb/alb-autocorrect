# 2. Literature Review

This chapter reviews the four bodies of work on which the thesis builds: classical autocorrect systems (§2.1), NLP for low-resource languages (§2.2), morphological and rule-based methods, with a description of the Albanian language (§2.3), and Large Language Models and their use in spelling and grammar correction (§2.4). It closes with the gap in Albanian language tools that the thesis addresses (§2.5).

## 2.1. Overview of Autocorrect Systems

### The task and its error types

Automatic spelling correction is one of the oldest problems in language technology; programs that detect and correct spelling errors were already surveyed by Peterson in 1980 [@peterson1980]. Kukich's survey, still the standard reference, divides the task into three problems of increasing difficulty [@kukich1992]:

- **non-word error detection**: deciding that a string such as *shkoll* is not a word of the language;
- **isolated-word error correction**: proposing the intended word (*shkollë*) without looking at the surrounding text;
- **context-dependent correction**: detecting and correcting errors that produce another valid word (a *real-word error*), such as *pare* typed for *parë*, which can only be found from the sentence.

The same survey distinguishes *typographic* errors (the writer knows the spelling but the fingers slip), *cognitive* errors (the writer does not know the spelling) and *phonetic* errors (a cognitive error that preserves the sound). The distinction matters for Albanian because the dominant error class is none of these in the usual sense: omitting ë and ç is a deliberate shortcut, encouraged by keyboards on which these letters need an extra key press. It behaves like a systematic, highly predictable substitution, which is why this thesis gives it its own treatment (§3.2).

An early and influential empirical result is due to Damerau, who found that about 80 % of the misspellings in his data differ from the intended word by a single operation: one inserted letter, one deleted letter, one substituted letter, or two adjacent letters transposed [@damerau1964]. Almost all classical correction systems are built on this observation. [#tab:errtypes] illustrates the four operations, and the diacritic omission that is characteristic of Albanian, with Albanian examples.

Table: Elementary spelling-error operations with Albanian examples. {#tab:errtypes}
widths: 22,22,22,34
| Operation | Intended word | Typed | Comment |
| Substitution | *rrugë* | *rrigë* | neighbouring keys *u* and *i* |
| Deletion | *kullota* | *kulota* | double letter reduced |
| Insertion | *preferuar* | *prefereuar* | extra letter |
| Transposition | *shkroi* | *shrkoi* | adjacent letters swapped |
| Diacritic omission | *është* | *eshte* | a special, very frequent substitution |

### Edit distance

The number of elementary operations needed to turn one string into another is its *edit distance*. Levenshtein distance counts insertions, deletions and substitutions [@levenshtein1966]; the Damerau–Levenshtein variant also counts the transposition of two adjacent characters as one operation [@damerau1964]. The distance between two strings of lengths *m* and *n* is computed by dynamic programming in *O(mn)* time with the algorithm of Wagner and Fischer [@wagner1974]: a table *D* is filled in which *D(i, j)* is the distance between the first *i* characters of one string and the first *j* characters of the other, each cell being the minimum over the three (or four) operations that could have produced it. For example, *shrkoi* is at Levenshtein distance 2 from *shkroi* (two substitutions) but at Damerau–Levenshtein distance 1 (one transposition), which reflects much better how the error arose.

Plain edit distance treats all operations as equally likely. In practice they are not: substituting a letter by its neighbour on the keyboard is far more likely than substituting a random letter, and in Albanian replacing *ë* by *e* is more likely than any other substitution. *Weighted* edit distances assign each operation its own cost. The corrector built in this thesis uses such a distance, in which a diacritic confusion costs a small fraction of an ordinary edit (§3.2.2).

### The noisy-channel model

The dominant statistical framework for spelling correction is the *noisy-channel model*, introduced for this task by Kernighan, Church and Gale [@kernighan1990] and developed by Church and Gale [@church1991]. The typed word *x* is regarded as the output of a noisy channel whose input was the intended word *w*. The corrector chooses the candidate that is most probable given what was observed:

$$ ŵ = argmax_w P(w | x) = argmax_w P(w) · P(x | w) $$

[#fig:channel] shows the model schematically. The first factor, the *language model* or *prior* *P(w)*, says how likely the word is in the language and is usually estimated from word frequencies in a corpus. The second, the *error model* or *channel model* *P(x | w)*, says how likely it is that *w* would be typed as *x*, and is estimated from the edit operations that separate them. Kernighan et al. estimated the probability of each single-letter operation from confusion matrices collected on newswire text. Brill and Moore later generalised the error model from single letters to arbitrary string-to-string substitutions and showed a clear gain in accuracy [@brill2000]. A textbook treatment of the model is given by Jurafsky and Martin [@jurafsky].

![The noisy-channel model of spelling correction.](noisy_channel.png){#fig:channel width=560}

The noisy-channel view explains two design decisions made in this thesis. A candidate may be very close to the typed word and still be a poor correction if it is extremely rare; and a very frequent word may be a poor correction if it is far from what was typed. The rule-based arm ranks candidates by exactly this product (§3.2.2), and the difference between the baseline “edit distance” condition and the “full” condition of the experiments is precisely whether the prior *P(w)* is used.

### Practical systems

Several widely used systems implement variants of this scheme. Norvig's tutorial corrector generates every string within one or two edits of the input, keeps those that are dictionary words and returns the most frequent [@norvig2007]; it is a few dozen lines of Python and remains the usual starting point for a new language. SymSpell avoids generating substitutions and insertions altogether: it pre-computes the *deletions* of every dictionary word and matches them against the deletions of the input, which is orders of magnitude faster [@garbe2012]. The language-independent `pyspellchecker` library packages the Norvig approach for many languages [@pyspellchecker]. Hunspell, the checker used by LibreOffice, Firefox and many other applications, adds a morphological component: its dictionaries consist of word stems plus *affix rules* that generate inflected forms, a design that originated in work on Hungarian and suits other richly inflected languages [@hunspell]. At the other extreme of data requirements, Whitelaw et al. showed that a correction system can be built without any hand-made dictionary by treating the web itself as a large noisy corpus [@whitelaw2009].

### Context-sensitive and neural correction

All methods above look at one word at a time and cannot find real-word errors. Mays, Damerau and Mercer were the first to use sentence context: they scored alternative sentences with a word-trigram language model and chose the most probable one [@mays1991]. Golding and Roth treated the problem as classification over predefined *confusion sets* of words that are commonly mistaken for one another [@golding1999]. Both ideas are directly relevant to Albanian, where the pairs created by dropping diacritics (*ne*/*në*, *te*/*të*, *pare*/*parë*) form natural confusion sets.

Neural networks replaced these hand-built context models. The NeuSpell toolkit collects ten neural spelling correctors and shows that models using contextual word representations clearly outperform context-free ones [@jayanthi2020]. Soft-Masked BERT couples an error-detection network with a BERT-based correction network [@zhang2020]. Closest in spirit to the hybrid studied in this thesis, Hu et al. generate candidates with edit distance and rank them with a pre-trained BERT language model, showing that a classical candidate generator combined with a contextual model outperforms either one alone [@hu2021]. The generative approach examined in §2.4, in which a language model rewrites the whole sentence, is the most recent step in this development.

### Evaluating correction systems

How a corrector is evaluated shapes what it is optimised for. Early work reported the share of misspelled words for which the intended word was ranked first among the suggestions. For systems that rewrite whole sentences, the edits made by the system have to be compared with the edits in a reference correction. The MaxMatch scorer of Dahlmeier and Ng does this at the level of phrases and reports precision, recall and their weighted mean F0.5, which counts precision twice as much as recall [@dahlmeier2012]; ERRANT extracts and classifies the edits automatically so that scores can be reported per error type [@bryant2017]. The preference for precision in these measures expresses a judgement that is shared in this thesis: for a writing aid, an unnecessary or wrong change is more harmful than a missed error [@bryant2023].

Spelling correction permits a simpler and stricter evaluation than grammar correction, because a spelling corrector should never add, remove or reorder words. If the corrected sentence has as many words as the original, the two can be compared position by position, and every word can be classified exactly as repaired, missed, wrongly changed or damaged. The evaluation framework of this thesis is built on this property (§3.3).

[#tab:approaches] summarises the families of methods and the trade-offs between them.

Table: Families of spelling-correction methods. {#tab:approaches}
widths: 22,26,26,26
| Family | Knowledge used | Strength | Weakness |
| Dictionary lookup + edit distance | word list | simple, fast, transparent | no ranking beyond distance; no context |
| Noisy channel | word frequencies, error model | principled ranking; precise | no context; needs a good lexicon |
| Morphology-aware (Hunspell) | stems and affix rules | covers inflected forms | rules must be written by hand |
| Context models (n-gram, confusion sets) | neighbouring words | finds real-word errors | sparse data; fixed confusion sets |
| Neural taggers and BERT-based rankers | pre-trained contextual model | uses the whole sentence | needs training data and a model for the language |
| Generative LLMs | pre-trained generative model | uses the whole sentence; no candidate list needed | may rewrite correct text; costly |

## 2.2. NLP for Low-Resource Languages

A language is called *low-resource* when the data and tools that modern methods take for granted (large annotated corpora, lexicons, pre-trained models) are missing. Joshi et al. classified the world's languages into six groups according to the amount of labelled and unlabelled data available for them and showed that a handful of languages receive almost all the attention of the research community, while most languages have next to nothing [@joshi2020]. Albanian lies between the extremes: it has a sizeable Wikipedia and a written standard, but few annotated resources and few maintained tools [@kastrati2022].

Hedderich et al. survey the strategies that have been developed for such settings [@hedderich2021]. Four of them are used in this thesis:

- **Injecting linguistic knowledge.** Hand-written rules can replace data that does not exist. The morphological component of the rule-based arm (§3.2.2) is of this kind.
- **Using unlabelled text.** Wikipedia is often the only large, freely licensed corpus of a language. Here it supplies both the frequency lexicon and the sentences used for training and testing.
- **Creating synthetic training data.** When no corpus of real errors exists, errors can be generated artificially by corrupting correct text. The quality of the result depends on how well the artificial errors resemble real ones, a limitation discussed in §5.2.
- **Transfer from multilingual models.** Models pre-trained on many languages at once, such as multilingual BERT [@devlin2019] and XLM-R, which covers one hundred languages [@conneau2020], transfer part of what they learn from large languages to small ones. The LLMs fine-tuned in this thesis are multilingual in the same sense.

Hamiti, Hoxha and Beqiri discuss the difficulties of building dictionaries for low-resource languages by unsupervised learning, a problem this thesis meets when it derives a lexicon from Wikipedia [@hamiti2021].

### Diacritic restoration

For many languages the most frequent “spelling error” is the omission of diacritics, and its repair has been studied as a task of its own. Yarowsky restored accents in Spanish and French with decision lists over the surrounding words [@yarowsky1994]. Mihalcea showed for Romanian that the task can be learned at the level of letters rather than words, which removes the need for a dictionary [@mihalcea2002]. Náplava et al. trained a character-level recurrent network combined with a language model and evaluated it on a dozen languages [@naplava2018]. These studies agree on two points that carry over to Albanian. First, a large part of the problem is easy: most diacritic-free forms correspond to only one valid word, so a lexicon resolves them. Second, the remainder is genuinely ambiguous and needs context. The measurements in §2.3 quantify both parts for Albanian.

## 2.3. Morphological and Rule-Based Methods

### The Albanian language: alphabet and orthography

Albanian forms a branch of its own in the Indo-European family. Its standard written form is based mainly on the southern (Tosk) dialect; the northern (Gheg) dialect differs in phonology and in parts of the morphology. The modern alphabet, adopted at the Congress of Manastir in 1908, has 36 letters: seven vowels (a, e, ë, i, o, u, y) and 29 consonants, nine of which are written as digraphs (dh, gj, ll, nj, rr, sh, th, xh, zh). The spelling is close to phonemic: each letter stands for one sound. A reference description of the standard language is given by Newmark, Hubbard and Prifti [@newmark1982].

Two letters lie outside the basic Latin set, **ë** and **ç**. To quantify their role, the 60,000-word frequency lexicon built for this thesis from the Albanian Wikipedia (§3.1.2) was analysed. The results are shown in [#tab:diacritics].

Table: The letters ë and ç in the Albanian Wikipedia lexicon (60,000 word types, 33.7 million word tokens; author's measurement). {#tab:diacritics}
widths: 62,38
| Quantity | Value |
| Share of all letters that are ë | 7.9 % (fourth most frequent letter, after e, t and i) |
| Share of all letters that are ç | 0.13 % |
| Running words (tokens) that contain ë or ç | 38.7 % |
| Distinct words (types) that contain ë or ç | 13,450 of 60,000 (22.4 %) |
| Of these, words whose diacritic-free spelling is also in the lexicon | 2,110 |

![Left: the twelve most frequent letters in the Albanian Wikipedia lexicon (ë highlighted). Right: share of the running words of the test sentences covered by the most frequent lexicon words.](letters_coverage.png){#fig:letters width=600}

More than a third of all running words are affected, so a text typed without ë and ç is misspelled in more than every third word; [#fig:letters] (left) shows the place of ë among the letters of the language. The last row measures the ambiguity. For 2,110 words the diacritic-free spelling is itself found in the lexicon. In some cases both spellings are genuine words; in others the plain spelling is in the lexicon only because Wikipedia contains the error often enough. [#tab:twins] gives examples of both kinds. The pair *më*/*me* (“more” / “with”) consists of two very frequent function words; nothing but context can tell them apart. The pair *është*/*eshte*, in contrast, shows a misspelling that occurs 6,124 times in Wikipedia, about 1.8 % of all occurrences of the word, in a corpus that is edited far more carefully than everyday writing.

Table: Words that differ only in ë (occurrences in the Albanian Wikipedia; author's measurement). {#tab:twins}
widths: 22,14,22,14,28
| With diacritic | Count | Without | Count | Status of the plain form |
| *më* (more) | 330,191 | *me* (with) | 519,502 | valid word |
| *së* (of the) | 241,997 | *se* (that) | 155,090 | valid word |
| *të* (particle) | 2,289,316 | *te* (at) | 95,462 | valid word, often also an error |
| *në* (in) | 1,628,733 | *ne* (we) | 53,001 | valid word, often also an error |
| *parë* (first, seen) | 75,986 | *pare* (money) | 2,682 | valid word, often also an error |
| *është* (is) | 341,333 | *eshte* | 6,124 | misspelling |
| *një* (a, one) | 686,945 | *nje* | 11,757 | misspelling |
| *shumë* (much) | 87,662 | *shume* | 4,263 | misspelling |

This has a practical consequence for system design. A corrector cannot simply add diacritics wherever a diacritic-bearing word exists (it would turn every *me* into *më*), and it cannot simply trust every word found in a corpus-derived lexicon (it would accept *eshte*). The rule-based arm resolves the conflict with frequency ratios and a short list of protected function words (§3.2.2), and leaves the truly ambiguous short words alone; the LLM arm is expected to resolve them from context.

### The Albanian language: morphology

Albanian nouns are inflected for number (singular, plural), case (nominative, accusative, genitive, dative and ablative) and definiteness. Definiteness is not expressed by a separate word, as in English, but by an ending attached to the noun. [#tab:noun] shows the paradigm of a masculine and a feminine noun. A single noun has eight distinct written forms, and many nouns form the plural with a change of the stem (*mik* “friend”, plural *miq*; *zog* “bird”, plural *zogj*).

Table: Declension of the nouns *mal* (mountain, masculine) and *vajzë* (girl, feminine). {#tab:noun}
widths: 24,19,19,19,19
| Case | Singular indefinite | Singular definite | Plural indefinite | Plural definite |
| Nominative | mal / vajzë | mali / vajza | male / vajza | malet / vajzat |
| Accusative | mal / vajzë | malin / vajzën | male / vajza | malet / vajzat |
| Genitive, dative | mali / vajze | malit / vajzës | maleve / vajzave | maleve / vajzave |
| Ablative | mali / vajze | malit / vajzës | malesh / vajzash | maleve / vajzave |

Verbs are inflected for person, number, tense, voice and mood. Beside the indicative, subjunctive, conditional and imperative, Albanian has an optative mood (wishes) and an admirative mood (surprise). [#tab:verb] shows part of the paradigm of a regular verb. Counting all tenses and moods, a single verb has several dozen distinct forms.

Table: Selected forms of the verb *punoj* (to work). {#tab:verb}
widths: 16,28,28,28
| Person | Present | Imperfect | Aorist |
| 1 sg. | punoj | punoja | punova |
| 2 sg. | punon | punoje | punove |
| 3 sg. | punon | punonte | punoi |
| 1 pl. | punojmë | punonim | punuam |
| 2 pl. | punoni | punonit | punuat |
| 3 pl. | punojnë | punonin | punuan |

For spelling correction the consequence is that no finite word list contains every valid form. Even the 60,000 most frequent Wikipedia words cover only 84.7 % of the running words in the held-out test sentences of this thesis (§3.1.3). The remaining words are names, rare words and, to a large extent, regular inflected forms of words that are in the list. A corrector that treats every unknown word as an error would “correct” them.

### Rule-based and finite-state morphology

The classical computational treatment of inflection is *finite-state morphology*. In Koskenniemi's two-level model a word form is related to a stem and a sequence of morphological tags by rules compiled into finite-state transducers [@koskenniemi1983]; Beesley and Karttunen describe the technology and its tools in detail [@beesley2003]. A lighter variant, used by Hunspell, stores stems with flags that refer to affix rules [@hunspell].

For Albanian, Sadiku and Biba present a rule-based stemmer [@sadiku2012]. Kadriu trains a part-of-speech tagger for Albanian with an iterative approach in NLTK [@kadriu2013]; Kabashi and Proisl build a gold standard for part-of-speech tagging and evaluate several taggers on it [@kabashi2018]. Kote et al. contribute a manually annotated corpus and neural models for morphological tagging and lemmatisation [@kote2019]. The Hunspell dictionary for Albanian (sq_AL) encodes noun and verb inflection as affix rules together with a list of common confusions [@kelmendi2009].

These resources show that the regular Albanian paradigms (the definite-article endings, plural formation with stem mutation, the oblique case endings and the verb endings of [#tab:noun] and [#tab:verb]) are compact enough to be written down by hand. This is the approach taken for the morphological component of this thesis (§3.2.2): a small set of ending tables is used, not to generate all forms in advance, but to recognise that an unknown word is a regular inflection of a known one and should therefore be left alone.

## 2.4. Large Language Models in Spelling and Grammar Correction

### From statistical language models to transformers

A *language model* assigns probabilities to sequences of words. The n-gram models used in the context-sensitive correctors of §2.1 estimate the probability of a word from the two or three words before it and suffer from data sparsity: most word sequences are never observed. Bengio et al. proposed to learn a distributed representation (an *embedding*) for each word together with a neural network that predicts the next word, so that similar words share statistical strength [@bengio2003]. Efficient methods for learning such embeddings from very large corpora followed [@mikolov2013].

Recurrent neural networks, in particular the long short-term memory network [@hochreiter1997], extended the context from a fixed window to the whole preceding text and made *sequence-to-sequence* learning possible: one network encodes an input sentence and another generates an output sentence [@sutskever2014]. Bahdanau et al. added an *attention* mechanism that lets the generator look back at every position of the input [@bahdanau2015]. Sequence-to-sequence models with attention became the standard approach to translation and, soon after, to grammatical error correction, which can be seen as translation from incorrect to correct text.

The *transformer* of Vaswani et al. removed recurrence altogether [@vaswani2017]. Each layer computes, for every position, a weighted combination of all other positions (*self-attention*):

$$ Attention(Q, K, V) = softmax(Q Kᵀ / √d) V $$

where the queries *Q*, keys *K* and values *V* are linear projections of the layer's input and *d* is their dimension. Several such attention “heads” run in parallel, followed by a feed-forward network; information about word order is added through positional encodings. Because all positions are processed at once, transformers can be trained on far more text than recurrent networks, and this scalability is what made today's large models possible.

Three families of pre-trained transformers emerged ([#tab:families]). BERT uses only the encoder and is trained to predict masked words from both left and right context; it produces representations that are then fine-tuned for classification or tagging tasks [@devlin2019]. The GPT family uses only the decoder and is trained to predict the next word; it generates text [@radford2018]. Encoder–decoder models such as T5 cast every task as mapping an input text to an output text [@raffel2020].

Table: Families of pre-trained transformer models. {#tab:families}
widths: 20,24,26,30
| Family | Pre-training objective | Typical use | Use in spelling correction |
| Encoder-only (BERT, XLM-R) | predict masked tokens | classification, tagging | detect errors; rank candidates in context |
| Encoder–decoder (T5, mT5) | reconstruct or transform text | translation, summarisation | rewrite the sentence (sequence-to-sequence GEC) |
| Decoder-only (GPT, Llama, Qwen) | predict the next token | open-ended generation, instruction following | rewrite the sentence on instruction |

### Large Language Models

Scaling decoder-only models to hundreds of billions of parameters changed how they are used. Brown et al. showed that GPT-3 can perform a new task from a description and a few examples placed in its input (the *prompt*), without any change to its weights; this is called *in-context* or *few-shot* learning [@brown2020]. Models that are further trained on instructions and dialogues follow natural-language requests directly. The term *Large Language Model* is now used for such instruction-following generative models.

Alongside commercial systems, *open-weight* models can be downloaded and run locally, among them Llama 2 [@touvron2023] and the Qwen series. Qwen2.5, used in this thesis, is a family of decoder-only transformers released in seven sizes from 0.5 to 72 billion parameters, each in a base and an instruction-tuned version, pre-trained on a multilingual corpus of up to 18 trillion tokens [@qwen2024]. Its layers follow the design that has become standard for open models: rotary positional embeddings, grouped-query attention, SwiGLU activations and RMSNorm pre-normalisation. Three properties made it suitable for this study: all sizes share one tokenizer and one chat format, so that model size can be varied while everything else is held constant; the licence permits local use; and the smaller sizes fit on a consumer graphics card.

### Tokenisation and low-resource languages

LLMs do not read words or letters but *tokens*, sub-word units learned from the training corpus by byte-pair encoding [@sennrich2016]. Frequent words of well-represented languages become single tokens; rare words, and words of languages that were rare in the training data, are split into many short pieces. [#tab:tokens] shows how the Qwen2.5 tokenizer, whose vocabulary has about 152,000 entries, splits Albanian text. A greeting of four words needs 14 tokens in Albanian and 7 in English. On the 1,000 test sentences measured for this thesis the tokenizer needs 2.5 tokens per Albanian word, against about 1.1 for a plain English sentence.

Table: Tokenisation of Albanian by the Qwen2.5 tokenizer (author's measurement). {#tab:tokens}
widths: 34,10,56
| Text | Tokens | Pieces |
| Hello, how are you today? | 7 | Hello · , · how · are · you · today · ? |
| Përshëndetje, si jeni sot? | 14 | P · ër · sh · ë · nd · et · je · , · si · j · eni · s · ot · ? |
| është | 4 | ë · s · ht · ë |
| eshte | 2 | es · hte |
| shkollës | 5 | sh · k · oll · ë · s |
| universitetit | 4 | un · ivers · itet · it |

This fragmentation has two consequences for the task. The model has to assemble Albanian words from pieces that carry little meaning, which makes it harder to know whether a sequence of pieces is a real word; and it must generate two to three times as many tokens as for English, which makes it slower. Notably, the correct form *është* costs twice as many tokens as the misspelled *eshte*.

### LLMs for grammatical and spelling correction

Grammatical error correction (GEC) is the best-studied correction task; Bryant et al. survey its development from rule-based systems through statistical and neural machine translation to pre-trained transformers [@bryant2023]. Two designs dominate the pre-LLM state of the art. Sequence-to-sequence models generate the corrected sentence; Rothe et al. show that a multilingual T5 model pre-trained on synthetic errors and fine-tuned on a small corrected corpus reaches state-of-the-art results in several languages [@rothe2021], a recipe (synthetic errors plus a pre-trained multilingual model) that this thesis follows for Albanian. Sequence-*tagging* models such as GECToR instead predict an edit operation for each input token (“keep”, “delete”, “replace by…”), which is faster and, importantly, cannot change a token it was not asked to change [@omelianchuk2020].

With instruction-following LLMs, correction can be requested directly: the model receives a possibly incorrect sentence and is asked to return the corrected one. Several studies evaluated ChatGPT and GPT-4 in this way on English GEC benchmarks [@wu2023; @fang2023; @coyne2023]. Their findings are consistent. The models produce fluent, grammatical output, but they tend to *over-correct*: they rephrase and change words that were acceptable. Measured against references that contain only minimal edits, this gives high recall and comparatively low precision.

The same risk exists for spelling. A generative model is not constrained to its input; it can drop, add or replace words. A correction system based on it must therefore be evaluated for the damage it does to correct text as well as for the errors it repairs, and it needs a rule for what to do when the output cannot be aligned with the input. Both points are built into the evaluation design of this thesis (§3.2.3, §3.3).

### LLMs and low-resource languages

The quality of LLM output drops for languages that were rare in pre-training. Three lines of work address this. Cahyawijaya, Lovenia and Fung show that a few in-context examples help LLMs understand low-resource languages [@cahyawijaya2024]. Joshi et al. adapt multilingual LLMs to a low-resource language by continued pre-training on a partly synthetic corpus [@joshi2024]. Ofer, Zamler and Azaria propose a trainable architecture around an LLM that improves its performance in low-resource languages [@ofer2025]. For Albanian itself, Shehu and Kryeziu, in the SEEU Review, pre-train a BERT-style masked language model from scratch [@shehu2023]. This thesis follows a cheaper route that fits a single consumer graphics card: task-specific fine-tuning of an existing multilingual LLM on synthetic (error, correction) pairs.

### Parameter-efficient fine-tuning

*Fine-tuning* continues the training of a pre-trained model on data for a specific task. Updating all weights of a model with billions of parameters needs many times the memory of the model itself, which is far beyond an 8 GB graphics card. *Parameter-efficient* methods train a small number of additional parameters and keep the original weights frozen. Houlsby et al. inserted small trainable “adapter” layers into each transformer block [@houlsby2019].

*Low-Rank Adaptation* (LoRA) is today the most widely used method [@hu2022lora]. For a frozen weight matrix *W₀* of size *d × k*, LoRA learns an update that is the product of two small matrices:

$$ W = W₀ + (α / r) · B A,   B ∈ ℝ^(d×r),  A ∈ ℝ^(r×k),  r ≪ min(d, k) $$

[#fig:lora] illustrates the idea. Only *A* and *B* are trained. With rank *r* = 16, as used here, they contain between 0.5 % and 1.2 % of the parameters of the models studied. *B* is initialised to zero, so training starts exactly from the pre-trained model, and after training the product can be added into *W₀*, so that the adapted model is no slower than the original.

![Low-Rank Adaptation: the pre-trained weight matrix stays frozen and a low-rank update is trained beside it.](lora.png){#fig:lora width=470}

*QLoRA* reduces memory further by storing the frozen base model in 4-bit precision [@dettmers2023]. Its *NormalFloat* (NF4) data type places the sixteen representable values where the weights of a neural network, which are approximately normally distributed, are densest; a second quantisation step compresses the quantisation constants themselves. Gradients flow through the 4-bit weights into LoRA matrices kept in higher precision. With QLoRA a model of seven billion parameters occupies roughly 5.5 GB instead of the 15 GB needed in 16-bit precision, which is what made the largest model of this study trainable on consumer hardware (§4.2).

[#tab:peft] compares the options.

Table: Ways of adapting a pre-trained LLM to a task. {#tab:peft}
widths: 22,26,24,28
| Method | What is trained | Memory needed | Used in this thesis |
| Prompting (zero- or few-shot) | nothing | inference only | yes, as the “prompt-only” baseline |
| Full fine-tuning | all weights | several times the model size | no (does not fit in 8 GB) |
| Adapters | small inserted layers | model + small overhead | no |
| LoRA | low-rank updates of selected matrices | model (16-bit) + small overhead | yes, for the 1.5B model |
| QLoRA | LoRA on a 4-bit base model | about a third of the 16-bit model | yes, for the 3B and 7B models |

## 2.5. Gaps in Albanian Language Tools

The mentor of this thesis, Prof. Dr. Arbana Kadriu, has an established line of work on Albanian text processing: a part-of-speech tagger [@kadriu2013], text classification of Albanian news articles and word analogies [@kadriu2017; @kadriu2019], authorship attribution in Albanian texts [@misini2024] and end-to-end speech recognition for Albanian [@rista2022]. Corpora exist for named-entity recognition [@cano2023ner], sentiment analysis [@cano2023more] and topic modelling [@cano2024news]. All of this work presupposes correctly spelled input, or works around noisy input, rather than repairing it.

[#tab:gap] sets the available resources against the requirements of an autocorrect system. Three gaps are visible. First, the only spelling resource, the Hunspell dictionary, checks membership and has no ranking model, no treatment of diacritic omission as a separate error class and no published evaluation. Second, no corpus of Albanian spelling errors is publicly available: two resources named in the proposal of this thesis could no longer be downloaded when the work began, and none of the existing corpora contains errors with their corrections. Third, no study evaluates LLMs, prompted or fine-tuned, for Albanian spelling correction, although the question of how well such models handle a language that is rare in their training data is exactly where a measurement is needed.

Table: Albanian language resources relevant to spelling correction. {#tab:gap}
widths: 28,26,14,14,18
| System or resource | Task | Uses context | Openly available | Evaluated for spelling |
| Hunspell sq_AL [@kelmendi2009] | spell checking (stems and affix rules) | no | yes | no |
| pyspellchecker [@pyspellchecker] | generic edit-distance correction | no | yes | not for Albanian |
| Sadiku and Biba [@sadiku2012] | stemming | – | no | – |
| Kabashi and Proisl [@kabashi2018]; Kote et al. [@kote2019] | tagging, lemmatisation | yes | partly | – |
| Kadriu et al. [@kadriu2013; @kadriu2019] | tagging, text classification | partly | partly | – |
| Çano [@cano2023ner; @cano2023more] | NER and sentiment corpora | – | yes | – |
| Shehu and Kryeziu [@shehu2023] | BERT pre-training | yes | – | no |
| **This thesis** | spelling correction: rules, fine-tuned LLMs and their hybrid | yes (LLM arm) | yes (MIT licence) | yes (Chapter 4) |

The thesis fills the last row: an open Albanian autocorrect system in which a classical and an LLM-based corrector are evaluated on the same data, together with the data and the evaluation framework needed to measure them. Hypotheses H1–H3 are the testable claims that give this comparison a precise form.

> NOTE: Check every citation in this chapter against the original paper before submission, in particular the entries marked “verify” in the bibliography, the description of Qwen2.5 (sizes, training data, architecture) against the technical report, and the summaries of the ChatGPT evaluation papers. Add a paragraph on any Albanian spell checker you can find in app stores or browser extensions, and, if you can, two or three more sources on LLM-based spelling correction in other small languages.
