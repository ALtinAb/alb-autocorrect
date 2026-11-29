# Thesis documents

| File | What |
|---|---|
| `Master Thesis - Albanian Autocorrect (DRAFT).docx` | Draft for the **final proposal** ("Building an Albanian Autocorrect System", Computer Science) in the layout of the faculty example: cover, title page, abstract, contents, lists of figures and tables, six numbered chapters, numbered bibliography, appendices. Amber **"Author note"** paragraphs mark what you still have to write, check or decide. |
| `chapters/*.md` | **The text.** One Markdown file per chapter (`00_front`, `01_introduction` ... `06_conclusion`, `90_appendices`). Edit these, not the docx, if you want to regenerate; or edit the docx directly in Word and stop regenerating. |
| `refs.json` | The bibliography (key -> reference in numbered IEEE style). Cite with `[@key]`; numbers follow the order of first citation. |
| `build_thesis.js` | Generator (`node build_thesis.js "<name>.docx"`, needs `npm i docx@8.5.0`). The Markdown subset it understands is described at the top of the file. |
| `finalize_docx.ps1` | Opens the result in Word, fills the table of contents and the lists of figures / tables, optionally exports a PDF. |
| `make_figures.py` | Draws `figures/*.png` from the saved results (`python docs/thesis/make_figures.py`, venv active). `figures/seeu_logo.png` is the faculty logo from the example and is not generated. |
| `example/` | Another student's thesis sent by the mentor as a layout example (not in git). |

## Rebuild

```
python docs/thesis/make_figures.py
cd docs/thesis
node build_thesis.js "Master Thesis - Albanian Autocorrect (DRAFT).docx"
powershell -ExecutionPolicy Bypass -File finalize_docx.ps1 "Master Thesis - Albanian Autocorrect (DRAFT).docx"
```

## Before submission
- Work through every Author note; rewrite the prose in your own words (the draft text was produced
  with an AI assistant: check the programme's rules on AI use and declare it).
- Confirm the title with Prof. Kadriu (the approved working title is used) and whether Albanian and
  Macedonian abstracts are required.
- Verify every reference against the original paper (entries marked "verify" could not be checked).
  Four entries in the approved proposal's bibliography have wrong authors or titles (Cahyawijaya et al.,
  Joshi et al., Kote et al., and the ë/ç claim, which is Hoxha & Baxhaku 2019); the corrected versions
  are used here.
- Review the 112 curated sentence pairs as a native speaker (they were drafted with AI assistance).
- Re-check all numbers against `../results/llm_study/`.
