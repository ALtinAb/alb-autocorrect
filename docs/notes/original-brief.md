# Original design brief

This is the verbatim brief that seeded the project (previously embedded in the
README). Kept for provenance / the thesis Methodology chapter. Some choices
here (e.g. the mandatory local LLM) are revisited in docs/

---

You are a senior Python engineer + NLP researcher. Help me build an OFFLINE Albanian autocorrect system from scratch, step-by-step, on Windows.

HARD REQUIREMENTS
1) Must work fully OFFLINE after initial setup (no OpenAI API, no internet calls).
2) Must use a LOCAL open-weights model: Qwen2.5 7B Instruct in GGUF format.
3) Must run on Windows 10/11 with these specs: Ryzen 7 5800X, 32GB RAM, RTX 3060 Ti (8GB VRAM).
4) Must be packaged as a pip-installable library, like: pip install alb-autocorrect
5) Must expose:
   - Python API: correct(text: str) -> str
   - CLI: alb-autocorrect "input text"
6) Must support Albanian spelling correction with context (sentence-level), and use a HYBRID approach:
   - Candidate generation: edit distance + Albanian character rules + word frequency list
   - Candidate ranking / contextual correction: Qwen2.5 7B locally via llama.cpp (llama-cpp-python)
   - Fallback rules when LLM confidence is low or output seems unsafe
7) Must include an evaluation script:
   - Input: CSV with columns [original, misspelled]
   - Output: accuracy, precision, recall, F1, and examples of failures
8) The library must not ship multi-GB model weights inside the PyPI wheel.
   Instead, implement a model manager that supports:
   - User provides MODEL_PATH to a local GGUF file OR
   - A one-time "download-model" command that downloads and caches the GGUF file (after that it works offline).
9) Keep code clean and minimal: type hints, docstrings, error handling, unit tests.
10) Provide EXACT Windows commands for every step.

WORKFLOW REQUIREMENTS
- Proceed in small steps.
- For each step, output:
  A) What files to create/modify
  B) The full code to paste (no placeholders)
  C) The exact Windows PowerShell commands to run
  D) A quick “expected output / how to verify” check
- Do NOT skip steps.
- Do NOT assume anything is installed; always include prerequisites.
- When there are choices (e.g., quantization type), pick the best default for RTX 3060 Ti and explain briefly.

TECHNICAL DEFAULTS
- Use Python 3.11
- Use llama-cpp-python with CUDA acceleration (where possible)
- Use GGUF 4-bit quantization as the default for performance on 8GB VRAM
- Use a clear project structure with pyproject.toml (setuptools)
- Use minimal dependencies: regex, numpy (only if needed), llama-cpp-python (optional extra)

START NOW
Step 1: Create the project folder structure and pyproject.toml, then implement a minimal working correct() that performs basic normalization (no LLM yet) and a CLI that calls correct().
