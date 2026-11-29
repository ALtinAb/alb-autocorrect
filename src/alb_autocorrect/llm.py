"""Optional local-LLM reranking (Phase 6 / future work).

Runs a local GGUF instruction model via ``llama-cpp-python`` as a *second
opinion* on the rule-based correction. It is never trusted blindly:

* the LLM is asked only to fix spelling, keep every word, and return one line;
* its output is accepted only if it keeps the token count, stays close to the
  rule-based output, and introduces no new out-of-vocabulary words;
* otherwise the rule-based correction stands.

Nothing here is imported unless ``Config.use_llm`` is set. Install with
``pip install "alb-autocorrect[llm]"`` and provide a model:

    alb-autocorrect download-model            # one-time, then works offline
    # or set ALB_AUTOCORRECT_MODEL_PATH=/path/to/model.gguf
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .channel import deaccent
from .lexicon import Lexicon
from .tokenize import words

# A small default that runs on CPU; the thesis target is Qwen2.5-7B-Instruct
# (Q4_K_M) which fits an 8 GB GPU. Override with download-model --repo/--file.
DEFAULT_MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

_ENV_MODEL_PATH = "ALB_AUTOCORRECT_MODEL_PATH"
_MAX_EXTRA_EDITS = 6          # LLM output may differ from rule output by <= this
_SYSTEM_PROMPT = (
    "You are an Albanian spelling corrector. Fix only spelling and diacritics "
    "(ë, ç). Keep every word and word order. Do not rephrase, translate, add or "
    "remove words. Reply with the corrected sentence on a single line and "
    "nothing else."
)


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    d = Path(base) / "alb-autocorrect" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_model_path(explicit: Optional[Path] = None) -> Optional[Path]:
    """Model path from (in order): argument, env var, downloaded cache."""
    for cand in (explicit, os.environ.get(_ENV_MODEL_PATH)):
        if cand:
            p = Path(cand)
            if p.is_file():
                return p
    # no explicit choice: use the largest cached GGUF (bigger ~= more capable),
    # ignoring split-shard parts after the first.
    hits = [
        p for p in cache_dir().glob("*.gguf")
        if "-of-000" not in p.name or p.name.endswith("-00001-of-00002.gguf")
    ]
    return max(hits, key=lambda p: p.stat().st_size) if hits else None


def download_model(
    repo_id: str = DEFAULT_MODEL_REPO,
    filename: str = DEFAULT_MODEL_FILE,
) -> Path:
    """Download a GGUF model into the cache (one time; then fully offline)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            'huggingface-hub is required: pip install "alb-autocorrect[llm]"'
        ) from e
    path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=cache_dir())
    return Path(path)


@dataclass
class LlmConfig:
    model_path: Optional[Path] = None
    n_ctx: int = 2048
    # -1 offloads all layers to GPU if a CUDA build is installed; ignored by a
    # CPU-only build. Override with ALB_AUTOCORRECT_LLM_GPU_LAYERS.
    n_gpu_layers: int = -1
    temperature: float = 0.0
    max_tokens: int = 256

    def __post_init__(self) -> None:
        env = os.environ.get("ALB_AUTOCORRECT_LLM_GPU_LAYERS")
        if env:
            try:
                self.n_gpu_layers = int(env)
            except ValueError:
                pass


def _prepare_cuda_dlls() -> None:
    """Make CUDA runtime DLLs loadable on Windows before llama-cpp-python imports.

    A prebuilt CUDA build of llama-cpp-python ships ``ggml-cuda.dll`` in its
    ``lib/`` folder but needs the matching ``cublas`` / ``cudart`` runtime
    reachable. We add the relevant directories to the DLL search path and
    pre-load the runtime into the process. No-op off Windows or when no CUDA
    runtime is present (the CPU backend then loads normally).
    """
    if os.name != "nt":
        return
    import ctypes
    import glob

    import importlib.util
    import site

    search_dirs: list[str] = []
    spec = importlib.util.find_spec("llama_cpp")
    if spec and spec.origin:
        search_dirs.append(os.path.join(os.path.dirname(spec.origin), "lib"))

    for root in set(site.getsitepackages() + [site.getusersitepackages()]):
        search_dirs.extend(glob.glob(os.path.join(root, "nvidia", "*", "bin")))

    for d in search_dirs:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
    for pat in ("cudart64_*.dll", "cublasLt64_*.dll", "cublas64_*.dll"):
        for d in search_dirs:
            for dll in glob.glob(os.path.join(d, pat)):
                try:
                    ctypes.WinDLL(dll)
                except OSError:
                    pass


@lru_cache(maxsize=2)
def _load_llama(model_path: str, n_ctx: int, n_gpu_layers: int):
    if n_gpu_layers != 0:
        _prepare_cuda_dlls()
    try:
        from llama_cpp import Llama
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            'llama-cpp-python is required: pip install "alb-autocorrect[llm]"'
        ) from e
    return Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
        logits_all=False,
    )


class LlmReranker:
    """Wraps a local GGUF model as a guarded spelling second-opinion."""

    def __init__(self, config: Optional[LlmConfig] = None) -> None:
        self.config = config or LlmConfig()
        path = resolve_model_path(self.config.model_path)
        if path is None:
            raise RuntimeError(
                "No GGUF model found. Run `alb-autocorrect download-model` or set "
                f"{_ENV_MODEL_PATH}."
            )
        self.model_path = path

    def _generate(self, sentence: str) -> str:
        llm = _load_llama(
            str(self.model_path), self.config.n_ctx, self.config.n_gpu_layers
        )
        out = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": sentence},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return out["choices"][0]["message"]["content"].strip().splitlines()[0].strip()

    def refine(self, rule_output: str, lexicon: Lexicon) -> str:
        """Return the LLM correction if it passes the safety checks, else the
        rule-based output unchanged."""
        try:
            cand = self._generate(rule_output)
        except Exception:  # noqa: BLE001 - never let the LLM break correction
            return rule_output
        return cand if _is_safe(rule_output, cand, lexicon) else rule_output


def _is_safe(rule_output: str, llm_output: str, lexicon: Lexicon) -> bool:
    if not llm_output:
        return False
    a = [w.lower() for w in words(rule_output)]
    b = [w.lower() for w in words(llm_output)]
    if len(a) != len(b):
        return False
    # Every changed word must be a real lexicon word and a small edit from the
    # original. This rejects the common failure mode of a weak model moving a
    # diacritic to the wrong vowel ("nesër" -> "nësër"), which is deaccent-equal
    # but not a real word.
    changes = 0
    for x, y in zip(a, b):
        if x == y:
            continue
        changes += 1
        if not lexicon.contains(y):
            return False
        if abs(len(x) - len(y)) > 2:
            return False
        if deaccent(x) != deaccent(y) and _quick_dist(x, y) > 2:
            return False
    return changes <= _MAX_EXTRA_EDITS


def _quick_dist(a: str, b: str) -> int:
    """Plain Levenshtein, capped - just for the safety check."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
