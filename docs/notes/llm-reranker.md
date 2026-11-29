# Local-LLM reranker (Phase 6)

`src/alb_autocorrect/llm.py`. A local GGUF instruction model gives a
safety-gated second opinion on the rule-based correction, via
`llama-cpp-python`.

## Design

- **Guarded, not trusted.** The model is prompted to fix only spelling and
  diacritics and to keep every word. Its output is accepted only if it (a)
  preserves the token count, (b) changes words only to lexicon words a small
  edit away, and (c) makes at most `_MAX_EXTRA_EDITS` non-diacritic changes.
  Otherwise the rule-based correction stands.
- **Optional and offline.** Nothing in `llm.py` is imported unless
  `Config.use_llm` is true. `download-model` fetches a GGUF once, then it runs
  with no network.
- Model resolution: `Config.model_path` -> `ALB_AUTOCORRECT_MODEL_PATH` ->
  largest `*.gguf` in `~/.cache/alb-autocorrect/models/`.
- GPU: `LlmConfig.n_gpu_layers` defaults to `-1` (offload everything);
  `ALB_AUTOCORRECT_LLM_GPU_LAYERS` overrides. A CPU-only `llama-cpp-python`
  ignores it; a CUDA build offloads.

## Results

Evaluated on the curated set (112 pairs, 5-fold), `full` vs `full_llm`:

| model | word acc. | detection recall | correction acc. | detection prec. |
|---|---|---|---|---|
| rules only (`full`) | 0.853 | 0.687 | 0.676 | 0.981 |
| + Qwen2.5-**1.5B** (CPU) | 0.845 | ~0.70 | ~0.66 | 0.97 |
| + Qwen2.5-**7B** (Q4, GPU) | **0.872** | **0.775** | **0.751** | 0.944 |

7B vs rules (`full_llm` − `full`, paired across folds):

| metric | curated (Δ, p, d) | synthetic (Δ, p, d) |
|---|---|---|
| detection recall | +0.088, 0.006, +2.4 | +0.067, 0.0001, +7.6 |
| correction accuracy | +0.075, 0.013, +1.9 | +0.040, 0.0008, +4.1 |
| detection precision | −0.038, 0.002, −3.3 | −0.080, 0.0003, −5.4 |
| correction precision | −0.051, 0.008, −2.2 | −0.100, 0.0001, −7.9 |
| word accuracy | +0.019, 0.098, +1.0 | −0.006, 0.002, −3.2 |

**Finding.** The **1.5B** model gives no improvement — it lacks Albanian
orthographic competence and its wrong proposals are mostly caught by the safety
gate. The **7B** model (Q4_K_M, all 28 layers offloaded to the RTX 3060 Ti,
~0.3-1 s/sentence) is a consistent, significant **recall/precision trade**: it
catches context-dependent errors the rules deliberately skip
(`per te gjithe` -> `për të gjithë`, `ne mbledhje` -> `në mbledhje`), lifting
detection recall (+0.07-0.09) and correction accuracy (+0.04-0.08), at a
significant precision cost (−0.04 to −0.10). Net word accuracy: a small gain on
realistic (curated) errors, a small loss on the mixed synthetic set. It is not
a clear win — for a precision-first writing aid the rules-only `full` config
remains the better default, and the LLM layer is worth enabling only when
coverage matters more than avoiding false positives.

## Installing a GPU (CUDA) build on Windows

The default `pip install "alb-autocorrect[llm]"` gives the CPU build. For GPU:

1. Check the driver's CUDA version: `nvidia-smi` (top-right). No CUDA Toolkit
   needed.
2. Install a matching prebuilt CUDA wheel. abetlen's index only goes up to
   an old build; community wheels track current releases, e.g.:
   ```powershell
   pip install llama-cpp-python==0.3.49+cu131 --force-reinstall --no-deps `
     --index-url https://github.com/JamePeng/llama-cpp-python/releases/expanded_assets/v0.3.49-cu131-win-20260831
   ```
   (or download the `cp311 win_amd64` `.whl` from that release and `pip install` it).
3. The wheel ships `ggml-cuda.dll` but needs the CUDA **runtime** DLLs
   (`cublas64_XX.dll`, `cudart64_XX.dll`) matching its CUDA major. If the
   `nvidia-*-cuXX` pip packages don't exist for that major yet, get them from
   NVIDIA's redist archive:
   `https://developer.download.nvidia.com/compute/cuda/redist/` — download
   `cuda_cudart` and `libcublas` for Windows, unzip, and drop the `bin/x64/*.dll`
   next to `ggml-cuda.dll` in `…/site-packages/llama_cpp/lib/`.
4. `alb_autocorrect.llm._prepare_cuda_dlls()` adds that folder to the DLL search
   path and pre-loads the runtime automatically, so no PATH changes are needed.

Verify:
```powershell
alb-autocorrect download-model --repo bartowski/Qwen2.5-7B-Instruct-GGUF --file Qwen2.5-7B-Instruct-Q4_K_M.gguf
alb-autocorrect --llm "Une mendoj se kjo ide eshte shume e mire per te gjithe."
```
Loading logs should say `assigned to device CUDA0` for the model layers.
