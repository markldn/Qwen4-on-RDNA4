# Qwen4-35B-A3B on Strata (AMD RDNA4, tested on a Radeon AI PRO R9700)

This branch runs **Qwen4-35B-A3B** (`qwen4exp`, Q8_0) on the Strata engine, with the DFlash2 drafter, up to the model's full
**1,048,576-token context**, and with up to four concurrent slots. It was done on one AMD Radeon AI PRO R9700 (gfx1201, 32 GB),
123 GB of RAM and ROCm 7.2.4. Nothing here was tried on other cards.

Prepared weights, packs and the drafter pack: <https://huggingface.co/markldn/Qwen4-35B-A3B-Q8-Strata>

## Results

Same machine, same prompts (temperature 0.7, thinking off, 400-600 token answers).

| Setup | Decode | Prefill |
|---|---|---|
| llama.cpp b12977 (upstream ROCm release), Q8_0, q8_0 KV, 2 GPUs, n-gram table in RAM | 17.5 tok/s | 2.1K tok/s |
| the same with f16 KV | 19.5 tok/s | - |
| the same with DFlash2 (llama.cpp, spec 4), code prompts only | 29.7 tok/s | - |
| **Strata**, one R9700, no drafter | about 55 tok/s | 3.1-3.3K tok/s |
| **Strata + ported DFlash2** (spec 6, `--draft-conf 0.5`) | **75-90 tok/s** average over five prompts, peak 112 on code | 3.6K tok/s to 143K tokens, 2.3K tok/s at 837K |

llama.cpp is launch-bound on this model (about 1,200 tiny kernels per token; kernels were 21 ms of 61 ms per token).

**Context.** A "code word hidden in a long document" test passed at 33K, 143K, 172K, 576K and 837K prompt tokens (the 837K request
took 363 s). With `--kv-resident` the K/V cache for the full context (10.3 GiB at int8) lives in pinned RAM.

**Several requests at once** (`"parallel": N`, 262,144 tokens per slot, 2.58 GiB of pinned RAM and 0.65 GiB of VRAM per slot).
Warm cache, wall-clock combined rate / sum of the streams' own decode rates:

| Slots | slot drafters on | slot drafters off (`STRATA_BATCH_DF2=0`) |
|---|---|---|
| 2 | **121 / 128** | 107 / 112 |
| 3 | 119 / 138 | 118 / 135 |
| 4 | 118 / 134 (`--draft-conf` 0.3 or 0.1: +1-2%) | **131 / 155** |

A batch window is 8 rows: each active slot takes one, the rest go to drafts. At four slots drafting gives 1.75x tokens per window
but the window costs 1.95x (more distinct experts), so the drafters only pay at one or two slots. Cold starts measure about 7% lower.

## What is approximate

- The big tensors (experts, attention projections, embeddings, output head) are the **original Q8_0 bytes** of the unsloth GGUF.
- 303 small dense tensors (0.65 GiB: hyper-connection projections, routers, ...) are rounded Q8_0 -> BF16 by the pack builder
  (largest error 0.0078), and the engine re-quantizes the hyper-connection projections to Q8_0 at load on RDNA4.
- The KV cache is **int8**, not fp16. The expert cache computes on the GPU, which rounds slightly differently from the CPU.
- The DFlash2 drafter is Q4_0; it only proposes tokens, the target verifies every one.
- **No perplexity or KL comparison against a reference (for example llama.cpp's Q8) has been run.** Output was checked for
  coherence and long-context retrieval only.

## Known problem

The matrix-core QSA prompt attention (`qsa_prompt_attn.cu`, the "prompt attention on matrix cores" path) gives non-finite logits
(HTTP 503, `#879`) for prompts longer than about 63 tokens at this head layout (16 query heads over 2 K/V heads). The first
non-finite values appear in layer 3, the first full-attention layer (found with `STRATA_DBG_NAN=1`). **Run with
`STRATA_HIP_WMMA=0`.** The root cause is not found; turning the path off cost no measurable speed. Setting
`STRATA_GFX12_DEFAULTS=0` or `STRATA_PF_FUSED=0` does not help.

## How to reproduce

Download the unsloth GGUF (`unsloth/Qwen4-35B-A3B-GGUF`, the `Q8_0` folder) and the drafter source if you want to rebuild its pack
(`RadixArk/Qwen4-35B-A3B-Dflash2`), or take the prepared files from the Hugging Face repo above.

1. **Build the engine for this shape.** The engine is compiled per model geometry; `q4_lite` is exactly this model.

   ```sh
   cmake -S engine -B build-hip-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
     -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGPU_TARGETS=gfx1201 \
     -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_BUILD_INKLING=ON \
     -DSTRATA_BUILD_INKLING2=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_BUILD_TESTS=OFF \
     -DSTRATA_GEOMETRY=q4_lite
   cmake --build build-hip-q4lite --target strata -j10
   ```

2. **Re-lay the GGUF** into the tensor layout Strata reads (about 3 minutes, 37 GB out). The published GGUFs fuse three kinds of
   tensors; this splits them as byte ranges (weights copied unchanged), drops the in-file MTP block, and writes one standalone file.

   ```sh
   pip install gguf   # or: export GGUF_PY=/path/to/llama.cpp/gguf-py
   python terminal/tools/qwen4_to_flashnext_gguf.py Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf qwen4-35b-a3b-q8-flashnext-layout.gguf
   python terminal/tools/qwen4_intake.py qwen4-35b-a3b-q8-flashnext-layout.gguf     # expect: CASE B
   ```

   The n-gram table stays in the original second shard and is passed with `--ple-gguf`.

3. **Pack and expert profile.**

   ```sh
   python terminal/tools/iq_pack.py --gguf qwen4-35b-a3b-q8-flashnext-layout.gguf --out strata-pack-q4lite-q8 --compat-bf16
   python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out strata-pack-q4lite-q8/expert-profile-neutral.bin
   ```

4. **DFlash2 drafter pack** (the Qwen4 drafter has the same tensor layout as Flash-Next's, different sizes):

   ```sh
   python terminal/tools/dflash2_pack.py model.safetensors config.json qwen4-35b-a3b-dflash2.q4_0.pack --q4_0
   ```

   `draft_vocab.bin` is the one already shipped for Flash-Next (the vocabulary is the same).

5. **Run.** Example configs are in `docs/examples/qwen4-35b-a3b/` (edit the paths). Set `STRATA_HIP_WMMA=0`. For several slots add
   `STRATA_BATCH_DF2=0` unless you run only two.

   ```sh
   cd terminal && STRATA_HIP_WMMA=0 python -m serve.server --engine strata --config ../docs/examples/qwen4-35b-a3b/single-1m-dflash2.json --port 8080
   ```

## What this branch changes

- `engine/include/strata/kernels/dflash2.hpp`, `engine/src/kernels/cuda/dflash2.cu`, `engine/src/core/dflash2.cpp`: the DFlash2
  drafter is no longer hard-wired to Flash-Next's 32 query / 8 K/V heads and 2560 hidden size. The drafter shape is derived from
  the geometry the engine is built for (Qwen4: hidden 2048, 16 / 2 heads, intermediate 6144). The attention tiles stay 32 queries
  (4 heads x 8 rows), so a K/V head with 8 query heads is processed as two tile groups. A wrong drafter can only lower
  acceptance; the target model verifies everything.
- `terminal/serve/server.py`: the server wrapper removes `--draft` flags for any model whose name is not `qwen3.8-flash-next-*`.
  New opt-in config key `"verbatim_draft_args": true` keeps the flags exactly as written. Nothing changes without it.
- `terminal/tools/make_profile.py`: new `--n-layer` option (default 48).
- `terminal/tools/qwen4_to_flashnext_gguf.py`: the converter above.
- `docs/examples/qwen4-35b-a3b/`: example configs.

## Credits and licences

Built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors and the
[alesha-pro](https://github.com/alesha-pro/Strata) fork (MIT, see `LICENSE`). Model: Qwen4-35B-A3B by the Qwen team (Apache-2.0).
GGUF quantization: unsloth. Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2`, whose repository **declares no licence**; the Q4_0 pack
published on Hugging Face is a conversion of it, so treat its terms as undetermined.
