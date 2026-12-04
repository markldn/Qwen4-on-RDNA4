# Qwen4-on-RDNA4

**Qwen4-35B-A3B (Q8_0) at 75-90 tok/s with a 1M-token context on one AMD Radeon AI PRO R9700.**

A fork of the [Strata](https://github.com/Niko1221/Strata) MoE inference engine, ported to run Qwen4-35B-A3B on AMD RDNA4
(gfx1201) under ROCm, with the DFlash2 speculative drafter and up to four concurrent 256K-token slots. Everything in this README
was measured on one machine: **Radeon AI PRO R9700 (32 GB), 123 GB RAM, ROCm 7.2.4, Linux 6.17**. Nothing here has been tried on
other cards.

- Weights stay the original unsloth **Q8_0** bytes; the GGUF is only re-laid out, not requantized.
- Full **1,048,576-token** context on a single GPU (int8 K/V kept in pinned host RAM).
- **3-4x faster decode than upstream llama.cpp** on the same card and the same quant.
- OpenAI-compatible server; in daily use behind llama-swap as the backend for an opencode coding agent.

Prepared weights, expert packs and the drafter pack: <https://huggingface.co/markldn/Qwen4-35B-A3B-Q8-Strata>

---

## Benchmarks (R9700, Qwen4-35B-A3B Q8_0)

Single request, short prompt, temperature 0.7, thinking off, 400-600 token answers:

| Setup | Decode | Prefill |
|---|---|---|
| llama.cpp b12977 (upstream ROCm), q8_0 KV, 2 GPUs | 17.5 tok/s | 2.1K tok/s |
| llama.cpp b12977, f16 KV | 19.5 tok/s | - |
| llama.cpp b12977 + DFlash2 (spec 4), code prompts | 29.7 tok/s | - |
| **This fork**, no drafter | **~55 tok/s** | **3.1-3.3K tok/s** |
| **This fork + DFlash2** (spec 6, `--draft-conf 0.5`) | **75-90 tok/s** (peak 112 on code) | **3.6K tok/s** up to 143K tokens, 2.3K tok/s at 837K |

llama.cpp is launch-bound on this model: about 1,200 tiny kernels per token, with kernels only 21 ms of a 61 ms token.

### Long context

Needle-in-a-haystack ("code word hidden in a long document") passed at **33K, 143K, 172K, 576K and 837K** prompt tokens. The 837K
request took 363 s end to end. With `--kv-resident` the K/V cache for the full 1M context (10.3 GiB at int8) lives in pinned RAM.

### Concurrent slots

`"parallel": N`, 262,144 tokens per slot (2.58 GiB pinned RAM + 0.65 GiB VRAM per slot). Warm cache, wall-clock combined
throughput / sum of the per-stream decode rates, in tok/s:

| Slots | slot drafters on | slot drafters off (`STRATA_BATCH_DF2=0`) |
|---|---|---|
| 2 | **121 / 128** | 107 / 112 |
| 3 | 119 / 138 | 118 / 135 |
| 4 | 118 / 134 | **131 / 155** |

A batch window is 8 rows: each active slot takes one, the rest go to drafts. At four slots drafting yields 1.75x tokens per window
but the window costs 1.95x (more distinct experts touched), so drafters only pay off at one or two slots. Cold starts are ~7% lower.

### Real workload: opencode agent (4 x 256K profile)

Pulled from the live server log while an opencode coding agent was driving the 4-slot profile (2026-12-04):

- Prompts of **80-92K tokens**; with prefix reuse each turn re-reads only the new 3-5K tokens, in **about 2 s** (1.7-1.9K tok/s
  on the new part).
- Short tool calls (shell, webfetch, websearch; 20-60 tokens): typically **30-40 tok/s** per stream.
- Long answers at ~90K context with other slots busy: **12-20 tok/s** per stream (e.g. 3,264 tokens in 171 s).
- Expert cache hit rate **97-99%**.

---

## Quick start

### 1. Build the engine (HIP, gfx1201)

The engine is compiled per model geometry; `q4_lite` is exactly Qwen4-35B-A3B.

```sh
cmake -S engine -B build-hip-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGPU_TARGETS=gfx1201 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_BUILD_INKLING=ON \
  -DSTRATA_BUILD_INKLING2=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-hip-q4lite --target strata -j10
```

### 2. Get the weights

Either download the prepared files from [markldn/Qwen4-35B-A3B-Q8-Strata](https://huggingface.co/markldn/Qwen4-35B-A3B-Q8-Strata),
or build them yourself from `unsloth/Qwen4-35B-A3B-GGUF` (Q8_0 folder) and `RadixArk/Qwen4-35B-A3B-Dflash2`:

```sh
pip install gguf
# Re-lay the GGUF into the tensor layout the engine reads (~3 min, 37 GB; weights copied unchanged, MTP block dropped)
python terminal/tools/qwen4_to_flashnext_gguf.py Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf qwen4-35b-a3b-q8-flashnext-layout.gguf
python terminal/tools/qwen4_intake.py qwen4-35b-a3b-q8-flashnext-layout.gguf     # expect: CASE B

# Expert pack + profile
python terminal/tools/iq_pack.py --gguf qwen4-35b-a3b-q8-flashnext-layout.gguf --out strata-pack-q4lite-q8 --compat-bf16
python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out strata-pack-q4lite-q8/expert-profile-neutral.bin

# DFlash2 drafter pack (draft_vocab.bin is the one shipped for Flash-Next; same vocabulary)
python terminal/tools/dflash2_pack.py model.safetensors config.json qwen4-35b-a3b-dflash2.q4_0.pack --q4_0
```

The n-gram table stays in the original second shard and is passed with `--ple-gguf`.

### 3. Run

Example configs (edit the paths) are in [`docs/examples/qwen4-35b-a3b/`](docs/examples/qwen4-35b-a3b/):

| Config | Use |
|---|---|
| `single-1m-dflash2.json` | one user, 1M context, DFlash2 - fastest single stream |
| `4-slots-256k.json` | four concurrent 256K slots - agents / several clients (add `STRATA_BATCH_DF2=0`) |
| `single-128k-no-drafter.json` | baseline, no drafter |

```sh
cd terminal
STRATA_HIP_WMMA=0 python -m serve.server --engine strata \
  --config ../docs/examples/qwen4-35b-a3b/single-1m-dflash2.json --port 8080
```

The server speaks the OpenAI chat-completions API on `localhost:8080`. Run `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in a
systemd unit) so the 20 GiB n-gram table can be locked in RAM; it is up to 6% faster in decode.

---

## Known issues

- **`STRATA_HIP_WMMA=0` is required.** The matrix-core prompt-attention path (`qsa_prompt_attn.cu`) produces non-finite logits
  (HTTP 503) for prompts over ~63 tokens at Qwen4's head layout (16 query heads over 2 K/V heads); the first NaNs appear in layer 3,
  the first full-attention layer. Root cause not found yet; disabling the path costs no measurable speed.
- **No perplexity / KL check yet** against a reference. Output was checked for coherence and long-context retrieval only.
- Text only: the vision encoder is not wired up for Qwen4.
- The in-file MTP head is dropped; DFlash2 is the only drafter.

## What is approximate

- Experts, attention projections, embeddings and output head are the **original Q8_0 bytes**.
- 303 small dense tensors (0.65 GiB: hyper-connection projections, routers, ...) are rounded Q8_0 -> BF16 by the pack builder
  (max error 0.0078); the hyper-connection projections are re-quantized to Q8_0 at load on RDNA4.
- K/V cache is **int8**, not fp16.
- The DFlash2 drafter is Q4_0. It only proposes tokens; the target verifies every one, so it cannot change output, only speed.

## What this fork changes

- `engine/.../dflash2.{hpp,cu,cpp}`: the DFlash2 drafter is no longer hard-wired to Flash-Next's 32/8 heads and 2560 hidden; its
  shape comes from the build geometry (Qwen4: hidden 2048, 16/2 heads, intermediate 6144). A K/V head with 8 query heads is
  processed as two 4-head tile groups.
- `terminal/tools/qwen4_to_flashnext_gguf.py`: GGUF re-layout (splits fused hc down/inject, attn qkv/gate, ssm beta/alpha tensors
  as byte ranges).
- `terminal/serve/server.py`: opt-in `"verbatim_draft_args": true` keeps `--draft` flags for models the drafting policy does not
  know.
- `terminal/tools/make_profile.py`: `--n-layer` option.
- Full write-up: [`docs/QWEN4_35B_A3B.md`](docs/QWEN4_35B_A3B.md).

## Credits and licence

Built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors and the
[alesha-pro](https://github.com/alesha-pro/Strata) fork, MIT (see [`LICENSE`](LICENSE)). Model: Qwen4-35B-A3B by the Qwen team
(Apache-2.0). GGUF quantization: unsloth. Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2`, whose repository declares no licence; the
Q4_0 pack on Hugging Face is a conversion of it, so treat its terms as undetermined.
