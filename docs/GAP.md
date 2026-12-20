# Architecture, Engine & Release Status

This document tracks the status of the pinned TensorFold `mistral5` patch series ([../engine/patches/README.md](../engine/patches/README.md), patches `0001`–`0009` on `ashhart/TensorFold` `454e9fb76a06e76f90aaf66ec5c1cf4f38935535` -> tree `66fe2badd6176f433cf6e43dc211d0fc23f581bf`) across `1x RTX PRO 6000 (sm_120)` and `1x DGX Spark GB10 (sm_121)`.

## 1. Engine Support Status (`mistral5` Family)

| Component | Status | Notes / Remaining Work |
|---|---|---|
| Family loader & `params.json` (`92` sublayers, `M-M-M*EMEMEM*...`) | **DONE (`sm_120`)** | Per-shard 256B-aligned GPU slab loader (`433` CUDA allocs), `85.9559 GiB` weights + `460,800` ctx + MTP3 in `91.34 GiB` steady VRAM (patches `0001`, `0002`, `0004`). |
| Tekken v15 tokenizer (`vocab = 262,144`) & tool calling | **DONE (`sm_120`)** | Exact Tekken v15 special IDs, `InstructTokenizerV15`, streaming/batch `[TOOL_CALLS]`/`[ARGS]` parser, UTF-8 carry buffer, `tool_choice` modes (`10/10` matrix + `3/3` OpenCode E2E PASS; patch `0005`). |
| GDP-3 linear attention (40 layers, `num_householder = 3`) | **DONE (`sm_120`)** | 1-warp decode, chunked WY TF32 Tensor-Core prefill (`0 B` spill on `sm_120`), and 13-arg `O(1)` snapshot rollback for MTP3 verify (patches `0003`, `0004`, `0006`). |
| DSA Sparse MQA + Lightning Indexer (12 layers, `n_kv_heads = 1`) | **DONE (`sm_120`)** | FP8 KV + FP8 indexer + 3-pass IEEE-754 radix-histogram 450K top-k validated up to `128K–187K` live prompts (`1,568 tok/s` @ `128K`). |
| Non-gated latent-1536 EXL3 MoE (`w1 [7168, 1536]`, `w2 [1536, 7168]`) | **DONE (`sm_120`)** | `SK=2/4/8` EXL3 dense GEMV + grouped fused W1 / `SK=4` W2 decode + `1024`-row batched Tensor-Core prefill (`1,596–1,736 tok/s`, `96.4%` mean TDP; patches `0003`, `0004`, `0006`). |
| All-VRAM Fit (`85.9559 GiB` unified pack) | **DONE** | Phase B `m5-rtx6000-86g-v1` achieved `85.9559 GiB` (`100%` VRAM on 1x 96 GB card) — Host-RAM expert offloading is **not required**. |
| Text & Multimodal Prefix Caching | **DONE (`sm_120`)** | Exact FP32 GDP-3 + FP8 MQA/MTP KV caching, exact-replay hits, per-image BF16 hash keying (`57.5x` image-turn speedup, `21.1x` follow-up), configurable `--prefix-cache-gb` (patches `0006`–`0009`). |
| Native MTP3 (`depth = 3`) | **DONE (`sm_120`)** | Batched `M=D+1` verify with `fillMtpCache`, `54.2%–64.2%` live acceptance (`1.62–1.92` tokens/round), `78.2 tok/s` BetterBench weighted decode median. |
| Pixtral 30-layer Vision Sidecar | **DONE (`sm_120`)** | CPU-default TCP sidecar (`scripts/vision/pixtral_sidecar.py`) verified live (`0.00 GiB` steady GPU VRAM delta, red/blue/text-badge + multimodal prefix-cache coherence PASS). |

## 2. Remaining Measurement & Target Gaps

1. **DGX Spark GB10 (`sm_121`) hardware bring-up:** All `sm_121` performance numbers remain **ESTIMATE** until built (`-Dgpu=spark`) and benchmarked on physical GB10 hardware with thermal-ladder auditing (`86/92/93 C`).
2. **300 W RTX PRO 6000 Max-Q roofline probe:** `hardware/rtx6000maxqx1.toml` intentionally omits `[roofline]` until `recipe roofline-probe` runs on the target SKU (never populated from spec sheets).
3. **Multi-concurrency BetterBench (`c = 2..16`), 30-min soak, and token-hash gates:** Single-stream decode (`78.2 tok/s`), batched prefill (`1,596–1,736 tok/s`), readiness (`tool_call`, `prefix_cache`, `prefill_utilization`), and OpenCode E2E (`3/3`) are measured; full concurrency BetterBench, 30-minute cancel soak, and `gates/hashes.json` `expected["*"]` population remain pending.
