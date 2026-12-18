# Architecture, Engine & Quantization Gap Analysis

This document tracks the remaining technical work between the pinned baseline (`ashhart/TensorFold` `454e9fb76a06e76f90aaf66ec5c1cf4f38935535`) and full production bring-up on 1x RTX PRO 6000 Max-Q (`sm_120`) and 1x DGX Spark GB10 (`sm_121`).

## 1. Engine Support Gaps (`mistral5` Family)

| Component | Baseline Status | Remaining Work |
|---|---|---|
| Family loader & `params.json` (`92` sublayers, `M-M-M*EMEMEM*...`) | Baseline `mistral5` family structure pinned; Flash dims + `decay.lower_bound = -20.0` + `router_bias_space = "logit"` contracted | Validate end-to-end 4-layer and full-model BF16/MXFP4 greedy token parity against Apache-2.0 Mistral reference |
| Tekken v15 tokenizer (`vocab = 262,144`) & chat template | Reference token-exact design from TensorFold PR #10229 (Apache-2.0) + llama.cpp template (MIT) | Verify `[THINK]`, `reasoning_effort` (`low`/`high`/`max`), tool calls, and Pixtral `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` splicing |
| GDP-3 linear attention (40 layers, `num_householder = 3`) | Reference ABI defined (`40` heads, `qk=128`, `v=64`, conv1d `k=4`, `lower_bound=-20.0`) | High-throughput register-resident decode, chunked prefill kernel, and `O(1)` snapshot rollback for MTP3 verify |
| DSA Sparse MQA + Lightning Indexer (12 layers, `n_kv_heads = 1`) | FP8 KV (`528 B/tok/layer`) + FP8 indexer (`132 B/tok/layer`) + `int64_t` indexing for 450K+ context | Benchmark 128K–450K indexer top-2048 latency and confirm `sharing` (`off`/`full`/`shared`) path |
| Non-gated latent-1536 EXL3 MoE (`w1 [7168, 1536]`, `w2 [1536, 7168]`) | TensorFold has gated 3-matrix EXL3 grouped experts (`K2 = 2..8` half-bit) | Optimize 2-matrix non-gated clamped ReLU² EXL3 kernels for `sm_120` and `sm_121` |
| CUDA Hybrid VRAM + Pinned Host-RAM Expert Tiering | Metal SSD streaming exists; CUDA `hybrid_offload` not wired | Implement hot-tail VRAM + pinned Host-RAM expert dispatch over PCIe Gen5 for 1x RTX PRO 6000 Max-Q |
| Native MTP3 + quantized draft head | 1-layer MoE + DSA drafter (`depth = 3`) specified | Quantize MTP experts (`2.0–2.5 bpw`), wire affine-4 / quantized draft `lm_head`, and verify 100% greedy parity |
| Pixtral 30-layer Vision Sidecar | Standalone Apache-2.0 CPU-default TCP sidecar shipped in `scripts/vision/pixtral_sidecar.py` | Wire HTTP image fetch + sidecar RPC client + `tf_ml5_embed_init_rows` splice in TensorFold server |

## 2. Quantization & Measurement Gaps

1. **Sub-2.25 bpw MXFP4-teacher floor:** Public day-1 `Strata-Q148` (`149.65 GiB`, cold tier `2.19 bpw`) showed `wikitext KLD = 0.302` and `code KLD = 0.0235`. Phase A2 sensitivity piloting is required to prove whether half-bit EXL3 (`1.5..4.0 bpw`) meets the `dom6 <= 0.030` / `code16k <= 0.025` KL bar at `~2.00–2.05 bpw`.
2. **300 W RTX PRO 6000 Max-Q roofline:** The kit's `rtx6000x1.toml` records a 600 W workstation card (`396 BF16 TFLOP/s`, `1522.3 GB/s`). Our `hardware/rtx6000maxqx1.toml` intentionally omits `[roofline]` until `recipe roofline-probe` runs on the 300 W Max-Q card.
3. **Pack checksums & token hashes:** `config/weights.sha256`, `config/pack.sha256`, and `recipes/*/gates/hashes.json` (`expected["*"]`) remain pending Phase B quantization and live server bring-up.
