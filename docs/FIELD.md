# Public Field Scan — Mistral 5 Flash 422B-A24B

Scan date: 2026-12-18 (one day after the 2026-12-17 release of `mistralai/NemoChonk-Flash-422B-A24B-Preview`, sha `418b84aa0a1f4c912fe220f544f515a44b259389`).

## Key Finding

No public benchmark or quantized release fits **Mistral 5 Flash 422B-A24B** on **one** RTX PRO 6000 Max-Q (`95.59 GiB` VRAM) or **one** NVIDIA DGX Spark GB10 (`121.0 GiB` unified). Every public Flash quant scanned is `>= 149.65 GiB`.

## 1. Public Flash Results (Reference)

| Source | Hardware | Engine | Quant | Reported Speed / Notes | License |
|---|---|---|---|---|---|
| `tonyd2wild/Mistral5-NemoChonk-Flash-4x-DGX-Spark` | 4x GB10 TP4 (200GbE RoCE) | vLLM (Mistral fork + SM12x patches) | MXFP4 experts + online MXFP8 trunk (`60.9 GiB/rank`) | `36.8 tok/s` BF16 trunk -> **`55.3 tok/s`** MXFP8 trunk (MTP3, 1 user); `57.7 tok/s` MTP4; 4 users `71.5 tok/s` agg | Apache-2.0 |
| `ggml-org/llama.cpp#35028` (merged) | Apple Silicon Metal / CUDA | `llama.cpp` | Native MXFP4 GGUF | `10.87 tok/s` plain -> `17.75 tok/s` MTP (Metal); Flash tool calls & OCR verified on CUDA | MIT |
| `vllm-project/vllm#75326` (open) | 4x B300 TP4 / 4x H200 | vLLM | MXFP4 experts, BF16 trunk | Quality refs: GSM8K `97.6%`, GPQA-D `92.1%`, MTP3 | Apache-2.0 |
| `vllm-project/vllm#75400` (open) | 4x MI355X | vLLM ROCm | MXFP4 experts, BF16 trunk | GSM8K `97.80%`, GPQA-D `91.98%`, MTP3 | Apache-2.0 |

## 2. Public Flash Quants Scanned

| Artifact | Format | Size | Fits 1x 6000 (95.6 GiB)? | Fits 1x GB10 (121 GiB)? | Quality Evidence |
|---|---|---:|---|---|---|
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` (base) | BF16 trunk + native MXFP4 experts | `240.5 GiB` | No | No | Reference teacher |
| `RTorney/NemoChonk-Flash-422B-A24B-Strata-Q148` | 3-tier: top-56/L MXFP4, warm `S3_K` 3.19b, cold `S2_K` 2.19b; FP8 trunk | `149.65 GiB` text (`155 GiB` w/ MTP+vision) | No | No | Mean KLD `0.1435` (median `0.0073`), top-1 `89.8%`, code KLD `0.0235`, wikitext KLD `0.302` (PPL `+4.2%`), MTP accept `67.2% -> 65.9%` |
| `ggml-org` GGUF `IQ2_M` | imatrix `IQ2_M` routed experts, MXFP4 MTP, `Q8_0` trunk | `157.7 GB` | No | No | None published |
| `mrfakename` / `mvid` / `lmstudio-community` GGUF | `Q3_K_M` .. `MXFP4_MOE` | `210–264 GB` | No | No | `cos = 0.99994` fork parity |

## 3. Same-Family Nano (95B-A7B) Signals Useful for Scaling

- **TensorFold PR #10229** (closed draft, Apache-2.0, `sm_121`): standalone `mistral5` family, BF16 greedy 16/16 exact parity, token-exact Tekken v15 tokenizer, `27.0 tok/s` plain on 1x GB10 (`41.7 tok/s` in follow-up author recipe).
- **`totally-tim/chonkengine-dual-sparks`** (Apache-2.0): register-resident GDP + `sm_120a`/`sm_121a` MXFP8/MXFP4 block-scale MMA, `72.7 tok/s` plain -> `141.2 tok/s` MTP3 (`78%` accept) on 2x GB10 TP2.
- **Mistral vLLM fork PRs #7/#18/#19/#21** (Apache-2.0): validated `~120 tok/s` on 1x RTX PRO 6000 Max-Q for Nano with quantized draft `lm_head` (`+8–15%`) and fused GDP gates.
- **Drafters:** No external EAGLE-3, DFlash2, or DSpark drafter exists for Flash yet; the built-in 1-layer MoE+DSA MTP (`depth = 3`) is the sole drafter available at launch.
