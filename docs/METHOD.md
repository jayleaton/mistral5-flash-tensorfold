# Methodology & Quantization Plan

Target checkpoint: `mistralai/NemoChonk-Flash-422B-A24B-Preview` (revision `418b84aa0a1f4c912fe220f544f515a44b259389`).
Shipped unified pack: `m5-rtx6000-86g-v1` (contract `mistral5-exl3-v1`, verified checksums in [../config/pack.sha256](../config/pack.sha256)).

All `1x RTX PRO 6000 (sm_120)` numbers below are **MEASURED** against verified receipts in [../receipts/rtx6000maxq-x1/](../receipts/README.md). All `1x DGX Spark GB10 (sm_121)` throughput figures are explicitly labeled **ESTIMATE** (unverified on hardware yet).

## 1. Base Checkpoint Structure (Metadata-Verified)

Programmatic inspection of all 13 safetensors shard headers (`77,432` tensors, `240.53 GiB`):

- **Routed experts (`405.87B` main + `11.27B` MTP = `417.15B` params):** Stored natively as QAT-packed MXFP4 (`4.25 bpw`, `U8` E2M1 packed weights + `U8` E8M0 block-32 scales = `206.39 GiB`). There is no public BF16 or FP8 checkpoint for the routed experts; native MXFP4 is the lossless teacher.
- **Dense non-expert trunk (`18.32B` params, `34.13 GiB` BF16):** 40 GDP linear-attention layers (`14.04 GiB`), 12 DSA sparse-MQA layers (`2.13 GiB`), 36 shared experts (`5.41 GiB`), 4 dense FFNs (`1.89 GiB`), 36 latent projections (`1.16 GiB`), `tok_embeddings` (`2.75 GiB`), `lm_head` (`2.75 GiB`), Pixtral 30-layer vision encoder (`3.16 GiB`), MTP dense (`0.50 GiB`), and `37` F32 router bias vectors (`75.8 KB`).
- **Alignment:** 100% of quantizable 2D matrices satisfy `N % 128 == 0` and `K % 128 == 0`. Only 7 tiny tensor patterns (`82.1 MB`, `0.03%`) fail alignment (`q/k/v_conv1d`, `w_beta`, `w_decay`, `indexer.weights_proj`) and remain strictly BF16.

## 2. Shipped Unified `exl3-tiered` Quantization Pack (`m5-rtx6000-86g-v1`, MEASURED)

Both `recipes/rtx6000maxq-x1` and `recipes/gb10-x1` share one **`85.9559 GiB`** 100% GPU-resident quantization pack (`0` Host-RAM expert offload needed on a single 96 GB card) plus a **`3.1612 GiB`** lossless BF16 `vision.safetensors` sidecar (`0.00 GiB` steady VRAM):

1. **Dense trunk (`balanced_m1_mtp35`, `15.26 GiB`, measured `+0.00051` trunk-only `Δasst_KL`):**
   - Q6 GDP-3 linear-attention projections, shared experts, dense FFNs, and `lm_head`.
   - Q8 DSA sparse-MQA + Lightning Indexer and `routed_expert_down_proj`.
   - Native BF16 ridge-healed `routed_expert_up_proj`.
   - `Q8_row` token embeddings (`vocab = 262,144`).
   - Built-in 3-token MTP kept (`2.31 GiB`, asymmetric `w1 = 2.0b, w2 = 1.5b` + quantized MTP dense).
2. **Routed experts (`70.69 GiB`, `1.7475 bpw` active / `1.4854 bpw` all-experts, `32,732` EXL3 `mul1` groups, `K2 ∈ {2..8}`):**
   - **ReLU² Dead-Channel `should_apply_out_scales()` Auto-Guard:** `10.6x–45.1x` MSE fix on MXFP4 `w1` and BF16 `shared_experts.w1`.
   - **Global Non-Uniform Domain-Safe REAP Pruning (`15.0%`, `2,765` experts):** Calibrated on `382,904` Tekken v15 tokens (`137.8M` routing events) with a 48-language multilingual protection floor; all pruned experts are masked with `router_biases[e] = -1e30 <= -1e20`.
   - **Asymmetric `w1 > w2` (`w1/w2 = 3.0`) + Fisher-`w1` (`out_hessian_diag`) + `refit_scales`:** Allocates precision where clamped ReLU² error amplifies most.
   - **Closed-Form `routed_expert_up_proj` Ridge Residual Healing:** Applied across all 36 MoE layers (`-4.2%` to `-7.5%` latent MSE reduction per layer, `1.5%–3.2%` Frobenius shift, `0` extra bytes or FLOPs).
   - **Error-Propagated Calibrated Hessians:** `256` domain-shuffled sequences (`144,258` tokens, `~3,980` tokens/active expert, `n_min_hess = 4096`).
3. **Memory placement (`14.37 GB/tok` active read):**
   - **1x RTX PRO 6000 (`95.59 GiB` VRAM, MEASURED):** `85.9559 GiB` weights 100% resident in VRAM (`9.63 GiB` free before KV); steady server VRAM at `context = 460800` + `--mtp-depth 3` + batched prefill buffers = **`91.34 GiB / 95.59 GiB`** (`93,532 MiB / 97,887 MiB`, `3,802 MiB` free).
   - **1x DGX Spark GB10 (`121.0 GiB` unified, ESTIMATE):** Same `85.9559 GiB` pack `100%` unified resident (`~35.0 GiB` free for OS + KV + activations, zero reconversion).
4. **Vision sidecar (`0.00 GiB` steady-state GPU VRAM, MEASURED):** The 30-layer Pixtral vision tower (`3.1612 GiB` BF16 `vision.safetensors`) runs out-of-VRAM on demand via `scripts/vision/pixtral_sidecar.py` (`--device cpu` default, `--idle-unload-s 300`).

## 3. Measured Quality, Performance & Readiness Gates (`sm_120`)

- **Pack Integrity (`packcheck_v1.json`, MEASURED):** `77,432 / 77,432` 1-to-1 source tensor coverage (`100.000%`), `32,732` EXL3 groups, `2,765` pruned experts masked, `0` errors, `0` warnings.
- **Held-Out Float64 KL (`eval_code16k_v1.json`, `eval_dom6_v1.json`, MEASURED — zero calibration leakage):**
  - `code16k` assistant (`13,176` tok): **`KL = 0.015684`**, `Top-1 = 96.29%`, `Top-5 = 100.00%`, `ΔNLL = +0.00051`.
  - `dom6` assistant (`15,609` tok): **`KL = 0.074248`**, `Top-1 = 93.29%`, `Top-5 = 99.36%`, `ΔNLL = +0.02829` (`reasoning` assistant **`KL = 0.008879`**, `Top-1 = 97.63%`, `Top-5 = 100.00%`).
- **Live Serving & Default Readiness (`1x RTX PRO 6000 sm_120`, `460,800` ctx, `mtp-depth=3`, MEASURED):**
  - **BetterBench 0.6.1 single-stream decode:** **`78.2 tok/s`** weighted median, `TTFT p50 = 152 ms`, `ITL 1%-low = 24.1 tok/s`.
  - **Batched cold prefill & GPU utilization:** **`1,596–1,736 tok/s`** (`2K–32K`) and **`1,568.3 tok/s`** @ `128K` (`drop_ratio = 1.055`) at **`96.44%` mean TDP** (`265.2 W` mean on `275 W` Max-Q cap) and **`94.32%` mean GPU util**.
  - **Text & multimodal prefix caching:** **`57.5x`** image-turn speedup (`22.52 s -> 0.39 s`), **`21.1x`** post-image follow-up speedup (`1.06 s`), safe per-image embedding hash invalidation, `17.1x–20.5x` multi-turn text speedup with side-request retention and `100%` greedy content parity.
  - **Tool calling & coding agent:** **`10 / 10`** streaming + non-streaming OpenAI tool-call matrix PASS + **`3 / 3`** OpenCode CLI E2E coding tasks PASS (`0` tool errors).
- **Remaining Pending Measurements:** `recipe roofline-probe` on the 300 W RTX PRO 6000 Max-Q SKU, multi-concurrency BetterBench (`c = 2..16`), 30-minute cancel soak, and `1x DGX Spark GB10 (sm_121)` hardware bring-up.
