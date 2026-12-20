# Methodology & Quantization Plan

Target checkpoint: `mistralai/NemoChonk-Flash-422B-A24B-Preview` (revision `418b84aa0a1f4c912fe220f544f515a44b259389`).

All speed, VRAM, and quality projections in this document are explicitly labeled **(ESTIMATE)** or **(measured-pending)** until hardware receipts are generated.

## 1. Base Checkpoint Structure (Metadata-Verified)

Programmatic inspection of all 13 safetensors shard headers (`77,432` tensors, `240.521 GiB`):

- **Routed experts (`405.87B` main + `11.27B` MTP = `417.15B` params):** Stored natively as QAT-packed MXFP4 (`4.25 bpw`, `U8` E2M1 packed weights + `U8` E8M0 block-32 scales = `206.39 GiB`). There is no public BF16 or FP8 checkpoint for the routed experts; native MXFP4 is the lossless teacher.
- **Dense non-expert trunk (`18.32B` params, `34.13 GiB` BF16):** 40 GDP linear-attention layers (`14.04 GiB`), 12 DSA sparse-MQA layers (`2.13 GiB`), 36 shared experts (`5.41 GiB`), 4 dense FFNs (`1.89 GiB`), 36 latent projections (`1.16 GiB`), `tok_embeddings` (`2.75 GiB`), `lm_head` (`2.75 GiB`), Pixtral 30-layer vision encoder (`3.16 GiB`), MTP dense (`0.50 GiB`), and `37` F32 router bias vectors (`75.8 KB`).
- **Alignment:** 100% of quantizable 2D matrices satisfy `N % 128 == 0` and `K % 128 == 0`. Only 7 tiny tensor patterns (`82.1 MB`, `0.03%`) fail alignment (`q/k/v_conv1d`, `w_beta`, `w_decay`, `indexer.weights_proj`) and remain strictly BF16.

## 2. Unified `exl3-tiered` Quantization Strategy

Both `recipes/rtx6000maxq-x1` and `recipes/gb10-x1` share one unified quantization artifact:

1. **Dense trunk quantization (mandatory):** `65.2%` of active decode GEMM parameters (`14.88B / 22.81B`) live in the dense trunk. Leaving the trunk in BF16 burns `15–21 GiB` and caps 1x GB10 decode at `~6.7 tok/s` (ESTIMATE). Quantizing GDP/shared/dense projections to Q6 or Q4.5 while keeping DSA attention, latent projections, and `lm_head` at Q8 frees `15–21 GiB` and raises the decode roof `1.87–2.9x` (ESTIMATE).
2. **Half-bit EXL3 trellis routed experts (`1.5..4.0 bpw`):** Per-expert routing-frequency allocation across `36` MoE layers (`512` experts/layer, `top-10`), non-gated 2-matrix latent-1536 layout (`w1 [7168, 1536]`, `w2 [1536, 7168]`) with clamped ReLU² (`clamp_scale = 16.0`).
3. **Native 3-token MTP kept (`~2.0–2.5 bpw` MTP experts + Q8 MTP dense):** Costs `+2.9–3.5 GiB` (`-0.06 to -0.07 bpw` on main experts) while projecting `+65% to +110%` single-stream decode speedup (ESTIMATE), especially paired with a quantized draft `lm_head`.
4. **Target memory placement (ESTIMATE):**
   - **1x DGX Spark GB10 (`121.0 GiB` unified):** `100%` resident in unified memory (`~103–108 GiB` weight budget leaving `13–18 GiB` OS + KV + GDP + safety floor).
   - **1x RTX PRO 6000 Max-Q (`95.59 GiB` VRAM, 300 W):** Full trunk + MTP + 450K KV/GDP + `~74 GiB` hot/early routed experts in VRAM, with cold tail experts (`~23 GiB`) pinned in Host RAM over PCIe Gen5 (`~55 GB/s` ESTIMATE). This avoids degrading experts below `1.7 bpw` for all-VRAM fit while sharing one unified pack.
5. **Vision sidecar (`0 GiB` steady-state GPU VRAM):** The 30-layer Pixtral vision tower (`3.16 GiB` BF16) runs out-of-VRAM on demand via `scripts/vision/pixtral_sidecar.py` (`--device cpu` default).

## 3. Plan-First Calibration, Quality Gates & BetterBench 0.6.1

- **Phase A0/A1 (Calibration):** Broad `1.0–1.2M` token Tekken v15 corpus (code, math/science, tool calls, chat/prose, boosted 10% multilingual across 48 tagged languages) ensuring all `18,432` main experts receive routing coverage.
- **Phase A2 (Sensitivity Pilot — Gate before full conversion):** Run trunk precision ablation (Q8 vs Q6 vs Q4.5) and 4-layer EXL3 pilot (`layers {6, 8, 48, 87}`) to validate predicted `dom6` / `code16k` KL before committing full conversion compute.
- **Quality Gates (measured-pending):**
  - `code16k`: served KL `<= 0.025` (stretch `<= 0.020`), top-1 `>= 95.0%` vs native MXFP4+BF16 teacher (`float64` KL scorer).
  - `dom6` (assistant-turn mask): served KL `<= 0.030` (target `<= 0.025`), per-domain reporting including multilingual and tool calls.
  - Task parity: GSM8K, AIME24/25, 12-item tool-calling chains, long-context needle (`32K`/`128K`), reasoning effort (`low`/`high`/`max`).
  - Exactness: `100%` greedy (`T=0`) token-hash parity between MTP3 and plain decode, and batched vs solo.
  - Default Live Readiness Checks (`recipe readiness` / `bench/run_readiness.sh` / `bench/opencode_tool_tests.py`):
    1. **Tool-Calling & Coding-Agent Readiness (`tool_call`):** Direct `/v1/chat/completions` matrix across both `stream: false` and `stream: true` (typed single call, multi-turn `role=tool` round-trip, parallel multi-tool round-trip, multiline patch JSON args, `tool_choice` `auto`/`required`/`none` + plain chat, zero leaked Tekken v15 control tokens), plus optional real `opencode run` 3-task coding smoke (`read`, `write`+`pytest`, `grep`/`edit`/`pytest` bug-fix loop).
    2. **Multi-Turn Prefix Cache Check (`prefix_cache`):** 6K shared-prefix Turn 1 -> +200-token Turn 2 -> interleaved unrelated side-request -> +200-token Turn 3; fails if warm TTFT > `0.5x` cold TTFT or if the side-request evicts the main conversation prefix.
    3. **Cold Prefill Utilization & Telemetry Check (`prefill_utilization`):** Cold prefill sweep (`2K`, `8K`, `16K`, `32K`) with concurrent GPU telemetry (`nvidia-smi` / `rocm-smi` power draw, TDP %, util %, steady VRAM, SM clocks) and `/metrics` MTP3 acceptance rate; fails on `<50%` TDP at `>=80%` GPU util (catching launch-bound/unbatched prefill) or `>2.5x` prefill `tok/s` drop across depth.
- **Benchmarks (measured-pending):**
  - `recipe roofline-probe` on the 300 W RTX PRO 6000 Max-Q card before publishing `% of roof`.
  - Two-phase BetterBench 0.6.1 (`bench/run_betterbench.sh`: `--decode --prefill` then `--concurrency` + `bench/merge_betterbench.py`) at `--max-model-len 460800`, `concurrency = [1, 2, 4, 8, 16]`, `prefill_depths = [2000, 8000, 16000, 32000, 64000, 131072]`.
  - Same-host ABBA medians, 100 ms GPU telemetry audit (dropping thermally throttled or >1% SM-clock drift rounds), and 30-minute cancel soak before promoting to `default`.
