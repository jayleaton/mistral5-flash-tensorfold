# Mistral 5 Flash 422B-A24B — 1x NVIDIA DGX Spark GB10

Kit-v2 (`schema = 2`) recipe for serving [`jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold`](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold) (unified `exl3-tiered` quantization of `mistralai/NemoChonk-Flash-422B-A24B-Preview`, `85.9559 GiB` unified pack, `460,800`-token 450K context per stream, NVMe/RAM prompt cache, native MTP3, on-demand Pixtral vision sidecar) on **1x NVIDIA DGX Spark GB10** (`sm_121`, 121.0 GiB unified LPDDR5X).

> **Status:** Shares the **MEASURED** `m5-rtx6000-86g-v1` quantization pack (`85.9559 GiB` GPU-resident + `3.1612 GiB` BF16 `vision.safetensors`, zero reconversion, `35.0 GiB` unified headroom). All GB10 (`sm_121`) throughput and latency numbers below are **ESTIMATE** (unverified on GB10 hardware yet).

## Results

Signed `tensorfold-recipe-kit` automated table (`recipe results results/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No verified GB10 (`sm_121`) hardware receipts yet._
<!-- recipe:results:end -->

### Analytical GB10 Projections (ESTIMATE — Unverified on Hardware)

| Metric | Value (ESTIMATE) | Basis |
|---|---:|---|
| Unified weight footprint (`m5-rtx6000-86g-v1`) | `85.96 GiB` (MEASURED pack size) | `100%` unified resident (`~35.0 GiB` free of `121.0 GiB` for OS + 450K KV + buffers) |
| Active read per token | `14.37 GB/tok` | Same unified pack as `recipes/rtx6000maxq-x1` |
| Plain decode roof | `~16.0 tok/s` (**ESTIMATE**) | LPDDR5X bandwidth projection, pending `sm_121` bring-up |
| MTP3 decode roof (`--mtp-depth 3`) | `~26–34 tok/s` (**ESTIMATE**) | Based on `54–64%` MTP3 acceptance observed on `sm_120`, pending `sm_121` verification |

## Configuration Highlights

- **Hardware profile:** `gb10x1` (kit profile, unified memory, 2100 MHz clock cap, thermal ladder `86/92/93 C`).
- **Context & prompt cache:** `460,800` tokens/stream (`--prompt-cache-disk prompt-cache`, 16 GiB RAM cache + 128 GiB NVMe pool).
- **Unified quant:** Reuses the exact same `85.9559 GiB` `exl3-tiered` pack as `recipes/rtx6000maxq-x1` (100% resident in GB10 unified memory, zero reconversion).
- **Sampling:** Mistral recommended `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005` (and deterministic greedy `T = 0` for gates).
- **Vision:** Enabled by default via [../../scripts/vision/pixtral_sidecar.py](../../scripts/vision/pixtral_sidecar.py) (`--device cpu`, `0.00 GiB` steady-state GPU VRAM).
- **Default Readiness Checks:** Configured under `[readiness]` (`recipe readiness` / [../../bench/run_readiness.sh](../../bench/run_readiness.sh) / [../../bench/opencode_tool_tests.py](../../bench/opencode_tool_tests.py)): streaming + non-streaming tool-call matrix (+ optional `opencode run` smoke), multi-turn text & multimodal prefix-cache retention, and `2K–32K` cold prefill GPU utilization & MTP3 acceptance telemetry.
