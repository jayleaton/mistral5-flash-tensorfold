# Mistral 5 Flash 422B-A24B — 1x RTX PRO 6000 Blackwell Max-Q

Kit-v2 (`schema = 2`) recipe for serving `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`exl3-tiered`, 450K context per stream, NVMe prompt cache, native MTP3, on-demand Pixtral vision sidecar) on **1x RTX PRO 6000 Blackwell Max-Q** (`sm_120`, 95.59 GiB VRAM, 300 W TDP).

## Results

Generated strictly from verified receipts (`recipe results receipts/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No verified receipts yet._
<!-- recipe:results:end -->

## Configuration Highlights

- **Hardware profile:** `rtx6000maxqx1` ([../../hardware/rtx6000maxqx1.toml](../../hardware/rtx6000maxqx1.toml)), 300 W board cap (`[roofline]` pending `recipe roofline-probe`).
- **Context & NVMe offload:** `460,800` tokens/stream (`--prompt-cache-disk prompt-cache`, 32 GiB RAM cache + 128 GiB NVMe pool).
- **Unified quant:** Reuses the exact same `exl3-tiered` pack as `recipes/gb10-x1` (hybrid VRAM + pinned Host-RAM hot-tail tiering for the cold routed experts).
- **Sampling:** Mistral recommended `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005` (and deterministic greedy `T = 0` for gates).
- **Vision:** Enabled by default via [../../scripts/vision/pixtral_sidecar.py](../../scripts/vision/pixtral_sidecar.py) (`--device cpu`, `0 GiB` steady-state GPU VRAM).
- **Default Readiness Checks:** Configured under `[readiness]` (`recipe readiness` / [../../bench/run_readiness.sh](../../bench/run_readiness.sh) / [../../bench/opencode_tool_tests.py](../../bench/opencode_tool_tests.py)): streaming + non-streaming tool-call matrix (+ optional `opencode run` smoke), multi-turn prefix-cache & side-request retention, and `2K–32K` cold prefill GPU TDP%/utilization & MTP3 acceptance telemetry.
