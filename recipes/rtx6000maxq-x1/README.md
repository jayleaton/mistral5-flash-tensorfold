# Mistral 5 Flash 422B-A24B — 1x RTX PRO 6000 Blackwell Max-Q

Kit-v2 (`schema = 2`) recipe for serving [`jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold`](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold) (unified `exl3-tiered` quantization of `mistralai/NemoChonk-Flash-422B-A24B-Preview`, `85.9559 GiB` 100% VRAM-resident pack, `460,800`-token 450K context per stream, NVMe/RAM prompt cache, native MTP3, on-demand Pixtral vision sidecar) on **1x RTX PRO 6000 Blackwell Max-Q** (`sm_120`, 95.59 GiB VRAM, 300 W TDP).

## Results

Signed `tensorfold-recipe-kit` automated table (`recipe results results/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No signed kit `recipe results` receipts yet; see measured `sm_120` release receipts below._
<!-- recipe:results:end -->

### Measured `sm_120` Release Receipts

- **Pack verification ([packcheck_v1.json](../../receipts/rtx6000maxq-x1/packcheck_v1.json)):** `85.9559 GiB` GPU-resident + `3.1612 GiB` lossless BF16 `vision.safetensors` (`0.00 GiB` steady VRAM), `77,432 / 77,432` tensors, `2,765` REAP-pruned experts, `0` errors / `0` warnings.
- **Held-out Float64 KL ([eval_code16k_v1.json](../../receipts/rtx6000maxq-x1/eval_code16k_v1.json), [eval_dom6_v1.json](../../receipts/rtx6000maxq-x1/eval_dom6_v1.json)):** `code16k` assistant `KL = 0.015684` / `96.29%` Top-1 / `100.00%` Top-5 / `+0.00051 ΔNLL`; `dom6` assistant `KL = 0.074248` / `93.29%` Top-1 / `99.36%` Top-5; `reasoning` assistant `KL = 0.008879` / `97.63%` Top-1.
- **BetterBench 0.6.1 single-stream decode ([betterbench-dec-pf-report.md](../../receipts/rtx6000maxq-x1/betterbench-dec-pf-report.md)):** **`78.2 tok/s`** weighted median (`460,800` ctx + `mtp-depth=3`, `TTFT p50 = 152 ms`, `ITL 1%-low = 24.1 tok/s`, measured on 1x RTX PRO 6000 Blackwell Workstation `sm_120`).
- **Batched cold prefill & VRAM ([readiness_v2.json](../../receipts/rtx6000maxq-x1/readiness_v2.json), [exact_depth_prefill_and_parity.json](../../receipts/rtx6000maxq-x1/exact_depth_prefill_and_parity.json)):** **`1,596–1,736 tok/s`** (`2K–32K`) and **`1,568.3 tok/s`** @ `128K` at **`96.4%` mean TDP** (`265.2 W` mean on `275 W` Max-Q cap); steady VRAM **`91.34 GiB / 95.59 GiB`** (`93,532 / 97,887 MiB`).
- **Multimodal & text prefix cache ([readiness_v3_multimodal_prefix_cache.json](../../receipts/rtx6000maxq-x1/readiness_v3_multimodal_prefix_cache.json), [readiness_v3_prefix_cache.json](../../receipts/rtx6000maxq-x1/readiness_v3_prefix_cache.json)):** **`57.5x`** speedup on image turn (`22.52 s -> 0.39 s`), **`21.1x`** on post-image follow-up (`1.06 s`), safe image-hash invalidation, and `17.1x–20.5x` multi-turn text speedup with `100%` greedy content parity.
- **Tool calling & coding agent ([readiness_v3_tool_call.json](../../receipts/rtx6000maxq-x1/readiness_v3_tool_call.json), [opencode_e2e_results.json](../../receipts/rtx6000maxq-x1/opencode_e2e_results.json)):** **`10 / 10`** streaming + non-streaming matrix PASS + **`3 / 3`** OpenCode CLI E2E coding tasks PASS (`0` tool errors).

## Configuration Highlights

- **Hardware profile:** `rtx6000maxqx1` ([../../hardware/rtx6000maxqx1.toml](../../hardware/rtx6000maxqx1.toml)), 300 W board cap (`[roofline]` pending `recipe roofline-probe`).
- **Context & prompt cache:** `460,800` tokens/stream (`--prompt-cache-disk prompt-cache`, dynamic host RAM cache `4–32 GiB` via `--prefix-cache-gb` + 128 GiB NVMe pool).
- **Unified quant:** Reuses the exact same `85.9559 GiB` `exl3-tiered` pack (`m5-rtx6000-86g-v1`) as `recipes/gb10-x1`, fitting 100% in VRAM with zero Host-RAM expert offload.
- **Sampling:** Mistral recommended `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005` (and deterministic greedy `T = 0` for gates).
- **Vision:** Enabled by default via [../../scripts/vision/pixtral_sidecar.py](../../scripts/vision/pixtral_sidecar.py) (`--device cpu`, `0.00 GiB` steady-state GPU VRAM).
- **Default Readiness Checks:** Configured under `[readiness]` (`recipe readiness` / [../../bench/run_readiness.sh](../../bench/run_readiness.sh) / [../../bench/opencode_tool_tests.py](../../bench/opencode_tool_tests.py)): streaming + non-streaming tool-call matrix (+ optional `opencode run` smoke), multi-turn text & multimodal prefix-cache retention, and `2K–32K` cold prefill GPU TDP%/utilization & MTP3 acceptance telemetry.
