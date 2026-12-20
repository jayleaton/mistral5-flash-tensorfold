# Known Issues & Open Risks

1. **DGX Spark GB10 (`sm_121`) numbers are ESTIMATE (unverified on hardware).**
   All live serving benchmarks and readiness receipts in [../receipts/rtx6000maxq-x1/](../receipts/README.md) were measured on **1x NVIDIA RTX PRO 6000 (`sm_120`, 95.59 GiB VRAM)**. GB10 (`sm_121`, 121.0 GiB unified) shares the exact same `85.9559 GiB` unified pack with `~35.0 GiB` unified headroom, but GB10 throughput and thermal behavior are unverified until hardware bring-up.

2. **Roofline probe, concurrency BetterBench, soak, and token-hash tables remain pending.**
   `hardware/rtx6000maxqx1.toml` intentionally omits `[roofline]` until `recipe roofline-probe` runs on the target SKU, and `recipes/*/gates/hashes.json` retains empty `expected["*"]` tables until deterministic token-hash capture is signed off alongside full concurrency BetterBench (`c = 2..16`) and 30-minute cancel soak.

3. **BetterBench 0.6.1 prefill sweep in `betterbench-dec-pf-report.md` predates batched Tensor-Core prefill.**
   The archived BetterBench report ([../receipts/rtx6000maxq-x1/betterbench-dec-pf-report.md](../receipts/rtx6000maxq-x1/betterbench-dec-pf-report.md)) was captured on a 1x RTX PRO 6000 Workstation card prior to patch `0006` (batched Tensor-Core prefill). Its single-stream decode result (`78.2 tok/s` weighted median, `TTFT p50 = 152 ms`, `ITL 1%-low = 24.1 tok/s`) stands; cold prefill throughput was subsequently raised from `547 -> 1,596–1,736 tok/s` (`2K–32K`) and `174 -> 1,568.3 tok/s` (`128K`) as measured in [../receipts/rtx6000maxq-x1/readiness_v2.json](../receipts/rtx6000maxq-x1/readiness_v2.json) and [../receipts/rtx6000maxq-x1/exact_depth_prefill_and_parity.json](../receipts/rtx6000maxq-x1/exact_depth_prefill_and_parity.json).

4. **Multilingual KL headroom vs code/reasoning.**
   On held-out Float64 KL ([../receipts/rtx6000maxq-x1/eval_dom6_v1.json](../receipts/rtx6000maxq-x1/eval_dom6_v1.json)), assistant-turn `reasoning` (`KL = 0.008879`, `97.63%` Top-1) and `code16k` (`KL = 0.015684`, `96.29%` Top-1, `100.00%` Top-5) are near-lossless, while `multilingual` assistant KL is higher (`0.266916`, `80.95%` Top-1) due to `1.7475 bpw` active routed expert compression from native MXFP4 under the `86 GiB` all-VRAM cap.

5. **275–300 W Max-Q power cap during sustained long prefill.**
   On a 275 W Max-Q board limit, batched `8K–128K` cold prefill sustains `96.4%` mean TDP (`265.2 W` mean / `282.0 W` peak, `~1,858 MHz` mean SM clock). Never compare Max-Q prefill receipts against 600 W Workstation rooflines.

6. **DGX Spark GB10 thermal throttling under sustained prefill.**
   Sustained prefill on GB10 can reach `92–94 C`. The kit thermal ladder (`resume_c = 86`, `pause_c = 92`, `hard_c = 93`) and 100 ms `nvidia-smi` telemetry auditing must drop any round with thermal throttling or `>1%` SM-clock drift.

7. **Sampling loop sensitivity.**
   Per the official Mistral 5 Flash model card, recommended sampling is `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`. Lowering `top_p` below `1.0` risks repetition loops and is avoided in `gates/conformance.json` and `gates/hashes.json`.

8. **450K (`460,800`) single-device context vs 1M native checkpoint.**
   The base checkpoint declares `max_position_embeddings = 1,048,576`. Both single-device recipes configure `context = 460800` (450K tokens/stream) with dynamic RAM/NVMe prompt-cache offload (`~3.85 GiB` FP8 KV + indexer per active 450K stream, `91.34 GiB / 95.59 GiB` steady VRAM measured on 1x RTX PRO 6000) to fit 100% of model weights in VRAM on a single 96 GB card.
