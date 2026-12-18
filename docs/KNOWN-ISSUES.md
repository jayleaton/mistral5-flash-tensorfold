# Known Issues & Open Risks

1. **All performance, KL, and conformance numbers are measured-pending.**
   No 250 GB base weights have been downloaded on the CPU scaffold host, no full quantization conversion has completed yet, and no GPU benchmarks or token hashes have been recorded. `recipes/*/gates/hashes.json` carries empty `expected["*"]` tables and `hardware/rtx6000maxqx1.toml` omits `[roofline]` until measured via `recipe roofline-probe`.

2. **Sub-2.25 bpw quality cliff on MXFP4-sourced routed experts.**
   Because base routed experts are already discrete 4-bit MXFP4 (`E2M1` + `E8M0`), re-quantizing to `~1.95–2.05 bpw` EXL3 carries medium quality risk — especially on multilingual prose across the 48 tagged languages (public `Strata-Q148` at `149.65 GiB` / `2.19 bpw` cold tier hit `wikitext KLD = 0.302`). An all-VRAM `1.60–1.70 bpw` pack on 1x RTX PRO 6000 Max-Q is high risk; the default strategy therefore shares the unified `~2.05 bpw` pack via hybrid VRAM + pinned Host-RAM expert tiering.

3. **300 W TDP throttling during long prefill on RTX PRO 6000 Max-Q.**
   While single-stream decode typically draws `<240 W` (ESTIMATE, unaffected by the 300 W cap), long high-compute prefill (`32K–131K`) will hit the 300 W power cap earlier than a 600 W RTX PRO 6000 Workstation card. Never compare Max-Q receipts against 600 W Workstation rooflines.

4. **DGX Spark GB10 thermal throttling under sustained prefill.**
   Sustained prefill on GB10 can reach `92–94 C`. The kit thermal ladder (`resume_c = 86`, `pause_c = 92`, `hard_c = 93`) and 100 ms `nvidia-smi` telemetry auditing must drop any round with thermal throttling or `>1%` SM-clock drift.

5. **Sampling loop sensitivity.**
   Per the official Mistral 5 Flash model card, recommended sampling is `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`. Lowering `top_p` below `1.0` risks repetition loops and is avoided in `gates/conformance.json` and `gates/hashes.json`.

6. **450K (`460,800`) single-device context vs 1M native checkpoint.**
   The base checkpoint declares `max_position_embeddings = 1,048,576`. Both single-device recipes configure `context = 460800` (450K tokens/stream) with NVMe prompt-cache offload (`~3.85 GiB` FP8 KV + indexer per active 450K stream, ESTIMATE) to preserve weight headroom while exceeding long-context coding-agent requirements.

7. **CUDA hybrid expert offload not yet wired upstream.**
   Hybrid VRAM + pinned Host-RAM tiering for `rtx6000maxq-x1` requires CUDA expert-tier dispatch in the `mistral5` TensorFold backend (`docs/GAP.md`).
