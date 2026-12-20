# Sanitized Release Receipts

Public-safe, sanitized measured receipts for `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`m5-rtx6000-86g-v1`, contract `mistral5-exl3-v1`) on **1x NVIDIA RTX PRO 6000 (`sm_120`, 95.59 GiB VRAM)** at `context = 460800`, `--mtp-depth 3`, and CPU-default Pixtral vision sidecar (`0.00 GiB` steady VRAM).

## `rtx6000maxq-x1/` Index

- [packcheck_v1.json](rtx6000maxq-x1/packcheck_v1.json) — Pack integrity (`85.9559 GiB` GPU-resident + `3.1612 GiB` BF16 `vision.safetensors`, `77,432 / 77,432` tensors, `2,765` REAP-pruned experts, `0` errors / `0` warnings).
- [eval_code16k_v1.json](rtx6000maxq-x1/eval_code16k_v1.json) — Held-out Float64 KL on `code16k` (`8 × 2,048` code; assistant `KL = 0.015684`, `96.29%` Top-1, `100.00%` Top-5, `+0.00051 ΔNLL`).
- [eval_dom6_v1.json](rtx6000maxq-x1/eval_dom6_v1.json) — Held-out Float64 KL on `dom6` (6 domains; assistant `KL = 0.074248`, `93.29%` Top-1, `99.36%` Top-5; `reasoning` assistant `KL = 0.008879`, `97.63%` Top-1).
- [betterbench-dec-pf-report.md](rtx6000maxq-x1/betterbench-dec-pf-report.md) — BetterBench 0.6.1 single-stream decode report (`78.2 tok/s` weighted median, `TTFT p50 = 152 ms`, `ITL 1%-low = 24.1 tok/s`; pre-patch-0006 prefill sweep superseded by batched Tensor-Core prefill in `readiness_v2.json`).
- [readiness_v2.json](rtx6000maxq-x1/readiness_v2.json) — Full readiness suite (`tool_call` 10/10, `prefix_cache` PASS, `prefill_utilization` PASS: `1,568.3 tok/s` @ `128K`, `96.44%` mean TDP, `94.32%` mean GPU util, steady VRAM `91.34 / 95.59 GiB`).
- [exact_depth_prefill_and_parity.json](rtx6000maxq-x1/exact_depth_prefill_and_parity.json) — Exact-depth `2K–32K` batched cold prefill sweep (`1,596–1,736 tok/s`) and greedy cold/warm-GPU/warm-host prefix-cache content parity (`100%` exact).
- [readiness_v3_multimodal_prefix_cache.json](rtx6000maxq-x1/readiness_v3_multimodal_prefix_cache.json) — Multimodal image-hashed prefix cache (`57.5x` speedup `22.52 s -> 0.39 s` on image turn, `21.1x` post-image follow-up, clean different-image invalidation).
- [readiness_v3_multimodal_coherence_probe.json](rtx6000maxq-x1/readiness_v3_multimodal_coherence_probe.json) — Multimodal red-image -> follow-up -> green-image coherence & invalidation proof.
- [readiness_v3_prefix_cache.json](rtx6000maxq-x1/readiness_v3_prefix_cache.json) — Text multi-turn prefix cache & side-request retention (`17.1x–20.5x` warm TTFT speedup).
- [readiness_v3_tool_call.json](rtx6000maxq-x1/readiness_v3_tool_call.json) — Direct `/v1/chat/completions` streaming + non-streaming `10 / 10` tool-call matrix.
- [opencode_e2e_results.json](rtx6000maxq-x1/opencode_e2e_results.json) — Real OpenCode CLI `3 / 3` E2E coding tasks (`0` tool errors).
