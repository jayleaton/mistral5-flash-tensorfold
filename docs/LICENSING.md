# Licensing & Clean-Room Provenance

All code, recipes, scripts, hardware profiles, tests, and documentation in this repository are licensed under the **Apache License, Version 2.0** ([../LICENSE](../LICENSE)).

**Zero `AGPL-3.0-only` code** is included in, linked by, or derived from in this repository.

## Summary of Components & Licenses

| Component | Source | License | Usage / Compliance Requirements |
|---|---|---|---|
| Recipe manifests, scripts, Pixtral sidecar, tests, docs | This repository | Apache-2.0 | Include `LICENSE` and `NOTICE`. |
| Model weights (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) | Hugging Face (`418b84aa0a1f4c912fe220f544f515a44b259389`) | **Mistral 5 Ecosystem Open-Weight License** (modified MIT; [../MODEL_LICENSE.md](../MODEL_LICENSE.md)) | Must retain `MODEL_LICENSE.md` and attribution `2026 - Mistral`. Section 2 requires a commercial agreement with Mistral for Model-as-a-Service (MaaS) hosting or organizations exceeding `$1B` aggregate 12-month revenue. Section 3 explicitly exempts internal testing, evaluation, and benchmarking. |
| Reference vLLM model code | `mistral/Mistral5-NemoChonk-Preview` | Apache-2.0 | Clean reference for architecture dimensions, GDP, DSA, and Pixtral layout. |
| TensorFold engine & PR #10229 | `ashhart/TensorFold` | Apache-2.0 | Pinned via `[engine.cuda]` `rev` and `tree` in `recipe.toml`; attributed in `NOTICE`. |
| `tensorfold-recipe-kit` | Pinned via `[kit] rev` (`e5a9f1447139b2e7c7671aaa6dc2e7d7b205ec7c`) | Apache-2.0 | Never vendored or copied into this repository. |
| ExLlamaV3 trellis format | `turboderp-org/exllamav3` | MIT | Format compatibility for `exl3-tiered` expert weights; attributed in `NOTICE`. |
| `llama.cpp` NemoChonk & GDP replay references | `ggml-org/llama.cpp` (#35028, #35025) | MIT | Numerics / chat-template / rollback reference; attributed in `NOTICE`. |
| `xgrammar` addon (`v0.2.8`) | `mlc-ai/xgrammar` | Apache-2.0 | Optional constrained-decoding build addon in `recipe.toml`. |
