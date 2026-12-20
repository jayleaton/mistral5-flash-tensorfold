# Mistral 5 Flash 422B-A24B on TensorFold

Standalone `tensorfold-recipe-kit` (schema 2) recipe repository for serving
[`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
(Mistral 5 Flash Preview, 422.2B total / 22.8B active GEMM parameters) on two single-device Blackwell targets:

- **1x RTX PRO 6000 Blackwell Max-Q** (`recipes/rtx6000maxq-x1`, `sm_120`, 95.59 GiB VRAM, 300 W TDP)
- **1x NVIDIA DGX Spark GB10** (`recipes/gb10-x1`, `sm_121`, 121.0 GiB unified LPDDR5X)

Both targets share one unified `exl3-tiered` quantization artifact (half-bit EXL3 trellis routed experts + quantized dense trunk + built-in 3-token MTP), 450K (`460,800`-token) per-stream context with NVMe prompt-cache offload, and an out-of-VRAM on-demand Pixtral 30-layer vision sidecar (`0 GiB` steady-state GPU VRAM).

> **Status:** Scaffolding, schema-2 manifests, hardware profile, Pixtral vision sidecar, BetterBench 0.6.1 runner, and unit tests are complete. All hardware benchmarks, roofline probes, KL evaluations, and token hashes are **measured-pending** (no fabricated numbers).

## Results

Generated strictly from verified receipts (`recipe results receipts/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No verified receipts yet._
<!-- recipe:results:end -->

### Analytical Roofline Projections (ESTIMATE — Measured-Pending)

All throughput numbers below are analytical bandwidth/compute estimates prior to hardware bring-up and `recipe roofline-probe` measurement. Measured `% of roof` values populate exclusively from verified receipts.

| Target | Quant & Placement | Active Read/Tok (GB, ESTIMATE) | Plain Roof (tok/s, ESTIMATE) | MTP3 Roof (tok/s, ESTIMATE) | % of roof | Status |
|---|---|---:|---:|---:|---|---|
| `1x RTX PRO 6000 Max-Q` (300 W) | Unified `2.05 bpw` EXL3 + Q6/Q8 trunk + MTP3 (`74 GiB` VRAM + `~23 GiB` pinned RAM hot-tail) | `13.9` VRAM + `0.14–0.51` PCIe | `54.1–84.2` | `130–175` | pending (measured-pending) | ESTIMATE |
| `1x DGX Spark GB10` (unified) | Unified `1.95–2.05 bpw` EXL3 + Q6/Q8 trunk + MTP3 (`100%` unified resident) | `14.42` | `16.0` | `26.3–33.6` | pending (measured-pending) | ESTIMATE |

## Repository Layout

- [hardware/rtx6000maxqx1.toml](hardware/rtx6000maxqx1.toml) — 300 W RTX PRO 6000 Blackwell Max-Q profile (`[roofline]` omitted until measured via `recipe roofline-probe`).
- [recipes/rtx6000maxq-x1/recipe.toml](recipes/rtx6000maxq-x1/recipe.toml) — Schema-2 recipe for 1x RTX PRO 6000 Max-Q (`context = 460800`, vision, NVMe prompt cache, MTP3, BetterBench 0.6.1).
- [recipes/gb10-x1/recipe.toml](recipes/gb10-x1/recipe.toml) — Schema-2 recipe for 1x DGX Spark GB10 sharing the exact same `exl3-tiered` quant format.
- [scripts/vision/pixtral_sidecar.py](scripts/vision/pixtral_sidecar.py) — Apache-2.0 CPU-default on-demand Pixtral 30-layer vision encoder sidecar (`0 GiB` steady-state GPU VRAM).
- [bench/bb-config.json](bench/bb-config.json), [bench/run_betterbench.sh](bench/run_betterbench.sh), [bench/merge_betterbench.py](bench/merge_betterbench.py) — Two-phase BetterBench 0.6.1 runner (`--decode --prefill` + `--concurrency` + JSON merge).
- [bench/run_readiness.sh](bench/run_readiness.sh), [bench/opencode_tool_tests.py](bench/opencode_tool_tests.py) — Default live readiness checks (`tool_call` stream + non-stream matrix & optional `opencode run` 3-task smoke, multi-turn `prefix_cache` reuse & side-request retention, and `prefill_utilization` cold depth sweep with GPU TDP%/util telemetry & MTP3 acceptance).
- [scripts/check-public.sh](scripts/check-public.sh), [scripts/check_secrets.py](scripts/check_secrets.py), [scripts/safe_exec.py](scripts/safe_exec.py) — Public hygiene and secret scanner.
- [docs/METHOD.md](docs/METHOD.md), [docs/GAP.md](docs/GAP.md), [docs/FIELD.md](docs/FIELD.md), [docs/LICENSING.md](docs/LICENSING.md), [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md), [docs/VISION.md](docs/VISION.md) — Engineering methodology, field scan, engine/quant gaps, licensing, and vision protocol documentation.

## Quick Verification (CPU-Only)

```sh
# 1. Public hygiene & secrets check
./scripts/check-public.sh

# 2. Validate recipes, hardware profile, vision sidecar, BetterBench merge, and default readiness checks
PYTHONPATH=/path/to/tensorfold-recipe-kit/kit:/path/to/tensorfold-recipe-kit/testkit/src \
    pytest -q

# 3. Run offline mock readiness & OpenCode tool-calling harness
PYTHONPATH=/path/to/tensorfold-recipe-kit/kit:/path/to/tensorfold-recipe-kit/testkit/src \
    MOCK=1 ./bench/run_readiness.sh
PYTHONPATH=/path/to/tensorfold-recipe-kit/kit:/path/to/tensorfold-recipe-kit/testkit/src \
    python3 bench/opencode_tool_tests.py --mock
```

## Licensing

- Code, recipes, scripts, and documentation: **Apache-2.0** ([LICENSE](LICENSE)).
- Model weights: **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`; [MODEL_LICENSE.md](MODEL_LICENSE.md)).
- Third-party attributions: [NOTICE](NOTICE) and [docs/LICENSING.md](docs/LICENSING.md).
- Zero `AGPL-3.0-only` code.
