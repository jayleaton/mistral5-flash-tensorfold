# Mistral 5 Flash 422B-A24B on TensorFold

Standalone `tensorfold-recipe-kit` (schema 2) recipe repository for serving
[`jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold`](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold)
— our unified `exl3-tiered` quantization of [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
(Mistral 5 Flash Preview, 422.2B total / 22.8B active GEMM parameters) — on two single-device Blackwell targets:

- **1x RTX PRO 6000 Blackwell Max-Q / Workstation** (`recipes/rtx6000maxq-x1`, `sm_120`, 95.59 GiB VRAM, 300 W Max-Q / 275–600 W SKUs) — **MEASURED**
- **1x NVIDIA DGX Spark GB10** (`recipes/gb10-x1`, `sm_121`, 121.0 GiB unified LPDDR5X) — **ESTIMATE** (unverified on hardware yet)

Both targets share one unified `exl3-tiered` quantization pack (`m5-rtx6000-86g-v1`, contract `mistral5-exl3-v1`): **`85.9559 GiB`** GPU-resident weights (100% in VRAM on a single 96 GB card — zero Host-RAM expert offload) + **`3.1612 GiB`** lossless BF16 `vision.safetensors` sidecar (`0.00 GiB` steady-state GPU VRAM), full **`460,800`-token (450K)** per-stream FP8 MQA KV context, native 3-token MTP (`--mtp-depth 3`), Tekken v15 tool calling, and text + multimodal image-hashed prefix caching.

> **Status:** Quantization pack (`m5-rtx6000-86g-v1`), held-out Float64 KL verification, TensorFold `mistral5` CUDA engine patches (`0001`–`0009`), BetterBench 0.6.1 decode, batched `2K–128K` cold prefill, multimodal prefix caching, `10/10` tool-call matrix, and `3/3` OpenCode E2E coding tasks are **MEASURED** on `1x RTX PRO 6000 (sm_120)`. `1x DGX Spark GB10 (sm_121)` hardware bring-up and `recipe roofline-probe` receipts remain pending (`ESTIMATE`).

## Results

Signed `tensorfold-recipe-kit` automated table (`recipe results results/ --write README.md`; verified in CI with `--check`):

<!-- recipe:results:start -->
_No signed kit `recipe results` receipts yet; see measured `sm_120` release receipts below._
<!-- recipe:results:end -->

### Target Summary (`MEASURED` on `sm_120` vs `ESTIMATE` on `sm_121`)

| Target | Quant & Placement | Active Read/Tok | Single-Stream Decode (MTP3) | Cold Prefill (`2K–128K`) | Steady VRAM / Unified | `% of roof` | Status |
|---|---|---:|---:|---:|---:|---|---|
| `1x RTX PRO 6000` (`sm_120`, `95.59 GiB`) | Unified `85.9559 GiB` EXL3 + Q6/Q8 trunk + MTP3 (`100%` VRAM) + `3.1612 GiB` CPU vision sidecar | `14.37 GB` | **`78.2 tok/s`** med (`TTFT p50 152 ms`, `ITL 1%-low 24.1 tok/s`) | **`1,596–1,736 tok/s`** (`2K–32K`), **`1,568 tok/s`** (`128K`) @ `96.4%` mean TDP | **`91.34 / 95.59 GiB`** (`460,800` ctx) | pending `recipe roofline-probe` | **MEASURED** |
| `1x DGX Spark GB10` (`sm_121`, `121.0 GiB` unified) | Same unified `85.9559 GiB` pack (`100%` unified resident, `35.0 GiB` free) | `14.37 GB` (ESTIMATE) | `~26–34 tok/s` (`~16.0 tok/s` plain, ESTIMATE) | pending (ESTIMATE) | `~91.3 / 121.0 GiB` (ESTIMATE) | pending (ESTIMATE) | **ESTIMATE** (unverified on hardware) |

### Pack Integrity (`m5-rtx6000-86g-v1`, MEASURED — [packcheck_v1.json](receipts/rtx6000maxq-x1/packcheck_v1.json))

| Check | Measured Result |
|---|---|
| Published Hugging Face pack | [`jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold`](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold) (`rev a7e49392`, `52` files, `89.16 GiB`) |
| Source checkpoint | `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`240.53 GiB` native MXFP4+BF16) |
| GPU-resident pack size (`<= 86.000 GiB` cap) | **`85.9559 GiB`** (`15.26 GiB` trunk + `70.69 GiB` routed experts) |
| Lossless vision sidecar (`vision.safetensors`) | **`3.1612 GiB`** BF16 on disk (**`0.00 GiB`** steady GPU VRAM) |
| Routed expert precision (`mul1` codebook, `32,732` EXL3 groups) | `1.7475 bpw` active / `1.4854 bpw` all-experts (`K2 ∈ {2..8}`) |
| Global non-uniform domain-safe REAP pruning (`15.0%`) | **`2,765`** pruned experts (all masked `router_biases[e] <= -1e20`) |
| 1-to-1 source tensor coverage & invariants | **`77,432 / 77,432`** (`100.000%`), **`0` errors**, **`0` warnings** |
| Verified SHA-256 manifest | [config/pack.sha256](config/pack.sha256) (`46` files incl. `tekken.json`) |

### Held-Out Float64 KL Verification (MEASURED, Zero Calibration Leakage)

Evaluated across all 52 decoder blocks + Q6 `lm_head` + `Q8_row` embeddings against native MXFP4+BF16 teacher logits over the full `262,144` Tekken v15 vocabulary ([eval_code16k_v1.json](receipts/rtx6000maxq-x1/eval_code16k_v1.json), [eval_dom6_v1.json](receipts/rtx6000maxq-x1/eval_dom6_v1.json)):

| Suite (Held-Out) | Slice | Tokens | `KL mean` | `KL p50` | `KL p95` | `TV` | `Top-1` | `Top-5` | `ΔNLL` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`code16k`** (`8 × 2,048` code) | **assistant** | `13,176` | **`0.015684`** | `0.000762` | `0.0774` | `0.0339` | **`96.29%`** | **`100.00%`** | **`+0.00051`** |
| **`code16k`** | all_tokens | `16,384` | `0.136675` | `0.003339` | `0.5987` | `0.0820` | `90.88%` | `98.08%` | `-0.00971` |
| **`dom6`** (6 domains) | **assistant** | `15,609` | **`0.074248`** | `0.002185` | `0.2733` | `0.0626` | **`93.29%`** | **`99.36%`** | `+0.02829` |
| **`dom6`** | all_tokens | `29,363` | `0.277109` | `0.017344` | `1.3069` | `0.1315` | `85.80%` | `96.80%` | `+0.01384` |
| `dom6` / **`reasoning`** | **assistant** | `8,452` | **`0.008879`** | `0.000072` | `0.0455` | `0.0229` | **`97.63%`** | **`100.00%`** | `-0.00132` |
| `dom6` / **`code`** | **assistant** | `1,334` | `0.154233` | `0.000580` | `0.6295` | `0.0528` | **`94.83%`** | `98.95%` | `+0.06423` |
| `dom6` / `chat` | assistant | `5,214` | `0.137245` | `0.030710` | `0.5063` | `0.1157` | `87.30%` | `98.96%` | `+0.06319` |
| `dom6` / `multilingual` | assistant | `609` | `0.266916` | `0.052872` | `1.2146` | `0.1666` | `80.95%` | `94.75%` | `+0.19359` |

### Live Serving Benchmarks & Readiness (`1x RTX PRO 6000 sm_120`, MEASURED)

| Suite / Check | Configuration | Measured Result | Receipt |
|---|---|---|---|
| **BetterBench 0.6.1 Single-Stream Decode** | `1x RTX PRO 6000 Workstation` (`sm_120`), `460,800` ctx, `mtp-depth=3`, `8` passes/cat | **`78.2 tok/s`** weighted med (`json 94.2`, `summarization 92.3`, `math 90.3`, `file_edit 84.1`, `code 75.3`, `chat 72.7`, `prose 69.5`, `reasoning 67.1`), **`TTFT p50 = 152 ms`**, **`ITL 1%-low = 24.1 tok/s`** | [betterbench-dec-pf-report.md](receipts/rtx6000maxq-x1/betterbench-dec-pf-report.md) |
| **Batched Cold Prefill (`2K–32K` & `128K`)** | `1x RTX PRO 6000 Max-Q` (`sm_120`, `275 W` cap), `460,800` ctx, `mtp-depth=3` | **`1,596–1,736 tok/s`** (`2K–32K` sweep) & **`1,568.3 tok/s`** @ `127,819` tok (`128K`), `drop_ratio = 1.055`, **`96.4%` mean TDP** (`265.2 W` mean), **`94.3%` mean GPU util**, steady VRAM **`91.34 / 95.59 GiB`** | [readiness_v2.json](receipts/rtx6000maxq-x1/readiness_v2.json), [exact_depth_prefill_and_parity.json](receipts/rtx6000maxq-x1/exact_depth_prefill_and_parity.json) |
| **Text Prefix Cache & Side-Request Retention** | `37,379`-tok shared prefix + interleaved side-request | Cold `22.76 s` -> Turn 2 `1.33 s` (**`17.1x`**) -> side-request -> Turn 3 `1.11 s` (**`20.5x`**); `100%` greedy content parity (`cold == warm_gpu == warm_host`) | [readiness_v3_prefix_cache.json](receipts/rtx6000maxq-x1/readiness_v3_prefix_cache.json), [exact_depth_prefill_and_parity.json](receipts/rtx6000maxq-x1/exact_depth_prefill_and_parity.json) |
| **Multimodal Image-Hashed Prefix Cache** | `37,375`-tok text prefix + image turn + follow-up + different-image invalidation | Cold `22.52 s` -> image turn **`0.39 s`** (**`57.5x`** speedup) -> post-image follow-up **`1.06 s`** (**`21.1x`** speedup) -> different image **`0.39 s`** (safe hash invalidation); CPU Pixtral sidecar `0.00 GiB` VRAM delta | [readiness_v3_multimodal_prefix_cache.json](receipts/rtx6000maxq-x1/readiness_v3_multimodal_prefix_cache.json), [readiness_v3_multimodal_coherence_probe.json](receipts/rtx6000maxq-x1/readiness_v3_multimodal_coherence_probe.json) |
| **Tool-Call Matrix (`stream` + `non-stream`)** | OpenAI `/v1/chat/completions`, Tekken v15 parser | **`10 / 10` PASS** (single typed, multi-turn `role=tool`, parallel 2-tool, multiline patch JSON, `tool_choice` `auto`/`required`/`none` + plain chat, `0` leaked control tokens) | [readiness_v3_tool_call.json](receipts/rtx6000maxq-x1/readiness_v3_tool_call.json) |
| **OpenCode CLI E2E Coding Tasks** | Real `opencode run` against live `mistral5-server` | **`3 / 3` PASS** (`0` tool errors: fixture `read`, `write`+`12` passing `pytest` tests, `read`/`glob`/`edit`/`shell` bug-fix `rc=1 -> rc=0`) | [opencode_e2e_results.json](receipts/rtx6000maxq-x1/opencode_e2e_results.json) |

## Repository Layout

- [hardware/rtx6000maxqx1.toml](hardware/rtx6000maxqx1.toml) — 300 W RTX PRO 6000 Blackwell Max-Q profile (`[roofline]` omitted until measured via `recipe roofline-probe`).
- [recipes/rtx6000maxq-x1/recipe.toml](recipes/rtx6000maxq-x1/recipe.toml) — Schema-2 recipe for 1x RTX PRO 6000 Max-Q (`context = 460800`, vision, NVMe prompt cache, MTP3, BetterBench 0.6.1, readiness checks).
- [recipes/gb10-x1/recipe.toml](recipes/gb10-x1/recipe.toml) — Schema-2 recipe for 1x DGX Spark GB10 sharing the exact same `85.9559 GiB` unified `exl3-tiered` pack.
- [engine/patches/README.md](engine/patches/README.md) — Complete 9-patch `mistral5` TensorFold CUDA engine series (`0001`–`0009`) pinned to tree `66fe2badd6176f433cf6e43dc211d0fc23f581bf`.
- [receipts/rtx6000maxq-x1/](receipts/README.md) — Sanitized measured receipts (pack verification, held-out Float64 KL, BetterBench 0.6.1, `2K–128K` prefill telemetry, multimodal prefix cache, tool-call matrix, OpenCode E2E).
- [config/pack.sha256](config/pack.sha256) & [config/weights.sha256](config/weights.sha256) — Verified SHA-256 checksums for all 46 pack files and base metadata.
- [scripts/vision/pixtral_sidecar.py](scripts/vision/pixtral_sidecar.py) — Apache-2.0 CPU-default on-demand Pixtral 30-layer vision encoder sidecar (`0.00 GiB` steady-state GPU VRAM).
- [bench/bb-config.json](bench/bb-config.json), [bench/run_betterbench.sh](bench/run_betterbench.sh), [bench/merge_betterbench.py](bench/merge_betterbench.py) — Two-phase BetterBench 0.6.1 runner (`--decode --prefill` + `--concurrency` + JSON merge).
- [bench/run_readiness.sh](bench/run_readiness.sh), [bench/opencode_tool_tests.py](bench/opencode_tool_tests.py) — Default live readiness checks (`tool_call`, `prefix_cache`, `prefill_utilization`).
- [scripts/check-public.sh](scripts/check-public.sh), [scripts/check_secrets.py](scripts/check_secrets.py), [scripts/safe_exec.py](scripts/safe_exec.py) — Public hygiene and secret scanner.
- [docs/METHOD.md](docs/METHOD.md), [docs/GAP.md](docs/GAP.md), [docs/FIELD.md](docs/FIELD.md), [docs/LICENSING.md](docs/LICENSING.md), [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md), [docs/VISION.md](docs/VISION.md) — Compression methodology, field scan, engine status, licensing, and vision protocol documentation.

## Download Weights

```sh
hf download jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold --local-dir ./m5_pack_v1
(cd ./m5_pack_v1 && sha256sum -c SHA256SUMS)
```

## Quick Verification (CPU-Only)

```sh
# 1. Public hygiene & secrets check
./scripts/check-public.sh

# 2. Kit publish-check
/path/to/tensorfold-recipe-kit/bin/recipe publish-check .

# 3. Validate recipes, hardware profile, vision sidecar, BetterBench merge, and default readiness checks
PYTHONPATH=/path/to/tensorfold-recipe-kit/kit:/path/to/tensorfold-recipe-kit/testkit/src \
    uvx pytest -q

# 4. Run offline mock readiness & OpenCode tool-calling harness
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
