# TensorFold `mistral5` Engine Patch Series

Applies cleanly on top of `ashhart/TensorFold` commit `454e9fb76a06e76f90aaf66ec5c1cf4f38935535`
to produce the pinned git tree `66fe2badd6176f433cf6e43dc211d0fc23f581bf`.

## Series contents

1. `0001-Add-mistral5-Flash-92-layer-family-with-450K-KV-MTP3.patch` — Flash 92L / Nano 72L
   `params.json` config, Tekken v15 tokenizer, 450K/stream FP8 MQA KV + DSA sharing, wide
   residual, Pixtral vision sidecar client, MTP3 state, and core `mistral5_ops.cu` kernels.
2. `0002-Address-review-EXL3-dense-Q8_row-embed-3-pass-450K-D.patch` — EXL3 dense trunk
   loading/dispatch, `Q8_row` embedding lookup, 3-pass IEEE-754 radix-histogram 450K DSA
   top-k, `K2=0` pruned-expert router-bias invariant, MTP3 verify + GDP rollback, and
   companion cubin auto-loading.
3. `0003-Integrate-mistral5-EXL3-expert-prefill-and-GDP-3-WY-.patch` — Custom non-gated
   latent-1536 EXL3 grouped decode/prefill (`K2 ∈ {0, 2..12}`) and GDP-3 1-warp decode +
   Chunked WY TF32 Tensor-Core prefill kernels (`0 B stack / 0 B spill` on `sm_120`/`sm_121`),
   CUDA catalog registration in `zig/build/cuda_kernels.zig`, and C++20 host reference suite.
4. `0004-mistral5-sm_120-slab-loader-SK-2-4-8-dense-grouped-S.patch` — Per-shard 256B-aligned
   GPU slab loader (`~433` CUDA allocs, 450K+MTP3 in 90.65 GiB), `SK=2/4/8` EXL3 dense GEMV +
   grouped fused W1 / `SK=4` W2 MoE decode, batched prefill + batched `M=D+1` greedy/sampled
   MTP3 verify with `fillMtpCache`, 13-arg GDP rollback ABI fix, and named server CLI flags +
   `/metrics` MTP acceptance telemetry.
5. `0005-mistral5-Tekken-v15-tool-calling-streaming-SSE-tool-.patch` — Correct Tekken v15
   special token IDs (`[AVAILABLE_TOOLS]=5/6`, `[TOOL_RESULTS]=7/8`, `[TOOL_CALLS]=9`,
   `[ARGS]=32`, `[CALL_ID]=33`, `[MODEL_SETTINGS]=36/37`), `InstructTokenizerV15` prompt
   formatting, `OutputParser` with UTF-8 carry buffering and streaming/batch `[TOOL_CALLS]`/`[ARGS]`
   extraction, `tool_choice` modes (`auto`/`required`/`none`/named), and chunked HTTP support.
6. `0006-mistral5-KV-GDP-3-prefix-caching-and-batched-Tensor-.patch` — Exact FP32 GDP-3 +
   FP8 MQA/MTP KV prefix caching (`PrefixCache`, GPU KV reuse, host RAM restore, side-request
   protection), 1024-row batched Tensor-Core prefill (`mistral5_exl3_pfdense.cu`,
   `mistral5_prefill_ops.cu`, `mistral5_gdp.cu` WY prefill, `0 B` spills on `sm_120`), and
   `/metrics` prefix-cache counters.
7. `0007-mistral5-exact-replay-prefix-cache-hit-cached_tokens.patch` — Exact-length prompt
   replay prefix cache hits via `last_norm_hidden` (zero prefill layers), OpenAI-standard
   `usage.prompt_tokens_details.cached_tokens`, and LRU `prompt_end` retention under cache pressure.
8. `0008-mistral5-multimodal-image-hashed-prefix-cache-and-de.patch` — Multimodal prefix-cache
   lookup/restore and post-image checkpointing keyed by per-image BF16 embedding hashes (invalidating
   safely on different images at the same token position), plus decode boundary (`[/THINK]` /
   `[TOOL_CALLS]`) and periodic checkpoints for tool-call turn prefix reuse.
9. `0009-mistral5-configurable-prefix-cache-gb-and-dynamic-RA.patch` — Configurable
   `--prefix-cache-gb <N>` CLI flag and dynamic host RAM cap (`clamp(25% MemAvailable, 4 GiB, 32 GiB)`,
   `24 GiB` fallback) replacing the hardcoded `4 GiB` ceiling so `200K–450K` sessions retain
   `prompt_end` + `think_end` + `gen_end` + interleaved side-requests without premature eviction,
   plus `prefix_cache_max_bytes` in `/metrics`.

Both `recipes/rtx6000maxq-x1` and `recipes/gb10-x1` reference this directory via `patches -> ../../engine/patches` and `[engine.cuda].series = ["patches"]`.
