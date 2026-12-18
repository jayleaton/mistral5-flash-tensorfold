# TensorFold `mistral5` Engine Patch Series

Applies cleanly on top of `ashhart/TensorFold` commit `454e9fb76a06e76f90aaf66ec5c1cf4f38935535`
to produce the pinned git tree `dea27f56ad92638a7656ff4fbd7c9a933c026790`.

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

Both `recipes/rtx6000maxq-x1` and `recipes/gb10-x1` reference this directory via `patches -> ../../engine/patches` and `[engine.cuda].series = ["patches"]`.
