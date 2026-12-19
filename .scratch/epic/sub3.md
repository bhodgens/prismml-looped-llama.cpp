## Goal

After the rebranch delivers upstream's fe1563f36b (tile-kernel q4_0/q8_0 KV) and 9b2d8001a3 (sparse q8 decode), re-seat the kvq 2-bit KV op (GGML_OP_KVQ_ATTN, kvq-attn*.cuh, kvq-coarse-sm70.cu) on the upstream tile-FA abstraction:

- reuse the upstream template-instance + compact-mask seam instead of the fork's pre-sync dispatch shape
- keep kvq as a separate op with per-cc gates; it does not replace the FA path
- re-merge posmask visibility/dispatch gating in fattn.cu (vec/tile/mma families) and the fattn-tile.cuh predicate copy against the new upstream dispatch ordering
- keep fattn-posmask-{launch}.cuh constraints (dense f16 K/V only, ncols2==1) consistent with new family selection
- verify cp-async.cuh kvq SIMT staging shim still matches upstream's cp-async usage post 94a1e4b722 refactor

Conflict-prone regions (from review): fattn.cu lines ~691-710 (posmask gates inside kernel selection), fattn-common.cuh (mask scan / KV_max), top-k.cu, ggml-cuda.cu supports_op wiring. fattn.cu is the single largest conflict surface.

## Exit criteria

- kvq op builds and passes per-cc gating on sm_86
- posmask path produces bit-identical output pre/post rebranch on the regression workload
- no dispatch ambiguity between kvq, posmask instances, and upstream quant-KV tile instances

Parent epic: #<epic>
