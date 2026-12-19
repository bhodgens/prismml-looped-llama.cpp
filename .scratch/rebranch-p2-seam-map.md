# P2 seam map: kvq 2-bit loader onto the upstream tile-FA template abstraction

Tree: plans/upstream-rebranch/p2-kvq-loader.md T2.1 deliverable. Date 2026-12-17.
Branch rebranch/merge-1 (post-P1), CUDA host unavailable (3090 hold) - CPU-verified only.

## 1. The upstream seam (post fe1563f36b / 9b2d8001a3 / 6b6061a687, as merged)

The upstream tile-FA quant-KV support is carried by these template axes:

- `flash_attn_tile<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed,
  type_K, type_V, use_kv_rows, use_sparse, use_posmask>` (fattn-tile.cuh:811).
  The K/V type axis (`type_K`, `type_V`) selects `T_K`/`T_V` through
  `ggml_cuda_fattn_kv_dtype<type>()` (fattn-common.cuh, half2 / block_q4_0 /
  block_q8_0) and the tile loader specializations
  `flash_attn_load_tile_impl<..., T_src, T_dst>` (fattn-common.cuh:137-689),
  which route quantized types through `flash_attn_load_tile_dequant` with a
  `dequantize_V_*<T, ne>` function argument.
- Instance registration is file-per-combination: fattn-tile.cu (typed switch) +
  template-instances/fattn-tile-instance-<k>-<v>-dkq*-dv*.cu, compiled only for
  the pairs selected by GGML_CUDA_FA_QUANTS (ggml/cmake/common.cmake
  ggml_cuda_fattn_instances, FA_TYPES + per-pair GGML_CUDA_FA_<K>_<V> defines on
  fattn.cu and fattn-tile.cu).
- The vec kernel (`flash_attn_ext_vec<D, ncols, type_K, type_V, ...>` in
  fattn-vec.cuh) selects codec code through the constexpr dispatchers
  `get_vec_dot_KQ<type_K, D, nthreads>()` and `get_dequantize_V<type_V, T, ne>()`
  which live in fattn-vec-quant.cuh since upstream 6b6061a687.
- fattn.cu dispatch rows: FATTN_VEC_CASES_ALL_D per pair + typed tile decls +
  ggml_cuda_fattn_kv_type_supported.

## 2. kvq's loader surface mapped onto that parameter set

| kvq piece (pre-merge wiring) | upstream seam element | decision |
|---|---|---|
| PQ2_0M K dot `vec_dot_fattn_vec_KQ_pq2_0m<D, nthreads>` | `get_vec_dot_KQ` type_K axis | KEPT kvq-internal (body byte-identical, frozen dp4a decode); dispatch row re-planted in fattn-vec-quant.cuh:533 |
| PQ2_0M V dequant `dequantize_V_pq2_0m<T, ne>` | `get_dequantize_V` type_V axis (the same axis the tile loader uses) | KEPT kvq-internal in fattn-common.cuh:412 (re-planted byte-identical from pre-merge :649; dropped by P1 hunk split); dispatch row re-planted fattn-vec-quant.cuh:560 |
| `GGML_TYPE_PQ2_0M` as a template-instance axis | `type_K`/`type_V` ggml_type template params | ADOPTED - no new template axis; PQ2_0M rides the standard K/V-type axis exactly like upstream Q4_0/Q8_0 |
| fattn-common.cuh's own `get_vec_dot_KQ` / `get_dequantize_V` + fork q5_1/q8_0/quantize copies | upstream moved the dispatchers to fattn-vec-quant.cuh (6b6061a687) | DROPPED AS DUPLICATED (redefinition class) |
| mask plumbing (fork mask stage/load_mask in kvq kernels) | upstream `bias_indexed` / compact-mask path | NOT PORTED - different op (GGML_OP_KVQ_ATTN has its own frozen src slot map + mask arg); dropping here would be a behavior change |
| kv_rows staging | upstream `use_kv_rows` + `KV_rows_ptr` | NOT PORTED - kvq has its own page table (pt) + resident-slot machinery (ridx/resmap); upstream kv_rows is mask-compaction, semantically different |
| score-topk (top-k.cu kvq score-topk) | upstream sparse row-converter | NOT PORTED - kvq-internal |
| cp_async_commit_group shim (fork, CA-8) | upstream cp_async_commit_group | MERGED shape kept: one guard per function; P1 left a duplicated #endif in cp_async_wait_group - removed (fix log #1) |

kvq op kernels (kvq-attn.cu coarse/precise/precise_m, kvq-attn-launch.cuh shared
op body, kvq-coarse-sm70.cu SIMT, kvq-attn-wmma.cuh HIP tile scan) are NOT
restructured: they are a separate op (GGML_OP_KVQ_ATTN), not FLASH_ATTN_EXT
instances, and P2 scope (T2.2.2) forbids touching them. The "tile-side loader"
of the P2 title is the KVQ_ 2-bit codec's presence inside the FA tile/vec
template families (PQ2_0M K/V support), which is what the old wiring duplicated.

## 3. Why the port is required for the CUDA build

GGML_CUDA_FA_QUANTS default (ggml/CMakeLists.txt:211) selects q4_0-pq2_0m and
pq2_0m-pq2_0m; those template-instance TUs instantiate the upstream vec kernel,
which calls get_vec_dot_KQ<GGML_TYPE_PQ2_0M> / get_dequantize_V<GGML_TYPE_PQ2_0M>.
After P1 those dispatchers had no PQ2_0M rows (fork branches lost in the
fattn-common.cuh split) -> static_assert(type == -1) at instantiation. P2
restores the rows on the upstream seam and de-duplicates the fork bodies.

## 4. Tile family guard

fattn-tile.cuh / fattn-tile.cu: no PQ2_0M tile instances exist and none are
declared; tile_can_use_quant admits only Q4_0/Q8_0, so a PQ2_0M FLASH_ATTN_EXT
node never instantiates a tile template with type=PQ2_0M (would abort in
ggml_cuda_fattn_kv_dtype). kvq 2-bit keeps its own TU via launcher-only
adaptation - conflict hotspot "keep kvq decode in its own translation unit"
satisfied: the codec decode bodies live only in fattn-common.cuh (kvq-internal),
referenced from the upstream dispatcher rows by pointer.

## 5. Dispatch precedence (CA-2 watch item)

fattn.cu: PQ2_0M/PQ2_0 rows in ggml_cuda_fattn_kv_type_supported (:834-835) and
the FATTN_VEC_CASES_ALL_D(PQ2_0M, ...) block (:776+) predate and do not overlap
the posmask gates (src[6] block returns NONE before type-based routing for
quantized K/V: posmask path declines ggml_is_quantized K/V outright, fattn.cu
~1016). posmask ON still preempts kvq types; no shadowing introduced. Verified
by reading the merged routing; runtime precedence test remains PENDING-GPU.

## 6. Verification state

- CPU gate build (make ggml llama in /Volumes/tmp/rebranch-cpu-check): green
  after the changes. CUDA headers are not compiled by the CPU build; the
  preprocessor/brace balance of the three edited .cuh files was checked
  mechanically (see P2 report).
- Tests-enabled configure (LLAMA_BUILD_TESTS=ON) was itself broken by P1 stitch
  artifacts in tests/CMakeLists.txt (fused `endif()`, duplicated target blocks);
  fixed this phase (fix log #7-#9). ctest -R kvq on the fresh
  /Volumes/tmp/rebranch-p2-ctest build: 6/10 green - test-llama-kvq-eligibility,
  test-kvq-attn, test-kvq-attn-n16, test-kvq-codec, test-kvq-f16tiles (GPU cells
  self-skipped, CPU oracle passes), test-kvq-autobits. The other 4 are blocked
  ONLY by the pre-existing common/speculative.cpp fork-WIP build break
  (issue #134, declared out of P2 scope at dispatch): their targets link
  llama-common and cannot compile.
- Equivalence cells (sm_86), determinism md5s, default-path spot check: PENDING-GPU.
