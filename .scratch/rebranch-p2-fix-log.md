# P2 fix log - rebranch/merge-1 (kvq 2-bit tile loader port)

Date: 2026-12-17. Branch rebranch/merge-1, HEAD 0e0f50bb9f. No commits made from this
agent (orchestrator commits per dispatch protocol). Entries appended per fix, newest last.
ASCII only.

## Entries

1. ggml/src/ggml-cuda/cp-async.cuh:84 - removed duplicated `#endif // CP_ASYNC_AVAILABLE`
   (P1 BOTH-stitch artifact: the merged hunk left two closing guards on
   cp_async_wait_group; the second #endif would fail any CUDA compile of this header and
   is the guard re-derivation the P2 doc calls out as "no ifdef stacking" - now a single
   guard per function, upstream guard shape preserved). Decision: delete the stray line,
   keep upstream guard structure + fork commit-group shim comment.

2. T2.1 seam-map finding (no edit): the P1 fattn-common.cuh reconciliation left three
   FORK-ONLY copies of functions upstream moved to the new fattn-vec-quant.cuh TU
   (upstream commit 6b6061a687 "reduce kernel instantiations and header dependencies"):
   vec_dot_fattn_vec_KQ_q5_1 (fattn-common.cuh:364), vec_dot_fattn_vec_KQ_q8_0 (:453),
   quantize_q8_1_to_shared (:480). Both headers are included by fattn-vec.cuh
   (and fattn-vec-quant.cuh includes fattn-common.cuh), so every FA TU would hit a
   redefinition error at the first CUDA compile. These are P1 residue, fixed in P2 as
   part of re-homing the quant-KV dispatch seam.

3. ggml/src/ggml-cuda/fattn-common.cuh:364-407 (q5_1), :410-436 region (q8_0 + quantize)
   - deleted the three fork-only duplicate definitions; kept upstream's dequantize_V_q4_0
   /q8_0 (tile loader needs them, GGML_CUDA_RESTRICT spelling = upstream shape). Bodies
   were byte-identical modulo __restrict__ vs GGML_CUDA_RESTRICT and the fork's raw
   __shfl_xor_sync vs upstream ggml_cuda_shfl_xor wrapper - upstream copies taken as
   canonical (no arithmetic-order change; both compute the same reduction tree, and the
   vec path is not part of the kvq determinism contract).

4. ggml/src/ggml-cuda/fattn-common.cuh:410-446 - the kvq 2-bit codec kernels stay kvq-
   internal in this file: vec_dot_fattn_vec_KQ_pq2_0m (kept, untouched dp4a decode =
   C-R2 frozen byte format) and dequantize_V_pq2_0m (body re-planted byte-identical from
   pre-merge looped-qwen35 fattn-common.cuh:649, it was dropped by the P1 hunk split).
   Placement keeps the codec decode in one TU that fattn-vec-quant.cuh already includes.

5. ggml/src/ggml-cuda/fattn-vec-quant.cuh:533-536 + :560-563 - re-planted the PQ2_0M
   rows onto the UPSTREAM dispatcher template seam (get_vec_dot_KQ<type_K,D,nthreads>,
   get_dequantize_V<type_V,T,ne>) as the fork's old parallel dispatch shape (branches
   inside fattn-common.cuh's own copies of these dispatchers, which upstream deleted).
   This is the T2.2 re-homing: the pq2_0m vec instances (template-instances/
   fattn-vec-instance-*-pq2_0m.cu, selected by the default GGML_CUDA_FA_QUANTS
   q4_0-pq2_0m / pq2_0m-pq2_0m rows) instantiate the upstream vec kernel template
   again. Without these rows the CUDA build breaks at instantiation (static_assert
   type == -1); with them the kvq 2-bit codes ride the upstream seam with no new
   template axis and no fork-owned dispatch duplication. No summation-order change on
   any kvq path (vec dot bodies byte-identical; kvq op kernels untouched).

6. Determinism audit (C-R2): changed bytes = removed duplicate host-referenced bodies +
   two constexpr dispatcher rows + one re-planted device dequant whose body is byte-
   identical to pre-merge. kvq_attn.cu / kvq-attn-launch.cuh / kvq-coarse-sm70.cu /
   kvq-attn-wmma.cuh / fattn-tile.cuh / fattn-mma-f16.cuh: NOT touched this phase. No
   kvq-path summation order changed -> no C-R2 breach; packed-route md5 cells remain
   PENDING-GPU (CUDA build not executable on this host).

7. tests/CMakeLists.txt:305 - fixed P1 stitch artifact `llama_build(test-fusion.cpp)endif()`
   (fork line and upstream closing brace fused onto one line = CMake parse error that broke
   ANY LLAMA_BUILD_TESTS=ON configure; the P1 CPU gate ran with tests OFF so this stayed
   invisible). Split into two lines.

8. tests/CMakeLists.txt:329-338 region - removed the duplicated unindented upstream block
   (generate-models / speculative-target fixture / test-llama-context / test-fusion) that
   the stitch kept alongside the fork's WIN32-guarded block with byte-identical
   definitions (plus fork-only test-kv-mean-center); duplicate targets made configure fail
   (CMP0002). Fork block kept as canonical (fork posture: guard covers all of them).

9. tests/CMakeLists.txt:308 - removed upstream's unconditional
   `llama_build(test-llama-archs.cpp)` duplicating the fork's guarded build at :257.

10. Verification: fresh configure /Volumes/tmp/rebranch-p2-ctest with
    GGML_CUDA=OFF LLAMA_BUILD_TESTS=ON now succeeds; ninja ggml llama test-kvq-* all
    link. ctest -R kvq: 6/10 passed (test-llama-kvq-eligibility 19 cases, test-kvq-attn,
    test-kvq-attn-n16, test-kvq-codec, test-kvq-f16tiles, test-kvq-autobits). The 4
    remaining (test-kvq-fidelity, test-kvq-store, test-kvq-autobits-e2e Not Run;
    test-kvq-quality-band Failed: fidelity binary missing) are ALL blocked exclusively by
    the pre-existing common/speculative.cpp fork-WIP build break = issue #134, NOT in
    P2 scope. test-kvq-f16tiles passes with its GPU cells self-skipped (no GPU backend
    in this tree). Main CPU gate build (/Volumes/tmp/rebranch-cpu-check, tests OFF)
    re-verified green after all edits.

