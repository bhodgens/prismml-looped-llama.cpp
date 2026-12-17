# f16 resident-set tiles for kvq packed attention (issue #67 round 3) - report

Date: 2026-12-12. Branch `fix/kvq-f16tiles` (from looped-qwen35 @ 6b429ad45), changes UNCOMMITTED in the
primary checkout /Users/caimlas/git/prismml-looped-llama.cpp for parent review. Nothing pushed.

## Implementation summary (file:line)

1. Tile storage + write at publish (src/llama-kvq-store.h / .cpp):
   - New per-layer tensors `tk16`/`tv16` in `layer_tensors` (llama-kvq-store.h:91-97): shared f16 device
     tensors `tk16_all` [D, cap16, G, n_layers] (row-major K; the per-row V gain words ride tile row
     cap16) and `tv16_all` [cap16, D, G, n_layers] (dim-major V), allocated in `enable()` after
     buf_codes (llama-kvq-store.cpp:994-1033). Allocation failure logs one WARN line and leaves the
     tensors null - the packed resident scan stays (G9 degrade, never fatal).
   - `write_tile_rows()` (llama-kvq-store.cpp:1177-1223): dequant of the pinned mirror rows via the
     production `kvq_test_dequant_row`, then the tile write via the shared static helpers
     `kvq_test_write_tile_row` / `kvq_test_write_tile_gain` (llama-kvq-store.h:135-152) - the SAME
     code the CPU tests compile (no drift doctrine).
   - Call sites: the worker's mirror-write path after `write_mirror` (llama-kvq-store.cpp:384-396,
     fresh fetched rows), the sinks re-upload branch of the KIND_JOIN callback
     (llama-kvq-store.cpp:1742-1755, slots [0, n_sink)), and the tile upload rides `issue_base`
     right behind the rkv_h upload (llama-kvq-store.cpp:1239-1247). Eviction needs no tile action:
     the kernel's ridx gate (below) keeps forgotten slots dead until rewritten (llama-kvq-store.cpp:215).
   - Tile counters `stat_tile_rows`/`stat_tile_stale` in the residency stats line
     (llama-kvq-store.cpp:762-767).
2. Op plumbing (ggml):
   - GGML_MAX_SRC 10 -> 12 (ggml/include/ggml.h:224); new mode flag GGML_KVQ_F16_TILES = 0x200
     (ggml.h:636); ctor extended with tk16/tv16 slots 10/11 + both-or-neither asserts
     (ggml.h:639-662, ggml/src/ggml.c:6733-6804); graph validator checks the tile contract: flag
     pairing, F16 type, shapes [D, cap16 >= cap, G, S] vs rkv, contiguity (ggml.c:6889-6904).
   - CPU reference forward reads the slots but keeps the q8_0 rows as the oracle (ops.cpp:11890-11896):
     the tiles are an execution detail, the numeric contract is unchanged.
3. WMMA tile-reading kernel (ggml/src/ggml-cuda/kvq-attn-wmma.cu, NEW, HIP-only):
   - `kvq_resident_wmma` (kvq-attn-wmma.cu:96-232): replaces ONLY the resident scan
     (kvq_precise_m slot, same 256-row blocks, same po/pm/pz partial slots at part0 = n_cblk, so
     kvq_final and the whole shared op body are untouched). Per 16-row tile: chained L mma over
     D/16 dim chunks (A = K chunk fed transposed, B = f16 q staged in LDS, direct), online softmax
     with the probe's GLOBAL running max (U read: lane lc holds column c0+lc, 8 rows + the lane^16
     twin), V mma per dim chunk (A = V^T chunk from the dim-major tile via the same transposed
     feed, B = P direct) with the tile alpha folded into the carried fragment (kvq-attn-wmma.cu:189-207).
   - Row liveness gate: a tile row contributes iff 0 <= ridx[slot] < ncs (kvq-attn-wmma.cu:145-159) -
     identical semantics to the SIMT scan's row = -1 check; stale tile content of forgotten/empty
     slots never lands.
   - Feeds are the rev-2 probe's validated fill maps (element (lane L, elem f) = logical cell
     [8*(L/16)+f][L%16]; A transposed, B direct, D = A*B) - .scratch/wmma-r2-report.md.
   - Bodies compile only under GGML_USE_HIP && RDNA4 (KVQ_TILE_WMMA_AVAILABLE,
     kvq-attn-wmma.cu:26-29; the RDNA3 builtin is ifdef'd out per CA-12). CUDA compiles
     NO_DEVICE_CODE stubs; sm_70 and Ampere paths untouched.
4. Dispatch wiring (fallback built in):
   - kvq_args gains the tile pointers/strides (kvq-attn-launch.cuh:60-67); kvq_op_body populates
     them from src[10]/src[11] (kvq-attn-launch.cuh:1225-1238).
   - `kvq_launch_simt` takes an optional scan-kernel parameter
     (kvq-attn-launch.cuh:241-247 + kvq-coarse-sm70.cu:727-733): non-null && tiles attached swaps
     the resident block launch to the WMMA kernel (kvq-coarse-sm70.cu:762-776); coarse, tail,
     score, prep, merge, final all stay the proven SIMT kernels.
   - The launcher policy `kvq_launcher_tile_wmma` (kvq-attn-wmma.cu:236-249) is selected in
     `ggml_cuda_op_kvq_attn_sm70` only when the device is tile-ready AND dst->src[10] != nullptr
     (kvq-coarse-sm70.cu:927-950); every other call runs kvq_launcher_simt unchanged.
   - Gate: `kvq_attn_tile_wmma_ready_cc` (kvq-attn.cuh:31-40, HIP+RDNA4 only) AND the one-flag
     opt-in `KVQ_HIP_F16_TILES_PROVEN` - commented OFF at kvq-coarse-sm70.cu:916-919, exactly the
     GGML_HIP_KVQ_SIMT_PROVEN doctrine: flip one line after the GPU nmse cell goes green.
   - Store side: build_decode_graph attaches l.t.tk16/tv16 + the flag only in ring mode
     (llama-kvq-store.cpp:2116-2119); dense (no --kvq) never sees tiles. No behavior change on any
     device while the flag is off.
5. Tests:
   - tests/test-kvq-f16tiles.cpp (NEW, 3 cells): T20 tile-write correctness vs the fragment map
     (K row-major + V dim-major + gain words, 2048 cells each, 0 mismatches); T21 WMMA feed
     emulation vs plain dot (nmse 0.000e+00 both stages, wrong-map control nonzero); T22 tile-call
     vs tile-free call BITWISE identity on the CPU backend + dense ctor identity
     (nmse 0, memcmp 0). Registered in tests/CMakeLists.txt:602-609 as `test-kvq-f16tiles` (LABEL kvq).
   - Call sites of the widened ctor updated: tests/kvq-attn-problem.h (kvq_build_node with optional
     tiles, kvq-attn-problem.h:129-186; P.tk16/P.tv16 fixture fields :57-61; upload :325-329),
     tests/test-kvq-codec.cpp (4 call sites).

## Memory accounting

Per (layer, head): K tile D x cap16 x 2 B + V tile cap16 x D x 2 B = 2 x cap16 x D x 2 B.
Ship shape (D=256, cap16 = cap_tot + 1 = 4101 + 1 = 4102 rows, G=4, 16 layers):
2 x 4102 x 256 x 2 B x 4 x 16 = 256.6 MiB total device (128.2 MiB tk16 + 128.2 MiB tv16),
fixed - does not grow with context depth. The gain words ride tk16 row 4101 (one 512 B row per
head, already counted). This is the .scratch/predecode-cost.md resident-set-only verdict
(whole-chunk tiling = 2.50 GiB, rejected there, not implemented). Note the buffer is allocated
per stream slice in the store as ONE shared tensor pair across layers (indexed by l.li), so the
footprint is the 256 MiB above regardless of n_seq for the ship S=1 config; the tensors are
allocated only when enable() succeeds (G9 ladder intact).

## Proof lines

- CPU build (Mac): `cmake --build .scratch/build-merge -j 10` -> `[100%] Built target llama-app`, 0 errors.
- `ctest -R kvq` in .scratch/build-merge: 8 tests, 7 pass, 1 fail:
  - PASS: test-kvq-attn, test-kvq-attn-n16, test-kvq-store, test-kvq-codec, test-kvq-fidelity,
    test-llama-kvq-eligibility, test-kvq-f16tiles (the new suite; its own line:
    `T20 ... mismatches: K 0/2048, V 0/2048, gains 0/8` / `T21 ... nmse 0.000e+00` /
    `T22 ... bitwise 1` / `OK`).
  - FAIL: test-kvq-quality-band - PRE-EXISTING on looped-qwen35, NOT mine: the test greps for
    `defaults: C5b 0.005 / 0.98` in test-kvq-fidelity's --compare usage, but commit 744bb12e6
    (merged in 6f38c218f, the branch point of this work) deliberately REPLACED the C5b defaults
    with required-args semantics ("a bare --compare must never print a vacuous PASS"), so the
    band gate (177213ad7, written against the older tool) now mismatches the newer harness.
    Verify: `git show 94d4c32b4:tests/test-kvq-fidelity.cpp | grep "defaults: C5b"` (present) vs
    `git show 744bb12e6:...` (absent). Needs a one-line harness/test reconciliation by whoever
    owns the band gate - out of scope here; untouched by this branch.
- HIP compile proof (borg, compile-only - GPU busy with step-9, no GPU cell run per the task):
  - Standalone: `hipcc --offload-arch=gfx1201 -O1 ... -c kvq-attn-wmma.cu` -> rc 0, object
    /tmp/kvq-attn-wmma-test.o (first pass found a leftover `kvq_tile_feed_a2` reference; fixed,
    see Discovered issues).
  - Full link: `hipcc ... kvq-attn-wmma.cu wmma_main.cpp -o /tmp/wmma8 -fgpu-rdc --hip-link` -> rc 0,
    binary carries `hipv4-amdgcn-amd-amdhsa--gfx1201` code objects (4x in the fatbin).
  - Live-body proof: the preprocessed TU (`-E`) contains
    `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` at line 118128 and the
    `__global__ ... kvq_resident_wmma` definition at 118167 - the device body is compiled for
    gfx1201, not stubbed.

## e2e GPU cell (parent follow-up - precise recipe)

1. Land: parent reviews this tree, commits on fix/kvq-f16tiles, pushes to the kvq-fix-eval bare;
   kvq-fix-eval-clone on borg fetches (the clone is at a64fcf0a8 on main; the parent will update).
2. Enable the gate: in ggml/src/ggml-cuda/kvq-coarse-sm70.cu:917 uncomment
   `// #define KVQ_HIP_F16_TILES_PROVEN` (one line; gate chain kvq_attn_tile_wmma_ready_cc ->
   ggml_cuda_kvq_tile_wmma_enabled -> op dispatch). Rebuild the HIP tree (build-hip-step9).
3. Correctness cell (before any timing): run tests/test-kvq-attn on borg with
   KVQ_DEVICE_NAME=the R9700 - the tile cells run the WMMA resident scan vs the CPU oracle.
   Gate: nmse <= 2e-5 per cell (the test-kvq-attn GPU bar), plus the bitwise-repeat and
   shuffled-page cells unchanged (they exercise the packed path that this change does not touch).
   Then an e2e cell: qwen35-looped with --kvq at >= 8192 tokens so publish + prefetch have run
   (activation proof per the skill: grep `kvq: store enabled` AND `published N chunk(s)` AND the
   new `kvq f16 tiles:` line), verify tokens stay on the C5b band at one shallow and one deep
   checkpoint (e.g. 32K) vs the packed path without tiles.
4. Timing cell (only when rocm-smi --showuse < 20% - every wmma-r2 number was taken at 95-100%
   contention): repeat the rev-2 probe shape with the SIMT resident scan (packed q8_0 decode)
   vs kvq_resident_wmma (f16 tile loads) at the ship shape (D=256, cap 4096+4, 48 cols), 25 reps,
   hipEvent split like kvq_launch_simt's KVQ_SIMT_TIMING. GO bar: the resident launch
   (kvq_precise_m slot) >= 2x faster per launch AND end-to-end predicted_per_token_ms improves
   measurably at 100K+ context (the coarse scan, NOT touched this round, stays SIMT-packed; the
   round-3 win is confined to the resident/tail split). Report absolute us/launch AND the ratio;
   the probe's 0.63-0.75x fill-bound result is the baseline to beat - the hypothesis under test
   is that removing the per-lane 2-bit decode from the resident scan unlocks the mma there.
5. If green: keep the flag defined (or wire it to a cparam), commit the flip as its own commit.

## Discovered issues

1. My first publish/join tile-write plan used `l.fetch.front().st` as the stream of
   write_tile_rows; fine for the ship S=1 prefetch shape (the plan is per-layer, streams share
   slots), but a multi-sequence prefetched ubatch would need per-(slot, stream) tile slices.
   The tile tensors are shared across layers and indexed by l.li only; S>1 tiles are a TODO
   (the ship config is S=1, G4 documented).
2. The WMMA tile kernel stages the f16 q per block (sQ16, 16*D halves/warp = 8 KiB/warp = 32 KiB
   LDS at D=256) on top of the P tile and alpha arrays; at D=256 that is ~34 KiB - under the 64 KiB
   RDNA cap but worth watching if the tile ever grows (cap16 rows stream, they are not staged).
3. The rev-2 probe's QS=32768 overflow trap (global running max) is implemented, but the tile
   path computes logits = (K.q)*scale2 directly in f32 with no f16 qt scaling - the tile values
   ARE the decoded f16s, so the logit magnitude differs from the packed path's power-of-2-scaled
   fragments. The e2e correctness cell (step 3 above) is the gate that this does not shift the
   softmax numerics past 2e-5; the CPU T22 identity cannot see it (CPU ignores tiles).
4. test-kvq-quality-band was ALREADY failing on the pristine branch point (see Proof lines) -
   the band gate's grep expects the C5b defaults string that 744bb12e6 replaced with
   required-args + a `-1.0` sentinel. Not caused by and not fixed in this branch; a parent
   decision is needed on which side is canonical (the harness commit message says the
   required-args behavior is deliberate: gh #75 "no vacuous PASS").
5. `ggml_kvq_attn`'s SCORE/SCORE_TOPK ctor (ggml_kvq_score_topk) was NOT widened - the tile path
   is ATTN-only this round (score reads packed codes of the whole coarse region; tiling those is
   the rejected whole-chunk form). SCORE_TOPK keeps its 10-src layout; the validator's reserved
   slot check still passes for it.
6. The tests/test-kvq-f16tiles T20 fixture initially memcpy'd 4-byte floats into 2-byte
   ggml_fp16_t slots (corrupting the rows, 465 fake mismatches); fixed to ggml_fp32_to_fp16.
   Recorded because it is exactly the self-consistent-wrong-fixture trap the skill warns about.

## Files changed

- ggml/include/ggml.h (GGML_MAX_SRC 12, GGML_KVQ_F16_TILES, ctor)
- ggml/src/ggml.c (ctor slots 10/11, validator)
- ggml/src/ggml-cpu/ops.cpp (oracle note)
- ggml/src/ggml-cuda/kvq-attn.cuh (tile gate + seam decl)
- ggml/src/ggml-cuda/kvq-attn-launch.cuh (args fields, kvq_res_scan alias, scan parameter, op body tile population)
- ggml/src/ggml-cuda/kvq-coarse-sm70.cu (launch seam, dispatch selection, flag + supported arm)
- ggml/src/ggml-cuda/kvq-attn-wmma.cu (NEW: the WMMA tile kernel + launcher policy)
- src/llama-kvq-store.h (layer_tensors tk16/tv16, tile helpers, private tile state, decl)
- src/llama-kvq-store.cpp (tile alloc in enable, write_tile_rows + call sites, issue_base upload, stats)
- tests/test-kvq-f16tiles.cpp (NEW), tests/CMakeLists.txt, tests/kvq-attn-problem.h, tests/test-kvq-codec.cpp
