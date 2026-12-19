# Rebranch Rehearsal Report - P0 (2026-12-17)

Phase P0 of plans/upstream-rebranch. Throwaway evidence only; no refs moved, no tree changes
outside .scratch/ (and the disposable /tmp/rebranch-rehearsal clone). ASCII only.

## T0.1 Branch and drift audit

- HEAD at P0 start: 54d809b13a (plans/upstream-rebranch, 2026-12-16).
- Merge-base HEAD..ggml/master: d854d98bae ("cuda : use std::string instead of VLA for
  archName", 2026-10-26) - unchanged from authoring.
- Drift re-count at P0 start (after `git fetch ggml master`, tip e2dd959dea 2026-12-17):
  upstream ahead 1520, fork ahead 776. master.md floor was 1514/775: moved +6/+1 in ~1 day.
  Plan figures confirmed stale-by-design; P1 should re-count again at dispatch.
- Fork-side commits per hook region since d854d98bae (vs upstream-side count on same path):

  | path | fork commits | upstream commits | merge-tree verdict |
  |---|---|---|---|
  | ggml/src/ggml-cuda/fattn.cu | 19 | 21 | CONFLICT, 13 hunks (posmask dispatch gates inside upstream kernel-selection churn) |
  | ggml/src/ggml-cuda/fattn-tile.cuh | 2 | 8 | CONFLICT, 12 hunks (posmask predicate copy vs template/type_K/type_V/kv_rows/sparse reshaping) |
  | ggml/src/ggml-cuda/cp-async.cuh | 1 | 2 | CONFLICT, 1 hunk (kvq SIMT staging shim vs upstream NO_DEVICE_CODE guards) |
  | ggml/src/ggml-cuda/top-k.cu | 4 | 4 | AUTO-MERGED CLEAN, 0 conflicts (kvq score-topk untouched; predicted LOW, measured zero) |
  | ggml/src/ggml-cuda/ggml-cuda.cu | 57 | 61 | CONFLICT, 11 hunks (includes + op dispatch + supports_op; includes region moved upstream) |

- Fork-only file inventory: upstream ggml/master has ZERO same-path files for
  kvq-attn.cu/.cuh, kvq-attn-launch.cuh, kvq-attn-wmma.cuh, kvq-coarse-sm70.cu,
  fattn-posmask.cuh, fattn-posmask-launch.cuh, src/llama-kvq-{codec,pool,store}.*,
  src/llama-kvq-{autobits,params}.h, src/models/qwen35-looped.cpp/.h,
  tools/loopedqwen-convert/ (git ls-tree spot checks all 0). Review section claim verified.
- Entry-criteria deviation found: worktree NOT fully clean - one uncommitted source change,
  ggml/src/ggml-cuda/mmvf.cu (warp_reduce_sum -> warp_reduce_sum_flag + a widened
  is_multi_token_id BF16 constexpr gate, 2 insertions/3 deletions). Likely leftover from a
  prior 3090 session. P1 entry requires committing or stashing it (orchestrator decision;
  do not silently discard).

## T0.2 PrismML-Eng overlap check

Remote `upstream` = PrismML-Eng/llama.cpp, fetched 2026-12-17. `upstream/prism` HEAD
751851bfd6; `codex/upstream-perf-cuda` tip 7a209e7320 (2026-12-14, merged into prism).

Divergence: prism and ggml/master share merge-base d854d98bae - prism carries 483 commits
not on ggml/master and is missing all 1520 new upstream commits. So PrismML has NOT synced
upstream master since 2026-10-26; its "upstream sync" lanes (codex/upstream-perf-cuda et al)
merged upstream content UP TO the old base only.

Section-1 High/Medium commit presence:

| item | on ggml/master | on upstream/prism | on codex/upstream-perf-cuda |
|---|---|---|---|
| fe1563f36b (tile q4_0/q8_0 KV) | Y | N | N |
| 499cfcc9db (FA mask scan shared-mask) | Y | N | N |
| 9b2d8001a3 (sparse q8_0 FA decode) | Y | N | N |
| 786da85942 (mma ncols2 selection) | Y | N | N |
| 054a1babf3 (K/V read-order L2 rotate) | Y | N | N |
| 7ec7912a93 (MMQ stream-k col order) | Y | N | N |
| 4530d1c836 (MUL_MAT_ID expert contiguity) | Y | N | N |
| 1b6935b227 (flash_attn_ext_rows) | Y | N | N |

Verdict: zero overlap - every section-1 item is master-only; no duplicated cherry-pick work.
Merging ggml/master directly is correct; PrismML is NOT a merge source (as the review says).

Prism-only commits NOT on ggml/master worth a P4 "propose upstream" scan (SM_86-relevant
sample): PTQ1_0/pq2 multi-column mat-vec family (7fe02163fe, 33185d9f5f, fcb7c8c101,
d3cebbc41b, d328fde618, 15337ae0ff, 86f161ea62), GGML_CUDA_PREFILL_OPT arch defaults
(cea47a51e3, ed53b180a2), tiered KV cache --kv-vram-cells (26890e57ee, e1091cfd14,
f34c2cfea4 - note: overlaps in spirit with our kvq two-tier host tier), batched tensor copy
API (f53b886b1a), GDN cache-reuse fixes (cde85d1b9a, 96dd297380). Also relevant: prism
carries its own qwen35 looped/MTP line (706543b592, 62c418ccd7, c9f31bb2fa) - our HEAD
diverged from prism at 43f31f400c (2026-11-26); HEAD..prism = 110 commits, prism..HEAD = 403,
and NO kvq/posmask/looped-path commits exist on prism that our HEAD lacks (checked: empty log
on those path globs).

## T0.3 Conflict inventory + rehearsal

`git merge-tree --write-tree HEAD ggml/master`: 114 conflicted paths.
Throwaway clone /tmp/rebranch-rehearsal, `git merge --no-commit ggml/master`:
113 UU + 1 AA (identical 114-file set, diff empty vs merge-tree). Merge-tree was accurate on
file granularity; hunk-level detail only visible in the real merge (~327 hunks total).

Classification (hunk counts in parens):

(a) Hook-region - P1 manual resolution, C-R3 log each:
- fattn.cu (13): fork's type_KV single-param template + posmask/volta gates vs upstream
  type_K+type_V split, sparse-kv `rows[]`, kv_rows, get_ncols2 refactor.
- fattn-tile.cuh (12): GGML_CUDA_FATTN_TILE_CONFIG_CASE gained F16/F16 type params upstream;
  fork's 320/256 extra configs + kpos posmask predicate copy vs upstream bias_indexed +
  use_sparse + use_kv_rows template args.
- cp-async.cuh (1): fork's cp_async_commit_group SIMT-staging variant (no NO_DEVICE_CODE,
  documented shim) vs upstream stricter guards + new cp_async_wait_group<n>.
- ggml-cuda.cu (11): include block moved upstream (6b6061a687/ca230f755e); kvq dispatch cases
  (line ~3271) and supports_op cases (~9125) ride inside upstream dispatch-area churn.
- top-k.cu: 0 conflicts - resolution stub "auto, nothing to do".

(b) Core op/type enum semantics (the CA-35 predicted class, CONFIRMED):
- ggml.h / ggml.c / ggml-rpc.h / ggml-common.h / ggml-backend*.cpp: upstream added
  GGML_OP_SLEEP + GGML_OP_SIGMOID_BACK (COUNT 101) vs fork's KVQ_ATTN + KVQ_FIT (COUNT 105);
  upstream adopted GGML_TYPE_PTQ1_0=143 (#29672, the Prism ternary) and Q1_0=41/Q2_0=42/
  F8_E4M3=43, fork carries PQ2_0=142/PTQ1_0=143/PQ1_0=144/PQ2_0M=145 (COUNT 146) + FTYPE
  collisions. P1 recipe: take upstream op list, append KVQ_ATTN/KVQ_FIT (COUNT 101 -> 103),
  fix both static_assert sites; take upstream type enum, re-slot pq1_0/pq2_0m after PTQ1_0,
  reconcile FTYPE_MOSTLY values; dedupe block_ptq1_0 typedef in ggml-common.h.

(c) Fork-diverged perf files, kvq-neutral, manual but mechanical-per-hunk:
- fattn-mma-f16.cuh (28, biggest single file: fork prefill-f16 conversion + sm_70 fixes +
  054a1babf3-style rotation already in fork vs upstream ncols2 refactor),
  fattn-vec.cuh (7), fattn-common.cuh (5), common.cuh (2), mmvq.cu (13), mmq.cu (7),
  mmq.cuh (9), mmq-config-*.cuh (2), quantize.cu/.cuh (9), norm.cu/.cuh (7), mmvf.cuh (1),
  rope.cu (4), scale.cu (1), ssm-conv.cuh (1), concat.cu (1), fwht.cu (2),
  moe-weighted-reduction.cu (5), gated_delta_net* (18 across .cu/.cuh),
  plus backend ports: ggml-vulkan.cpp (10) + shaders (7), ggml-sycl.cpp (10) + files (8),
  ggml-metal (11), ggml-cpu (19), ggml-hip/musa/vulkan CMake (3).

(d) Mechanical / policy (take-ours or take-theirs, low risk):
- cmake: ggml/cmake/common.cmake (function rename ggml_cuda_fattn_vec_instances ->
  ggml_cuda_fattn_instances; keep upstream name, add pq2_0m to FA_TYPES),
  ggml/CMakeLists.txt GGML_CUDA_FA_QUANTS default (union: upstream f8_e4m3 pair + fork
  q4_0-pq2_0m/pq2_0m-pq2_0m pairs), tests/CMakeLists.txt, ggml-{musa,vulkan,hip}/CMakeLists,
  scripts/ui-assets.cmake.
- non-source: .github (4), AGENTS.md/CONTRIBUTING.md/README.md, docs/speculative.md,
  gguf-py (constants.py 5 + pyproject), common/{arg,common,common.h,json-schema,parsers} (10),
  include/llama.h (2), src llama-* graph/context/kv-cache/arch/model files (fork MTP/GDN
  set_input(mctx) signature refactor vs upstream mctx refactor - ~60 hunks, judgment-light),
  tools/server (15), tools/llama-bench (1), tests (31).

### Probe build (throwaway clone, macOS host, NO CUDA toolkit available)

- CUDA configure impossible on this host (no nvcc/CUDA toolkit) - the plan's
  -DGGML_CUDA=ON build-reh step CANNOT run here. Substituted: CPU-only configure
  (-DGGML_CUDA=OFF -DLLAMA_DSPARK_MARKOV_CUDA=OFF -DLLAMA_DSPARK_MARKOV_BLAS=OFF) after
  probe-resolving 3 cmake conflicts (common.cmake function rename, ggml/CMakeLists FA_QUANTS
  union, tests/CMakeLists take-upstream). Configure: SUCCESS ("Generating done").
- Note: LLAMA_DSPARK_MARKOV_CUDA requires GGML_CUDA - a new hard coupling the merge must
  respect; on the 3090 lane it is fine, but any CPU-only CI cell post-merge must also pass
  -DLLAMA_DSPARK_MARKOV_CUDA=OFF.
- CPU probe build of llama-cli: FAILED, ~43 errors, ALL in the predicted semantic classes:
  1. GGML_OP enum (undeclared GGML_OP_KVQ_ATTN/KVQ_FIT after taking upstream side in probe;
     static_assert COUNT mismatch; ggml-backend-meta.cpp duplicate-case GGML_KVQ_ATTN=1 vs
     GGML_OP_DUP) - fix per (b) recipe; P2/P3 gate via kvq ctest.
  2. GGML_TYPE enum (PQ1_0/PQ2_0/PQ2_0M undeclared on upstream side; duplicate case
     GGML_TYPE_PTQ1_0 in ggml-quants.c; block_ptq1_0 typedef redefinition in ggml-common.h).
  3. ggml-backend.cpp sched-region redefinitions / conflict markers (upstream sched refactor
     vs fork GDN-replay hooks) - needs a real manual pass, not mechanical.
  4. ggml.c kvq/posmask validate call sites reference helpers the probe resolution dropped -
     re-added by the (b) recipe in P1.
- No UNPREDICTED breakage class appeared beyond (b)+(3); CA-35's known classes were exactly
  the ones that fired. GGML_MAX_SRC: kvq attn uses 12 src slots; upstream did not shrink
  GGML_MAX_SRC (verified upstream ggml.h still 16) - no risk.

## Resolution stubs for P1 (C-R3 seed)

| file | decision | why |
|---|---|---|
| fattn.cu | manual: adopt upstream type_K/type_V template split; re-add posmask visibility/dispatch gates + volta ncols<32 tile decline as extra constexpr branches | upstream reshaped dispatch; posmask gates are additive predicates |
| fattn-tile.cuh | manual: adopt upstream typed config cases; re-add fork 320/256 configs as F16/F16 instances; port kpos predicate into upstream bias_indexed/mask branch shape | keeps both instance sets buildable |
| cp-async.cuh | ours: keep fork SIMT-staging commit_group shim; add upstream cp_async_wait_group<n> guarded variant | shim documented under CA-8; upstream guard shape preserved |
| top-k.cu | auto (clean) | zero conflicts |
| ggml-cuda.cu | manual: union include sets (upstream layout) + keep kvq dispatch/supports_op cases at upstream's reshaped anchors | C-R2 |
| ggml.h/ggml.c/ggml-rpc.h | recipe (b): upstream ops + append KVQ_ATTN/KVQ_FIT, COUNT 101->103, fix static_asserts; upstream types + re-slot pq1_0/pq2_0m after PTQ1_0 | avoids breaking upstream-adjacent code |
| ggml-common.h | dedupe block_ptq1_0 (identical intent, take one typedef) | fork and upstream both carry it |
| ggml-backend.cpp | manual pass on sched region | semantic, not mechanical |
| cmake files | as in class (d) above | mechanical |
| everything else | per class (c)/(d): upstream side then re-apply fork deltas per file | fork deltas are PerfML-private perf changes, kvq-neutral |

Estimated manual-resolution count for the P1 brief: 4 hook files + ~6 enum/core files +
ggml-backend.cpp sched region + ~35 fork-diverged perf/backend files resolved
hunk-by-hunk (mostly taking upstream shape and re-applying small fork deltas);
~60 files are pure take-theirs/take-ours.

## Disposition

- Report archived here per exit criteria; throwaway clone left at /tmp/rebranch-rehearsal
  (disposable; rm -rf when convenient - it holds the probe-resolved merge state if P1 wants
  to inspect hunk detail).
- Exit criteria: drift re-count DONE; overlap table DONE (no dup work); merge-tree + real
  merge report DONE (this file); resolution stubs DONE; rehearsal build configured clean on
  CPU (CUDA build impossible on this host - enumerated, owner: P1/P3 on the 3090 lane).
