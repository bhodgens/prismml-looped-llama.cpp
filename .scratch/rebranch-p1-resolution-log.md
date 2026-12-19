# P1 Resolution Log (C-R3) - rebranch/merge-1

Merge of ggml/master e2dd959dea into looped-qwen35 6f20a5451e (merge-base d854d98bae).
Branch rebranch/merge-1 created from looped-qwen35; merge left UNCOMMITTED for orchestrator review.
Date: 2026-12-17. Drift at merge: upstream +1520, fork +777. Conflicted paths: 114 (113 UU + 1 AA
src/models/dspark.cpp). All 114 resolved; index staged; no commit made (orchestrator commits per
dispatch protocol). ASCII only.

Decision vocabulary: UP = take upstream side; OURS = take fork side; BOTH = union; STITCH =
manual merge of both sides' logic in one region.

## Hook regions (p1-merge.md T1.1.2, C-R3 mandatory)

- ggml/src/ggml-cuda/fattn.cu (13 hunks) - STITCH. Adopted upstream type_K/type_V template split,
  get_ncols2 refactor, ncols2_max, indexed-bias early route, sparse row-converter clause, and the
  TILE alloc-size case. Re-planted fork posmask gates as an extra constexpr/dispatch predicate:
  volta ncols<32 tile decline inside switch_ncols1, posmask src[6] visibility gate + volta decline
  in get_best_fattn_kernel, batch-invariant vec early return, blck-size guard for PQ2_0/PQ2_0M,
  PQ2_0/PQ2_0M+F8_E4M3 in fattn_kv_type_supported, kv-native (Q4_0/Q8_0 in-place) case 128/256
  dispatches re-expressed as explicit type_K/type_V args on the upstream template. Why: posmask
  gates are additive predicates on upstream's reshaped dispatch; taking either side bare would
  silently drop posmask gating (ours) or the new tile quant-KV instances (upstream).
- ggml/src/ggml-cuda/fattn-tile.cuh (12) - STITCH. Adopted upstream typed CONFIG_CASE macro
  (F16/F16 params), bias_indexed/use_kv_rows/use_sparse kernel template, typed launch switch.
  Fork 320/256 configs re-added as F16/F16-typed instances; posmask predicate copy ported into
  upstream's iter shape as use_posmask template flag (kernel + iter), kpos/qpos/n_window params
  kept after fattn_bias_indexed bias, tile_hidden K-tile skip re-planted in all three loop
  branches, posmask prefill branch in switch_ncols2 re-wired to the typed kernel
  (use_posmask=true instantiation) and typed nthreads/nbatch_fa helpers. Why: keeps both
  instance sets buildable and posmask behavior identical; kvq 2-bit loader port is P2, not done here.
- ggml/src/ggml-cuda/cp-async.cuh (1) - BOTH. Kept fork SIMT-staging cp_async_commit_group shim
  (empty group under !CP_ASYNC_AVAILABLE, CA-8 documented) and added upstream cp_async_wait_group<n>
  with its NO_DEVICE_CODE guard shape. Why: shim is kvq-required; upstream guard shape preserved.
- ggml/src/ggml-cuda/ggml-cuda.cu (11) - STITCH. Union include set (fork extras mmvq.cuh,
  moe-reduce.cuh, moe-weighted-reduction.cuh, l2-hint.cuh kept alongside upstream layout); fork
  GDN/fusion node skips + virtual_rms kept ahead of upstream's internal-async join + guarded
  try_fuse; fork timing end_graph AND upstream async join(nullptr) both kept; upstream graph-reuse
  refactor taken; supports_op: fork GDN src[6] decline + KVQ_ATTN/KVQ_FIT cases kept, upstream
  CUSTOM/SLEEP cases added, PQ2_0M union'd into the type gate with upstream's BF16-src clause.
  KVQ_ATTN compute_forward dispatch case rides upstream's reshaped switch (verified at ~line 3265).
  Why: C-R2 (kvq/posmask routing identical) + gain upstream dispatch refactor.
- ggml/src/ggml-cuda/top-k.cu (0) - AUTO. Auto-merged clean at P0 and again here; kvq score-topk
  untouched, bitonic/radix only (CA-26d determinism contract intact). No manual action needed.

## Core op/type enum semantics (class (b), the CA-35 predicted class)

- ggml/include/ggml.h (4) - STITCH. Ops: upstream list (adds GGML_OP_SLEEP, GGML_OP_SIGMOID_BACK)
  then fork append-last GGML_OP_GATED_DELTA_NET_REPLAY, GGML_OP_KVQ_ATTN, GGML_OP_KVQ_FIT;
  GGML_OP_COUNT 101 -> 103; existing op numbers do not move (fork invariant). Types: upstream
  base (F8_E4M3=43 adopted, upstream PTQ1_0=143 kept) + fork re-slot PQ2_0=142, PQ1_0=144,
  PQ2_0M=145; GGML_TYPE_COUNT 144 -> 146. FTYPE: upstream F8_E4M3=29 + PTQ1_0=129 with fork's
  PQ2_0=128 / PQ1_0=130. Kept BOTH the upstream FA bias API (set_bias/bias_is_indexed) and the
  fork posmask API (set/get_posmask + GGML_FLASH_ATTN_EXT_N_WINDOW_PARAM_INDEX=5). Why: recipe
  (b) from the P0 report; avoids breaking upstream-adjacent code while preserving fork codecs.
- ggml/include/ggml-rpc.h (1) - UP + count. RPC_PROTO_MAJOR 8->12, PATCH 4->0 (fork patch 4 is
  obsolete: upstream reset the patch level with the major bump), static_assert COUNT 101 -> 103.
  Why: fork's 105 assumption died upstream; 103 = upstream 101 + 2 fork ops.
- ggml/src/ggml.c (6) - STITCH. OP_NAME/OP_SYMBOL tables: upstream SLEEP/SIGMOID_BACK then fork
  GATED_DELTA_NET_REPLAY/KVQ_ATTN/KVQ_FIT entries, both static_asserts COUNT 101 -> 103. ftype
  switch: fork PQ2_0/PTQ1_0/PQ1_0 cases kept (dropped duplicate PTQ1_0 line). FA region: upstream
  set_bias validation + deprecated shims AND fork posmask validate/set/get both kept (shared
  closing brace stitched). GDN region: fork ggml_gated_delta_net_rows + set_raw_gates + replay
  ctor kept; upstream ggml_gated_delta_net_ext/ggml_gated_delta_net impl-based wrappers added;
  duplicate PTQ1_0 type_traits entry (auto-merge artifact) removed - one canonical entry remains.
  Why: op count lockstep (CA-13) + fork ctor surface.
- ggml/src/ggml-common.h (1 + 1 dup) - BOTH/dedupe. Kept fork QI_PQ2_0/QR_PQ2_0; removed fork's
  duplicate block_ptq1_0 typedef (identical intent, upstream's canonical copy kept, one
  static_assert). Why: recipe (b); redefinition would break every TU including common.h.

## ggml-backend.cpp sched region (class (b) item 3 - genuine manual pass)

- ggml/src/ggml-backend.cpp (2) - STITCH. Kept fork ARC-LAB sync-trace block (set_cause/get_cause/
  trace_on/is_host_weight) ahead of upstream's new copy_input(sched, split, int input_id); the
  stale fork copy_input(sched, split, tensor*) body REPLACED by upstream's new body (split-input
  struct, prefetch early-return, fast_async_host_input) with the fork kvq callback_copy_early
  block re-planted after the fast-async early return (returns true now, matching upstream's bool
  ABI). compute_splits: upstream's requires_copy/ host_read_pending loop taken; fork's
  upload_host_input/n_uploads/sync_split_backend machinery deleted (superseded by upstream's
  fast_async_host_input path in copy_input). Why: upstream's sched-split-input refactor changes
  the input ABI; fork kvq early-callback is a host-weight hook that upstream's callback_copy
  already half-covers - early hook kept for CA-3, NULL short-circuit keeps default path intact.
- ggml/src/ggml-backend-meta.cpp (1) - BOTH. Fork GDN reshape special-case kept ahead of
  upstream's axis/stride logic in handle_view. Why: fork-only GDN state view shapes.

## CMake (class (d) + FA types)

- ggml/cmake/common.cmake (1) - UP + fork type. Upstream function name
  ggml_cuda_fattn_instances adopted (all callers renamed); FA_TYPES = upstream f8_e4m3 + fork
  pq2_0m. Why: upstream name is the call-graph owner; pq2_0m FA instance must keep compiling.
- ggml/CMakeLists.txt (1) - BOTH (union). GGML_CUDA_FA_QUANTS = upstream list + fork
  q4_0-pq2_0m / pq2_0m-pq2_0m pairs. Why: both instance sets must configure.
- tests/CMakeLists.txt (1) - OURS. Fork test fixtures (generate-models, speculative-model,
  kvq/looped suites) kept; upstream removed that block but fork tests depend on it. Why: fork
  ctest suites are C-R2/P3 gates.

## Fork-diverged perf files (class (c)) - OURS wholesale, per P0 stub
"fork deltas are PerfML-private perf changes, kvq-neutral": re-take fork side, defer upstream
re-tunes to P2/P3. Applied to: fattn-mma-f16.cuh (28 hunks - fork prefill-f16 conversion +
posmask + sm_70 fixes over upstream ncols2 refactor; upstream re-tune is P2/P3, do not improvise
in P1), fattn-vec.cuh (7 - STITCH: upstream typed kernel template adopted, posmask use_posmask
flag + kpos/qpos/n_window tail added, fork ABI wrappers deleted, posmask launcher re-wired to the
typed kernel, fattn-posmask.cuh typedef and launch args updated to upstream fattn_kernel_t +
posmask tail), fattn-common.cuh (5 - STITCH: upstream flash_attn_load_tile_impl/load_tile_dequant
structs + launch_fattn_mask_to_KV_max wrapper taken, fork vec_dot/dequantize helpers incl
pq2_0m + get_vec_dot_KQ/get_dequantize_V dispatchers kept; mask_to_KV_max kernel moved upstream
into fattn.cu, verified), fattn-posmask-launch.cuh + fattn-posmask.cuh (fork-only files, no
conflict, ABI updated to match upstream kernel signatures - C-R1 dependency),
mmq.cuh (9), mmq.cu (7), mmvq.cu (13), quantize.cu (7), quantize.cuh (2, BOTH),
mmq-config-cdna.cuh (1), mmq-config-gcn.cuh (1 - fork PQ1_0/PQ2_0/Q2_0 codec cases over upstream
tile retune), norm.cu (6, fork-side priority; upstream l2_clip additions in empty-ours hunks
taken), norm.cuh (1, BOTH), ssm-conv.cuh (1, BOTH), mmvf.cuh (1, BOTH), rope.cu (4, fork fused
rms_norm_mul_rope), scale.cu (1, UP launch refactor), concat.cu (1, UP flat kernel; fork
transpose kernel superseded), fwht.cu (2, UP restructure), moe-weighted-reduction.cu (5, fork
scale_table gather; upstream BF16 arm noted as P3 add-back candidate), gated_delta_net.cu (15,
fork replay machinery), gated-delta-net-mma.cu/.cuh (2/1, UP typed T-template API),
common.cuh (2: dup include block dropped, fork unroll/warp helpers kept over upstream section),
ggml-cuda.cu covered above.

## Backend ports (class (c) tail) - OURS
ggml-cpu (arch-fallback.h 7, quants.c/h 3, ggml-cpu.c 5, ggml-cpu.cpp 1, ops.cpp 1,
arch/x86/quants.c 1), ggml-metal (11), ggml-sycl (18), ggml-vulkan (17), ggml-hip/musa/vulkan
CMake (3), ggml-webgpu (1). Why: fork GDN_REPLAY/KVQ/pq-codec backend support vs upstream churn;
upstream-side changes here ride the fork files' feature set, semantic reconciliation belongs to
P2/P3 cells per backend.

## Mechanical / policy (class (d))
- UP: .github (4 files), AGENTS.md, CONTRIBUTING.md, README.md, docs/speculative.md,
  gguf-py (constants.py 5 + pyproject), scripts/ui-assets.cmake, tests/test-json-schema.cpp,
  test-llama-archs.cpp, test-quantize-fns.cpp, tools/llama-bench.
- OURS: common/ (arg, common, common.h, json-schema, qwen3-coder, speculative - fork MTP/looped
  CLI surface), include/llama.h, src/ llama-* (arch, batch, context, cparams, ext, grammar,
  graph, kv-cache, memory-recurrent, model-loader, model, quant - fork MTP/GDN
  set_input(mctx)-line engine over upstream mctx refactor, ~60 hunks judgment-light per P0),
  src/models/ (delta-net-base, dflash, dspark AA - fork file, qwen35, qwen35moe, models.h),
  tests/test-backend-ops.cpp, tools/server (server-common/context/task .cpp/.h).

## Verification performed on this host
- git ls-files -u == 0; all 114 paths staged; merge state intact (MERGE_HEAD e2dd959dea).
- Conflict-marker sweep over ggml/src common include tools tests scripts docs: CLEAN.
- NOT run: CUDA build (no toolkit on macOS host, matches P0), CPU cmake configure (user-declined
  during P1; orchestrator may re-run before commit), ctest smoke, identity gates (T1.2/T1.3 are
  GPU-host work - 3090 owner hold; belong to P1 build lane / P3 per plan).
- Risk flags for orchestrator review (from OURS-wholesale classes): upstream mmq/mmvq tile
  retunes and moe-weighted BF16 arm are deferred; upstream llama.cpp mctx refactor not adopted in
  src/ (fork engine line kept); CPU probe predicted ~43 errors if enums were mis-resolved - the
  (b) recipe above is applied exactly, but a CPU configure before commit is cheap insurance.
