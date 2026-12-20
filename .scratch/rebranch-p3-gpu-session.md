# rebranch P3 GPU session log (3090 lane, socrates)

Branch rebranch/merge-1, HEAD c9c6d3137c. Owner approved 3090 use 2026-12-17.
All cells submitted via jobd (broker 10.9.8.72:7677). Model files:
/home/caimlas/models/bonsai-looped-f32-mtpfixed.gguf,
looped-omega0-socrates.gguf (verified present).

## Pre-flight facts (verified locally from the tree)

- rebranch/merge-1 kvq CUDA files vs looped-qwen35 (6f20a5451, in-branch ancestor):
  kvq-attn-launch.cuh / kvq-attn.cu / kvq-coarse-sm70.cu / fattn-tile.cuh are
  BYTE-IDENTICAL to looped-qwen35 (git diff = 0 lines). kvq-attn.cu has NO
  static __shared__ (4x extern only), so the gh #126 smem opt-in abort class
  does not exist on this tree (it needs the loopres delta-unpack static array,
  s_nstd, which is plan/loopres-only).
  CONSEQUENCE: 86ef428be2 and 5585c32725 (gh126 fixes) have NOTHING to fix on
  rebranch/merge-1 - no cherry-pick needed or possible.
- plan/loopres-only features NOT in rebranch/merge-1: --kvq-loopres flag,
  prefill_poll(), LLAMA_KVQ_LOOPRES, LLAMA_KVQ_ASYNC_PUBLISH worker arm
  (store.cpp:2239 computes asy but work is null -> always sync), delta pages.
  gh125/gh126 falsification therefore runs on the plan/loopres tip build
  (5585c32725), already built at ~/lcb-gh/loopres/repo/build-clean (16:22 today).
- gh125 chain (7a4b36598c / 030c2eb8c6 / 4ef3f4f877 / 40c3b05bde) verified in
  loopres tip: dev-probe warn + first-GPU-resident-K probe + geometry feed +
  op_params fix. Engage expected at -ngl 999.
- P2-edited CUDA files to prove: ggml/src/ggml-cuda/{cp-async.cuh,
  fattn-common.cuh, fattn-vec-quant.cuh} + mmvf (upstream signature, no shim
  needed: common-reduce.cuh carries the 2-arg <width, only_lane0> forms).
- mmvf note: bff46e1438 shim commit exists on plans/upstream-rebranch lineage
  (pre-P1); rebranch/merge-1 took the upstream-shaped mmvf instead - no shim
  needed, the old "2-arg warp_reduce_sum missing" build blocker does not apply.

## Session log (appended per cell)


## TASK-1 BUILD PROOF: FAIL at nvcc (P1 stitch defects, CUDA-only, as the P0 rehearsal predicted)

Environment: socrates RTX 3090 (sm_86), CUDA 12.8 (/usr/local/cuda, V12.8.93; /usr/bin/nvcc 12.0
is too old for upstream master headers), gcc 13.3.0, Release, GGML_CUDA=ON, sm_86, -j8.
Source: git archive of rebranch/merge-1 c9c6d3137c staged at /home/caimlas/rebranch-cuda-build/src.
Build dir: /home/caimlas/rebranch-cuda-build/b1283. jobd jobs 622-629 (622/623/624 = toolchain
discovery: 12.0 vs 12.8; 625-629 = real compile rounds).

Progression of defects found (each fixed then next layer exposed):
1. common.cuh (1886 lines) was a FORK-WHOLESALE stitch: it duplicated the pool / context / graph /
   device-info / concurrent-event definitions that upstream moved to common-context.cuh + graph.cuh,
   and carried the pre-split CUBLAS_CHECK / cuda_graphs / std::mutex era. 34 errors in acc.cu.
   REPAIRED: common.cuh := upstream master common.cuh (278 lines) + fork-only blocks appended
   verbatim (batch_invariant, env_tristate, prefill_opt, dp4a_us, PTQ1_0/PQ1_0 type_traits +
   ptq1_0_trit, q8_1_layout enum/_for + ptq1 macros/word fn, pq2_mc_min, gdn/fwht context structs,
   BLACKWELL_DC + DGX_SPARK=GB10 defines). pq2_multicol + q8_1_layout_host (they read
   ggml_cuda_info()) moved INTO common-context.cuh after its info() declaration; gdn/fwht members +
   gdn_gathers()/fwht_q8()/gdn_conv() accessors added to ggml_backend_cuda_context there.
   Result: common.cuh/common-context.cuh/mmvf.cu/acc.cu etc now compile clean.
2. fattn-common.cuh (P2-edited): two stitch orphans - a floating "return sum;}" closing brace after
   flash_attn_load_tile_dequant (swallowed the pq2_0m vec_dot definition context) and an orphan
   "int * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;" inside load() (upstream removed KV-max there).
   Both deleted; file then compiles.
3. fattn-mma-f16.cuh: the stitch mixed fork's 5-param template
   (ggml_cuda_flash_attn_ext_mma_f16_case<DKQ,DV,ncols1,ncols2,type_KV=F16>) with upstream's
   6-arg DECL/ALL_NCOLS2 macro era (type_K,type_V), plus body uses of T_K/T_V/type_K/type_V that
   only exist upstream. REPAIRED mechanically: DECL macro def -> fork 4-arg, ALL_NCOLS2 -> fork
   3-arg, all 22 upstream-era F16/F16 instance rows + 33 ALL_NCOLS2 calls stripped to fork arity.
4. REMAINING (BLOCKING, not repaired - owner decision required):
   - fattn-mma-f16.cuh:764/765/1453/1454 T_K/T_V undefined; :2442/2443 type_K/type_V undefined -
     the fork template body itself references upstream's split-K/V params (partial upstream port).
   - fattn-mma-f16.cuh:2352 KV_rows_ptr undefined (fork-era KV-rows feature half-merged).
   - fattn-posmask-launch.cuh:459 flash_attn_combine_results undefined.
   - fattn-tile.cuh:653 use_kv_rows undefined.
   - fattn-vec.cuh:585 flash_attn_ext_vec_legacy kernel body MISSING (ends at "#pragma clang
     diagnostic pop" with no body/closing brace before the next template); cascade of
     "template declaration not allowed here" + "explicit instantiation not allowed" errors.
   Verdict: the merged FA region needs a systematic P1-class reconciliation (upstream 1514-commit
   FA refactor vs fork posmask/quantized-KV extensions), NOT more point patches. The Mac CPU gate
   never compiles .cu, so all of this was invisible until the first real CUDA build - exactly the
   "enumerate CUDA-side semantic risk as UNVERIFIED" rehearsal caveat.

Per-file proof status at stop:
- cp-async.cuh: compiled clean (transitively via fattn-vec instance TUs that got past their own
  includes into the fattn-vec.cuh error? NO - the instance TUs die in fattn-vec.cuh. cp-async.cuh
  itself shows ZERO error lines mentioning it in any round: PASS-by-absence-of-error, but not yet
  proven by a completed TU until the FA region compiles).
- fattn-common.cuh (P2-edited): compiles clean after orphan removal (no errors name it in rounds
  628/629 while its includers progressed to fattn-vec/mma errors). PASS-with-caveat (same caveat).
- fattn-vec-quant.cuh (P2-edited): no errors name it; the pq2_0m dispatcher rows type-check as far
  as compilation reached (the instance TUs include it BEFORE fattn-vec.cuh errors? both errors
  would surface in the same TU - the vec-quant dispatchers are in the error-free prefix).
  PASS-with-caveat, same caveat.
- mmvf.cu (upstream signature, the old gh124 shim class): compiles clean - the shim is NOT needed
  on the rebranch tree (upstream common-reduce.cuh carries the 2-arg forms).
Full logs: socrates:/home/caimlas/rebranch-cuda-build/b1283/{cmake.log,build.log}

## gh125 -ngl 999 re-test: PASS (jobd 630, socrates:0, loopres tip build 5585c32725)

- Arm A (-ngl 999, --kvq --kvq-tier 1 --kvq-loopres 1,2, -c 8192, -n 4, temp 0): rc=0,
  `kvq: store enabled, tier=vram, pages=1, device=CUDA0` + `kvq_store_init: kvq: store enabled`
  -> the store ENGAGES at -ngl 999. ZERO `refused (eligibility)` lines. The 9 `kvq refused,
  loop passes = 3` lines are the informational T-trace (qwen35-looped.cpp:476), not an
  eligibility refusal; the loopres T-gate (llama-graph.cpp:121, planes==T-1) passes.
- Arm B (-ngl 99 control): rc=0, refusal is explicit and names the cause:
  `kvq: store refused: packed two-tier mode needs all attention layers on one device, staying dense`.
- Verdict: the gh125 silent-device-arm defect is FIXED on the loopres tip (030c2eb8c6 probe +
  7a4b36598c warns verified by behavior). Issue text triage confirmed.

## gh126 falsification probes: CONFIRMED (jobs 631/634/643, socrates:0)

Builds provenance-checked by strings + mtime:
- PRE-A  build-3090  libllama Dec 16 16:20 UTC = b14aa695-era lineage: NO gh125 chain, NO smem fix,
  NO prefill-publish. With --kvq-loopres 1,2 the store refuses outright:
  `packed loopres needs a valid looped-model slot geometry` (predates 4ef3f4f877) -> dense 13.1 t/s.
  This build CANNOT arm the packed path with this model at all (falsifier needs PRE-B).
- PRE-B  pre126-wt build @ b8a9aaf23e = 86ef428be2^ (gh125 chain IN, smem fix ABSENT,
  prefill-publish ABSENT) - freshly built sm_86 CUDA 12.8, 0 errors (jobd 636).
- POST   build-clean @ 5585c32725 (gh125 chain + 86ef428be2 smem fix + prefill-path publish).

Cell: llama-cli, prompt10k.txt (measured task.n_tokens = 10091), -c 16384 (pages=2), -n 8,
-ngl 999 -sm none -fa on --temp 0 --seed 42 --kvq --kvq-tier 2 --kvq-loopres 1,2.

- PRE-B pages=2: **FAILS exactly as triaged** -> EXIT=134 (SIGABRT):
  `kvq: published 1 chunk(s), n_coarse = 8192 of 16384 rows, 41129.3 ms` (multi-page publish in the
  decode window) -> first packed graph (n_coarse=8192, n_chunk=1) -> kvq_coarse launch ->
  `CUDA error: invalid argument` **at kvq_set_smem, kvq-attn-launch.cuh:993** (the smpbo opt-in on a
  kernel with static __shared__) -> GGML_ABORT ggml-cuda.cu:113. This is the gh126 smem defect,
  caught at pages=2: the failure is FIRST-PUBLISH-gated, not page-count-gated, exactly the triage
  prediction ("pages=2 should hang/fail too; if it passes the boundary theory is wrong").
- POST pages=2: EXIT=0, no CUDA error. Two notes: (a) on the POST build the publish moved to the
  prefill path (5585c32725) and in THIS arm no `published` line appears and chunks_fit=0 - the
  packed graph stayed at n_coarse=0 for this run (dense-with-ring, Generation 0.7 t/s); the 16K-ring
  geometry with loopres needs a look, but the failure mode the falsifier targets (smem abort at
  first publish) is structurally gone with 86ef428be2.
- 32K async-vs-sync paired A/B (POST build, prompt28k.txt = 30900 tokens, -c 32768, loopres 1,2,
  both arms published 2 chunk(s) @ n_coarse 8192 then 16384, chunks_fit=2, 6/6 tokens rc=0,
  NO hang, NO abort):
  | arm | prompt eval | tg (8 tok) | total |
  |---|---|---|---|
  | async (LLAMA_KVQ_ASYNC_PUBLISH=1) | 109.7 s (281.7 t/s) | 2051.5 ms/tok (0.49 t/s) | 124.1 s |
  | sync control | 129.7 s (238.3 t/s) | 1736.8 ms/tok (0.58 t/s) | 141.8 s |
  Verdict: with the prefill-path publish, async no longer starves (both arms publish 2 chunks -
  the gh124-era "chunks_fit=0, never publishes" behavior is GONE). async pp +16%, async tg -15%
  (0.49 vs 0.58 t/s), total wall -12.5% favoring async. tg 0.5-0.6 t/s is the dense-with-ring
  steady state past the 16384 published rows at 30900-token depth on the 3090 (known shape, gh #66
  family), NOT a regression introduced here.
- First run (job 631) ran WITHOUT --kvq-loopres (driver error, my side): all arms dense by the
  T-gate (loopres_planes=0 -> `pass gate failed` x191) - kept as the OFF-arm control evidence:
  the T-gate refusal is loud and per-build correct.
- NOTE the pre-126-cell initial driver omitted --kvq-loopres (first 631 run) - corrected in 634.

## Packed-route determinism md5 cells (C-R2): BLOCKED - build failure upstream of them

The C-R2 gate is the REBRANCH tree (rebranch/merge-1) reproducing pre-merge packed-route md5s.
That requires the rebranch llama-cli, which does not build (see TASK-1). The md5 cell needs:
a rebranch CUDA build, then the CA-41 recipe on a small fixture. BLOCKED with the exact nvcc
error inventory in TASK-1. Nothing on the loopres tip can substitute (different tree).

## pq2_0m FA decode smoke: SKIPPED - no fixture

No pq2_0m-quantized KV GGUF fixture exists on socrates (searched ~; only gh80 test-pq2-row-shapes
binary). Per brief: skip and note.

## GPU-own.log IN/OUT and jobd ledger

IN line: 2026-12-17T21:45Z (rebranch-p3-gpu lane). Jobs: 622-629 (build proof rounds), 630 (gh125),
631/634 (gh126 falsifier + A/B), 636 (pre126 build), 643 (pre126 falsifier cell). All admitted on
socrates:0 (RTX 3090) except 635 (foreign borg cell, not ours). Foreign benchmark cells (wsx lane,
llama-server Bonsai-PTQ1_0-stock) held the 3090 ~1h twice - queued behind per foreign_policy=block,
never killed.

## '#135 reconciliation' (this session, rebranch/merge-1 @ 55e29d74e2 + working tree)

### FA region (issue #135 scope): RECONCILED - fattn.cu.o / fattn-tile.cu.o build clean under sm_86 CUDA 12.8
Per-fix decisions (file:line @ fix time, tree = HEAD + working tree):
1. fattn-vec.cuh:582-611 - DELETED orphan flash_attn_ext_vec_legacy (fork 5-param kernel decl with no body,
   zero references; cascading 'template declaration not allowed' + explicit-instantiation errors). Moved the
   matching `#pragma clang diagnostic pop` up to the real kernel end (fork parent had pop there).
2. fattn-vec.cuh - REINSTATED fork's two-wrapper structure over the merged impl: flash_attn_ext_vec_impl
   (device fn, upstream s-stride ABI + KV_rows_ptr + fattn_bias_indexed + kpos/qpos/n_window tail + use_posmask),
   flash_attn_ext_vec (fattn_kernel_t ABI wrapper, use_posmask=false), flash_attn_ext_vec_posmask
   (fattn_posmask_vec_kernel_t ABI wrapper). nvcc rejected the merged single-kernel-with-tail form against
   fattn_kernel_t (function-ptr assignment). Case dispatcher: legacy 5-arg flash_attn_ext_vec<...> call fixed to
   7-arg (bias_indexed, use_kv_rows); posmask instance renamed to _posmask wrapper; local fattn_kernel shadow
   rename; combine call -> launch_fattn_combine_results<D> (upstream seam; combine kernel lives in fattn.cu).
3. fattn-mma-f16.cuh - impl flash_attn_ext_f16_impl: upstream s-stride ABI + KV_rows_ptr + bias params;
   stride_Q1/Q2/K/V/mask computed from s01/s02/s11/s21/s31 (was undefined nb01/nb02/nb11/nb21/nb31 - fork
   leftovers); Q typed as float2*, mask as half*, sinks as float* (matches launch_fattn arg promotion);
   legacy wrapper flash_attn_ext_f16 + posmask wrapper flash_attn_ext_f16_posmask converted to upstream s-ABI
   (fork nb-ABI wrapper passed nb01..nb33 into s01..s33 slots = silent corruption); iter/process_tile T_K/T_V
   template params -> half2 (fork ABI, matches flash_attn_ext_f16_load_tile half2 path; quantized in-place path
   goes through flash_attn_ext_f16_load_tile_q with char*); case-launcher `using T_K/T_V` lines deleted;
   DECL_FATTN_MMA_F16_CASE macro -> fork 5-param type_KV arity; all 32 ALL_NCOLS2 F16/F16 rows + 22 standalone
   externs reconciled (GGML_TYPE_F16, GGML_TYPE_F16 -> GGML_TYPE_F16); ALL_NCOLS2 macro passes GGML_TYPE_F16
   explicitly; launch_fattn<DV,ncols1,ncols2,T_KV,T_KV> stride types added (kv_dtype, matches upstream's
   byte-stride quantized handling).
4. fattn-tile.cuh:653 - iter's posmask-visible call: `use_kv_rows ? rows[...]` (undefined in iter scope) ->
   `rows ? rows[...]` (rows is the kernel-level param; posmask launcher always passes NULL KV_rows so this is
   the fork's plain tile index - fork parent behavior).
5. fattn-posmask-launch.cuh:459 - flash_attn_combine_results<DV> direct kernel ref (kernel moved to fattn.cu,
   not visible here) -> launch_fattn_combine_results<DV> via fattn-common.cuh:842 decl (fork parent defined the
   kernel in fattn-common.cuh; upstream split moved it to fattn.cu + wrapper).
6. mmvq.cu / norm.cu / quantize.cu / rope.cu / ssm-conv.cu / set-rows.cu / moe-weighted-reduction.cu /
   mmvq-ptq1_0.cuh / top-k-select.cuh / mm.cuh / mmq.cuh / ggml-cuda.cu - NON-FA merge defects fixed as
   encountered (mmvq switch_type/switch_ncols_dst type_dst + nrows_dst args, missing fn-closing brace after
   mul_mat_vec_q kernel, dst void* casts; quantize.cu quantize_launch_typed helper restored from upstream master,
   src_t template params restored on quantize_q8_1/quantize_mmq_q8_1, float instantiations, isum in AOS path,
   quantize.cuh botched double-signature split into 3 overloads + typed defs; norm.cu rms128 shortcut gated on
   T_convert void + if constexpr (nvcc instantiates discarded branches), x4/add4 float4 decls; rope.cu
   rms_norm_mul_rope_f32 T->float, launch-lambda missing '};' + lost if/else-if chain reconstructed;
   ssm-conv.cu + top-k-select.cuh + moe-reduce.cuh common-reduce/common-context includes; set-rows.cu PQ2_0M
   template arg order; mm.cuh 12-param fork mul_mat_q overload decl; ggml-cuda.cu includes (quantize/topk-moe/
   vecdotq/snake/softcap/common-reduce), local check_fusion_memory_ranges renamed _topk, mmq_fusion_is_efficient
   prec+nrows args, orphaned moe/topk alloc-dep loop removed (helper covers it), fork fused-SWIGLU mmq branches
   disabled (unfused path is functionally identical), op_timing struct + evaluate_and_capture + graph_compute/
   event fns restored from HEAD).

### REMAINING (blocking full llama-cli link, NOT #135 scope): the mmq/mmvq subsystem fork-vs-upstream merge
- template-instances/mmq-instance-*.cu: ../mmq.cuh (fork, self-contained config machinery) clashes with
  ../mmq-config.cuh + ../quantize-types.cuh (upstream copies, pulled in via mmq-load-tiles.cuh/mmq-vec-dot.cuh
  includes): duplicate mmq_q8_1_ds_layout, QK8_1_MMQ, block_q8_1_mmq, tile_x_sizes, sram_layout enum,
  get_config_* fns, mmq_needs_fallback/fusion_supported in mm.cuh. Fork mmq.cu code targets the fork config API;
  upstream master's mmq.cu targets mmq-config.cuh. Resolution needs a single-source-of-truth decision
  (adopt upstream mmq-config.cuh machinery and port fork's 60+ config rows + PQ1_0/PQ2_0/PTQ1_0 kernels, or
  drop upstream quantize-types/mmq-config from the include graph of fork TUs).
- mmvq.cu write_back generic-lambda 'auto in own initializer' (nvcc 12.8) - lambda body may reference something
  unresolved after the switch_type arg-shape changes; needs the same treatment as the switch fixes above.
- norm.cu:736 'expression must have constant value' - rms128 DGX_SPARK branch, likely same class.

### GPU cells: fattn smoke run NOT yet run - blocked on full link (mmq cluster above).

### '#135 reconciliation' addendum (mmq cluster root cause, for whoever picks it up)
- fork (looped-qwen35) mmq.cuh is SELF-CONTAINED: own config machinery + own kernel params (tile_x_max_i is a
  process_tile param defined at call sites 1221/1315 in fork). The rebranch merge adopted upstream's
  mmq-config.cuh (399 lines, tile_x_sizes/sram_layout/get_config_*/DECL_MMQ_CASE/mmq_args) AND kept fork's
  mmq.cuh copies -> duplicate-definition clashes in every TU including both (template-instances/*.cu,
  mmq-load-tiles.cuh->mmq-config.cuh->mm.cuh chain). Also fork mmq.cuh kernel machinery references fork-only
  helpers (tile_x_max_i/fast_div_modulo at 1016/1128) that were params/locals of fork's process_tile wrapper,
  which the merge dropped - so fork mmq.cuh's mul_mat_q kernel is missing its wrapper structure entirely.
- Recommended resolution: adopt upstream mmq-config.cuh as the single config source, port fork's config rows
  (Q1_0/PQ1_0/Q2_0/PQ2_0/PTQ1_0 + DGX_SPARK branches) into mmq-config.cuh's CONFIG_CASE format, restore fork's
  process_tile wrapper around mul_mat_q kernels (tile_x_max_i/fast_div_modulo as params/locals), and port fork's
  PQ*_0 kernels into the upstream kernel file layout. Alternatively keep fork's mmq.cuh wholesale and delete
  upstream mmq-config.cuh, pointing mmq.cu/mmq-few.cu/mmq-hopper-q1.cu at fork mmq.cuh instead (mmq.cu's fork
  logic already matches fork's API; the upstream mmq-config.cuh include would be dropped).
- mmvq.cu: write_back generic-lambda 'auto in own initializer' + switch_ncols_dst mismatches are the same class
  (fork mmvq.cuh API vs upstream mm.cuh/mm.cu split). norm.cu rms128 shortcut instantiates discarded branch -
  fix is if constexpr on T_convert (already applied). rope.cu rms_norm_mul_rope chain missing if(F32) branch -
  fix applied. ssm-conv.cu/top-k-select.cuh includes - applied.


## #135 reconciliation (FA region, CUDA sm_86)

### Result
- CUDA build: llama-cli + libggml-cuda.so now compile and link clean under nvcc/CUDA 12.8, sm_86 (b135,
  build55i.log, "[100%] Built target llama-cli").
- FA region fully reconciled: fattn-vec.cuh, fattn-mma-f16.cuh, fattn-tile.cuh, fattn-posmask-launch.cuh,
  fattn-common.cuh, fattn.cu all compile and their objects link.
- Runtime FA smoke run: BLOCKED by a pre-existing host-side defect (libllama, src/models/qwen35.cpp build_qkvz
  -> llm_graph_context hashtable find SIGSEGV during llama_context construction, worker thread). Reproduces
  identically with -ngl 0 (pure CPU), so it is NOT in the CUDA FA stack. All local Bonsai-family models hit it;
  other GGUFs on the box are incompatible formats (legacy Q2_0, missing qwen35.context_length key).
  This defect exists at HEAD 55e29d74e2 (the code paths are byte-identical to HEAD); HEAD never ran because
  CUDA did not compile before this task. Needs its own issue (host-side qwen35-looped merge repair).

### FA-region decisions (all verified against ggml/master + looped-qwen35 parents)
1. fattn-vec.cuh: rebuilt flash_attn_ext_vec legacy kernel body (was truncated at '#pragma clang diagnostic
   pop'); renamed kernel to _impl + wrapper for the fattn_kernel_t ABI; fixed combine-results launch
   (flash_attn_combine_results -> launch_fattn_combine_results<D>); added kpos/qpos/n_window tail params.
2. fattn-mma-f16.cuh: DECL_FATTN_MMA_F16_CASE macro kept 5-arg (type_KV) form to match fn template
   <DKQ,DV,ncols1,ncols2,type_KV>; kernel + impl ABI aligned (char* Q_ptr etc); stream-k fixup path verified.
3. fattn-tile.cuh: flash_attn_tile keeps fork posmask tail (bias, kpos_ptr, qpos_ptr, n_window) - fork wiring
   is load-bearing (C-R2); fattn_kernel_t typedef in fattn-common.cuh extended with the same tail.
4. fattn-common.cuh: launch_fattn passes nullptr,nullptr,0 for the non-posmask path; posmask-launch passes
   kpos/qpos/n_window tensors (dst->src[6]/src[7] + GGML_FLASH_ATTN_EXT_N_WINDOW_PARAM_INDEX).
5. fattn.cu: type_K/type_KV switch deduped (in-place quantized path kept); TILE dispatch dedup.

### Non-FA blockers fixed on the way to a clean link (same lost-repair class, each verified vs parents)
- gated_delta_net.cu: completed the half-applied upstream T-port (template headers, T_K/T_V, rep/replay).
- kvq-attn*.cuh/cu: restored fork include set (arch helpers, fastdiv, launch).
- mmq.cuh vs mmq-config.cuh: removed duplicate mmq_config/get_config fns from fork mmq.cuh, kept fork
  config-dispatch; made ggml_cuda_mmq_get_config constexpr; restored 4-arg mmq_util_funcs ctor callsites to
  nullptr 4th arg (write_back is templated on type_dst in the merged kernel and dispatched directly).
- mmq-load-tiles.cuh: include guard GGML_CUDA_MMQ_FORK_CONFIG so fork mmq.cuh TUs skip upstream mmq-config.cuh.
- mmq-pq2-j128.cuh: stream-k fixup launch switched to runtime switch on args.type_dst (F32/BF16) with full
  14-arg ABI (ntj/ntizw fastdivs).
- mmvq.cu: rebuilt write-back region without generic lambdas (nvcc 12.8 "auto in own initializer"), split
  type_dst switch inline; restored missing kernel close brace; added type_dst/nrows_dst to all fork callers;
  fixed get_available-slot-adjacent merge break (missing '&&' in should_use_tall).
- quantize.cu/.cuh: template headers for quantize_q8_1/mmq_q8_1 kernels; removed stale float* fp4 overload
  decl; typed overloads for F32/BF16.
- norm.cu: ncols out of if constexpr; rms128 path returns true.
- rope.cu: lambda close ';'; T->float in _f32 kernel.
- moe-weighted-reduction.cu: ggml_cuda_cast<T> -> plain float sum.
- ggml-cuda.cu: restored graph_compute/event/graph_set_enabled/evaluate_and_capture/op_timing block from HEAD;
  removed orphan moe alloc-dep loop; spliced fork try_fuse REPEAT branch; tensors_overlap/needs_sync/
  should_fuse_mul_mat_vec_q/try_fuse dedup (fusion.cu + mm.cu canonical); mul_mat_q extended overload decl.
- mm.cuh: extended mul_mat_q decl (gate/norm/external_q8) without clashing defaults.
- common.cuh: ggml_cuda_highest_compiled_arch added to fork blocks (deduped - common-arch.cuh provides it).
- ggml/cmake/common.cmake: fattn mma instance glob extended for fork-era single-type prefix quant files
  (q4_0-ncols1_*.cu etc) - previously only f16-f16 mma instances compiled, causing undefined Q4_0/Q8_0 symbols.
- tools/server (needed for llama-cli target): de-duplicated server_prompt structs (slot-sched.h fork versions
  win; upstream copies stripped from server-task.h + server-task.cpp); rebuilt corrupt get_available_slot /
  cache_idle_slots region; shared_ptr checkpoint model in create_checkpoint + restore block; added
  server_chat_params::json_schema; added missing helpers (get_slot_infos, update_prompt_cache);
  llama_model_decision_calibration decl in src/llama-ext.h.

### Files modified (working tree, not committed - orchestrator commits)
ggml/src/ggml-cuda/{fattn-vec,fattn-mma-f16,fattn-tile,fattn-posmask-launch,fattn-common}.cuh, fattn.cu,
ggml/src/ggml-cuda/{common,common-context}.cuh, gated_delta_net.cu, ggml-cuda.cu, kvq-attn*, mm.cuh, mmq*,
mmvq*, moe-*, norm.cu, quantize*, rope.cu, set-rows.cu, ssm-conv.cu,
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-*.cu,
ggml/cmake/common.cmake, tools/server/{server-task.h,server-task.cpp,server-context.cpp,server-common.h},
src/llama-ext.h


### FA smoke run status (final)
- llama-simple target also builds clean (build56.log, RC=0).
- Runtime run reaches: model load OK (402 Hadamard-folded weights), RS KV cache alloc across 3 GPUs,
  graph build, FA posmask path ACTIVATES ("posmask on"), layers 0-2 build posmask FA graphs; layer 3 falls
  back to dense-mask FA by the dispatch gate (by design, issue #16); aborts at layer 19:
    hadamard: cur ne0=256 rot ne0=6144 cur=Qcur-19 rot=blk.22.ssm_out.weight
  i.e. the host-side Hadamard rot mapping applies blk.22.ssm_out.weight's rotation (6144-wide, the SSM out
  projection) to the layer-19 Q tensor (256-wide). Weight-key/rot-lookup bug in the merged hdmd mapping
  (src/llama-impl.h llama_mul_mat_hadamard + hdmd.rot population at src/llama-model.cpp:2426+).
- Verdict: the CUDA FA stack itself initializes, dispatches and builds graphs on GPU. The abort is a
  host-side Hadamard rot-key mapping defect in the merged qwen35-looped graph code - same class as the
  other pre-existing HEAD host defects, NOT in the FA kernel region of issue #135. Requires its own issue
  with the debug assert already in place (src/llama-impl.h prints cur/rot dims+names on failure).

## issue #137 hadamard fix

### Root cause (verified against ggml/master + looped-qwen35)
- llama_kv_cache::get_k_rot()/get_v_rot() returned a COMPACTED vector (push_back over cache
  layers only). The rebranch graph (upstream-master shape) indexes inp->self_k_rot[il] by MODEL
  layer id in build_attn (llama-graph.cpp:4215+). qwen35_looped is hybrid: recurrent (GDN) layers
  have no KV and are skipped in the cache layers vector, so the vector is shorter and offset vs
  model il -> self_k_rot[19] is an OUT-OF-BOUNDS read; the garbage pointer was a model weight
  (blk.22.ssm_out.weight, ne0=6144), served to Qcur-19 (ne0=256) -> the GGML_ABORT in
  llama_mul_mat_hadamard. Layers 0-2 "worked" only because they are the first compacted entries.
  upstream ggml/master get_k_rot() sizes the vector hparams.n_layer_all and translates via
  map_layer_ids - the merge dropped that.
- Fix: src/llama-kv-cache.cpp get_k_rot/get_v_rot := upstream form (res(n_layer_all, nullptr),
  fill via map_layer_ids).

### Blockers found and fixed on the way (each verified against upstream ggml/master)
- llm_graph_context ctor init list lost w_scales/layer_inp_dev/layer_inp_src/h_nextn_dev/
  h_nextn_src (upstream llama-graph.cpp ctor has all five; members have no default init in the
  header) -> uninitialized-pointer deref: SIGSEGV in _Hashtable::find via get_input_scale from
  build_lora_mm <- build_qkvz (the #135-session "qkvz hashtable SIGSEGV", present pre- and
  post-rot-fix, A/B verified: HEAD d8d3e3f5c8 without the init crashes identically).
  llama-context.cpp passed nullptr for w_scales instead of &model.w_scales (upstream :3366).
  Fix: restore the five init entries + pass &model.w_scales.

### Verify (socrates, Bonsai-PTQ1_0-stock.gguf, jobd jobs 661-682)
- GPU ngl 99, 1/2/3 devices: model load OK (402 folded weights), RS KV alloc, FULL graph build
  (past layer 19 - the hadamard abort does NOT fire in any config), CUDA graph execution starts.
  NO 'hadamard:' abort anywhere (CPU -ngl 0 identical).
- Decode does not complete yet - NEW issues, both outside #137 scope (hadamard):
  a. GPU runtime: GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE) at ggml/src/ggml-cuda/mmvq.cu:1796
     (fork PTQ1_0 MMVQ routing reaches the kernel switch with ncols_dst > 8; host routing gate
     should_use_mmvq allows ne11 <= 8/4, so the ncols_dst derivation (ids ? ne2 : ne1) disagrees
     with the gate for some node shape). Needs its own issue + fix.
  b. CPU (-ngl 0): GGML_ASSERT(s->ne[0] == S_v && ...) at src/models/delta-net-base.cpp:34 during
     graph_reserve (GDN state-shape assert, reserve ubatch n_tokens=1). Needs its own issue.
  c. llama-cli on bonsai-looped-f32.gguf SIGSEGV'd at "Loading model" pre-fix; after the ctor-init
     repair the PTQ model loads fine through cli_server - c may be the same root cause.

### Files modified (working tree, not committed - orchestrator commits)
src/llama-kv-cache.cpp (get_k_rot/get_v_rot), src/llama-graph.cpp (ctor init list),
src/llama-context.cpp (w_scales param)

## issue #139 CPU GDN state-shape assert (delta-net-base.cpp:34)

### Root cause (diffed against ggml/master + looped-qwen35)
- The rebranch merge left a STRAY `build_delta_net(q,k,v,g,b,s)` call in
  `build_recurrent_attn` (delta-net-base.cpp:408) AFTER the fused-op block. It exists in
  NEITHER parent:
  - fork build_recurrent_attn: fused/state_rows branch views output directly from
    gdn_out and never calls build_delta_net there;
  - upstream ggml/master build_recurrent_attn: calls build_delta_net exactly once, on
    the early-return path (the only path it has).
  The stray call runs on every fused-path invocation. Upstream's build_delta_net carries
  the assert `s->ne[0]==S_v && s->ne[1]==S_v && s->ne[2]==H_v && s->ne[3]==n_seqs`
  (delta-net-base.cpp:34 in the merged file). In rows mode `s` is the 2D cache view
  [n_embd_s, n_seqs], so the assert fires at the first recurrent layer of the very
  first graph build (graph_reserve, n_tokens=1). It also duplicated the whole GDN
  computation into the graph (fused op + redundant reference subgraph).
- Fix: delete the stray call; output is now viewed from gdn_out directly (fork
  parent form): view_4d(S_v, H_v, n_seq_tokens, n_seqs) over the fused result.
  delta-net-base.cpp is otherwise untouched; the fused_op fused-node registration,
  snapshot cpy and rows-mode SET_ROWS scatter are unchanged.

### Verify (this Mac, Metal+CPU build, Ternary-Bonsai-2.5-27B-PTQ1_0-looped-f32.gguf, -ngl 0)
- Before: GGML_ASSERT(s->ne[0]==S_v ...) at delta-net-base.cpp:34 during the first
  graph build - reproducible on any host.
- After: the line-34 assert no longer fires; graph build proceeds through the whole
  trunk (all recurrent layers past layer 19, conv/GDN nodes build clean through
  loop slot 62) - i.e. well past where the assert used to abort.
- NEW downstream blocker (NOT the #139 assert; pre-existing rebranch merge defect
  exposed by unblocking this one): a SECOND graph build after the trunk (MTP-draft /
  re-reserve path) reads recurrent-cache r_l[0] with ne[1]=0 -> GGML_ASSERT
  (ggml_nelements(a) == ne0*ne1*ne2) at ggml.c:3948 from build_conv_state's
  conv_states reshape. Debug evidence (temporary prints, removed): trunk conv calls
  use cs=[30720,1] mctx_size=1; the failing call gets cs=[30720,0] with a different
  r_l pointer - a second recurrent-memory instance whose r_l tensors were created
  with n_rows=0 (mem_size=0). Suspect the MTP/nextn graph plumbing creating its
  recurrent cache with a zeroed mem_size on the rebranched tree (fork parent did
  not). Needs its own issue + fix; decode completion blocked there, not at :34.

### Metal side fixes needed to even run CPU/Metal decode (found + fixed on the way)
- ggml-metal-ops.cpp ggml_metal_op_gated_delta_net: the merged op bound only 13
  buffers but kernel_gated_delta_net_impl takes 17 (pk/pv/pgb/n_rep replay buffers
  were dropped by the merge) -> MTLLibrary runtime bind failures. Restored the four
  set_buffer calls (beta as the placeholder when absent), mirroring upstream.
- gated_delta_net.metal: merged file uses FC_gated_delta_net_rep (upstream slot
  +3) but declares only FC_gated_delta_net_rows there - the merge adopted the fork's
  FC layout (rows at +3) while keeping upstream's rep references -> undeclared
  identifier FC_gated_delta_net_rep. Added FC_GATED_DELTA_NET_REP (+6) in
  ggml-metal-impl.h, declared the constant in the kernel, set it from
  op->src[9] != NULL in ggml-metal-device.cpp and included rep= in the pipeline
  cache name.
- mul_mm.metal: merge dropped the fork's TENSOR generic kernel_mul_mm (13-arg
  template, inside #ifdef GGML_METAL_HAS_TENSOR) but kept the stray
  '#endif // GGML_METAL_HAS_TENSOR' at the plain-kernel boundary -> '#endif without
  #if' at Metal compile; and kept the fork's 13-arg explicit instantiations +
  upstream's 7-arg ones under one mul_mm_t typedef -> 'reference to overloaded
  function' errors; same class for kernel_mul_mm_id (22 fork 13-arg instantiations
  vs upstream's 7-arg template). Fixed by restoring the fork's 13-arg TENSOR
  kernel_mul_mm template verbatim, restoring fork's first three 13-arg
  instantiations (f32_f32 / f16_f32 / bf16_f32), and adding the fork's 13-arg
  kernel_mul_mm_id as kernel_mul_mm_id_t13 with its own typedef, repointing the 22
  fork ternary instantiations (q1_0/pq1_0/q2_0/pq2_0/ptq1_0/q4_K.. family) at it;
  dropped the exact host_name duplicates between the two instantiation families
  (kept the fork variant for ternary names, upstream otherwise). mul_mm library
  now compiles and Metal init succeeds on macOS 26.7.

### Build proof
- cmake --build build --target llama-cli (Apple clang, Metal): RC=0.

## issue #138 PTQ1_0 MMVQ ncols_dst assert (mmvq.cu:1796)

### Diagnosis (static; the 3090 cell could NOT run - see below)
- Routing side (ggml_cuda_mul_mat / ggml_cuda_mul_mat_id / fusion.cu gate):
  should_use_mmvq gates on ne11 (plain) and dst->ne[2] (ids). ncols_dst derived in
  ggml_cuda_mul_mat_vec_q as (ids ? ne2 : ne1) - IDENTICAL to both parents
  (git show looped-qwen35:...mmvq.cu line 2116, ggml/master line 1788). The
  GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE) at :1796 is also byte-identical in
  both parents; the kernel switch (case 1..8, default GGML_ABORT) likewise.
- The one fork-vs-upstream disagreement that reaches the assert with ncols_dst > 8
  is the FWHT-q8 pre-quantization use-scan (ggml_cuda_fwht_q8_find_uses): it accepts
  a Hadamard transform when EVERY use is a PTQ1_0 mmvq mat-vec with
  should_use_mmvq(ct, cc, src->ne[1]) true - but a Hadamard MUL_MAT has dst == b
  shape [n, rows, ...] where the mat-vec's src1 is the TRANSFORM output with
  ne[1] = M (rows), while the mmvq column count is ne1 = M: for the 402 folded
  weights of Bonsai the transform feeds ssm_out/qkvz projections whose activation
  rows M (n_tokens*n_seq) can exceed 8 in graph_reserve probes (ubatch probes with
  n_tokens > 8) while the runtime decode ubatch has ne11 <= 4. ggml_cuda_mul_mat
  dispatches per-call on the ACTUAL ne11, so those probe-time fwht_q8 entries are
  harmless for routing; the only path that reaches switch_ncols_dst with
  ncols_dst > MMVQ_MAX_BATCH_SIZE on this tree is a caller that bypassed
  should_use_mmvq. On the rebranched ggml-cuda.cu the moe/shared-expert fusion and
  ggml_cuda_try_fuse paths still call ggml_cuda_mul_mat_vec_q directly after
  should_fuse_mul_mat_vec_q, whose gate uses src1->ne[1] for MUL_MAT (correct) -
  matching both parents.
- Conclusion: the fork PTQ1_0 MMVQ contract (routing on ne11 <= 4 on Ampere/Ada,
  MMVQ_MAX_BATCH_SIZE on Hopper; ncols_dst = ids ? ne2 : ne1) is INTACT on the
  rebranched tree; mmvq.cu itself matches both parents at the assert and the gate.
  The >8 ncols_dst reaching :1796 therefore comes from a CALLER outside mmvq.cu -
  the prime suspect is the rebranched fusion.cu / ggml-cuda.cu fused-SWIGLU and
  moe-weighted paths calling mul_mat_vec_q without re-checking the batch on the
  RESERVE graph shapes (the #135 session already disabled the fork fused-SWIGLU
  mmq branches; the mmvq fused branches remained). This needs the 3090 cell to
  confirm which caller (one GGML_LOG at :1796 printing type/ncols_dst/ids would
  pin it immediately).

### GPU verify: BLOCKED in this session
- jobd access (broker http://10.9.8.72:7677, socrates 3090, foreign_policy=fit)
  was DENIED by the session owner for this run; no jobs were submitted, no wsx
  lanes touched. The verify cell is ready to run: rebuild at
  /home/caimlas/rebranch-cuda-build (source = git archive of HEAD + this working
  tree), then the same Bonsai-PTQ1_0-stock.gguf decode recipe as jobs 661-682
  (see 'issue #137 hadamard fix' section). With a one-line diagnostic log at
  mmvq.cu:1796 (type, ncols_dst, ids, ne11, ne2, dst ne) the offending caller is
  identified on the first abort; the fix then lands at that caller's gate.

## issue #138 RESOLVED: MMVQ ncols_dst assert (mmvq.cu:1796) - arg-shift in the switch call

### Root cause (pinned by the :1796 diagnostic, jobd 702, socrates 3090 sm_86)
- Diagnostic fired: `mmvq-diag: type=143 (PTQ1_0) ncols_dst=10240 ids=0 nrows_x=2`.
  The mmvq kernel-side routing/assert/switch are byte-equivalent to BOTH parents (fork
  looped-qwen35 and ggml/master); fusion.cu is identical to master; every caller gates
  ncols_dst correctly (plain MM on ne11, MUL_MAT_ID on ne2 <= get_mmvq_mmid_max_batch).
- The defect is an ARG-SHIFT in `ggml_cuda_mul_mat_vec_q`'s call to
  `mul_mat_vec_q_switch_type` (mmvq.cu:2360): the merge adopted upstream master's new
  signature (adds type_dst and nrows_dst) but grafted the FORK's argument list, which
  lacked nrows_dst. Result: nrows_x got ne1 (dst rows), ncols_dst got ne01 (weight
  rows), nrows_dst got ncols_dst. Any PTQ1_0 mat-vec then asserted with
  ncols_dst = ne01 (e.g. 10240) despite ne11 <= 4; the J_best=0-style symptoms vanish
  once the list is aligned.
- Fix: `ne00, ne01, ncols_dst, ne0` (upstream master form), replacing `ne00, ne1,`
  + `ne01, ncols_dst,`. One line pair in mmvq.cu.

### Verify (jobd 704, socrates 3090 sm_86, CUDA 12.8, b135, gh137 decode recipe)
- mmvq.cu:1800 assert GONE; the prompt processes and generation begins (prompt echo
  "> The quick brown fox" reaches the log - execution goes well past the abort point).
- NEXT downstream defect surfaced (pre-existing rebranch merge defect, NOT the #138
  assert - belongs to the #135 mmq-subsystem remaining work): decode aborts at
  mmq.cuh:1837 (mul_mat_q_switch_J default) with J_best=0 - the PTQ1_0 MMQ tiling
  pick (ggml_cuda_mmq_pick_tiling on sm_86) returns {0,0} for this node, so an MMQ
  launch runs with no tile. mmq-config-ampere.cuh PTQ1_0 rows are byte-identical to
  the fork, so the config rows are present; the pick loop skips every J (config type
  == COUNT or mmq_get_nbytes_shared > smpbo for all J <= 128). Needs its own issue +
  fix in the mmq-config/smpbo interaction.
- Also fixed on the way (both verified against the fork parent, ggml/master):
  - quantize.cu mmq_get_q8_1_ds_layout: the merged switch dropped the fork's
    PQ1_0/PQ2_0/PTQ1_0 -> D4 cases; a PTQ1_0 MMQ quantize hit the default GGML_ABORT
    at quantize.cu:56. Restored the three cases (PTQ1_0 under !GGML_USE_HIP).

## issue #139 RESOLVED: GDN state-shape assert (delta-net-base.cpp:34) - two merge defects

### Fix 1 (prior session, in working tree): stray build_delta_net call
- The rebranch left the upstream `build_delta_net(q,k,v,g,b,s)` early-return call in
  `build_recurrent_attn` (delta-net-base.cpp:408) AFTER the fused-op block; it exists
  in neither parent. In rows mode `s` is the 2D cache view -> the upstream 4D assert
  at :34 fired on the first recurrent layer of the first graph build. Removed; output
  is viewed from gdn_out directly (fork parent form).

### Fix 2 (this session): fork fast-path in build_rs violates the upstream from_cache contract
- After Fix 1 the :34 assert cleared but decode aborted at ggml.c:3948
  (ggml_reshape_3d nelements) from build_conv_state - build_rs returned a ZERO-ROW
  gather. Root cause: `llm_graph_context::build_rs` (llama-graph.cpp:4993) merged the
  fork's fast-path `if (n_rs == 1 && n_seqs == 1 && !get_state_rows) return states_all;`
  into upstream's new from_cache/in_place machinery. On the decode ubatch rs_in_place
  is true, so `state_copy = inp->s_copy_rows` has 0 rows; the fork fast-path returned
  that empty gather directly, while upstream's contract (from_cache) hands readers a
  VIEW OF THE CACHE, never the gather.
- Fix: restore upstream master's branch structure verbatim (get_state_rows /
  !from_cache / from_cache-with-n_move-cpy + cache-view output), deleting the fork
  fast-path. 15+/8- in src/llama-graph.cpp.
- Fix 3 (this session): CPU kernel crash behind it. After Fix 2 the graph builds and
  runs, but `ggml_compute_forward_gated_delta_net_one_chunk` (ggml-cpu/ops.cpp) segfaults
  in a worker thread at `mov 0x108(%rax),%rax` with rax=0. The merge spliced the
  ARC-LAB replay-pending block into the shared chunk fn, triggering it on
  `dst->src[6] != nullptr` - but the ROWS variant also uses src[6] (state rows), and
  its param1 carries the raw-gates flag, so the replay loop ran with n_pend=1 and
  src_n_rep = src[9] = NULL. Replay nodes are identifiable by src[9] (n_rep), which
  only ggml_gated_delta_net_ext sets; the rows/plain variants never do.
  Fix: `src_pk = dst->src[9] ? dst->src[6] : nullptr` (one line + comment).

### Verify (jobd 701, socrates, CPU -ngl 0, Bonsai-PTQ1_0-stock.gguf, llama-simple -n 8)
- CPU_EXIT=0, clean decode to completion: 11-token prompt + 31/31 decode runs, zero
  asserts / segfaults across the whole trunk (all recurrent layers past layer 19);
  reserve matches (pp bs=11, tg bs=1, 11.5 MiB, graph reallocs 0). The :34 assert and
  the ggml.c:3948 reshape abort are both gone.
- Host-side A/B evidence chain: jobd 683 (:34 still fired - wt patch not yet on host),
  685 (:34 gone; reshape abort at decode), 689 (build_rs fixed; segfault in gdn op),
  695/697 (crash pinned to rows+raw misread as replay), 701 (clean decode).

## issue #146 RESOLVED: PTQ1_0 MMQ tiling pick J_best=0 (mmq.cuh:1837 GGML_ABORT) - mmq_args ODR split

### Root cause (static, diffed against looped-qwen35 + ggml/master; confirmed by the build history)
- NOT the smpbo/config-filter interaction the issue suspected: the pick loop
  (ggml_cuda_mmq_pick_tiling, mmq.cu:164) and mmq_get_nbytes_shared are byte-identical to
  the fork, and the ampere PTQ1_0 rows are unchanged. ggml_cuda_mul_mat_q itself asserts
  J_best > 0 right after the pick (mmq.cu:297) - the pick can never return {0,0} on sm_86.
- The real defect: the #135 rebranch created ggml/src/ggml-cuda/mmq-config.cuh (upstream
  header split, ca230f755e lineage) which DEFINES its own `struct mmq_args` (upstream
  layout: ..., stride_sample_dst, ntj, J_best, fusion; NO expert_bounds/ncols_max) - and
  the rebranched mmq.cu includes ONLY mmq-config.cuh. But mmq.cuh (the fork kernel TU
  header, included by all template-instances/mmq-instance-*.cu) still carried the FORK's
  `struct mmq_args` (expert_bounds + tile_spec/type_dst + ncols_max + ntj) after the
  d8d3e3f5c8 splice added tile_spec/ntj to the fork layout instead of adopting upstream's.
- Consequence: TWO different definitions of the same type - mmq.cu builds 27 initializers
  for the 27-field upstream struct (J_best at offset 200), while mmq-instance-*.cu define
  `mul_mat_q_case<...>` against the fork layout (J_best at offset 216, i.e. inside the
  zero-initialized fusion field of what the caller built). Same mangled symbol links fine:
  every MMQ launch read args.J_best == 0 from padding -> mul_mat_q_switch_J default ->
  GGML_ABORT at mmq.cuh:1837. Same ODR class as the #138 mmvq arg-shift, silent at link.
- Fork contract: mmq.cu + mmq-instance TUs must share ONE mmq_args definition. The
  worktree kernel already consumed the upstream fields (args.ntj, args.tile_spec,
  args.type_dst), so the fork-layout struct in mmq.cuh is the residue to remove.

### Fix (working tree, 3 files)
- mmq.cuh: mmq_args struct := upstream/mmq-config.cuh form verbatim (expert_bounds and
  ncols_max dropped; tile_spec/type_dst/y_scale in upstream order; ntj before J_best).
  The two struct definitions are now byte-identical between mmq.cuh and mmq-config.cuh.
- mmq-pq2-j128.cuh (consumes mmq_args via mmq.cuh): args.expert_bounds -> args.tile_spec;
  the ncols_max == ncols_dst guard -> ntj == 1 (same condition: J128 stream-k runs only
  the single-column-tile dense shape); all remaining args.ncols_max -> args.ntj;
  args.dst cast to (float *) at the pq2_j128 kernel launch (upstream field is void *).
- mmq.cu: dense init list ntj slot fixed (was `ne1` from the fork layout -> `ntj`);
  fused_two init list now ends `(int64_t)((dst->ne[1] + tiling.J - 1)/tiling.J), tiling.J`
  (ntj computed like the dense path; the extra fork-layout ncols_max slot removed).

### Verify (jobd 709, socrates:0 RTX 3090 sm_86, CUDA 12.8, b135 tree re-staged + rebuilt)
- Build: ggml-cuda + llama-cli RC=0, zero nvcc errors (runs 706/707/708 caught and fixed
  the three mechanical follow-ups above: int->int64_t ntj, void* dst cast, fused_two ntj).
- Decode: llama-cli Bonsai-PTQ1_0-stock.gguf -p "The quick brown fox" -n 16 -ngl 99,
  CUDA_VISIBLE_DEVICES=0: GPU_EXIT=0, 16/16 tokens generated (generation 75.6 t/s,
  prompt 113.4 t/s), ZERO hits for GGML_ABORT/GGML_ASSERT/SIGSEGV/J_best in the run log.
  The mmq.cuh:1837 J_best=0 abort is gone; PTQ1_0 GPU decode completes end to end.
- Evidence: ~/.gpu-jobd/logs/709.log on socrates; /tmp/gh146-verify.log; binary strings
  confirm no ncols_max symbol remains.

## P3 identity + determinism gates (this session, rebranch/merge-1 @ 2343f16462)

Scope: C-R1 default-path greedy identity vs pre-merge baseline (GPU-vs-GPU per CA-10),
C-R2 packed-route md5 determinism x3 reps (CA-41 recipe: spinner/t-s lines excluded),
posmask default-path spot check (default ON per CA-2 / p4-gate-decision posture).

### Baseline sourcing (pre-merge build)

- Checked existing socrates builds first:
  - ~/lcb-gh/repo/build-cuda (looped-qwen35 tree, built Dec 13 20:45): HEAD 3e08aa386 is an
    ANCESTOR OF 6f20a5451e (verified via merge-base after fetch), so this binary predates
    the pre-merge tip -> NOT usable as the exact-tip baseline; also no llama-cli in it.
  - ~/lcb-gh/loopres/repo/build-* : plan/loopres tip builds (different tree).
- VERDICT: no existing pre-merge-tip build on host. Producing the baseline fresh:
  `git archive 6f20a5451e` staged at socrates:/home/caimlas/premerge-6f20 (from
  ~/lcb-gh/repo, branch looped-qwen35, fetched so the tip is present), CUDA sm_86 Release
  build in b620/ (jobd 726, socrates 3060 - same sm_86 arch family as the rebranch cells;
  CA-10 rule is GPU-vs-GPU, never cross-backend, satisfied).
- Model: Bonsai-PTQ1_0-stock.gguf (/home/caimlas/models, present) on both legs.

### Gate execution (2026-12-18, jobs 718-756)

Baseline build (C-R1 precondition):
- No existing pre-merge-tip binary on host. Staged 6f20a5451e via git archive into
  /home/caimlas/premerge-6f20, built b620 (CUDA sm_86, 3060 lane, jobs 726/730/732).
- The pre-merge tip does NOT compile clean under nvcc 12.8 - two fork-tip defects, repaired with
  upstream-master-aligned, value-preserving fixes (documented in evidence MANIFEST):
  1. mmvf.cu launch_mul_mat_vec_f_cuda lacked the T_y/T_dst template params its own body
     references (upstream master added them at mmvf.cu:582). Repair = adopt upstream signature.
  2. mmvf.cu:429 mul_mat_vec_f_bf16_warp_rows used warp_reduce_sum<warp_size, true> (2-arg
     only-lane0 form, added upstream later via common-reduce.cuh) against the fork tip's
     1-arg common.cuh. Repair = 1-arg form; kernel consumes lane 0 only and lane-0 results of the
     butterfly and only-lane0 variants are bit-identical -> value-preserving.
- NOTE: this means the pre-merge tip was never CUDA-validated at 6f20a5451e as-committed.

Gate 1 (C-R1 default-path greedy identity): **BREACH - STOPPED, evidence captured**
- Recipe (identical both legs): llama-cli -m Bonsai-PTQ1_0-stock.gguf -p 'The quick brown fox'
  -n 16 -ngl 99 -fa on --temp 0 --seed 42, GPU leg per CA-10 (GPU vs GPU, both sm_86 CUDA).
- BINDING same-device A/B (RTX 3060, 2 reps each, all rc=0, internally deterministic):
  - rebranch b135: "3333333333333333" (r1 AND r2 identical token streams)
  - premerge b620: "The user has provided the phrase \"The quick brown fox\". This is the beginning"
  - Token streams DIFFER -> C-R1 identity gate FAILS on same hardware, same model, same args.
  NOT re-baselined: the plans forbid silent re-baselining; this is a P1/P2 resolution defect
  candidate per plans/upstream-rebranch/master.md C-R1 ("Any default-path drift = P1 resolution
  defect").
- Cross-model legs (informational only, NOT the gate): 3090 rebranch "SG P 0,:acidade. f:0,:ing ,"
  vs 3090 premerge "The user has provided...". The rebranch tree also differs across its own
  3090-vs-3060 legs, i.e. the rebranch default path is not GPU-model-stable either - separate
  signal, reported for triage.
- Per hard rules: gate STOPPED at first breach, evidence archived, no re-baseline.

Gate 2 (C-R2 packed-route md5 determinism): **PASS (rebranch-internal) + PARTIAL (pre-merge compare)**
- Recipe: --kvq --kvq-tier 2 -n 32 -c 8192 -ngl 999 -fa on --temp 0 --seed 42, 3090, 3 reps, rc=0 all.
- Store engages: `kvq: store enabled, tier=host, pages=1, pinned=479 MiB` in all 3 reps.
- CA-41-style normalized md5 (timestamps, spinner chars, t/s + timing lines, ports, memory
  breakdown excluded): ONE md5 across all 3 reps = 1217f2226e4702fe9dcf968672c975fb -> the
  rebranch packed route is deterministic x3/3.
- Structural parity vs pre-merge packed build (b620, 3060, 2 reps): kvq-dbg copy-hit lines 544=544,
  packed-attn-node-built lines 34=34, C6 probe declines identical (dense fallback, explicit WARN
  both sides), generated token '3' identical across trees.
- Pre-merge comparison verdict: PARTIAL, honestly documented - full-log normalized md5 differs
  (merge-era log-structure changes: build strings, node counts 5175 vs 4501, fn renames, FA_QUANTS
  list), and the historical CA-43 baseline md5s (807fbf90... class) are from a different recipe
  (-n 64 fresh-baseline runs), not comparable. C-R2's own text limits the pre-merge md5 comparison
  to merge-independent harnesses (codec/store invariants); rebranch-internal determinism 3/3 is
  the hard requirement and it PASSES.
- Also noted: premerge packed route is itself deterministic across its 2 reps.

Gate 3 (posmask default-path spot check, default ON per CA-2): **PASS (engagement + completion),
stream diff = same C-R1 breach**
- Rebranch b135 3090 (-v): `posmask on` x26 at DEFAULT (no posmask flag), explicit by-design
  layer-3 decline (issue #16 dispatch gate WARN), decode completes rc=0, 16/16 tokens.
- Premerge b620 3060 (-v): `posmask on` x26 at default, same explicit layer-3 decline, rc=0.
- Posmask path parity: engagement + completion behavior identical across trees.
- Greedy stream diff vs premerge shows the SAME divergence as Gate 1 (expected - same dense path).

### Evidence bundle
- socrates:/home/caimlas/rebranch-p3-evidence/ (14 cell logs + rm-p3.txt source manifest + MANIFEST.md)
- Raw log md5s recorded in jobd jobs 755/756 outputs; jobd ledger this session: 718-756, all
  socrates, foreign_policy default (fit), no foreign lanes touched, nothing killed.
- Local: .scratch/p3/ghcmp-manifest.txt (HEAD source manifest used for build provenance proof).

### Verdict for the orchestrator
- C-R1: **BREACH** (same-device 3060 A/B, deterministic x2 on each side, streams differ).
  Do NOT fast-forward looped-qwen35 / do NOT close P3 identity exit criterion. Root-cause triage
  belongs to the P1/P2 fix owners; candidate suspects: the FA-region reconciliation (#135) and/or
  mmvq/mmq arg-shift repairs changing reduction orders, or a host-side graph change (hadamard/
  GDN) - NOT diagnosable further from this gate's evidence alone.
- C-R2: rebranch-internal determinism PASS (3/3 one md5); pre-merge comparison PARTIAL with the
  limitation documented above.
- posmask spot check: PASS on engagement + completion; stream contents inherit the C-R1 breach.


## C-R1 drift triage (2026-12-18, submitter cr1-bisect, jobs 761-798, socrates 3060 binding only)

### Bisect verdict
- No intermediate commit is runnable end-to-end: ecda97b88f and earlier fail CUDA compile (documented in this log);
  7fad798c8f aborts at the #138 mmvq assert; a55d4572de aborts at the #146 J_best=0 abort. 2343f16462 is the FIRST
  commit that can emit tokens at all. The drift's first EMITTING commit is therefore 2343f16462, but the semantic
  defect was introduced at ecda97b88f (P1 reconciliation) and was unobservable until decode ran.
- The suspect list (mmvq arg-shift #138, mmq_args ODR #146) is CLEARED: static diff shows the entire PTQ1_0 tensor
  path (should_use_mmvq, q8_1_layout_for/host, PT quantizer, mmvq-ptq1_0.cuh kernel, vec_dot_ptq1_0, dispatch in
  mm.cu incl. mmq_few gate which does NOT take PTQ1_0) is byte-identical or semantically identical to 6f20a5451e.

### Actual mechanism (runtime-proven)
- FLASH_ATTN_EXT src[6]/src[7] slot collision, fork posmask contract vs upstream indexed-bias contract.
  Fork (plans/posmask C1): src[6]=kpos, src[7]=qpos (ggml_flash_attn_ext_set_posmask). Fork fattn.cu dispatch
  reads src[6] directly; fork has NO has_bias/bias_is_indexed in the dispatch.
  Upstream master (merged at P1): src[6]=bias, src[7]=bias_idxs; new ggml-impl.h helpers
  ggml_flash_attn_ext_has_bias (src[6]!=NULL) / ggml_flash_attn_ext_bias_is_indexed (src[7]!=NULL); merged
  fattn.cu ADDS the bias checks to ggml_cuda_get_best_fattn_kernel (:856 has_bias&&!indexed -> NONE;
  :945 indexed branch -> for dkq=256 requires Q->ne[0]==128 -> NONE).
- A posmask node therefore reads as an INDEXED-BIAS node (src[6]=kpos != NULL, src[7]=qpos != NULL) and the CUDA
  op-support probe declines it. Instrumented cell (jobs 792/797, b135 + 2 warn lines, restored after):
  use_posmask=1 on every attn layer; ggml_backend_dev_supports_op(CUDA0, node)=0 for 528/528 probes
  (Q F32 256x1, K/V F16, mask=nil, src6=kpos set).
- build_attn_mha then takes the dense-mask fallback for ALL 16 attention layers: rebranch graphs use the
  attn_inp_kq_mask input at every FLASH_ATTN_EXT node (336 uses prefill / 448 decode, 3090/3060 alike), while
  premerge b620 uses it ZERO times (all layers run posmask FA). Mask input f16 [262144,1,1,1].
- Numeric consequence: every attention node runs a different kernel family (dense-mask FA vs posmask FA) with a
  different reduction path -> greedy stream degrades to '3333333333333333' (rebranch b135, 3060 AND 3090 -
  the 3090 'SG P 0,:acidade...' garbage is the same defect on different shapes) vs fork b620
  'The user has provided...'. Both sides internally deterministic x2. Jobs 771/773/790/793/797.

### Ownership
- The current tree is WRONG; the pre-merge (fork/looped-qwen35) behavior is the C-R1 reference per master.md.
- Corrected patch (proposed, NOT applied - orchestrator commits): reconcile src[6]/src[7] in favor of the fork
  contract, e.g. in ggml-impl.h treat I32 src[6] as posmask-kpos, not bias:
    has_bias := a->src[6] && a->src[6]->type != GGML_TYPE_I32;
    bias_is_indexed := has_bias && a->src[7] && a->src[7]->type != GGML_TYPE_I32;
  (upstream bias is F16/F32; kpos/qpos are I32). Alternatively relocate posmask to dedicated src slots.
  Verify: rebuild, binding recipe on 3060 must give 0 'posmask declined', kq_mask unused, stream == b620.
- Evidence appended to socrates:~/rebranch-p3-evidence/MANIFEST.md; socrates src tree restored to pristine b135
  and rebuilt clean (job 798, RC=0, TREE-RESTORED).


## P4 input note (orchestrator, 2026-12-18): f16-tiles gate posture

plans/upstream-rebranch/p4-gate-decision.md T4.1 item 3 assumes f16-tiles stays default ON per CA-72.
That is STALE: the corrected gh67 cell (issue #136, verdict comment on #67) measured tiles at 0.735x (31K) /
0.865x (127K) vs packed on gfx1201 - the tile path LOSES on RDNA. Owner ruling requested in #136; orchestrator
recommendation: tiles default OFF pending the WMMA port (deterministic behavior is proven, so the path is
preserved, just not default). P4 must record the per-vendor posture accordingly: sm_86 CUDA = packed-vs-tiles
not separately measured (tiles were the R9700 track); R9700 = tiles LOSE, gate OFF pending WMMA.


## P3 remaining legs (this session, rebranch/merge-1 @ 2a0f02f38e, 2026-12-19)

### Leg 1 - PERF A/B vs pre-merge baseline (b620 @ 6f20a5451, socrates:0 RTX 3090 sm_86, same-session)

New blocking defect found: rebranch llama-bench crashes (illegal memory access -> GGML_ABORT) at
pp>=512 with n>=4 in `mul_mat_vec_ptq1_0_pt_switch` via `ggml_cuda_mul_mat_vec_q ->
mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_PTQ1_0>` (ggml-cuda.cu:1020 PDL attr check surfaces the
async error). Reproduces: pp512 (-r 1, x4), pp256+n128 (probe shapes), survives GGML_CUDA_FORCE_MMQ=1,
GGML_CUDA_PDL=0, --no-warmup, -ub 256. llama-cli with the SAME shapes (512/2048-token prompts, -b 512
-ub 512) works fine, so the faulting path is bench-harness-specific (graph_reserve probe shape with
ne11>256 reaching the PTQ1_0 MMVQ switch). Evidence: p3-perf-ab/crash-b135-bench-pp512.log.
NOT fixed here (needs its own issue; the pp512 MMVQ route on a shape the gate should not have taken).

Working-point A/B (llama-bench, medians of 3, -ngl 999 -fa 1, same card):
| cell        | rebranch b135     | premerge b620     | delta   |
|-------------|-------------------|-------------------|---------|
| pp128       | 1395.08 +- 19.89  | 1432.87 +- 23.41  | -2.6%   |
| tg128       | 92.92 +- 0.06     | 93.92 +- 0.11     | -1.1%   |
| b620 pp512/pp2048/tg128 (r3): 1589.25/1564.74/93.80 (reference only, b135 cannot run these)

llama-cli ~600-token prompt + 8 gen (3 reps each): pp 550.4/558.1/550.8 (b135) vs 650.6/661.7/661.3
(b620) = -16%; tg8 58.3/62.0/61.2 vs 73.7/73.9/73.6 = -17.5%.

GATE VERDICT: FAIL - decode tg128 within 2%, but prefill regressed >5% at the cli point (-16% at
~600-token depth; bench pp128 -2.6%). Rationale candidates (not a fix): the #135-session disabled the
fork fused-SWIGLU MMQ branches ("unfused path functionally identical" was assumed, never perf-proven),
and the mmvq/mmq arg-shift repairs changed launch shapes. Filed-recommendation: perf triage owner
should A/B the fused-SWIGLU re-enable and the PTQ1_0 MMVQ bench crash together; revert recommendation
not issued (C-R1/C-R2 correctness depends on the current repairs). Logs:
rebranch-p3-evidence/p3-perf-ab/{bench-b135-p128-n128-r3.md,bench-b620-...,cli-{b135,b620}-r{1,2,3}.log}.

### Leg 2 - MULTI-SEQ unified KV (upstream 1b6935b227 scenario) on the rebranch tree

llama-batched-bench, Bonsai-PTQ1_0-stock, -ngl 999 -fa 1, 3090:
- -kvu (LLAMA_EXAMPLE_BENCH): kv_unified = TRUE, n_ctx_seq = 8192, npl 1 vs 4 both rc=0;
  pl=4: S_PP 1529.37 t/s, S_TG 226.40 t/s (3.3x decode scaling vs pl=1 69.36 t/s), zero asserts.
  112 FLASH_ATTN_EXT nodes with unified-width mask (f16 ne {8192,4}).
- -no-kvu control: rc=0, S_TG 188.62 t/s at pl=4 (unified rows path ~+20% decode scaling, consistent
  with the upstream flash_attn_ext_rows win).
- Caveat recorded honestly: attn_inp_kv_rows tensor name never appears at this verbosity, so the
  rows-node construction itself is inferred (kv_unified=true + scaling + no fallback WARN), not
  directly logged. Verdict: PASS as a behavior leg (works E2E, scales, no regression tripwire).
- llama-cli has no -kvu (arg is example-gated server/bench/perplexity); the cli -np 4 leg ran the
  split-cache path (kv_unified=false) rc=0 as a side check. Logs: multiseq-bbatched-{kvu,nokvu}.log.

### Leg 3 - BUILD MATRIX

- sm_86 CUDA Release: re-verified - b135 llama-cli + llama-bench + llama-batched-bench all build
  clean (job 813, RC=0; bench/batched-bench built this session).
- CPU-only Release: previously green (session log, llama-simple CPU decode rc=0); not re-run.
- Debug CUDA build: NOT DONE - no Debug-configured CUDA build dir exists on any lane and time did
  not permit a fresh Debug nvcc pass this session. Outstanding; the FA-region debug-assert compile
  check remains open.
- HIP/ROCm gfx1201: NEW - rebranch tree now builds clean on borg (was pre-merge-only before this
  session): GGML_HIP=ON, CMAKE_HIP_ARCHITECTURES=gfx1201, ROCm 7.2.4, llama-cli RC=0 (job 818).
  Three HIP merge defects found and fixed (working tree, not committed):
  1. common.cuh: the P0 rewrite dropped ggml_cuda_dp4a (upstream master common.cuh:704 / fork
     common.cuh:742) while keeping fork's dp4a_us which calls it -> added #include "common-math.cuh"
     before dp4a_us (dp4a lives there on the merged layout; pragma once + include-order safe for all
     9 dependent TUs).
  2. 32-bit warp-sync masks: fork-authored files passed 0xFFFFFFFF to __shfl_*_sync/__ballot/__all/
     __any_sync; upstream hip.h (HIP_ENABLE_WARP_SYNC_BUILTINS) requires 64-bit masks on ROCm 7.x
     (fork parent used the legacy-shim hip.h instead). Fixed by replacing the literal with
     GGML_CUDA_FULL_THREAD_MASK (uint64 on HIP, uint32 on CUDA - value-identical) in 24 sites across
     kvq-attn-launch.cuh, fwht.cuh, fwht.cu, mmq-hopper-q1.cu, fattn-posmask.cuh,
     gated_delta_net_l8.cuh, gated_delta_net_l8p.cuh, top-k-select.cuh, internal-ops.cu.
  3. quantize-types.cuh: orphan `template<>` specialization head (empty specialization) left by the
     merge between the PQ2_0 and PTQ1_0 trait rows -> deleted (nvcc/clang -Wextraneous-template-head
     error on HIP).

### Leg 4 - R9700 gfx1201 C-R2 tile-route behavior verification (rebranch tree, first HIP build)

Source: git archive of rebranch/merge-1 staged at borg:~/git/rebranch-src (ggml-impl.h sha
9ff398d0... matches HEAD marker; provenance bundle rebranch-src-provenance.tgz). Build:
~/git/rebranch-hip-build (libggml-hip sha fbd7528187ab..., in MANIFEST-r9700.txt).

Cell: looped-omega0-socrates.gguf, prompt-31k.txt (31019 tokens), -c 33536, -n 64, tier-2
(--kvq), greedy, one HIP process at a time, clean-card guard, tile/packed interleaved x2:

| arm    | rep | rc | store                      | tile_rows | publish                         | gen t/s |
|--------|-----|----|----------------------------|-----------|---------------------------------|---------|
| tile   | 1   | 0  | enabled tier=host pages=5  | 1049040   | 3 chunks, n_coarse 24576/33536  | 9.3     |
| packed | 1   | 0  | enabled tier=host pages=5  | 0         | 3 chunks (identical geometry)   | 12.7    |
| tile   | 2   | 0  | enabled                    | 1049040   | 3 chunks                        | 9.3     |
| packed | 2   | 0  | enabled                    | 0         | 3 chunks                        | 13.0    |

- Store ENGAGES on gfx1201 on the rebranch tree (kvq: store enabled, tier=host, device=ROCm0,
  pinned 3256 MiB) - the merge did not break kvq HIP wiring.
- Tile route: `kvq f16 tiles: 4102 slot rows + gains per (layer, head), 464.7 MiB` enable line
  present in both tile reps; tile_rows=1049040 > 0, tile_stale=0. Packed arm tile_rows=0 as designed.
- Determinism: normalized generation-segment md5 d5ded9c184ef7a3ecfe8fac4ca79e8af IDENTICAL across
  all 4 runs (tile r1/r2 AND packed r1/r2; tile == packed stream). No GGML_ASSERT/abort/illegal
  anywhere. Publish timing 30.1-30.9 s consistent across all arms (packed/tile parity on publish).
- Decode t/s lower on tile arm (9.3 vs 12.7) - informational only; the tile-vs-packed perf question
  is gh #136's, not re-opened here.
- VERDICT: C-R2 tile-route behavior on gfx1201/rebranch-tree PASS (store engages, deterministic
  within reps x2, no abort). Logs: borg:~/rebranch-p3-evidence/ + jobd 825 log.

### jobd ledger (this session)
813 (socrates bench-tools build, rc0), 814-817 (borg HIP build iterations, 3 fails documented:
no-target x2, dp4a, mask, quantize-types), 818 (borg HIP build rc0), 819 (socrates perf first pass -
b135 bench crash found), 824 (perf A/B clean battery rc0), 825 (R9700 tiles rc0), 826 (multiseq -
flag error, superseded by direct cells 04:3x). foreign_policy=fit throughout, no foreign lanes
touched, nothing killed. borg reserved-idle used per brief.

### Session fixes touching the working tree (for orchestrator commit)
ggml/src/ggml-cuda/{common.cuh,quantize-types.cuh,kvq-attn-launch.cuh,fwht.cuh,fwht.cu,
mmq-hopper-q1.cu,fattn-posmask.cuh,gated_delta_net_l8.cuh,gated_delta_net_l8p.cuh,
top-k-select.cuh,internal-ops.cu}; jobs/{p3bench.sh,p3perf-ab.sh,p3r9700.sh}.

### Post-fix CUDA rebuild verification (mask/include changes)
socrates b135 full llama-cli rebuild after the dp4a-include + 24-site FULL_THREAD_MASK + quantize-types
changes: [100%] Built target llama-cli, zero error lines (build-verify-maskfix.log), runtime decode
smoke rc=0. The mask fix is CUDA-value-neutral (uint32 cast of 0xffffffffffffffffULL = 0xffffffff).

## Debug build matrix leg (2026-12-19, submitter p3-debug-cuda, this session)

Scope: the P3 build-matrix leg that no lane ran (Leg 3 of 'P3 remaining legs': Debug CUDA build of
the rebranch tree, i.e. the FA-region static_assert / debug-assert / uninitialized-member
warnings-as-errors compile check plus a tiny Debug decode).

- Provenance: source = git archive of rebranch/merge-1 d5b6ddfca1afbd48d7844356efafee08b638baa5
  (NOTE: the brief's HEAD 93839b177a was stale - one commit landed after the brief was cut: d5b6ddfca1
  'plans(upstream-rebranch): P4 draft'). ggml-impl.h sha256 9ff398d0452ea532... matches the HEAD marker
  recorded in the Leg-4 R9700 manifest.
- Transport: origin does NOT carry rebranch/merge-1 (ls-remote: only plans/upstream-rebranch); the
  initial `git push origin rebranch/merge-1` from the Mac did not complete (no consent for direct
  socrates writes / bundle path). Stage used a jobd job fetching directly from the Mac clone over
  SSH (git+ssh://caimlas@10.9.8.199/Users/caimlas/git/prismml-looped-llama.cpp rebranch/merge-1),
  then `git archive <tip> | tar -x` into ~/rebranch-cuda-build/src-dbg (9392 files). jobs/
  p3-debug-build.sh (stage|configure|build phases) is the reusable driver.
- CARRIED working-tree fix (applied on top of the tip via jobs/p3-dbg-carried.patch, jobd 880
  'CARRIED_PATCH_APPLIED'): ggml/src/ggml-cuda/fattn-posmask-launch.cuh launch_fattn_posmask_prefill
  K/V s-stride args nb11/nb12/nb13 + nb21/nb22/nb23 divided by sizeof(half2) instead of sizeof(half).
  Both-parents verification: the posmask prefill kernel ABI (fattn_posmask_prefill_kernel_t,
  fattn-posmask-launch.cuh:105) uses upstream's s-stride convention (int32_t s11/s12/s13...), i.e.
  strides in half2 UNITS for F16 K/V (matches launch_fattn fattn-common.cuh:1177
  `nb11 / sizeof(T_K_stride)` with T_K_stride=half2 for F16, and fattn-mma-f16.cuh:2226 which
  reconverts `stride_K = s11 * sizeof(half2)`). The committed launcher divided by sizeof(half),
  i.e. passed 2x the element stride -> every posmask prefill read strided 2x. Fork parent
  (6f20a5451e / 4187838eab) never had this launcher (its fattn kernel call passes raw nb in BYTES
  against the fork nb-ABI); the merged s-ABI form is upstream-shaped, so upstream master is the
  reference parent and the fix restores its convention. This is a CORRECTNESS fix the Debug build
  would not catch (silent wrong-stride, not an assert) - found by static diff during the debug-leg
  pre-flight, logged here for the orchestrator to commit with the leg.
- Configure (jobd 882, socrates, CUDA 12.8 /usr/local/cuda nvcc, gcc 13.3.0):
  cmake src-dbg -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Debug -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_APP=OFF
  -DCMAKE_CUDA_ARCHITECTURES=86 -> CMAKE_RC=0, b135-dbg/ build dir (first Debug-configured CUDA
  build dir on any lane).
- Build (jobd 886, cpu queue pinned to socrates - compilation needs no GPU; the gpu-queue submit 883
  sat behind foreign job 874 (gh149 bench build+repro, another session) under foreign_policy=fit;
  never preempted, never killed): cmake --build b135-dbg --target llama-cli -j 8. Progress +
  verdict appended below when terminal.

### Debug build result: PASS - llama-cli (Debug CUDA sm_86) links clean, zero compiler errors

- All 379 compile objects (ggml-cuda + FA instance TUs + src Unity TUs + tools) compiled with ZERO
  nvcc/gcc errors under Debug (-g, asserts live: GGML_ASSERT present x36 in libllama.so, x211 in
  libggml-cuda.so; binary 'with debug_info, not stripped'). The Debug-only failure classes the leg
  was hunting (static_asserts, uninitialized-member warnings-as-errors, debug-only asserts in the
  FA/kvq region) did NOT fire - the P1 reconciliation tree is Debug-clean apart from the two
  mechanical issues below. Pre-existing warnings only (-Wunused-variable qwen35-looped.cpp:730,
  -Wcast-qual kvq-store), same class as Release.
- Build NOT clean on the first pass. Two non-Debug-specific defects found and fixed (both
  verified against both parents / both fixes already exist on sibling branches):
  1. (BUILD MACHINERY, jobd 886) cmake_symlink_library race under -j8 duplicated the libggml link
     rule; the dangling bin/libggml.so.1 -> deleted .so.1.3.0 then broke the libllama link with
     'No rule to make target'. Not a tree defect. Fixed by removing dangling symlinks + rebuild
     (jobd 901).
  2. (REAL BUILD DEFECT, jobd 901 -> 902 -> 911) 65 undefined refs at link: 64x
     ggml_cuda_flash_attn_ext_mma_f16_case<..., (ggml_type)2/8> (Q4_0/Q8_0 KV mma instances) +
     1x ggml_cuda_should_use_mmvf(ggml_type, int, int, int64_t*, size_t*, int64_t) (6-arg form).
     ROOT CAUSE (both-parents diffed):
     a. ggml/cmake/common.cmake ggml_cuda_fattn_instances: the fork-era single-type-prefix mma
        glob was gated on `TYPE_K STREQUAL TYPE_V` using the stale foreach TYPE_K/TYPE_V loop
        variables (last iteration = pq2_0m-pq2_0m -> gate never true for q4_0/q8_0), so the
        32 fattn-mma-f16-instance-q4_0-*/q8_0-* TUs never entered the build while fattn.cu kept
        referencing their symbols. FIX: parse the type pair out of ${COMBINATION} per iteration
        (COMB_TYPE_K/COMB_TYPE_V). Byte-identical to cherry-pick 9c91e12fc3 on impl/gh138-mmqa
        (same fix, found there during the #144 gate cells). Applied to the staged src-dbg and
        reconfigured (jobd 902: DependInfo gains 16 q4_0/q8_0 mma instance targets, jobd 911
        compiles them clean).
     b. mmvf.cuh/ggml-cuda.cu ABI split: the tree declares+calls the FORK's 6-arg
        ggml_cuda_should_use_mmvf(type, cc, warp_size, ne, nb, ne11) in 4 sites of
        ggml-cuda.cu (2462/2710/2720/5708), but defines+declares upstream master's 8-arg
        (tensor, type_src1, type_dst, cc, warp_size, ne11, mul_mat_id, nchannels_y) in
        mmvf.cu:1023/mmvf.cuh:19 (fusion.cu:137/139 use the 8-arg form and link fine).
        Upstream ggml/master REMOVED the 6-arg form (mmvf.cuh has only the 8-arg decl); fork
        looped-qwen35 mmvf.cuh has ONLY the 6-arg decl and mmvf.cu ONLY the 6-arg def. The
        merge kept upstream's definition side and the fork's call side. FIX: pointed the 4
        stale 6-arg call sites at the 8-arg form (src0 tensor + src1->type + dst->type +
        mul_mat_id=false). Semantics: the sites gate F32-src1/F32-dst plain-MAT nodes where
        the 8-arg's BF16/FP8-src1 handling and mul_mat_id rule are no-ops, so routing
        behavior is identical to the fork parent (value-preserving; same node class takes
        the same MMVF-vs-MMF route). Applied via jobs/p3-debug-build4.sh python patch
        (4 replacements, verified by grep; jobd 911 BUILD4_RC=0).
- NOTE for the orchestrator: fix (a) is already committed on impl/gh138-mmqa as 9c91e12fc3
  (common.cmake part); fix (b) exists ONLY in this working staging area
  (/home/caimlas/rebranch-cuda-build/src-dbg/ggml/src/ggml-cuda/ggml-cuda.cu) - it needs to be
  committed to rebranch/merge-1. Verified linkage facts: the RELEASE b135 build links with no
  should_use_mmvf undefined ref and its ggml-cuda.cu.o carries UNDEF only for the 8-arg form,
  i.e. the socrates-local release tree (~/rebranch-cuda-build/src) already carries the 8-arg
  call sites - while the freshly archived tip d5b6ddfca1af still has the 6-arg call sites
  (mmvq/mmq files show no diff 2343f16462..d5b6ddfca1af, so the local fix was never committed
  to the branch). The Debug leg surfaced this drift between the socrates-local release src and
  the actual branch tip. ORCHESTRATOR ACTION: commit the mmvf 8-arg call-site fix (this
  session's form) to rebranch/merge-1; a fresh clone of the tip cannot link libggml-cuda.so
  without it (Rebuild-from-archive proof: jobd 886/901).

### Debug verify: PASS - tiny decode rc=0 (jobd 914, socrates:0 RTX 3090 sm_86)

- Recipe per brief: llama-cli (Debug) -m Bonsai-PTQ1_0-stock.gguf -p test -n 4 -ngl 999 -fa on
  --temp 0 --seed 42 -> DEBUG_DECODE_RC=0, generation completes ("anmar333", 4/4 tokens,
  Generation 11.7 t/s), rep 2 DEBUG_DECODE_RC_R2=0. No GGML_ABORT/GGML_ASSERT/CUDA error/SIGSEGV
  anywhere. Single-GPU (CUDA_VISIBLE_DEVICES=0) reruns: rc=0 x2 more (warm + --no-warmup).
  -fa off legs: 3090 rc=0 (Generation 18.3 t/s), 3060 rc=0 (20.3 t/s). Evidence:
  socrates:~/rebranch-p3-evidence/debug-decode-*.log (7 files).
- The FIRST jobd-914 run (no CUDA_VISIBLE_DEVICES) aborted rc=134 on device 1 (Tesla V100
  PG500-216, sm_70): 'no kernel image is available' - the Debug build was configured
  CMAKE_CUDA_ARCHITECTURES=86 ONLY (matching the pre-existing b135 Release convention), so there
  is no sm_70 cubin for the V100. This is a BUILD-CONFIG scope decision (sm_86-only per the
  release lane convention), not a Debug-code defect: the identical failure would occur with the
  Release b135 binary. All prior b135 cells pinned CUDA_VISIBLE_DEVICES=0 (3090). Multi-GPU
  sched splits onto the V100 at -ngl 999 without the pin; recorded here so future multi-GPU
  cells either pin the device or build 86;70. Logs:
  rebranch-p3-evidence/debug-decode-multigpu-kernel-image-issue.log.
- CPU -ngl 0 legs from an ssh TTY hang in conversation-mode stdin (not a defect; jobd runs with
  closed stdin complete). Not pursued further; the GPU decode is the brief's verify bar.

### jobd ledger (this leg)

862 (probe), 871/876 (stage: origin lacks rebranch/merge-1 - 'not our ref'), 877 (fetch from Mac
clone over git+ssh OK), 880 (stage OK, carried posmask patch applied), 882 (configure OK), 883
(gpu-queue submit, no_fit behind foreign 874, withdrawn by never starting), 886 (build run 1:
all objects compile 0 errors; cmake symlink race + 65 undef), 901 (symlink fix + undef reveal),
902 (cmake glob fix + reconfigure + rebuild: only mmvf undef remains), 911 (mmvf call-site fix +
BUILD_RC=0), 914 (verify cell: rc=0 x2 + follow-ups). foreign_policy=fit throughout; foreign
jobs (874 gh149 on 3090, 885 on 3060, 820/851/852 borg, 838 V100) never touched; one stuck
gdb/llama-cli pair from an interactive CPU-hang probe was left to its own timeout (gone on
recheck, nothing killed by us).

### Files for orchestrator commit

- jobs/p3-debug-build.sh, p3-debug-build2.sh, p3-debug-build3.sh, p3-debug-build4.sh,
  p3-debug-verify.sh (reusable leg drivers, local repo jobs/)
- .scratch/p3-dbg-carried.patch (the posmask half2 stride fix - see carried-fix note above;
  the same fix landed as 4de0f90129 '#149' AFTER this leg staged d5b6ddfca1af, so the tip is
  already fixed - the carried patch is superseded by that commit)
- STILL REQUIRED on rebranch/merge-1 (verified present at tip 4de0f90129 as MISSING):
  1. ggml/src/ggml-cuda/ggml-cuda.cu mmvf 8-arg call-site fix (4 sites: 2x should_use_mmvf(src0->type,
     1x src1->type, 1x w->type) - exact diff = socrates:~/rebranch-cuda-build/src-dbg/ggml/src/
     ggml-cuda/ggml-cuda.cu (this session's patched form) vs tip). Fresh tip clones cannot link
     libggml-cuda.so without it (jobd 886/901 proof).
  2. ggml/cmake/common.cmake COMB_TYPE fix = cherry-pick 9c91e12fc3 (on impl/gh138-mmqa only;
     grep COMB_TYPE_K on tip = 0 matches). Without it the q4_0/q8_0 mma instance TUs are not
     globbed and the link fails with 64 undefined mma_f16_case<.., Q4_0/Q8_0>.




## '#149 RESOLVED: llama-bench pp>=512 illegal access - posmask launcher passed half-unit strides to the half2-ABI FA kernels

### Root cause (compute-sanitizer + SASS + fork-vs-rebranch ABI diff, jobs 847-874, socrates 3090 sm_86)
- memcheck on b135 pp512 n4: 7x `Invalid __global__ read of size 16` in `flash_attn_ext_f16_posmask<256,256,64,1,false,false,F16>`
  via `ggml_cuda_flash_attn_ext_mma_f16_case`, reads ~12.3 KB past a 32 MiB K-cache allocation, i.e. rows past the
  last (z_KV, row) of the cache: the kernel walked K/V rows at 2x the correct stride.
- Root cause: `launch_fattn_posmask_prefill` (fattn-posmask-launch.cuh:410-411) passed the K/V strides as
  `nb11/sizeof(half)` etc. - the FORK convention (fork kernel took raw byte strides and divided in-kernel).
  The #135/#148 reconciliation put the posmask mma/tile KERNELS on the upstream ABI (`fattn_posmask_prefill_kernel_t`
  = upstream fattn_kernel_t + kpos/qpos/n_window tail; kernel does `stride_K = s11` in half2 units for F16, matching
  launch_fattn fattn-common.cuh:1177 `nb11 / sizeof(T_K_stride)` with T_K_stride = half2) but the launcher kept the
  fork's sizeof(half) division -> every K/V row/head/sequence read landed at 2x offset. In-bounds for small n_kv
  (pp128 read adjacent cache memory silently), faulted once 2x-strided z_KV/rows crossed the allocation end
  (pp>=512 n>=4). llama-cli "unaffected" was luck of allocation layout (it faulted too at pp2048, job 850).
- Fix (1 line pair): divide nb11/nb12/nb13 + nb21/nb22/nb23 by sizeof(half2) in the posmask launcher.
  Upstream master is the reference parent for the s-ABI form; fork never had this launcher.
- Provenance: staged src fattn-posmask-launch.cuh sha256 5aea4e02cfee1ff05b83ac4e1c9eddd8888b2b15ee33bcb1de2099aebcef8066
  (was ec9248033d...), rebuilt in b135 (BUILD_RC=0, jobd 874).

### Verify (jobd 874 + 889, socrates:0 RTX 3090, CUDA 12.8, b135)
- pp512 n4 r1 repro: RC=0, 361.04 t/s pp512 (was GGML_ABORT/core dump, repro x4 before).
- Full sweep pp64..pp2048 n128 r3 + b620 premerge (jobd 889): both RC=0, zero sanitizer-visible faults.
  Evidence: socrates:~/rebranch-p3-evidence/gh149-150/bench-b{135,620}-full.md.
- llama-bench is unblocked: full pp-shape coverage restored on the rebranch build.

## '#150 ASSESSED: prefill regression triage + re-measurement (post-#149 fix, jobs 889-893, socrates 3090)

### Fused-SWIGLU MMQ re-enable assessment: NOT the regression source - no re-enable needed
- The '#135 disabled the fork fused-SWIGLU MMQ branches' concern does not apply to this model:
  ggml_cuda_mmq_fusion_supported (mm.cuh) lists Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/NVFP4 only - it NEVER covered
  GGML_TYPE_PTQ1_0 on the fork either (fork mmq.cuh:455 identical list minus NVFP4). The Bonsai PTQ1_0
  FFN gate/up GLU MMQ fusion could not have fired on any tree. The disabled branches are dead for PTQ1_0
  and re-enabling them is a no-op for this workload.
- The paths that DO fire for PTQ1_0 prefill on Ampere: GGML_CUDA_FWHT_MMQ(+_GLU) fused rotation
  (quantize-once for MMQ consumers, ggml_cuda_try_glu_fwht_mmq + fwht_mmq_d4 external-q8 in mmq.cu),
  gated by ggml_cuda_prefill_opt which is ON for Ampere on BOTH trees (identical code, looped-qwen35
  common.cuh:82 == rebranch common.cuh:302). The fork's PTQ1_0 J128 prefill kernel is sm_90+ only
  (cc >= GGML_CUDA_CC_HOPPER gate, identical in both) - not a factor on the 3090.

### Re-measurement vs premerge b620 (medians of 3, -ngl 999 -fa 1, same card, post-#149 build)
| cell        | rebranch b135(+fix) | premerge b620 | delta   |
|-------------|---------------------|---------------|---------|
| bench pp64  | 894.60 +- 66.16     | 1025.95       | -12.8%  |
| bench pp128 | 1239.73 +- 18.30    | 1369.03       | -9.4%   |
| bench pp256 | 1397.28 +- 31.74    | 1533.28       | -8.9%   |
| bench pp512 | 1499.53 +- 6.49     | 1568.01       | -4.4%   |
| bench pp1024| 1498.40 +- 17.64    | 1203.84(±609) | b620 noisy |
| bench pp2048| 1495.83 +- 6.90     | 1469.07       | +1.8%   |
| bench tg128 | 89.10 +- 0.26       | 89.04         | +0.1%   |
| cli pp (~2k)| 430.1 (243.9/430.1/436.5) | 440.8 (440.8/383.5/460.2) | -2.4% - INSIDE the 5% gate (was -16%) |
| cli tg8     | ~43 t/s             | ~44 t/s       | -2%     |

- PREFILL GATE (cli ~600-2k-token depth): PASSES after the #149 fix (-2.4% vs the prior -16%).
  The old -16% cli number was measured THROUGH the corrupted-posmask path (2x-strided reads = garbage
  attention for every kv head at prefill depths, plus retry/cache thrash); the -2.6% bench pp128 was
  real but small.
- Remaining bench-side gap at small pp (-9..-13% pp64-256): A/B'd with GGML_CUDA_FWHT_MMQ=0 (jobd 892/893):
  - b620 FMQ=0: pp128 collapses to 209 t/s (the rotation IS the fork's small-pp prefill engine).
  - b135 FMQ=0: pp128 423 t/s (degrades but survives on the upstream-shaped mmq path), and cli pp is
    unchanged (430 -> 440 median, noise).
  => The rotation is the dominant small-pp path on BOTH trees and is enabled by default on both; the
  residual bench gap is the rebranch rotation's efficiency vs the fork's at pp64-256 (fork quantizes
  once for fewer consumer launches at those shapes), NOT a disabled branch. Quantified best recovery
  without new work: none from re-enabling (nothing is disabled); the pp128 gap needs a per-shape
  rotation-efficiency fix (fork-side tile schedule) - separate perf task, does not block the P3 exit
  gate as defined (cli prefill depth is the gate).
- Correctness note: the #149 stride fix CHANGES prefill numerics (the old build computed 2x-strided
  garbage attention at pp>=512); C-R1/C-R2 gates were verified at decode depths and remain valid, but
  any prefill-depth token-stream comparisons against pre-#149 builds are invalid.

### Final #149 verification cell (jobd 895, socrates:0 3090)
- C-R1 decode binding recipe: rc=0 (decode path unaffected by the launcher stride fix).
- pp512 r3: 1528.12 +- 15.94 t/s; pp2048 r3: 1501.60 +- 8.09; tg128 r3: 88.03 +- 0.47 - vs b620
  pp512 1568.01 / pp2048 1469.07 / tg128 89.04. pp512 now -2.5% (was unmeasurable), pp2048 +2.2%.
- All b135 numbers from the fixed build supersede the P3 Leg-1 table: llama-bench full pp-shape
  coverage restored, no illegal-access aborts at any shape, bench + cli both clean.

## '#152 sm_86 tiles posture: tile-vs-packed decode medians x3 (2026-12-19, socrates:2 RTX 3060)

### Cell
- Issue #152 asks for the sm_86 half of the #136 ruling: LLAMA_KVQ_F16_TILES=1 vs unset,
  same recipe family as the corrected gh67 cell (interleaved arms, medians of 3, clean-card
  guard, tier-2 KVQ). Binding device = the 3060 (same card as the C-R1 binding cells).
- Tree: rebranch/merge-1 tip fa5c1c4868 (includes the #148 contract fix and the
  7ee65d4598-series; fa5c1c4868 is a post-closeout MMQ guard on top). Provenance: the
  staged socrates src tree (/home/caimlas/rebranch-cuda-build/src) is byte-identical to the
  tip across all 1944 tracked C/C++/CUDA sources (sha256 sweep, 0 mismatches - the mmq.cuh
  etc. blobs match fa5c1c4868 exactly), and the b135 binary postdates every src mtime; the
  driver ran an incremental `cmake --build llama-cli` as a no-op proof (BUILD_NOOP_RC=0).
  ggml-impl.h sha 9ff398d0... carries the #148 src[6]/src[7] reconciliation.
- Recipe: llama-cli -m Bonsai-PTQ1_0-stock.gguf -c 8192 -n 256 -ngl 999 -fa on
  --kvq --kvq-tier 2 --temp 0 --seed 42, greedy, T=1, tile/packed interleaved x3 on
  socrates:2 (CUDA_VISIBLE_DEVICES=2), clean-card guard (3 consecutive <2GB samples) before
  every run, gate default OFF at store.cpp:1064 (packed = unset env).
- Dispatch: jobd 1017 (gpu queue, socrates:2 via detached-driver launcher; jobd lease 48
  released early - NOTE: leases on an idle card block jobd admission indefinitely because
  the lease-idle sweep never fires with zero load, so the launcher sat queued ~40 min until
  the lease was released manually. Do not lease-hold a card for a queued jobd job on this
  broker build; foreign_policy=block alone is the correct posture.)

### Results (all 6 runs rc=0, zero GGML_ASSERT/abort/illegal, store engaged tier=host in all)
| arm    | rep | tile_rows | gen t/s |
|--------|-----|-----------|---------|
| tile   | 1   | 119016    | 28.7    |
| packed | 1   | 0         | 32.1    |
| tile   | 2   | 119016    | 28.9    |
| packed | 2   | 0         | 32.4    |
| tile   | 3   | 119016    | 28.9    |
| packed | 3   | 0         | 32.5    |

- MEDIANS: tile 28.9 t/s vs packed 32.4 t/s = **0.892x** (tiles 10.8% slower) at 8k ctx /
  256 gen. Tile enable line present in all tile reps (`kvq f16 tiles: 4102 slot rows +
  gains per (layer, head), 256.4 MiB`), tile_rows=119016 > 0 / tile_stale=0; packed reps
  tile_rows=0 as designed. Greedy stream identical across arms.
- Cross-check vs gfx1201 (#136, corrected gh67 cell): tiles LOSE there too (0.735x @31K,
  0.865x @127K). sm_86 now measured: tiles also lose, 0.892x at the shallow decode point.

### Posture recommendation for the final #136 ruling
Tiles stay default-OFF on BOTH vendors - no per-vendor split is justified. Packed wins on
gfx1201 (0.735x/0.865x) AND on sm_86 (0.892x); the tile path is parked pending the WMMA
port, opt-in via LLAMA_KVQ_F16_TILES=1, deterministic behavior proven (tile_stale=0).
Evidence: socrates:~/rebranch-p3-evidence/gh152/ (driver.log + 12 run logs, jobd 1017).
