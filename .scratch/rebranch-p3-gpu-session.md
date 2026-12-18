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
