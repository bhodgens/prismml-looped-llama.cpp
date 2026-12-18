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
