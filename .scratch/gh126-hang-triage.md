# gh #126 triage: kvq tier=host decode hang at pages>=4 (32K/128K)

Status: READ-ONLY static triage, no code changes. Anchors: looped-qwen35 tip
6f20a5451e; hang cells ran plan/loopres @ b14aa695 lineage (jobd 413/415,
3090 sm_86); fix 86ef428be2 landed on plan/loopres after the cells. Evidence:
src/llama-kvq-store.cpp, llama-kvq-pool.cpp, ggml/src/ggml-cuda/kvq-attn*.cuh/.cu
(@ 86ef428be2^ = the tree the cells ran), step9-out3 logs on borg
(~/git/kvq-fix-eval-clone/), plans/kvq/master.md CA-58/CA-68/CA-69,
plans/loopres/master.md wave-3, #125 comment thread.

## 1. Root cause (verified at file:line, CUDA path)

`kvq_set_smem` (ggml/src/ggml-cuda/kvq-attn-launch.cuh:982-997 @ 86ef428be2^)
requests the FULL opt-in max for every kvq kernel, once per kernel per device:

    CUDA_CHECK(cudaFuncSetAttribute(kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int) ggml_cuda_info().devices[id].smpbo));   // smpbo = opt-in max

CUDA refuses this with cudaErrorInvalidValue when the kernel carries ANY static
__shared__ (static + requested may not exceed the opt-in max). kvq_coarse has
exactly that: `__shared__ int s_nstd[2];` (kvq-attn.cu:294, the #68 loopres
delta-unpack field rebuild, leaf 03 8c7e86ec4) = 8 static bytes. So the first
`kvq_set_smem<kvq_coarse>` call fails, CUDA_CHECK -> ggml_cuda_error ->
GGML_ABORT("CUDA error"). kvq_prep/kvq_precise only use `extern __shared__`
(kvq_smem) so their opt-in requests succeed; kvq_coarse is the one armed kernel.

The coarse kernel only launches when `a.n_chunk > 0` (kvq_launch in
kvq-attn.cu), i.e. only when n_coarse > 0 at the packed graph's compute. That
is why the failure is gated on the multi-page publish cycle:

- publish_chunks (llama-kvq-store.cpp:2192 looped-qwen35; :1904 loopres) runs
  in poll() on every packable decode ubatch. bound = ub_lo/n_crow*n_crow.
- The publish is a no-op until the first decode ubatch whose ub_lo crosses a
  chunk boundary. When it does, the FIRST publish event is MULTI-PAGE: it
  publishes every whole chunk below the ubatch at once (c0 = 0, c1 = bound/8192
  = 3 chunks at the 28K/32K cell, 15 at the 120K/128K cell), reserving 4/16
  pages from the pool in reserve()->acquire_pages() (pick/take/queue/wait).
- finish_publish (sync path, the default; no LLAMA_KVQ_ASYNC_PUBLISH in these
  cells) bumps n_coarse inline in poll, BEFORE the same ubatch's graph builds.
  So the very first post-boundary decode graph is a packed graph with
  n_coarse > 0 -> coarse launches -> the smem opt-in fires -> abort. This is
  the "multi-page publish/residency join" correlation in the issue title: the
  publish itself is fine; it is the gate that arms the broken kernel launch.

Manifest-vs-mechanism note: the harness symptom reads as a hang (no tokens,
ctor-rebuild loop lines, 0% GPU, "internal terminate" at ~24 min). Statically,
the CUDA path terminates at the first packed coarse launch (GGML_ABORT); the
rebuild-loop lines are the looped model's per-build ctor logging (the same
lines appear 1656x in the PASSING step-9 log - they are noise, not a livelock
counter), and the ~24 min terminate is the harness giving up on a process that
died/stalled at the first decode graph. The 3 instrumented lines in section 4
settle this at runtime.

## 2. Why pages=1 (8K) "works" and why the trigger LOOKS page-count-gated

The 8K cell is "-c 8192, ~1K prompt". A ~1K prompt never reaches ub_lo = 8192,
so no decode ubatch ever crosses the first chunk boundary: publish_chunks
returns at `bound <= q.n_coarse` (0 <= 0), n_coarse stays 0, n_chunk = 0, the
coarse kernel never launches, the broken opt-in call never fires. The store
ENABLES (16 pages... 1 page, ring bound, logs clean) and decode is healthy.

Prediction (cheap falsifier): pages=2 should hang too. "-c 16384" with a
~10K-token prompt crosses one boundary -> 2-page publish -> packed coarse
launch -> same failure. If that cell PASSES, the boundary theory is wrong and
the join-path candidates in section 5 are back on the table.

## 3. Why step-9 (pages=16, 126K, R9700) did NOT hang - the key contrast

Two independent env/protocol differences, either sufficient:

1. BACKEND: step-9 ran the R9700 HIP build (build-hip-step9). Under
   GGML_USE_HIP kvq_set_smem is a NO-OP (kvq-attn-launch.cuh:983-989; the HIP
   no-op was established in fc54ece694 after the RDNA invalid-argument abort).
   hipFuncSetAttribute is never called, so the broken call cannot fire on
   ROCm no matter how many pages publish. The hang cells ran 3090 sm_86 CUDA,
   the only backend where the opt-in is attempted.
2. GRAPH PATH: the step-9 tree (a64fcf0a8 lineage) refuses the packed build at
   T=3 (gh #78 T=1-only gate, pre-T-gate-lift). Verified in the step-9 log:
   1656x "kvq refused, loop passes = 3", 0x "packed attn node built", and the
   decode ran DENSE over the bound host ring (0.79 t/s at 126K - exactly the
   gh #66 PCIe-pull geometry). Dense graphs launch no kvq kernels, so the
   armed kernel is never reached. The 413-415 cells ran the loopres tree whose
   gate PASSES T=3 with --kvq-loopres (and the OFF control arm refused but
   still hung - see section 5).

So "step-9 passed at pages=16" is NOT evidence of multi-page health: step-9
never executed one CUDA packed coarse launch with n_coarse > 0.

## 4. Minimal repro recipe (deterministic, one decode token)

Hardware: any CUDA sm_80+ (the cells: 3090 sm_86). ROCm cannot reproduce (HIP
no-ops the opt-in).
Tree: plan/loopres (any commit from 8c7e86ec4 through 86ef428be2^ carries the
defect; looped-qwen35 tip carries the same kvq-attn-launch.cuh code).

    # ~28K-token prompt (crosses 3 chunk boundaries at first decode), T=3 looped
    llama-server -m bonsai-looped-f32-mtpfixed.gguf \
        -sm none -ngl 999 -fa on -c 32768 -np 1 --jinja \
        --kvq --kvq-tier host        # packed store, no loopres needed ON TREE 86ef428be2^
    # send a completion with a 28K-token prompt, max_tokens 4
    # expected pre-fix: prefill completes (~119 s), then at the first decode
    # ubatch: multi-page publish (3 chunks / 4 pages) -> packed graph with
    # n_coarse=24576 -> GGML_ABORT "CUDA error: invalid argument" at the
    # kvq_coarse cudaFuncSetAttribute (surfacing in the harness as the hang)

CPU-only pin (already landed with the fix): test-kvq-store T25
(test_multipage_publish_cycle, 5 + 16 pages) drives the exact publish-cycle
chunk arithmetic + pool lifecycle; it does NOT execute the kernel, so it is
green on the broken tree too - the abort needs the CUDA device.

Known good at the same geometry (controls): same cell on ROCm (no-op opt-in);
same cell pre-loopres tree at T=3 (gate refuses, dense-with-ring, slow not
hung - 0.79 t/s at 126K per step-9).

## 5. What the smem chain does NOT explain (kept honest)

The OFF control arm (plain --kvq, jobd 413) hung identically, and on that arm
the build gate REFUSES (loopres off) -> the graph is DENSE -> no kvq kernel
launches -> the smem opt-in cannot fire. Two possibilities:

- (a) The abort never happened in the ON arm either (the harness symptom is
  a live hang, not a crash) and the real blocker is shared with the OFF arm:
  the dense-with-bound-ring decode path (gh #66 per-token PCIe pull plus the
  in-poll multi-page fit fan of publish_fit_range blocking the decode thread
  ~4 min per publish event at these geometries) or a sched split/copy stall.
- (b) The ON arm aborted (smem chain above) and the OFF arm has a second,
  distinct defect.

The section-6 lines split (a)/(b) in one run. Static read of the classic
join-path candidates, for whoever picks this up:

- join_publish cv (store.cpp:2446 looped-qwen35): balanced. Worker stores
  pub_state 2/3 under pub_m + notify_all (:353-355); join's predicate waits
  for != 1; the 0->1 transition happens only in publish_chunks; publish entry
  skips (state 1) instead of waiting (gh #64 rule). No missed-wakeup shape.
- pool wait/queue_ahead/wait_frees (llama-kvq-pool.cpp): the gh #76 n_inflight
  fix closed the mid-alloc race; wait()'s predicate st >= ST_READY covers
  ST_FAILED (returns false -> publish stays precise, logged). No hang shape.
- worker mirror wait (store.cpp worker loop :376): NOTE - plan/loopres REMOVED
  `|| st.ring` from the predicate (`stop || l->joined` only). Ring-mode joins
  do call mark_joined when l.pending at the JOIN callback, so the normal cycle
  clears; but any path that submits a prefetch job whose graph is then rebuilt
  without a JOIN/PREFETCH callback (the dense-refused rebuild loop is exactly
  such a window IF a job was ever submitted) blocks the worker forever. In the
  refused/dense graphs no anchors place, so no job is ever submitted - latent,
  not the observed hang. Flagged for the sibling who owns the file.
- #109-family orphaned-prefetch: the pending-join-before-replace handshake
  (:2504-2518) is present on both trees; CA-58's fix holds.

## 6. Three instrumented lines (apply on any hung cell, one run decides)

1. store.cpp, top of publish_chunks after the bound computation (before the
   rows copy):

   LLAMA_LOG_INFO("KVQ126 pub seq=%d c0=%d c1=%d pages=%d bound=%d n_coarse=%d asy=%d\n",
       seq, c0, c1, (int)(c1-c0), bound, q.n_coarse, (int) asy);

   -> timestamps the multi-page publish against the first missing token.

2. llama-graph.cpp, inside the kvq packed branch right before
   build_decode_graph (and once in the refusal arm it already logs):

   LLAMA_LOG_INFO("KVQ126 packed build il=%d n_coarse=%d n_chunk=%d eligible=%d\n",
       il, (int) kvq_store->n_coarse_pub(), (int)(kvq_store->n_coarse_pub()/
       kvq_store->chunk_rows()), (int) kvq_build_eligible);

   (or read the store's n_coarse via an existing accessor) -> says whether the
   graph that failed to produce a token was PACKED (smem path live) or DENSE
   (OFF-arm path).

3. kvq-attn-launch.cuh, kvq_set_smem CUDA branch, before/around the attribute
   call:

   cudaError_t e = cudaFuncSetAttribute((const void *) kernel,
       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes_req);
   LLAMA_LOG_INFO("KVQ126 smem req=%zu static>=8 optin=%zu rc=%s(%d)\n",
       nbytes_req, smpbo, cudaGetErrorString(e), (int) e);

   (nbytes_req = the launch size under the 86ef428be2 scheme, smpbo under the
   broken one) -> a failed rc here with line 2 showing "packed" pins the smem
   chain; no line 3 with line 2 showing "dense" pins the OFF-arm path instead.

Read-out: hang right after [1]+[2 packed]+[3 rc!=0] -> smem chain confirmed
(fix = 86ef428be2, already landed). [2 dense], no [3] -> OFF-arm dense+ring
path; next probe is LLAMA_KVQ_DENSE_FALLBACK=1 on the same cell (dense without
the ring override) plus the publish cadence from [1].
