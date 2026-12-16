# 00: async-publish join/wait audit (for gh #126 fixer)

READ-ONLY static audit. Tree: plan/loopres worktree @ b8a9aaf23e. All file:line
cite src/llama-kvq-store.cpp / src/llama-kvq-pool.cpp / src/llama-graph.cpp /
src/llama-context.cpp / src/llama-graph.h on this tree (line numbers verified
this session). No code changed, no commits. Confidence: [H] = read the cited
line; [M] = inferred, not executed (no GPU run here).

Inputs: gh #113 (+2 owner comments), gh #126, plans/loopres/master.md
wave-3 outcome (store enabled + dense graph hangs at pages=4/16; 8K pages=1
decodes; NOT loopres-specific - plain --kvq hangs identically).

---

## 1. Every cv/wait/poll site in the kvq publish + worker path

### 1a. The publish cv (pub_m / pub_cv / pub_state) [H]

State machine (store.h:1102-1118): 0 idle, 1 fitting on worker, 2 fit done
(join applies), 3 fit failed (join warns).

- SET 1: publish_chunks store.cpp:1963 `pub_state.store(1, release)` then
  submit_publish (worker.cpp:411-417, notify cv_job). Only producer of state 1.
- SET 2/3: worker loop store.cpp:357-361 under st.pub_m, then
  `st.pub_cv.notify_all()` (:361). Only producer of 2/3.
- WAIT: join_publish store.cpp:2092-2106; the blocking wait is :2097
  `pub_cv.wait(lk, pub_state != 1)`.

join_publish callers (all three, complete) [H]:
1. store.cpp:1139 set_n_coarse - NO runtime caller on this tree (grep: zero
   external callers; seq_bounds declared at store.h:742 has no definition in
   the .cpp - dead). Dead on the live path.
2. store.cpp:1847 release_from (via release_all :1871) - NO runtime callers.
   Dead on the live path.
3. store.cpp:1913 publish_chunks - reached only when pub_state != 1
   (:1909-1913: state 1 SKIPS with an early return :1910-1912). So this call
   sees only states 2/3: the cv-wait predicate is already true, :2097 never
   blocks here.

Conclusion [H]: on this tree the blocking cv-wait at :2097 is unreachable
from the decode path. The gh #113 issue-body mechanism ("cv-wait serializes
per token") is refuted at file:line level, same as the owner's comment.

### 1b. Worker thread (prefetch + publish jobs) [H]

worker struct store.cpp:330-437, one thread, loop :342-397:
- :345 `cv_job.wait(stop || !jobs.empty() || pub_job)` - idle wait.
- :348-366: pub_job runs only when jobs.empty(); runs publish_fit_range on the
  worker, sets state 2/3, notifies pub_cv.
- :367-370: run_prefetch (plan + gather; run_prefetch :1624-1627 first does
  `ggml_backend_event_synchronize(l.ev_read)` - the selection readback event).
- :373-374: `l.done = true; cv_done.notify_all()`.
- :379-394: if l->mir_busy: :380 `cv_done.wait(stop || l->joined)`, then base/
  tail uploads + write_mirror, `l.mir_busy = false`, notify. l.joined is set
  ONLY by mark_joined (:424-430); mark_joined is called only from drop()
  :1639 and from the NON-ring KIND_JOIN path :1724.

Decode-thread waits on the worker:
- :419-422 worker::wait -> :421 `cv_done.wait(lk, l.done)`; store::wait
  :1630-1634 (asserts l.pending). Callers: build_decode_graph :2153-2155
  (`if (lt.pending) wait(lt)`), non-ring KIND_JOIN :1679, drop() :1638.
- :432-435 worker::wait_mirror -> `cv_done.wait(!l.mir_busy)`; used by
  wait_mirrors :1172-1178 and the non-ring join path.

THE WEDGE [H, line-level]: in ring mode (tier=host) the KIND_JOIN copy
callback returns early at :1661-1673 (`return true` :1673) BEFORE the block
containing mark_joined (:1724). drop()/drop_pending (:1164) has no live
caller on the decode path. Therefore, once any prefetch job is running on the
worker, the worker reaches :380 and waits for `l->joined`, which nothing in
ring mode ever sets. The worker is wedged forever with no lock held but never
looping again.

### 1c. gather_pool (store.cpp:225-323) [H]
- :266 helper idle wait; :314 run() waits n_left == 0. Self-contained, joins
  its helpers; no cross-dependency with pub_cv. Benign.

### 1d. Page pool (llama-kvq-pool.cpp) [H]
- pool thread run() :260-327, idle wait :269; allocations/frees serialized on
  the pool thread (pinned frees sync the device, CA-16).
- :172-186 wait(page): decode thread waits `cv_done.wait(stop ||
  st[page] >= ST_READY)` :183. Called from acquire_pages store.cpp:1814.
- :147-150 wait_frees: waits until the pool is fully drained. Called from
  acquire_pages :1801 on the host_fits miss path only.
- trim/queue/queue_ahead: notify-only, no decode-thread wait.

### 1e. Backend event waits on the decode path [H]
- issue_tail :1208-1243, issue_base :1189-1203, read_ring :1245-1258: event
  record/wait on backend_main / backend_cp / backend_bu streams. Ring KIND_JOIN
  (:1661-1673) is upload-only: it never waits on the worker.
- store::synchronize :858-868: synchronous wait on all three streams; called
  from llama_context::synchronize (llama-context.cpp:1135, :1145) - cheap
  stream drains, not a full-store cv barrier.

## 2. Multi-page decode sequence: where pages >= 4 diverges from pages = 1

Flow of one decode token in ring mode (packed arm, loopres on) [H]:

1. poll() store.cpp:1354-1414: accepts the ubatch (1 seq, contiguous pos,
   n <= 64), sets ub_lo/ub_hi, then :1410 `publish_chunks(seq_id)`, then
   :1412-1413 `is_packed = true; epoch++`.
2. publish_chunks :1904-1981: in-flight async skip :1909-1913; boundary
   :1915-1917 `bound = kvq_test_publish_boundary(ub_lo, n_crow)`
   (store.h:121-123: floor to chunk), `if (bound <= q.n_coarse) return`.
   THIS is the pages=1 vs pages>=2 fork: with chunk_rows=8192 frozen
   (llama-kvq-params.h:22) and a 1K prompt at 8K ctx, ub_lo stays < 8192 so
   bound == 0 == n_coarse forever: NO publish ever runs, n_coarse stays 0.
   At a >= 8K-position prompt the first decode poll crosses a boundary:
   reserve(seq, bound) :1919 -> 1794-1843 -> acquire_pages -> pool waits
   (:1801/:1814) -> page-rows memcpy :1929-1946 -> fit (sync inline
   :1983-1994 or async handoff :1948-1967) -> finish_publish :2039-2043 sets
   n_coarse = bound. The report's "pages>=4" is "publish actually runs"
   (28K prompt crosses 3 boundaries at once on the first token; 32K ctx =
   4 pages total, n_pg = n_chunk + n_sq - 1, store.cpp:533/:729).
3. finish_publish moves n_coarse > 0 in BOTH modes (sync inline at :1992;
   async at :2102 inside join, which on this tree only runs from
   publish_chunks :1913 at the NEXT publish attempt). fetch_state
   (store.cpp:1891-1897, store.h:115-117) becomes >= 1 the moment
   n_coarse > 0 - mode-independent.
4. Graph build (next token): build_decode_graph store.cpp:2121-2200.
   :2145-2155: with fetch_state(il_t) >= 1 and il_t == il + lead
   (kvq_test_pf_place store.h:669-671), the KIND_PREFETCH anchor for layer
   il + lead is placed - and if lt.pending, :2153-2155 `wait(lt)` ->
   worker::wait :421.
5. Graph compute: the anchor fires the KIND_PREFETCH callback :1728-1774:
   selection readback, `l.pending = true` :1771, `work->submit(l)` :1773
   (submit :399-409 sets mir_busy = true, notify cv_job).
6. Worker: pops the job, run_prefetch, `l.done = true` :373, then hits
   :380 `cv_done.wait(stop || l->joined)` - l.joined never set in ring mode
   (see 1b). Worker wedged. All later jobs stay queued; their layers keep
   pending = true, done = false.
7. Next token's build: the first anchor whose target layer has pending &&
   !done blocks the DECODE THREAD at :421 forever. No token, no further
   rebuild, GPU 0%. This is the exact gh #109 comment scenario (:2149-2154)
   but worse than the authors assumed: the pending job is not merely
   "callback dropped", it is wedged inside the worker, so the join-first
   remedy deadlocks.

Divergence summary: the single fork is n_coarse > 0 (step 2/3). pages = 1
(8K ctx) never publishes -> no anchors -> no submit -> no wedge. pages >= 2
(observed >= 4) publishes -> anchors arm from the next graph -> wedge at the
following build. It is NOT per-page serialization of the fit and NOT a wait
for ALL pages; it is an anchor-arming side effect of the first successful
publish. The publish of multiple chunks at once (c0=0, c1=3 on the first
token at 28K, pub_pages store.cpp:1927) only scales the one-time fit cost.

Dense-arm amplifier (both arms show the hang; NOT loopres-specific) [H]:
even when the build gate refuses the packed path (plain --kvq at T=3,
llama-graph.cpp:121 + :3433-3438), process_ubatch still runs poll
(llama-context.cpp:2075-2077) and poll still bumps epoch :1413. The reuse
gate (llama-graph.h:1096 kvq_store/kvq_epoch, llama-context.cpp:3454
packed_epoch(), store.h:716-719) then forces a FULL graph rebuild on every
accepted poll. Combined with the one-time multi-page fit on the decode
thread, this is the rebuild-every-token loop + near-zero GPU utilization
seen in #126 ("kvq refused, loop passes = 3" is the ctor line
qwen35-looped.cpp:476, printed once per rebuild in both arms).
[M] static reasoning cannot split the dense arm into "wedged" vs
"minutes-per-token rebuild"; the packed arm's wedge at :421/:380 is
line-level certain.

## 3. gh #113 claim check: per-token full-store synchronize scaling with pages?

Claim: "join_publish cv-wait serializes decode, the wait lands per-token,
async 3x worse at 31K" [H refuted in mechanism, [M] plausible in effect]:

- No per-token cv-wait exists (see 1a: the only reachable join call site is
  state-gated to non-1, :1909-1913).
- No per-token full-store synchronize exists. store::synchronize (:858-868)
  is a stream drain called from llama_context::synchronize
  (llama-context.cpp:1135/:1145); it waits for the store's streams to go
  idle, cost does not scale with page count.
- What DOES scale with the async window: while the worker's fit runs,
  n_coarse reads the OLD value (finish_publish is the only writer,
  :2041/:2102), so every overlapped token's tail view
  (`n_tail = min(ub_hi, n_cell) - n_coarse`, :2193-2199 and the prefetch view
  :2160-2166) spans the whole unpublished region, and issue_tail
  (:1208-1243) uploads that full window per layer per token. Plus the fit's
  all-core fan (kvq_test_fit_threads store.h:535-545 defaults to
  hardware_concurrency) and its blocking per-page uploads (:2021-2033)
  contend with live decode. That is the 3x-worse effect class: degraded
  geometry during the fit + CPU/copy contention, not cv serialization.
  Matches the owner's second #113 comment (overlap-vs-contention split).

## 4. Verdict

MOST LIKELY HANG LINE (gh #126, packed/loopres arm):
  src/llama-kvq-store.cpp:421 - worker::wait `cv_done.wait(lk, l.done)`
  reached from build_decode_graph :2153-2155 (`wait(lt)` on a pending,
  not-done prefetch target layer), because the worker is wedged at
  src/llama-kvq-store.cpp:380 - `cv_done.wait(lk, stop || l->joined)` -
  and l.joined is never set in ring mode: the ring KIND_JOIN callback
  returns at :1673 before mark_joined (:1724). The wedge arms exactly when
  the first publish moves n_coarse > 0 (boundary crossing; pages >= 2,
  observed >= 4). Secondary/parallel mechanism in the dense arm: the
  kvq_epoch reuse gate (store.cpp:1413 + llama-graph.h:1096) rebuilds the
  graph on every accepted poll, multiplied by the multi-page fit cost.

DOES SYNC PUBLISH (LLAMA_KVQ_ASYNC_PUBLISH=0) AVOID IT? NO [H]:
  - The wedge depends on n_coarse > 0 arming the anchors (fetch_state >= 1),
    which finish_publish sets identically in sync mode (:1992 inline, same
    function as the async join applies at :2102). Mode-independent.
  - The epoch rebuild-per-poll is mode-independent.
  - The async env only moves WHERE the fit runs (worker vs poll thread,
    :1949-1967 vs :1983-1994). "Use sync publish" is NOT a valid immediate
    mitigation for the #126 gate cells.
  Mitigations that DO avoid the hang path today:
  - LLAMA_KVQ_DISABLE=1 (llama-graph.cpp:93): kills the store; gate cells
    lose kvq entirely (dense), so it unblocks the band re-run only without
    kvq measurements.
  - Keep ctx/prompt below the first chunk boundary (bound == n_coarse == 0,
    :1916) - what already "works" at 8K; not a real option for 32K/128K.
  Fix directions for the fixer (from this audit):
  a) make the ring KIND_JOIN path drive the worker lifecycle (mark_joined or
     skip the mir_busy handoff in ring mode) - removes the :380 wedge; AND
  b) re-examine whether KIND_PREFETCH anchors should arm at all while
     `!pages ready / publish in flight`, and whether pending-forever layers
     need a timeout/force-drop; AND
  c) consider gating poll's epoch bump (or the reuse miss) so dense-refused
     builds do not rebuild every token - the dense-arm amplifier.

## Appendix: wait-site table (file:line, condition, notified by)

- store.cpp:2097  join_publish pub_cv.wait   cond: pub_state != 1
  notified: worker :361 (sets 2/3). Unreachable-blocking from decode [H].
- store.cpp:345   worker cv_job.wait          cond: stop || jobs || pub_job
  notified: submit :407, submit_publish :416, dtor.
- store.cpp:380   worker cv_done.wait         cond: stop || l->joined
  notified: mark_joined :429 - NEVER in ring mode [H: the bug].
- store.cpp:421   worker::wait cv_done.wait   cond: l.done
  notified: worker :374 after run_prefetch. Hang line via :2153-2155.
- store.cpp:434   wait_mirror cv_done.wait    cond: !l.mir_busy
  notified: worker :394.
- store.cpp:266   gather helper cv_work.wait  cond: stop || gen != seen
  notified: gather_pool::run :287.
- store.cpp:314   gather_pool::run cv_done    cond: n_left == 0
  notified: helpers :275.
- pool.cpp:149    wait_frees cv_done.wait     cond: pool fully drained
  notified: pool thread :282/:294/:310/:318.
- pool.cpp:183    pool::wait cv_done.wait     cond: st[page] >= ST_READY
  notified: pool thread alloc/free completions.
- pool.cpp:269    pool thread idle cv_work    cond: stop || todo || todo_free
  notified: queue :169, trim :141, dtor.
- store.cpp:1625  event_synchronize(ev_read)  readback event from :1765-1770
- :1208/:1221/:1226/:1247/:1686/:1695/:1708/:1718-1719/:1755: backend event
  waits on main/cp/bu streams (ordering, self-notifying).
