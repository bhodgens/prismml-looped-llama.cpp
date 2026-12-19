# gh #113 triage: why LLAMA_KVQ_ASYNC_PUBLISH is 3x slower than sync (CA-44)

Status: READ-ONLY triage, no code. Anchors @ fb4a28252 (looped-qwen35 origin tip);
CA-44 was measured on the older tree d88e97a9b (call structure identical, line
numbers shifted). Companion doc: .scratch/gh110-mitigations.md (M1).

## 1. Headline: the issue-title mechanism is refuted at file:line level

The title says "join_publish cv-wait ... lands per-token instead of
per-chunk-boundary". There is NO per-token join site on any tree:

- join_publish() is src/llama-kvq-store.cpp:2122-2137 (fb4a28252;
  :1958-1973 on d88e97a9b - the CA-44 memo's ":1958" is the function
  DEFINITION line, not a call site; the mis-cite propagated into the title).
- Its only 3 call sites: publish_chunks entry :1987 (extend path),
  release_from :1921 (page release), set_n_coarse :1123 (rollback). None run
  per decode token in a steady generation.
- The in-flight case SKIPS, it does not wait: publish_chunks :1983-1986 -
  pub_state == 1 -> return, new rows ride the precise tail (gh #64 rule).
  join_publish only consumes a FINISHED publish (state 2/3); its
  pub_cv.wait (:2127) never blocks on a running fit from poll().

So the cv-wait itself cannot be the 3x. The 3x is real (1.7 vs 5.6 t/s,
CA-44) and lives in what async changes AROUND the wait.

## 2. The actual mechanism: the overlap window amplifies, sync amortizes

Paths (fb4a28252):

- Sync: publish_chunks :2043-2050 runs publish_fit_range INLINE in poll(),
  on the decode thread. Decode emits ZERO tokens during the fit (~11 s/chunk
  post-#64; CA-44-era d88e97a9b already had the fan). The fit's wall time is
  paid once, by a thread that was going to stall anyway. After
  finish_publish (:2101-2103) n_coarse = bound and every later token sees
  the SMALL tail view [n_coarse, p1) (build_decode_graph :2226).
- Async: publish_chunks :2024-2040 does the page memcpy stage synchronously
  (:2004-2020), then pub_state = 1 + work->submit_publish() and RETURNS.
  Decode keeps running. The serialization chain is:
  1. Worker ordering: the publish job runs only when jobs.empty()
     (worker loop :341-356) - it queues behind the round's prefetch jobs.
  2. The fit (~11 s of CPU, kvq_test_fit_threads auto-width = ALL hardware
     threads, store.h:461-471) runs on the worker WHILE decode emits tokens.
  3. During the whole fit, n_coarse still reads the OLD value (it moves only
     in finish_publish :2103, reached via join at the NEXT publish entry
     :1987, release :1921, or rollback :1123). Every overlapped token pays
     the PRE-publish geometry: tail view [n_coarse_old, p1) spanning the
     unpublished chunk region - the most expensive per-token state in the
     run, the same class of cost as CA-44's ~4.1 ms/token per 1K-row slope.
  4. The fit's blocking device uploads (ggml_backend_tensor_set per page,
     :2089-2096) and a hardware-wide CPU fan now contend with the LIVE
     decode loop's host-side work (graph build, sched, kernel launch
     stream, sampling) instead of with nothing (sync blocks decode).
  5. Wakeup granularity is one notify per whole publish (:354): no
     incremental progress, so the degraded geometry persists for the entire
     fit duration, not per-page.

Net: sync pays the fit once and tokens before/after it are both cheap-ish.
Async pays the fit AND ~fit-duration worth of tokens at the worst per-token
geometry AND adds fit-vs-decode contention. At CA-44's cell (31,254 tok,
exactly ONE chunk boundary crossing, 64-token measurement window) there is
no amortization: one handoff, one degraded window, whole-window accounting.

Honest caveat: CA-44 ran pre-#71 (CA-50: every packed number before fd93867fd
carried degenerate codes), so the absolute 1.7/5.6 numbers are not re-quoted
as ground truth for the fixed tree; the structural argument above is tree-
independent. The per-token split of the 3x (overlap geometry vs CPU/device
contention) is NOT yet instrumented - one LLAMA_KVQ_STEP_PROFILE cell with
per-token t/s around the boundary crossing on the post-#71 tree would split
the two terms cheaply if anyone ever needs it.

## 3. Would async ever win?

Only if (a) fits are frequent enough to amortize, (b) the overlapped tokens
cost near the post-join geometry, and (c) the fit does not contend with
decode. (b) and (c) fail by construction today: the fit moves n_coarse only
at its end, and it saturates the CPU + device copy path. (a) fails at every
measured depth (chunks_fit 0/1/3 at 31K/65K/127K, gh #110 doc section 0).
With M1 (publish-during-prefill, gh #110 section 2) decode-time publishes
stop existing entirely, so decode never hands off or joins anything: the
async knob has no remaining workload that favors it. The design is not
"unsalvageable" in the sense of broken - the state machine is correct - but
it is dominated: no configuration of the current design beats sync, and M1
removes the problem it was meant to soften.

## 4. Fix options

- F0 (recommended): supersede-by-M1. Do not touch the async path. M1
  (#110 section 2.2) reuses the same worker handoff but NEVER joins from a
  decode step - joins only at next-publish/teardown - and moves the fit to
  prefill where minutes are already being spent. After M1 lands, re-test
  LLAMA_KVQ_ASYNC_PUBLISH once (CA-52 caveat: never re-tested post-#109)
  and close as won't-fix-need-gone if it still loses. Cost: 0 days here;
  M1 is budgeted 4-6 eng-days in #110.
- F1 (fix-in-place, only if M1 is blocked): move the apply to the worker.
  The worker already holds everything finish_publish needs; let it call
  finish_publish directly (worker loop after publish_fit_range, ~:349-354)
  instead of parking state 2 for a decode-side join. join_publish then only
  handles the failure path + teardown. This removes the :1987 join from the
  next publish entry and makes n_coarse move as early as possible. Does NOT
  fix the overlap-window geometry (tokens during the fit still see old
  n_coarse) or the contention - expected recovery is partial. Cost: 1-2
  eng-days + the CA-55-style re-measure cell. Note the ordering hazard the
  current design deliberately avoids (finish_publish touches seqs[]/residency
  read by poll on the decode thread - needs a pub_m-protected read or an
  atomic n_coarse publish; audit set_n_coarse :1122-1146 interplay).
- F2 (not recommended): page-granular n_coarse advance (move n_coarse per
  uploaded page instead of per publish). Fixes the overlap geometry but
  breaks the "never half-published pages" invariant (:2025-2028 comment) and
  the CA-40 bitwise page contract; a new correctness surface for a knob M1
  retires anyway.

## 5. Disposition

Supersede by M1 (gh #110). LLAMA_KVQ_ASYNC_PUBLISH stays default-off and
untouched; the #110 dependency order (section 4, item 5) already schedules
the post-M1 re-test that closes this issue.
