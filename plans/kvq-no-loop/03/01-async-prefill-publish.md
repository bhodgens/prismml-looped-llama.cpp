# Async prefill publish - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks using TDD. The gate tests (tests/test-kvq-prefill-async.cpp)
> ALREADY EXIST and are committed - make them pass; do NOT weaken them.
> Do NOT commit. Do NOT use read_file on existing sources. Write once, stop.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** add prefill_poll_async (non-blocking enqueue on the gh#64
  worker) with a synchronous fallback env; never block the prefill caller.
- **Dependencies:** 00T TESTS_VALIDATED
- **Estimated Context:** 65K
- **Budget:** wall 30m | tool calls 110 | thinking full
- **Budget exceptions:** build86 rebuild ~15m detached (socrates) or CPU
  test build (~5m) for ctest
- **Concurrency Group:** B (alone)

## Goal

Extend the existing gh#64 async publish machinery (worker thread, pub_job
queue, fit fan) to the prefill path: `prefill_poll_async(seq, p0, p1)`
enqueues the chunk range and returns immediately; the worker drains fits
and uploads at full fan width; unpublished rows keep riding the precise
tail window (existing behavior). The old synchronous `prefill_poll`
remains, selectable with `LLAMA_KVQ_PREFILL_SYNC=1`.

## Context

- src/llama-kvq-store.cpp:1668 - `prefill_poll` (sync): polls
  `kvq_test_prefill_publish`, then `synchronize()` + `publish_chunks(seq)`.
- src/llama-kvq-store.cpp ~1900 - the worker thread; ~2338 - the fit fan
  + upload implementation; `pub_job` flag (line ~328) - the async publish
  queue slot from gh#64.
- src/llama-kvq-store.h:644 - env knob pattern (LLAMA_KVQ_FIT_THREADS);
  :1267 - fit fan + apply state.
- The decode path already enqueues publishes on the worker (gh#64 default
  async; LLAMA_KVQ_SYNC_PUBLISH opt-out) - copy its enqueue/join pattern
  for prefill.
- Contract C2 (root master.md) is the signature source of truth.

## Verified Anchors

- src/llama-kvq-store.cpp:1668-1684 - prefill_poll + publish_chunks call
- src/llama-kvq-store.cpp:328 - pub_job queue flag
- src/llama-kvq-store.cpp:1900+ - worker thread loop
- src/llama-kvq-store.cpp:2338+ - fit fan + uploads (gh #64)
- src/llama-kvq-store.h:644-650 - env knob read pattern
- tests/test-kvq-prefill-async.cpp - the gate tests you must pass

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// src/llama-kvq-store.h:
void prefill_poll_async(int32_t seq, int32_t p0, int32_t p1);
//   - never blocks the caller; enqueues the range on the gh#64 worker
//   - caller may run the next ubatch before this publish joins
//   - LLAMA_KVQ_PREFILL_SYNC=1 routes to the existing prefill_poll path
// prefill_poll keeps its exact signature/semantics (sync fallback)
```

### What This Leaf Consumes

- The worker thread + pub_job queue (existing) - extend, do not duplicate.
- C3 window knob (KVQ_PREFILL_WINDOW) is leaf 02's - read nothing here.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Add prefill_poll_async to the store: validate range like prefill_poll, then enqueue (worker job) instead of synchronize+publish. Reuse the gh#64 pub_job slot; do not create a second queue. Respect an existing in-flight publish (join semantics identical to the decode path: caller extension waits only at the NEXT poll join, not inside this call) | Modify: src/llama-kvq-store.h, src/llama-kvq-store.cpp | `ctest -R test-kvq-prefill-async` (T2 rows) | symbol undefined => link RED | async rows green | Given a store with LLAMA_KVQ_TEST_GEOM; When prefill_poll_async is called; Then it returns before the publish joins (queue depth increments, no block) |
| T2 | Sync fallback: LLAMA_KVQ_PREFILL_SYNC=1 (presence) routes prefill_poll_async to the old prefill_poll body bit-for-bit | Modify: src/llama-kvq-store.cpp (entry routing) | `ctest -R test-kvq-prefill-async` | fallback cell RED (no route) | fallback cell green; outputs identical to pre-sync build | Given SYNC=1; When called; Then behavior matches the old blocking path exactly |
| T3 | Tail-window correctness: unpublished rows during an in-flight async publish ride precise (existing gh#64 rule) - assert via the store's debug counters or the fit histogram in the gate test | Modify: src/llama-kvq-store.cpp (join path only if needed) | `ctest -R test-kvq-prefill-async` | precision assert RED if async path drops rows | green | Given an in-flight publish; When decode reads the tail region; Then rows outside published chunks serve precise (unchanged) |
| T4 | Wire the prefill call sites: replace prefill_poll calls in the prefill path with prefill_poll_async (grep the call sites; keep prefill_poll itself intact for SYNC) | Modify: src/llama-context.cpp (poll call site(s)) | full build (CPU test build or socrates build86) + ctest gate | call sites still call sync version (not a failure, but async unexercised e2e) | e2e path uses async by default | Given a real prefill; When prefill_poll_async is hit; Then no synchronous publish join occurs on the decode thread |

## Self-Verification Checklist

- [ ] Gate tests green (ctest -R test-kvq-prefill-async)
- [ ] No second queue invented; gh#64 machinery reused
- [ ] SYNC fallback byte-identical to old path
- [ ] No decode-path behavior change (decode async default untouched)
- [ ] No debug artifacts; diff minimal

**DO NOT COMMIT.** Orchestrator commits after review.

## Completion Report Format

1. **Files touched:** store.h/.cpp, llama-context.cpp call sites
2. **Verify command + output:** ctest + build, last 20 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Signature matches C2 exactly
- [ ] Non-blocking property proven by test (not by assertion)
- [ ] Sync fallback intact; decode untouched
- [ ] No new locks/queues beyond gh#64 patterns

Output: APPROVED or specific gaps.

## Notes

- The worker drains at fit-fan width; do not serialize the fan (the whole
  point is prefill no longer waits on it).
- If publish_chunks has an internal synchronize() that assumes caller
  context, hoist that assumption carefully - the decode async path already
  solved this; mirror it.
