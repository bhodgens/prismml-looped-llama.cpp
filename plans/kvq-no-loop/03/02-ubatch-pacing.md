# Ubatch pacing window - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks using TDD. Gate tests exist (tests/test-kvq-prefill-async.cpp)
> - make them pass; do NOT weaken them. Do NOT commit. Do NOT use read_file
> on existing sources. Write once, stop.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** bound the number of in-flight async publishes with
  KVQ_PREFILL_WINDOW; the prefill caller extends ubatches while the worker
  drains, up to the window, then joins the oldest.
- **Dependencies:** 01 REVIEWED (owns the queue this paces)
- **Estimated Context:** 50K
- **Budget:** wall 25m | tool calls 80 | thinking full
- **Budget exceptions:** build86 rebuild ~15m detached / CPU test build ~5m
- **Concurrency Group:** C (after 01: shared llama-context.cpp surface)

## Goal

The staging pipeline must not queue unbounded chunks (host RAM) nor starve
the GPU (sync today). A window of N in-flight publishes (default 2) keeps
the worker fed while the GPU keeps prefilling: when the caller would
enqueue beyond the window, it joins the oldest publish first (bounded
wait), then enqueues. This is the DMA-queue-depth analogy; env 0 restores
the fully-synchronous old behavior.

## Context

- Contract C3 (root master.md): `KVQ_PREFILL_WINDOW=<N>` (default 2,
  0 = old sync), `LLAMA_KVQ_PREFILL_SYNC=1` (01's fallback, takes
  precedence over the window).
- 01's prefill_poll_async is the enqueue point; the window lives beside it
  (store state, not a second queue).
- Read the knob once at store init (llama-kvq-store.h:644 pattern).

## Verified Anchors

- src/llama-kvq-store.h:644-650 - env read pattern
- src/llama-kvq-store.cpp - 01's prefill_poll_async + pub_job state
- tests/test-kvq-prefill-async.cpp - window rows (F6)

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// env KVQ_PREFILL_WINDOW=<N>, read once at store init:
//   default 2; 0 => old synchronous behavior (join-before-return each poll)
// in-flight count never exceeds N; enqueue beyond N joins oldest first.
```

### What This Leaf Consumes

- C2 prefill_poll_async (leaf 01) - the enqueue it paces.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Window state in the store: in-flight counter + N read once from KVQ_PREFILL_WINDOW (default 2; 0 = sync semantics) | Modify: src/llama-kvq-store.h, src/llama-kvq-store.cpp | `ctest -R test-kvq-prefill-async` | window rows RED (no knob) | knob rows green | Given N=2; When 3 async polls arrive; Then the third joins the oldest before enqueueing; in-flight never exceeds 2 |
| T2 | Join-oldest-then-enqueue in prefill_poll_async; N=0 reproduces pre-SYNC-fallback blocking semantics exactly | Modify: src/llama-kvq-store.cpp | `ctest -R test-kvq-prefill-async` | bound test RED | bound + N=0 rows green | Given N=0; When called; Then each call blocks until its own publish completes (old semantics) |
| T3 | Server-level plumbing: the prefill path reads the window once and logs it at kvq enable (one line: `prefill window = N`) | Modify: src/llama-kvq-store.cpp (enable log) | full build + ctest | log line absent | log present at engagement | Given store enable; When kvq logs its config; Then the window value appears |

## Self-Verification Checklist

- [ ] Gate tests green incl. window rows
- [ ] N=0 path byte-identical to old sync behavior
- [ ] No unbounded growth possible (proof by test)
- [ ] No debug artifacts; diff minimal

**DO NOT COMMIT.** Orchestrator commits after review.

## Completion Report Format

1. **Files touched:** store.h/.cpp
2. **Verify command + output:** ctest + build, last 20 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Window bound proven by test, not comment
- [ ] N=0 path identical to legacy
- [ ] Knob read once (init), not per-poll getenv
- [ ] No scope creep

Output: APPROVED or specific gaps.

## Notes

- Window default 2 is a measured-conservative start; the bench leaf (03)
  may justify 3-4 later - do not tune here, ship the knob.
- The window counts prefill publishes only; the decode async queue (gh#64)
  has its own budget - do not couple them.
