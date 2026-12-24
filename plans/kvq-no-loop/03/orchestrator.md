# kvq prefill pipeline - Branch Orchestrator

> **For the executing agent:** You are the orchestrator for this subtree.
> Dispatch leaf agents, review in-session, track completion. Do NOT
> implement code yourself.

## Meta

- **Role:** Branch
- **Parent:** ../master.md
- **Children:** 3 leaves
- **Scope:** pipeline kvq tier-2 prefill staging so deep-context prefill
  stops blocking on chunk fit/upload, then measure the win on the 3090.

## Goal

kvq tier-2 measured +21% decode tg and -4 GiB device VRAM at 128K, but
prefill runs 140-165 tok/s vs ~1080 dense: each chunk's publish (CPU codec
fit + H2D upload) blocks the prefill path. gh#64 already built the async
publish machinery for decode (worker thread, job queue, fit fan); this
branch extends the same machinery to the prefill path and adds ubatch
pacing, then re-runs the ladder to prove the win.

## Architecture

- 03/01 adds `prefill_poll_async` on the existing worker queue (C2) with a
  synchronous fallback env (`LLAMA_KVQ_PREFILL_SYNC=1`).
- 03/02 decouples ubatch submission from publish completion (C3): a window
  of in-flight chunks (`KVQ_PREFILL_WINDOW`, default 2), the caller extends
  the ubatch while the worker drains.
- 03/03 re-runs the 2026-12-24 kvq-ladder Phase-1 tier-2 prefill row on
  socrates and reports measured numbers. No code.

Files: 03a touches src/llama-kvq-store.h/.cpp (+ tests already in the
gate). 03b touches src/llama-context.cpp (the prefill poll call sites) -
SERIALIZED after 03a because both may touch llama-context.cpp (03a may add
a forward decl there). 03i touches nothing (bench only).

## Interface Contracts

Held by the root (C2 prefill_poll_async, C3 window knobs). This branch adds
none.

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 01 | 01-async-prefill-publish.md | leaf | 00T VALIDATED | 65K | B |
| 02 | 02-ubatch-pacing.md | leaf | 01 REVIEWED | 50K | C |
| 03 | 03-integration-bench.md | leaf (bench) | 01, 02 REVIEWED | 55K | D |

## Dispatch Protocol

1. Wait for root to mark TESTS_VALIDATED, then dispatch 01.
2. Review 01 in-session; commit; dispatch 02.
3. Review 02; commit; dispatch 03 (socrates bench leaf).
4. Report the measured tier-2 prefill number to the root with the gate
   verdict: >= 2x improvement over 140-165 tok/s baseline, decode tg
   unchanged (>= 39 tok/s), task passes unchanged.

## Review Checklist

Same as root, plus:

- [ ] prefill_poll_async is non-blocking (test proves return-before-join)
- [ ] Sync fallback reproduces old prefill_poll semantics bit-for-bit
- [ ] Window bound holds under N rapid calls (test proves the bound)
- [ ] Bench leaf reports the paired same-session ladder with proof lines

## Coding Conventions

Root conventions apply. Additional: any new worker-queue state must follow
the existing gh#64 job-queue patterns in llama-kvq-store.cpp (pub_job
flag, epoch guards); do not invent a second queue.

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 01-async-prefill-publish | PENDING | 0 | |
| 02-ubatch-pacing | PENDING | 0 | |
| 03-integration-bench | PENDING | 0 | |

## Execution Budgets

| Leaf | Wall | Tool calls | Thinking | Gate exceptions |
|------|------|-----------|----------|-----------------|
| 01-async-prefill-publish | 30m | 110 | full | build86 rebuild (~15m detached) |
| 02-ubatch-pacing | 25m | 80 | full | build86 rebuild (~15m detached) |
| 03-integration-bench | 60m | 100 | full | 128K prefill ladder (~40m GPU detached) |

## Integration Test Plan

1. `ctest -R test-kvq-prefill-async` green (gate tests from 00T).
2. Full build86 rebuild zero FAILED.
3. 03/03 measured ladder (the gate).
4. Tier-2 decode tg still >= 39 tok/s (no decode regression).

## Test Gate

Covered by the root's 00T (F5, F6 rows). No additional test leaves.

| # | Feature | Source | Unit tests | E2E tests | Status |
|---|---------|--------|-----------|-----------|--------|
| F5 | async non-blocking + sync fallback | C2 | test-kvq-prefill-async | 03 bench | PENDING |
| F6 | window bound + env semantics | C3 | test-kvq-prefill-async | 03 bench | PENDING |

## Frozen Documents

Leaf documents freeze at dispatch; corrections ride dispatch context.

## Notes

- The measured baseline to beat: tier-2 prefill 140-165 tok/s (paired
  same-session 2026-12-24 ladder, /home/caimlas/kvq-ladder/ on socrates).
- Do not chase full dense parity (1080 tok/s); the gate is >= 2x over the
  tier-2 baseline. CPU fit fan + 2-4 chunk overlap window is the design;
  the 7.2 GB/s PCIe wire says full parity is not available by staging
  alone.
- If a leaf discovers the synchronous join inside publish_chunks is load-
  bearing for correctness (tail-window precision), STOP and report to the
  root - that is a design change, not a bug fix.
