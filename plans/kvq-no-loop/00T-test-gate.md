# kvq gate + prefill async - Test Gate Leaf

> **For the implementing agent:** You are the test-gate implementer. Write
> tests ONLY - they must fail RED for missing-implementation reasons. Do
> NOT implement the features. Do NOT commit. Explore with search_files or
> terminal cat; do NOT use read_file on existing sources. Write each file
> once and stop.

## Meta

- **Parent:** ../master.md
- **Scope:** the gate + async-prefill test suite that Phase-0 validates
  before leaves 03a/03b dispatch.
- **Dependencies:** none
- **Estimated Context:** 45K
- **Budget:** wall 25m | tool calls 90 | thinking full
- **Budget exceptions:** none
- **Concurrency Group:** A

## Goal

Create the committed test files that encode contracts C1 (kvq eligibility
at default depth), C2 (prefill_poll_async non-blocking + sync fallback),
C3 (pacing window env semantics), and the T>=2 refusal invariant (F3).
Implementation leaves 02, 03a, 03b then make them pass.

## Context

- `src/llama-graph.cpp` lines ~74-125: the kvq eligibility predicate
  (`LLAMA_KVQ_LOOPRES` guard, loop_passes gate, `kvq refused` log).
- `src/llama-context.cpp`: kvq cparams plumbing (~line 1024-1049) and the
  engagement init.
- `src/llama-kvq-store.h/.cpp`: prefill_poll (sync, line ~1668), worker
  thread (~1900), gh#64 async publish queue.
- Existing test patterns: `tests/` (registered in tests/CMakeLists.txt);
  look at test-looped-lora.cpp and test-kvq-* files for the fixture style
  (tiny looped GGUF via tools/loopedqwen-convert/make_tiny_gguf.py).
- A CPU build is acceptable for these tests (the gate predicate is CPU
  reachable; docs note "CPU serves the reference forward in tests only").

## Verified Anchors

- src/llama-graph.cpp:74-125 - kvq eligibility predicate (grep `kvq refused`)
- src/llama-context.cpp:1024-1049 - kvq cparams + engagement init
- src/llama-kvq-store.cpp:1668 - prefill_poll entry
- src/llama-kvq-store.h:644 - LLAMA_KVQ_FIT_THREADS knob pattern
- tests/CMakeLists.txt - test registration site

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
tests/test-kvq-gate.cpp            // C1/F1-F3: engagement matrix
tests/test-kvq-prefill-async.cpp   // C2/C3/F5-F6: async queue semantics
// both registered in tests/CMakeLists.txt as test-kvq-gate and
// test-kvq-prefill-async
```

### What This Leaf Consumes

- The tiny looped GGUF fixture pattern (see make_tiny_gguf.py) for a
  CPU-reachable model.
- The existing env-presence kill-switch conventions.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Engagement-matrix test: (a) default depth (no env) + --kvq => engagement expected (F1); (b) LLAMA_LOOPED_PASSES=1 => engaged (F2); (c) LLAMA_LOOPED_PASSES=2 => refused with `kvq refused` log (F3) | Create: tests/test-kvq-gate.cpp; Modify: tests/CMakeLists.txt | `ctest -R test-kvq-gate` | test file absent => build fails; then (a) fails because the current gate refuses default depth | all three cells green after leaf 02 | Given a CPU fixture model; When the context initializes with each env matrix; Then the kvq enable log matches the expected cell |
| T2 | prefill-async test: prefill_poll_async enqueues without blocking (returns before worker joins), sync fallback via LLAMA_KVQ_PREFILL_SYNC=1 preserves prefill_poll semantics, window knob KVQ_PREFILL_WINDOW bounds in-flight count | Create: tests/test-kvq-prefill-async.cpp; Modify: tests/CMakeLists.txt | `ctest -R test-kvq-prefill-async` | symbol prefill_poll_async undefined => link fails | green after leaves 03a/03b | Given a store with a small test geometry (LLAMA_KVQ_TEST_GEOM); When prefill_poll_async is called N times; Then the call returns immediately, in-flight never exceeds the window, and SYNC=1 reproduces the old blocking path |
| T3 | T>=2 regression guard test: looped graph passes = 2 still loops with kvq off | extend tests/test-kvq-gate.cpp | `ctest -R test-kvq-gate` | n/a (guard may pass today - it must stay green through leaves 02/03) | green at all times | Given LLAMA_LOOPED_PASSES=2 and no --kvq; When the graph builds; Then the passes proof line reports 2 |

## Self-Verification Checklist

- [ ] Both test files created and registered in tests/CMakeLists.txt
- [ ] `ctest -R test-kvq-gate` fails RED with the exact (a)-cell reason
- [ ] `ctest -R test-kvq-prefill-async` fails RED at link (undefined symbol)
- [ ] No implementation changes anywhere (git diff shows only tests/)
- [ ] No debug artifacts

**DO NOT COMMIT.** The orchestrator validates, then commits the gate.

## Completion Report Format

1. **Files touched:** tests/test-kvq-gate.cpp, tests/test-kvq-prefill-async.cpp, tests/CMakeLists.txt
2. **Verify command + output:** the two ctest commands, last 20 lines each
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Tests encode F1-F6 per the matrix, RED for implementation-absence
- [ ] No engine file touched
- [ ] Test registration matches repo convention

Output: APPROVED or specific gaps.

## Notes

- The CPU-build fixture path is the same one test-looped-lora.cpp uses;
  reuse its setup code style.
- If the store async test needs the worker thread on CPU, gate it behind
  the existing LLAMA_KVQ_TEST_GEOM pattern rather than real GPU work.
