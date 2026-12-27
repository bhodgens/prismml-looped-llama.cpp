# PF re-arm test gate - Test Gate Leaf

> **For the implementing agent:** You are the test-gate implementer. Write
> tests ONLY - RED for missing-implementation reasons. Do NOT commit.
> Explore with search_files or terminal cat; do NOT use read_file on
> existing sources. Write once and stop.

## Meta

- **Parent:** ../master.md
- **Scope:** gate cells for the LLAMA_KVQ_PF_REARM knob helper and the
  0->>0 transition helper.
- **Dependencies:** none
- **Estimated Context:** 25K
- **Budget:** wall 20m | tool calls 50 | thinking full
- **Budget exceptions:** CPU build (~10m)
- **Concurrency Group:** A

## Goal

Pin the C1 contract symbols so leaf 01's build fails RED until they land:
kvq_test_pf_rearm() (env presence) and the transition helper
(kvq_test_pf_rearm_transition(prev, now) -> bool: true iff prev == 0 and
now > 0).

## Context

- plans/kvq-pf-rearm/master.md contract C1 (frozen names).
- tests/test-kvq-arc.cpp - EXTEND (append cells + a touch in the existing
  unreachable-guard style); it is committed at 20 checks on this branch.
- The knob pattern to pin: kvq_test_prefill_window (src/llama-kvq-store.h
  ~:660) - static inline, getenv.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// EXTEND tests/test-kvq-arc.cpp:
//   T9 knob cell: LLAMA_KVQ_PF_REARM unset -> kvq_test_pf_rearm() false;
//     set -> true (setenv/unsetenv per cell, prefill-window pattern)
//   T10 transition cell: kvq_test_pf_rearm_transition(0, 8192) == true;
//       (5, 8192) == false; (0, 0) == false; (8192, 16384) == false
//       (the bump fires ONCE per session - only the 0->>0 edge)
//   touch_pf_rearm(llama_kvq_store&) unreachable-guard reference to the
//     pf_rearm_on member path (via kvq_test_pf_rearm - the member wiring
//     is leaf 01's; the cell pins the helper surface)
```

### What This Leaf Consumes

- Contract C1 names (frozen).

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T9 | knob presence cell | Modify: tests/test-kvq-arc.cpp | cmake --build build-kvq02 --target test-kvq-arc | undefined kvq_test_pf_rearm | green after 01 | Given env unset/set; When the helper is called; Then false/true |
| T10 | transition edge cell | Modify: tests/test-kvq-arc.cpp | same | undefined kvq_test_pf_rearm_transition | green | Given (prev, now) pairs; When the helper runs; Then only 0->>0 is true |

## Self-Verification Checklist

- [ ] Existing 20 checks byte-identical; RED proof captured exactly
- [ ] No engine file touched; no debug artifacts

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** tests/test-kvq-arc.cpp
2. **Verify command + output:** the RED build errors, exact
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Appended cells only; hand-checked transition table (4 pairs)
- [ ] RED from reachable code

Output: APPROVED or specific gaps.
