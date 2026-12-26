# ARC SC3 test gate - Test Gate Leaf

> **For the implementing agent:** You are the test-gate implementer. Write
> tests ONLY - they must fail RED for missing-implementation reasons. Do
> NOT implement the features. Do NOT commit. Explore with search_files or
> terminal cat; do NOT use read_file on existing sources. Write each file
> once and stop.

## Meta

- **Parent:** ../master.md
- **Scope:** gate tests for the arc stats surface (C1) and the hit-rate
  formula (C2).
- **Dependencies:** none
- **Estimated Context:** 30K
- **Budget:** wall 25m | tool calls 60 | thinking full
- **Budget exceptions:** CPU build of the test target (~10m)
- **Concurrency Group:** A

## Goal

Encode the SC3 measurement contracts as tests: the kvq_arc_stats struct +
arc_stats() accessor + the summary log line, and the hit-rate formula the
bench verdict will use. RED at link until leaf 01 lands the symbols.

## Context

- plans/kvq-arc-sc3/master.md contracts C1/C2 (frozen names).
- src/llama-kvq-store.h - the arc block (kvq_arc_state, arc_enabled,
  arc_pick_victim, arc_admit at ~:845-895; RE-VERIFY); the kvq_test_*
  static helper pattern (kvq_test_place_rows ~:786, kvq_test_prefill_window
  ~:660); existing pf counters near :139 (n_pf_fires/n_pf_rows - RE-VERIFY).
- tests/test-kvq-arc.cpp - the existing ARC suite (12 checks, leaf 01T
  style; touch_arc_surface RED pattern). EXTEND it, do not duplicate.
- Registration: tests/CMakeLists.txt test-kvq-arc already registered.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// EXTEND tests/test-kvq-arc.cpp with new cells (append, do not modify
// existing rows):
//   T6 stats struct cell: kvq_arc_stats fields exist; accum helper sums
//   two partials exactly (integer arithmetic, no float drift)
//   T7 hit-rate formula cell: kvq_test_arc_stats_accum feeding
//      hit_rate = (req - miss)/req checked against hand-computed values
//      (e.g. req=1000, miss=600 -> 0.4; the SC3 multiple is a ratio of
//      two such rates)
//   T8 log-line surface cell: reference arc_stats() so the link fails
//      until leaf 01 lands it; assert the arc-on-only print contract via
//      the existing SKIPPED-no-kvq-device store pattern
// RED proof = undefined arc_stats / kvq_arc_stats / kvq_test_arc_stats_accum
```

### What This Leaf Consumes

- The contract names in master.md C1 (frozen).

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T6 | stats struct + accum arithmetic cell | Modify: tests/test-kvq-arc.cpp | build test-kvq-arc | undefined kvq_arc_stats | green after 01 | Given two partial stat blocks; When accumulated; Then sums match exactly |
| T7 | hit-rate formula cell, hand-checked values | Modify: tests/test-kvq-arc.cpp | build + run | undefined helper | green | Given req/miss counts; When the formula runs; Then hit-rate matches hand math (0.4 etc.) |
| T8 | arc_stats() accessor + log-line surface reference | Modify: tests/test-kvq-arc.cpp | build | undefined arc_stats() | green; device cells SKIP cleanly on Mac | Given a store; When stats read; Then the summary surface exists |

## Self-Verification Checklist

- [ ] Existing 12 checks untouched and still green after leaf 01 lands
- [ ] RED proof captured (undefined-symbol build error, exact lines)
- [ ] No engine file touched; no debug artifacts

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** tests/test-kvq-arc.cpp
2. **Verify command + output:** the RED build error, exact
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Appended cells only; existing rows unmodified
- [ ] Formula cell uses hand-computed expected values (no circular asserts)
- [ ] RED at link, reachable code paths

Output: APPROVED or specific gaps.

## Notes

- The summary log line itself (C1: "kvq: arc stats ...") is implemented in
  leaf 01; your cell pins the CONTRACT (the accessor + field names), not
  the print. Where the print lands is leaf 01's choice (detach/summary
  site), following the enable() log pattern.
