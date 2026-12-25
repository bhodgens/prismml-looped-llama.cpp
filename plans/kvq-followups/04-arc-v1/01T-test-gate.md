# ARC v1 test gate - Test Gate Leaf

> **For the implementing agent:** You are the test-gate implementer. Write
> tests ONLY - they must fail RED for missing-implementation reasons. Do
> NOT implement the features. Do NOT commit. Explore with search_files or
> terminal cat; do NOT use read_file on existing sources. Write each file
> once and stop.

## Meta

- **Parent:** orchestrator.md
- **Scope:** the ARC v1 test suite: identity parity cell, unit cells for
  victim ranking / admission filter / hysteresis / invariants, negative-
  scope greps.
- **Dependencies:** none
- **Estimated Context:** 40K
- **Budget:** wall 30m | tool calls 80 | thinking full
- **Budget exceptions:** CPU build of the test target (~10m)
- **Concurrency Group:** B

## Goal

Encode the ARC v1 contracts as tests before any implementation exists:
F3 (env-off identity), F4 (env-on policy behavior), F5 (negative scope).
Implementation leaves 02/03 then make them pass.

## Context

- docs/kvq-arc-residency-design.md sections 3-4 - the normative design
  (tiers, ghost counters, admission filter, hysteresis, invariants, SC4).
- src/llama-kvq-store.h - the real fields: q.req / q.res / q.ridx /
  slot_stamp / free_age / page_tab / layer_seq; placement in place()
  (~:1732), cut_request (~:1695), the pool page state (llama-kvq-pool.h
  ~:150-155). RE-VERIFY these anchors; the store moved recently
  (prefill_poll_async at ~:1690, window knob at ~:660).
- The placement unit-test pattern that already exists:
  llama_kvq_store::kvq_test_place_rows (src/llama-kvq-store.h ~:786) and
  its usage in tests/test-kvq-store.cpp - reuse this style for CPU-reachable
  placement cells; do NOT invent device-dependent fixtures.
- Contract CB1 names (frozen): arc_enabled(), kvq_arc_state,
  arc_pick_victim(...), arc_admit(chunk_idx). CB2: env-off identity.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
tests/test-kvq-arc.cpp            // the whole suite
tests/CMakeLists.txt              // registered as test-kvq-arc (llama_build_and_test,
                                  // LINK llama, LABEL kvq - mirror test-kvq-prefill-async)
```

### What This Leaf Consumes

- The kvq_test_* static helper pattern (CPU-reachable cells only; device
  cells skip with an explicit SKIPPED-no-kvq-device marker - copy the
  test-kvq-prefill-async.cpp pattern).

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Identity parity cell: drive kvq_test_place_rows (or the placement helper pair) with a fixed seeded fixture twice - once with arc disabled (today's path is the only path once implemented; for RED purposes call arc_enabled() and assert false-by-default semantics: env unset -> arc_enabled() == false) and record slot assignments; the RED proof is the undefined symbol arc_enabled (link failure) | Create: tests/test-kvq-arc.cpp; Modify: tests/CMakeLists.txt | build the target | undefined arc_enabled => RED | env unset -> arc_enabled false; env set -> true (after leaf 02) | Given LLAMA_KVQ_ARC unset/set; When the store initializes; Then arc_enabled reports false/true |
| T2 | Victim-ranking unit cell: with arc enabled (simulate via direct state), a victim-pick over a small slot table (say cap 8, 2 sinks) returns the lowest (score, LRU) candidate; sinks and trash are never returned; a q.req row is never returned | Create: same file | build + run | arc_pick_victim undefined => RED | cells green after leaf 02/03 | Given a slot table with scores/stamps; When picking a victim; Then the lowest-ranked evictable slot wins and pinned rows never do |
| T3 | Admission-filter + hysteresis unit cell: arc_admit(chunk) returns true when the resident side has free slots; denies a chunk with ghost_hits < 2 when overflow; admits after 2 ghost hits | Create: same file | build + run | arc_admit / kvq_arc_state undefined => RED | cells green after leaf 03 | Given overflow and ghost_hits; When admitting; Then deny until hits >= 2 |
| T4 | Score-update cell: the ghost-state update consumes the per-row max score the plan path already computes (h_val readback / cut_request evidence) and moves the chunk's score class without new device work | Create: same file | build + run | kvq_arc_state update fn undefined => RED | cell green after leaf 03 | Given score evidence for a chunk; When the update runs; Then the chunk's ghost score class reflects it |
| T5 | F5 negative scope (static greps, in-test): assert via #ifdef-free source checks is NOT possible in-test - instead print a checklist and assert the env names; the grep itself is the orchestrator's review step. Add a comment block listing the forbidden symbols (COLD-CODES / COLD-ROWS / re-prefill recovery) so reviewers grep for them | Create: same file (comment block) | manual grep by reviewer | n/a | comment present | Given v1 scope; When reviewed; Then no cold-path symbols exist |

## Self-Verification Checklist

- [ ] test-kvq-arc.cpp created + registered; builds FAIL at link (RED) on
      the undefined arc symbols
- [ ] All cells CPU-reachable or explicitly SKIPPED-no-kvq-device
- [ ] No implementation changes anywhere (git diff shows only tests/)
- [ ] No debug artifacts

**DO NOT COMMIT.** The orchestrator validates, then commits the gate.

## Completion Report Format

1. **Files touched:** tests/test-kvq-arc.cpp, tests/CMakeLists.txt
2. **Verify command + output:** the RED build error (undefined symbol), last 10 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Tests encode F3/F4/F5 per the matrix, RED for implementation-absence
- [ ] Identity cell compares actual slot assignments, not just "ran without crash"
- [ ] No engine file touched
- [ ] Registration matches repo convention

Output: APPROVED or specific gaps.

## Notes

- If kvq_test_place_rows cannot express the parity cell (e.g. it lacks
  score inputs), test at the highest CPU-reachable level that still
  compares real decisions; note the limitation in the report.
- T5's grep checklist: the reviewer runs `grep -rn "cold_codes\\|COLD_CODES\\|cold_rows\\|COLD_ROWS\\|re_prefill" src/` and expects zero hits.
