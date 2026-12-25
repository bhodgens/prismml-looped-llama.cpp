# Graded placement policy - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> The gate tests (tests/test-kvq-arc.cpp) ALREADY EXIST and are committed -
> make them pass; do NOT weaken them. Do NOT commit. Do NOT use read_file
> on existing sources. Write once, stop.

## Meta

- **Parent:** orchestrator.md
- **Scope:** arc_enabled() + victim ranking + admission filter call sites
  in place() - the decision layer of ARC v1.
- **Dependencies:** 01T TESTS_VALIDATED
- **Estimated Context:** 65K
- **Budget:** wall 35m | tool calls 100 | thinking full
- **Budget exceptions:** CPU test build (~10m)
- **Concurrency Group:** C (alone)

## Goal

Add the graded-placement decision functions behind the opt-in env
LLAMA_KVQ_ARC (getenv-presence, read once at store init). Env unset =
today's placement path bit-for-bit (SC4 identity). Env set = score-then-LRU
victim ranking + admission filter with hysteresis, honoring the design
doc invariants: sinks/trash/q.req/tail-window rows never evicted; no
device-work changes; no cold paths (D4/D5 out of v1).

## Context

- docs/kvq-arc-residency-design.md sections 3-4 - normative. Section 4's
  pseudo-code names real fields: adapt, do not invent parallel state.
- src/llama-kvq-store.h - struct fields: layer_seq (q.req, q.res, q.ridx,
  slot_stamp, free_age), place() declaration, cut_request. The env
  read-once pattern: kvq_test_prefill_window (~:660).
- src/llama-kvq-store.cpp - place() ~:1732, cut_request ~:1695 (RE-VERIFY
  anchors; the store moved), the sinks/trash slot layout
  (src/llama-kvq-store.h ~:18-23, ~:224-231).
- Contract CB1 (branch orchestrator): frozen names arc_enabled(),
  kvq_arc_state, arc_pick_victim(...), arc_admit(chunk_idx).
- The committed gate tests tests/test-kvq-arc.cpp - the acceptance surface.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// src/llama-kvq-store.h:
//   bool arc_enabled() const;
//   struct kvq_arc_state;            // forward; leaf 03 fills the body
//   int32_t arc_pick_victim(...);    // signature per gate-test usage
//   bool arc_admit(int32_t chunk_idx);
// src/llama-kvq-store.cpp:
//   env read once (LLAMA_KVQ_ARC, presence), the victim ranking,
//   the admission filter wired at the place() call sites
// identity: !arc_enabled() -> place()/cut_request() take today's path
```

### What This Leaf Consumes

- The real slot table + score evidence fields; kvq_arc_state's BODY is
  leaf 03's - stub it minimal here if needed to compile, but every gate
  symbol must exist by the end of this leaf.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | arc_enabled(): env presence, read once at init, stored; unset -> false. Gate T1 cells go green | Modify: llama-kvq-store.h/.cpp | build + run test-kvq-arc | symbol undefined | T1 green | Given env unset/set; When initialized; Then false/true |
| T2 | arc_pick_victim: score-then-LRU over evictable slots; sinks/trash never returned; q.req rows never returned. Gate T2 cells green | Modify: same | build + run | undefined | T2 green | Given slot table; When picking; Then lowest (score, LRU) evictable wins |
| T3 | arc_admit: free-slot pass-through; overflow deny when ghost_hits < 2; admit at >= 2. kvq_arc_state stub body is enough for T3's arithmetic. Gate T3 cells green | Modify: same | build + run | undefined | T3 green | Given overflow + hits; When admitting; Then deny until >= 2 |
| T4 | Wire the place()/eviction call sites: env-off -> identical decisions (byte-identical placement; the parity cell in the gate must stay green with env off); env-on -> victims via arc_pick_victim, admissions via arc_admit | Modify: src/llama-kvq-store.cpp (place + callers) | build + full gate run + test-kvq-gate + test-kvq-prefill-async | env-on path absent | parity green off; policy path exercised on | Given env off/on; When placing; Then identical / graded decisions |
| T5 | Negative scope: zero COLD-CODES/COLD-ROWS/re-prefill symbols land | Modify: none (verify) | grep -rn "cold_codes\|COLD_CODES\|cold_rows\|COLD_ROWS\|re_prefill" src/ -> zero | n/a | zero hits | Given v1 scope; When reviewed; Then no cold paths |

## Self-Verification Checklist

- [ ] test-kvq-arc green (T1-T4 cells)
- [ ] test-kvq-gate + test-kvq-prefill-async stay green
- [ ] env-off path untouched (diff review: placement code behind the flag)
- [ ] No cold-path symbols; no debug artifacts; diff minimal

**DO NOT COMMIT.** The orchestrator commits after review.

## Completion Report Format

1. **Files touched:** llama-kvq-store.h/.cpp
2. **Verify command + output:** test-kvq-arc run, last 15 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Identity: env-off diff is a pure branch around today's code
- [ ] Victim pool provably excludes sinks/trash/q.req
- [ ] Env read once, not per-poll
- [ ] No cold paths; no second queue; gh#64 machinery untouched

Output: APPROVED or specific gaps.

## Notes

- Do NOT implement the ghost-state update logic (score EWMA, counters) -
  that is leaf 03. Stub what T3's arithmetic needs.
- If the fused signal update turns out NOT to be O(n_top*L) integer work,
  STOP and report - design change, not a fix.
