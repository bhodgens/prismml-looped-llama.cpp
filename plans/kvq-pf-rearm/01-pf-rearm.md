# PF re-arm implementation - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> The gate cells exist and are committed - make them pass; do NOT weaken
> them. Do NOT commit. Do NOT use read_file on existing sources. Write
> once, stop.

## Meta

- **Parent:** ../master.md
- **Scope:** the LLAMA_KVQ_PF_REARM knob + the 0->>0 transition epoch bump
  in finish_publish.
- **Dependencies:** 00T VALIDATED
- **Estimated Context:** 45K
- **Budget:** wall 25m | tool calls 60 | thinking full
- **Budget exceptions:** CPU build (~10m)
- **Concurrency Group:** B

## Goal

Re-arm the packed decode graph on the first publish so KIND_PREFETCH
anchors can exist in ring mode. The bump is transition-gated (once per
session), knob-gated (env unset = byte-identical), and logged.

## Context

- plans/kvq-pf-rearm/master.md contract C1 - normative, exact code sketch.
- src/llama-kvq-store.cpp finish_publish (~:2537 call site; the function
  body sets q.n_coarse = n via set_n_coarse - grep it) - the transition
  site. The n_coarse assignment is at set_n_coarse (~:1288-1311): capture
  prev BEFORE q.n_coarse changes. NOTE: finish_publish receives (bound,
  n, ...); prev is q.n_coarse BEFORE the set - read the actual body and
  wire the capture there, not inside set_n_coarse (callers other than
  publish must NOT bump).
- src/llama-kvq-store.cpp epoch++ at :1677 (enable()) - the reuse-gate
  mechanism (gh #114; consumer llama-context.cpp:4122 +
  llama-graph.h:1246).
- src/llama-kvq-store.h arc block ~:880-905 - where the knob helper lives
  (kvq_test_prefill_window pattern ~:660).
- tests/test-kvq-arc.cpp T9/T10 - the committed cells.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// src/llama-kvq-store.h:
//   static bool kvq_test_pf_rearm();  // getenv("LLAMA_KVQ_PF_REARM") presence
//   static bool kvq_test_pf_rearm_transition(int32_t prev, int32_t now);
//     // return prev == 0 && now > 0;
// member: bool pf_rearm_on = false;  // read once at ctor
// src/llama-kvq-store.cpp:
//   ctor: pf_rearm_on = kvq_test_pf_rearm();
//   finish_publish: capture prev = q.n_coarse before the set; after the
//   set succeeds:
//     if (pf_rearm_on && kvq_test_pf_rearm_transition(prev, n) && is_packed) {
//         epoch++;
//         LLAMA_LOG_INFO("kvq: pf re-arm: n_coarse 0 -> %d, graphs rebuild\n", n);
//     }
```

### What This Leaf Consumes

- finish_publish / set_n_coarse; the epoch member; the knob pattern.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | knob helper + transition helper (exact T10 table) | Modify: llama-kvq-store.h | build test-kvq-arc | undefined symbols | T9/T10 green | Given the pairs; When called; Then only 0->>0 true |
| T2 | ctor read-once + finish_publish transition bump + log line | Modify: llama-kvq-store.cpp | build + suites | n/a (no device cell) | compiles; suites green | Given env set + first publish; When n_coarse goes 0->>0; Then one epoch bump + one log line |
| T3 | identity sweep: env unset adds zero behavior (no bump, no line, no hot-path change); suites all green | Modify: verify only | full suite run | n/a | arc 20/0, store 389/0, prefill-async 16/0, gate 14/0, lora 36/0 | Given env unset; When any workload; Then byte-identical to pre-leaf |

## Self-Verification Checklist

- [ ] test-kvq-arc green (existing 20 + T9/T10)
- [ ] All sibling suites green
- [ ] The bump is INSIDE the pf_rearm_on && transition guard (never
      per-publish; verify by reading the diff: one bump site, edge-gated)
- [ ] No new env beyond LLAMA_KVQ_PF_REARM; no debug artifacts

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** llama-kvq-store.h/.cpp
2. **Verify command + output:** suite results, last lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Transition edge-gated exactly (prev == 0 && now > 0)
- [ ] env-off byte-identical (diff review)
- [ ] set_n_coarse other callers unaffected (bump lives in finish_publish,
      not set_n_coarse - verify by grep of set_n_coarse call sites)

Output: APPROVED or specific gaps.

## Notes

- If finish_publish's body differs from the sketch (e.g. q.n_coarse set
  via set_n_coarse(seq, n) inside), capture prev at the top of
  finish_publish and pass the check around the set call - keep the bump
  out of set_n_coarse itself (rollback callers use it too).
- The graph rebuild this triggers is ONE per session - gh #114's per-token
  concern does not apply; do not add extra guards.
