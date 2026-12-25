# ARC v1 - Branch Orchestrator

> **For the executing agent:** You are the orchestrator for this subtree.
> Dispatch leaf agents, review in-session, track completion. Do NOT
> implement code yourself.

## Meta

- **Role:** Branch
- **Parent:** ../master.md
- **Children:** 5 leaves (1 test gate + 3 implementation + 1 bench)
- **Scope:** build ARC-style graded KV residency v1 per
  docs/kvq-arc-residency-design.md under the owner ruling
  D1/D2/D3/D6/D7/D8 = yes, D4 = deferred, D5 = rejected-for-now.

## Goal

The store today keeps a fixed 4096-row resident cap per (layer, head) with
LRU-style placement, 4 pinned sinks, and prefetch lookahead. The design
(upgraded with owner rulings) adds: score-then-LRU victim ranking,
chunk-granular ghost/score evidence, an admission filter active only when
admission overflows, hysteresis (ghost_hits >= 2), fused signal update in
the existing cut_request worker pass, and an opt-in env
(LLAMA_KVQ_ARC=1) whose unset state is byte-identical to today's
placement decisions (SC4 identity). No COLD-CODES, no COLD-ROWS in v1.

## Architecture

- 01T writes the full test gate FIRST (parity/identity cell + unit cells
  for filter/ranking/hysteresis/invariants), RED for missing-implementation
  reasons.
- 02 adds the placement policy skeleton: env read-once, victim ranking,
  admission filter call sites in place() - the decision functions.
- 03 adds the ghost/score state: chunk-granular counters, the EWMA-style
  score update fused into cut_request, hysteresis. Serialized after 02
  (same file, llama-kvq-store.cpp).
- 04 wires the enable log line and the deployment-doc row.
- 05 runs the socrates bench gate (SC1/SC2/SC4 + informational SC3).

Files: 02 + 03 both touch src/llama-kvq-store.cpp/.h - SERIALIZED (group
C then D). 01T touches tests/ only. 04 touches the enable() log site
(llama-kvq-store.cpp) + docs - after 03. 05 touches nothing.

## Interface Contracts

Held by the root (C3 env + identity). Branch contracts:

### CB1: policy entry points

```
// src/llama-kvq-store.h additions (names frozen):
//   bool arc_enabled() const;              // env read-once at init
//   struct kvq_arc_state;                  // chunk-granular ghost state
//   // victims: score-then-LRU over evictable slots; sinks/trash never
//   int32_t arc_pick_victim(...);
//   // admission filter: deny a chunk when resident is full AND
//   // ghost_hits(chunk) < 2 (hysteresis)
//   bool arc_admit(int32_t chunk_idx);
```

### CB2: identity invariant

```
// arc_enabled() == false => every placement decision identical to today.
// Enforced by the 01T parity cell (same inputs, same slot assignments).
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 01T | 01T-test-gate.md | leaf (tests) | none | 40K | B |
| 02 | 02-graded-placement.md | leaf | 01T VALIDATED | 65K | C |
| 03 | 03-ghost-state.md | leaf | 02 REVIEWED | 55K | D |
| 04 | 04-enable-log-and-doc.md | leaf | 03 REVIEWED | 20K | E |
| 05 | 05-bench-gate.md | leaf (bench) | 04 REVIEWED | 55K | F |

## Dispatch Protocol

1. Dispatch 01T alone. Validate RED in-session (parity cell fails for
   missing arc_enabled; unit cells fail on missing symbols). Commit tests,
   mark 02/03 TESTS_VALIDATED.
2. Dispatch 02. Review in-session (diff minimal, identity holds, design
   doc section 4 semantics). Commit.
3. Dispatch 03 (serialized: same file). Review. Commit.
4. Dispatch 04. Review. Commit.
5. Dispatch 05 on socrates. Review the measured table against SC1/SC2/SC4.
   Report the numbers to the root with the verdict.

## Review Checklist

Same as root, plus:
- [ ] Sinks, trash slot, q.req rows, and tail-window rows are provably
      outside the victim pool (test asserts it)
- [ ] Cold actions (if any state drops) happen only after join_publish
- [ ] No per-poll getenv (env read once at init)
- [ ] Identity parity cell exists and is strong (same-seed fixture run,
      slot-assignment comparison, not just "no crash")

## Coding Conventions

Root conventions apply. Additional: the design doc's section 4 pseudo-code
is normative; adapt names to the real struct fields (q.req, q.res, q.ridx,
slot_stamp, free_age, page_tab) - do not invent parallel state when a real
field exists.

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 01T-test-gate | PENDING | 0 | |
| 02-graded-placement | PENDING | 0 | |
| 03-ghost-state | PENDING | 0 | |
| 04-enable-log-and-doc | PENDING | 0 | |
| 05-bench-gate | PENDING | 0 | |

## Execution Budgets

| Leaf | Wall | Tool calls | Thinking | Gate exceptions |
|------|------|-----------|----------|-----------------|
| 01T-test-gate | 30m | 80 | full | CPU build of test targets (~10m) |
| 02-graded-placement | 35m | 100 | full | CPU test build (~10m) |
| 03-ghost-state | 30m | 90 | full | CPU test build (~10m) |
| 04-enable-log-and-doc | 10m | 20 | low | none |
| 05-bench-gate | 60m | 100 | full | 128K ladder cells (~40m GPU, detached) |

## Integration Test Plan

1. `ctest -R test-kvq-arc` (the 01T suite) green.
2. Existing kvq gates stay green (test-kvq-gate, test-kvq-prefill-async).
3. Socrates: SC1 decode >= 39.6 tok/s tier-2 128K with LLAMA_KVQ_ARC=1;
   SC2 prefill unregressed vs 377.8; SC4 identity row (env unset parity);
   SC3 hit-rate delta reported as measured (informational in v1).
4. Looped suites stay green (T>=2 untouched).

## Test Gate

Covered by 01T. Matrix rows F3/F4/F5 in the root.

## Frozen Documents

Leaf documents freeze at dispatch; corrections ride dispatch context.

## Notes

- v1 success = policy lands with identity proven and no SC1/SC2 regression.
  SC3 (hit-rate 2x) is explicitly NEXT-tree scope; do not tune past the
  budget chasing it.
- If implementing discovers the fused signal update cannot stay O(n_top*L)
  integer work (design doc risk 1), STOP and report to the root - that is
  a design change, not a bug fix.
