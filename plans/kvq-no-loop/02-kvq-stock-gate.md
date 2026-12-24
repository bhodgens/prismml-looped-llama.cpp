# kvq stock-arch gate - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks below using TDD. If the tests-first gate ran, the
> failing tests ALREADY EXIST (tests/test-kvq-gate.cpp) - your job is to
> make them pass; do NOT weaken them. Do NOT commit. Do NOT use read_file
> on existing sources. Write files once and stop.

## Meta

- **Parent:** ../master.md
- **Scope:** kvq engages on the stock-arch T=1 graph with no loop env var;
  T>=2 refusal and T=1-with-env behavior unchanged.
- **Dependencies:** 00T-test-gate (TESTS_VALIDATED)
- **Estimated Context:** 55K
- **Budget:** wall 25m | tool calls 80 | thinking full
- **Budget exceptions:** CPU build of the test target (~5m)
- **Concurrency Group:** A (file-disjoint from 01, 04)

## Goal

Today kvq silently refuses unless `LLAMA_LOOPED_PASSES=1` is exported
(measured 2026-12-24: default depth logs `kvq refused, loop passes = 3`
and runs dense). With T=1 as ship default and stock-arch serving as the
target, the gate must treat "loop absent / passes unset" as T=1-equivalent.
This leaf changes ONLY the eligibility predicate and its cparams plumbing -
no kvq kernel/store change, no loop-machinery change.

## Context

- `src/llama-graph.cpp` ~74-125: eligibility predicate. The T-gate is the
  `loop_passes` term (`kvq refused, loop passes = N` log line nearby).
- `src/llama-context.cpp` ~1024-1049: kvq cparams init; `loop_passes` is
  written by the looped graph ctor (qwen35-looped.cpp sets it during
  build). On the STOCK qwen35 arch, `loop_passes` may stay 0 (never set).
- `src/models/qwen35.cpp` (stock graph) never sets loop_passes - that is
  the "stock" case the gate must accept.
- The gate test (tests/test-kvq-gate.cpp, from 00T) encodes the matrix:
  default depth => engaged, =1 => engaged, =2 => refused.

## Verified Anchors

- src/llama-graph.cpp:74-125 - predicate; the `kvq refused` warning site
- src/llama-context.cpp:1024-1049 - kvq cparams write-back
- src/models/qwen35-looped.cpp (~657) - `cparams.loop_passes = passes`
  (the only writer today)
- tests/test-kvq-gate.cpp - the gate matrix you must satisfy

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// C1 refined eligibility term (src/llama-graph.cpp):
//   passes_ok := (cparams.loop_passes == 0) || (cparams.loop_passes == 1)
// loop_passes == 0 means "stock arch / loop knob absent" - kvq eligible.
// loop_passes >= 2 still refuses with the existing log line (unchanged).
// T>=2 graphs (looped arch, passes>=2) are unaffected in every other way.
```

### What This Leaf Consumes

- tests/test-kvq-gate.cpp (from 00T) - the acceptance matrix.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Make the gate test matrix (a) cell pass: default depth (no env) + --kvq engages kvq (no `kvq refused` log; engagement proof line present) on the CPU fixture | Modify: src/llama-graph.cpp (predicate term only); possibly src/llama-context.cpp (ensure loop_passes defaults to 0 when unset - verify, likely already 0) | `ctest -R test-kvq-gate` (CPU build) | cell (a) fails: current predicate requires loop_passes==1 | (a) green: engaged | Given --kvq with no loop env on the stock/looped-default graph; When the context initializes; Then kvq engagement proof logs and no refusal appears |
| T2 | Keep cells (b) and (c) green: LLAMA_LOOPED_PASSES=1 still engages; =2 still refuses with the same log line and dense path | Modify: src/llama-graph.cpp (same term) | `ctest -R test-kvq-gate` | (already passing; guard against regression) | (b),(c) green | Given env =1 / =2; When initialized; Then engaged / refused respectively |
| T3 | T>=2 regression guard stays green (looped graph passes = 2 proof line with kvq off) | none (guard test from 00T) | `ctest -R test-kvq-gate` | n/a | green | Given =2 and no --kvq; When graph builds; Then passes proof = 2 |
| T4 | Update the deployment doc kvq eligibility matrix row (section 7.3) to state: passes 0 (stock/unset) or 1 eligible; >=2 refuses; note the 2026-12-24 measured silent-refusal gotcha | Modify: docs/looped-deployment.md (7.3 table row + a one-line note) | manual: grep the doc for the new wording | doc contradicts behavior | doc matches | Given the amended gate; When an operator reads 7.3; Then the matrix reflects reality |

## Self-Verification Checklist

- [ ] Gate test matrix fully green on a CPU build
- [ ] The ONLY semantic change is the passes_ok term (diff review: no
      kernel/store/loop-machinery edits)
- [ ] `kvq refused` log text unchanged for the >=2 case
- [ ] Doc row updated; no debug artifacts

**DO NOT COMMIT.** The orchestrator handles git after review.

## Completion Report Format

1. **Files touched:** src/llama-graph.cpp (+ maybe llama-context.cpp), docs/looped-deployment.md
2. **Verify command + output:** ctest -R test-kvq-gate last 20 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Diff is minimal: one predicate term + doc row
- [ ] T>=2 path byte-identical (no loop-side change)
- [ ] Gate matrix green; refusal log preserved
- [ ] No scope creep; no debug artifacts

Output: APPROVED or specific gaps.

## Notes

- Watch for a second pass-gate in qwen35-looped.cpp (~469-471 per docs
  7.3): that one is the looped-arch T-gate; leave it - it keys off the
  looped ctor's own passes, which is correct there.
- If the CPU fixture cannot build the full store on this CI box, the gate
  test may assert at the predicate level (call the eligibility function
  directly with cparams variants) - the 00T leaf already chose the
  workable shape; follow it.
