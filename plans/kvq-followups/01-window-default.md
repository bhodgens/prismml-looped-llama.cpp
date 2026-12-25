# Window default 2 -> 1 - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks using TDD. Do NOT commit. Do NOT use read_file on
> existing sources - explore with search_files or terminal cat. Write files
> once and stop.

## Meta

- **Parent:** ../master.md
- **Scope:** change the KVQ_PREFILL_WINDOW code default from 2 to 1 and
  update the affected knob-arithmettic test rows.
- **Dependencies:** none
- **Estimated Context:** 20K
- **Budget:** wall 10m | tool calls 25 | thinking low
- **Budget exceptions:** none
- **Concurrency Group:** A (file-disjoint from 02)

## Goal

Owner accepted the measured recommendation: KVQ_PREFILL_WINDOW=1 is the
ship default for tier-2 depth serving (decode median 43.3 vs 15.4 tok/s at
window 2; prefill 377.8 vs 334.4; socrates 3090, 128K tier-2, paired
same-session). The env knob keeps working exactly as before - only the
unset/negative fallback changes.

## Context

- `src/llama-kvq-store.h` ~:655-663 - `kvq_test_prefill_window()`:
  currently `env ? atoi : 2; return n < 0 ? 2 : n;`
- `tests/test-kvq-prefill-async.cpp` - the leaf-03b knob rows near the end
  of `test_publish_boundary_arith()` (default=2 row, negative-clamps-to-2
  row, unset-again row).
- `src/llama-kvq-store.cpp` ~:1219 - the enable log prints the helper's
  return; no change needed there.
- The comment block above the helper documents "default 2" - update it.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// C1: kvq_test_prefill_window():
//   env unset -> 1 (was 2). Negative -> 1 (was 2). Junk -> 0 (sync,
//   fail-safe, unchanged). Explicit env values read through verbatim.
```

### What This Leaf Consumes

- Nothing outside the two files it edits.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Update the three knob rows in test-kvq-prefill-async.cpp: default (unset) == 1; negative (-3) clamps to 1; unset-again == 1. Keep the 0=sync, 1, 4, junk->0 rows unchanged | Modify: tests/test-kvq-prefill-async.cpp (leaf-03b additions block only) | `cmake --build build*/ --target test-kvq-prefill-async` then run the binary | rows currently assert 2 | rows assert 1 | Given no env / negative env / unset env; When the helper is called; Then it returns 1 |
| T2 | Change the helper: unset -> 1, negative -> 1; update its comment block (default 2 -> default 1) | Modify: src/llama-kvq-store.h (~:655-663) | same build + binary run | helper returns 2 | helper returns 1 | Given the new code; When called unset; Then 1 |
| T3 | Update the window-comment on prefill_poll_async decl (~:985) and any doc line that states the default (grep docs/looped-deployment.md for KVQ_PREFILL_WINDOW; the 03b row says default 2) | Modify: src/llama-kvq-store.h comment, docs/looped-deployment.md (one cell) | grep for 'default 2' -> zero hits in kvq window context | doc contradicts code | doc says default 1 | Given an operator; When they read the dial table; Then it matches the code |

## Self-Verification Checklist

- [ ] Binary run shows the new rows green (16 checks -> same count, updated values)
- [ ] `grep -n "default 2" src/llama-kvq-store.h docs/looped-deployment.md` zero hits in the window context
- [ ] No other files touched; no debug artifacts

**DO NOT COMMIT.** The orchestrator handles git after review.

## Completion Report Format

1. **Files touched:** the three paths
2. **Verify command + output:** binary run last lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Only the default/negative fallback changed; junk->0 sync path untouched
- [ ] Test rows updated, not weakened (row count identical)
- [ ] Comments + doc match the new default
- [ ] No scope creep; no debug artifacts

Output: APPROVED or specific gaps.

## Notes

- The measured basis lives in socrates:/home/caimlas/kvq-ladder/pipeline/
  BENCH-VERDICT.txt (the window table + addendum). Do not re-measure.
- Do NOT touch kvq_test_prefill_window's junk->0 arm: that is the fail-safe
  sync path and it stays.
