# Enable log + doc row - Implementation Leaf

> **For the implementing agent:** Documentation + one log line. Do NOT
> commit. Write once, stop.

## Meta

- **Parent:** orchestrator.md
- **Scope:** the kvq enable log line for ARC + the deployment-doc row.
- **Dependencies:** 03 REVIEWED
- **Estimated Context:** 20K
- **Budget:** wall 10m | tool calls 20 | thinking low
- **Budget exceptions:** none
- **Concurrency Group:** E

## Goal

Operators must see ARC state at engagement, and the dial table must
document the env. Mirror the `kvq: prefill window = N` pattern
(src/llama-kvq-store.cpp ~:1219).

## Context

- src/llama-kvq-store.cpp enable() - the log block around :1216-1220.
- docs/looped-deployment.md - the 7.x dial table (find the LLAMA_KVQ_*
  rows, ~:560-580).

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// enable() adds one line when arc_enabled():
//   kvq: arc graded residency enabled
// (one line, arc-on only - silence when off keeps the default log unchanged)
// docs row: LLAMA_KVQ_ARC=1 | unset | graded HOT/WARM residency (v1):
// opt-in; unset = today's placement exactly; chunk-granular ghost state;
// D4/D5 (cold levels) not built in v1; measured gates SC1/SC2/SC4
```

### What This Leaf Consumes

- Leaf 02's arc_enabled().

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | The enable() log line (arc-on only) | Modify: src/llama-kvq-store.cpp | grep enable() for the line | line absent | line present, arc-on only | Given arc on; When the store enables; Then the line logs |
| T2 | The docs dial-table row | Modify: docs/looped-deployment.md | grep the row | row absent | row present, matches contract | Given an operator; When reading 7.x; Then ARC scope + gates documented |

## Self-Verification Checklist

- [ ] One log line, arc-on only; doc row in table style; ASCII only
- [ ] No other edits

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** the two paths
2. **Verify command + output:** greps
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Log line + doc row match the contract verbatim in substance
- [ ] No collateral edits

Output: APPROVED or specific gaps.
