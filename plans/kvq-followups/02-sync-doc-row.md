# Sync-mode doc row fix - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Documentation-only leaf. Do NOT commit. Do NOT use read_file on existing
> sources. Write once and stop.

## Meta

- **Parent:** ../master.md
- **Scope:** correct the `LLAMA_KVQ_PREFILL_SYNC` dial-table row in
  docs/looped-deployment.md to match the measured behavior.
- **Dependencies:** none
- **Estimated Context:** 10K
- **Budget:** wall 10m | tool calls 15 | thinking low
- **Budget exceptions:** none
- **Concurrency Group:** A (file-disjoint from 01)

## Goal

The 03i followup bench measured that `LLAMA_KVQ_PREFILL_SYNC=1` restores
the prefill_poll call path (blocking join inside each poll) but does NOT
restore the pre-gh#64 blocking-prefill baseline: `publish_chunks` itself
remains worker-async, so multi-chunk fit batches still land outside
prefill (measured 308-378 tok/s prefill, decode median 11.8 - the sync
env is a control for the decode-median shape only). The current doc row
implies the old blocking baseline is restored. Fix the wording.

## Context

- docs/looped-deployment.md ~:570 - the `LLAMA_KVQ_PREFILL_SYNC=<any>`
  row (added by leaf 03a). Read the neighboring rows for style.
- The measured evidence: socrates:/home/caimlas/kvq-ladder/pipeline/
  BENCH-VERDICT.txt addendum, SYNC-CONTROL READ paragraph.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// C2: the row must state:
//   - sync routes prefill_poll_async per-call to the old prefill_poll body
//   - publish_chunks itself stays worker-async, so the pre-gh#64
//     blocking-prefill baseline is NOT restored
//   - the env controls the decode-median shape only (one-line basis cite:
//     2026-12-24 ladder pipeline BENCH-VERDICT addendum)
```

### What This Leaf Consumes

- Nothing.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Rewrite the LLAMA_KVQ_PREFILL_SYNC row per contract C2, keeping the table style (env, default, description columns) | Modify: docs/looped-deployment.md (~:570) | grep the row for 'blocking-prefill baseline is NOT restored' | row claims the old baseline is restored | row matches measured behavior | Given an operator; When they read the row; Then they know what sync does and does not restore |

## Self-Verification Checklist

- [ ] Row rewritten; neighboring rows untouched
- [ ] ASCII only; no emdash; style matches the table
- [ ] No other doc content changed

**DO NOT COMMIT.** The orchestrator handles git after review.

## Completion Report Format

1. **Files touched:** docs/looped-deployment.md
2. **Verify command + output:** the grep of the new row text
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Wording matches contract C2 exactly in substance
- [ ] No collateral doc edits; table style preserved
- [ ] ASCII only

Output: APPROVED or specific gaps.

## Notes

- Keep it to one row. If you find a second doc site claiming the old
  baseline is restored, report it as a discovered issue instead of editing.
