# Arc stats surface - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> The gate tests exist and are committed - make them pass; do NOT weaken
> them. Do NOT commit. Do NOT use read_file on existing sources. Write
> once, stop.

## Meta

- **Parent:** ../master.md
- **Scope:** kvq_arc_stats aggregate + arc_stats() + counters wired into
  the arc admission path + the summary log line.
- **Dependencies:** 00T VALIDATED
- **Estimated Context:** 45K
- **Budget:** wall 30m | tool calls 80 | thinking full
- **Budget exceptions:** CPU build (~10m)
- **Concurrency Group:** B

## Goal

Give the SC3 bench a numbers surface: per-store aggregate counters that
prove whether the admission filter fired (denied > 0) and how many rows
were served from slots vs fetched - the inputs to the hit-rate formula
(C2). Arc-on only: env-off must add zero work and zero log lines.

## Context

- plans/kvq-arc-sc3/master.md contracts C1/C2 - names and formula frozen.
- src/llama-kvq-store.h: the arc block (~:845-895: kvq_arc_state,
  arc_enabled, members arc_on/arc_overflow/arc_state), existing pf
  counters near :139 (n_pf_fires/n_pf_rows - RE-VERIFY the live line),
  place() arc-on branch (src/llama-kvq-store.cpp ~:1900-1944: n_miss,
  n_admit, arc_admit(c), arc_state.ghost_bump(c)).
- src/llama-kvq-store.cpp enable() log block (~:1216-1229) - the print
  pattern. A summary/detach site for the stats line: grep the destructor
  or the existing per-run summary prints; if no natural site exists, print
  the stats line from enable() docs OR at store destruction - choose the
  site where per-run numbers are complete, and say which in the report.
- tests/test-kvq-arc.cpp - the committed cells you must pass (T6/T7/T8).

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// src/llama-kvq-store.h:
//   struct kvq_arc_stats {
//     int64_t pf_fires, pf_rows, req_rows, miss_rows, admitted, denied, ghost_bumps;
//   };
//   const kvq_arc_stats & arc_stats() const;
//   static kvq_arc_stats kvq_test_arc_stats_accum(const kvq_arc_stats & a,
//           const kvq_arc_stats & b);   // exact integer sum, CPU cell helper
// members: kvq_arc_stats arc_stats_m; (init-zeroed; reset at enable)
// counters wired: place() arc-on branch (admitted/denied/ghost_bumps),
// the pf/requested rows folded from the existing per-(layer,head)
// counters at aggregation points (RE-VERIFY n_pf_fires/n_pf_rows ~:139)
// log line (arc-on only, at the site you choose):
//   kvq: arc stats pf=<fires>/<rows> miss=<miss>/<req> adm=<admitted>/<denied> ghost=<bumps>
```

### What This Leaf Consumes

- The existing pf counters (source of truth for served-without-fetch).
- Leaf 02 consumes your log line + results aggregation.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | kvq_arc_stats struct + arc_stats() + accum helper + arc_stats_m member (zero-init; reset at enable) | Modify: llama-kvq-store.h/.cpp | build test-kvq-arc | undefined symbols (00T RED) | T6/T7 green | Given two partials; When accumulated; Then exact integer sums |
| T2 | Wire admitted/denied/ghost_bumps in place() arc-on branch (denied = misses past n_admit that arc_admit rejected; ghost_bumps counts arc_state.ghost_bump calls) | Modify: llama-kvq-store.cpp (place) | build + test-kvq-arc | counters absent | counters move under arc-on; env-off adds nothing | Given overflow; When place runs; Then denied counts exactly the arc_admit-rejected misses |
| T3 | Fold pf/req/miss from the existing per-(layer,head) counters into arc_stats_m at the aggregation point (poll/prefill summary or per-ubatch - your call, say where) | Modify: llama-kvq-store.cpp | build + suites | pf numbers not surfaced | req/miss/pf rows consistent with the kvq-dbg copy-hit totals on a short run | Given a decode window; When aggregated; Then pf_rows + miss_rows == req_rows (conservation) |
| T4 | Summary log line, arc-on only, at your chosen site; env-off silent | Modify: llama-kvq-store.cpp | build + grep | line absent | line present arc-on only | Given arc-on store; When summary site hits; Then the C1-format line logs once |
| T5 | Identity: env-off adds zero branches on the hot path beyond the existing arc_on guard | Modify: verify only | grep diff review | n/a | env-off behavior identical | Given env unset; When serving; Then identical decisions, no stats lines |

## Self-Verification Checklist

- [ ] test-kvq-arc green (T6-T8 + the existing 12)
- [ ] All other suites stay green (store 389/0, prefill-async 16/0, gate 14/0, lora 36/0)
- [ ] pf+miss == req conservation holds (or the discrepancy is explained in the report)
- [ ] Env-off: no new lines, no hot-path additions beyond the existing guard
- [ ] No cold-path symbols; no debug artifacts

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** llama-kvq-store.h/.cpp
2. **Verify command + output:** test-kvq-arc full output; the summary-line format from a CPU run if reachable
3. **Deviations:** none or listed (say WHERE the summary line prints)

## Review Checklist (For Review Agent)

- [ ] Counters only move under arc_on (env-off pure)
- [ ] pf/miss/req conservation checked and explained
- [ ] No new env names; log format exactly C1
- [ ] No scope creep; no debug artifacts

Output: APPROVED or specific gaps.

## Notes

- The bench leaf needs per-CELL numbers: if your summary prints only at
  destruction, the bench reads it at server shutdown per cell - fine. Say
  so explicitly in the report so leaf 02's driver greps the right moment.
- If the pf counters at :139 are per-layer not per-store, aggregate at the
  point they're already summed (grep where n_pf_rows is read today).
