# SC3 re-run bench - Implementation Leaf

> **For the implementing agent:** You are the bench implementer. NO engine
> code - build, run the SC3 grid with re-arm ON, produce the verdict. Do
> NOT commit. Detach long jobs; short ssh.

## Meta

- **Parent:** ../master.md
- **Scope:** the SC3 overflow ladder re-run with LLAMA_KVQ_PF_REARM=1, plus
  the gh#40 parity control row.
- **Dependencies:** leaf 01 merged + pushed
- **Estimated Context:** 55K
- **Budget:** wall 60m | tool calls 100 | thinking full
- **Budget exceptions:** grid GPU (~40m, detached, declared)
- **Concurrency Group:** C

## Goal

Re-measure SC3 now that the producer is reachable: with re-arm ON,
KIND_PREFETCH anchors should emit after the first publish (stat_pf_placed
> 0), place() becomes reachable, and tight caps force overflow. Score the
vacuity-ruled SC3 multiple, the gh#40 prefetch parity row (re-arm off/on
at cap 8192 - the bigger-than-ARC question), and stop honestly if the
producer hypothesis is still wrong (STOPPED #2).

## Context

- Root master.md contract C2 (vacuity: denied > 0 AND stat_pf_placed > 0
  per scored cell) - normative.
- The SC3-STOPPED record: kvq-ladder/arc-sc3/BENCH-VERDICT.txt (READ ONLY)
  - stat_pf_placed = 0 everywhere, the n_coarse=0 graph-reuse mechanism.
- Leaf 01's log line when the bump fires: 'kvq: pf re-arm: n_coarse 0 ->
  N, graphs rebuild' - the per-cell proof the re-arm happened.
- Toolchain: CUDA 12.8 (/usr/local/cuda) + gcc-13 host; full option mirror
  from /home/caimlas/git/main-src/build86/CMakeCache.txt. The arc-sc3-wt
  worktree + build86-cuda128 dir may still exist on socrates - checkout the
  NEW branch (plan/kvq-pf-rearm, pushed) there and incremental-build, or
  build a fresh dir; never delete existing dirs.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
/home/caimlas/kvq-ladder/pf-rearm/results.json
// rows: {cell, cap, rearm, arc, pp_tok_s, tg_tok_s, vram_mib,
//         pf_placed, denied, admitted, ghost, hit_rate, notes}
/home/caimlas/kvq-ladder/pf-rearm/BENCH-VERDICT.txt
// SC3-VERDICT: PASS / FAIL / STOPPED-#2 (+ the gh#40 parity row)
```

### What This Leaf Consumes

- The merged branch (leaf 01); leaf 01's stats + re-arm log lines; the
  arc-sc3 STOPPED record for protocol reuse.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Build the merged branch; canary: CUDA0 memory, store enabled tier=host, and with LLAMA_KVQ_PF_REARM=1 the 'pf re-arm' line fires after first publish (grep the canary log) | (build) | canary log + strings | no re-arm line => leaf 01 not live => STOP | canary green | Given env set; When first publish lands; Then the rebuild line logs |
| T2 | gh#40 parity row: cap 8192, arc off, rearm off vs on, 128K + decode 512 (the prefetch pipeline's own A/B - bigger than ARC) | pf-rearm/results.json | rows present | missing => VOID | tg + pp per arm; prefetch fires (kvq-dbg KIND_PREFETCH lines) counted | Given re-arm on; When serving; Then prefetch pipeline engages (or its absence is the finding) |
| T3 | SC3 ladder with re-arm ON: caps 512/256/128, arc off/on, same protocol as arc-sc3 run (127,561 prompt, decode 512, median 3, warmup discarded); record pf_placed + denied per cell; VACUITY: denied > 0 AND pf_placed > 0 per scored cell | pf-rearm/results.json | grid + counters | pf_placed still 0 everywhere => STOPPED-#2 | scored cells have both proofs | Given re-arm + tight caps; When the ladder runs; Then overflow fires and is counted |
| T4 | SC3 multiples + SC1' parity per cap + the verdict | BENCH-VERDICT.txt | verdict present | n/a | >= 2x PASS / < 2x FAIL / STOPPED-#2 | Given valid cells; When compared; Then the honest verdict |

## Self-Verification Checklist

- [ ] Same cap both arms; VRAM per cell; denied + pf_placed per scored cell
- [ ] Load < 2 pre-cell; no orphan servers; foreign pids + GPU2 untouched
- [ ] Baselines read-only; nothing committed; run artifacts in pf-rearm/
- [ ] STOPPED-#2 reported with the run_prefetch trace if pf_placed stays 0

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** /home/caimlas/kvq-ladder/pf-rearm/* (bench artifacts only)
2. **Verify command + output:** the grid table, verbatim
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Vacuity proofs (denied AND pf_placed) per scored cell
- [ ] gh#40 parity row present (the control bigger than ARC)
- [ ] SC1' parity framing (not the absolute 39.6)
- [ ] Protocol identical to arc-sc3 (comparable grids)

Output: APPROVED or specific gaps.

## Notes

- Possible outcomes, all acceptable: SC3 PASS with cap named; FAIL with
  multiples; STOPPED-#2 (producer hypothesis wrong) with the trace; and
  the gh#40 row may itself be a finding (prefetch may cost more than it
  saves at 128K - measure, report, no tuning).
- Decode 512, median of 3, warmup discarded - identical to arc-sc3 for
  grid comparability.
- n_pf_fires/n_pf_rows semantics changed in leaf 01 of kvq-arc-sc3? NO -
  leaf 01 added NEW counters (arc_stats_m); the :139 prefetch counters are
  untouched. The kvq-dbg copy-hit lines + the new arc stats line + the
  pf_placed counter are your three evidence sources.
