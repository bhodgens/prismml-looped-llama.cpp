# ARC SC3 - resident hit-rate gate - Implementation Orchestrator

> **For the executing agent:** You are the orchestrator for this tree node.
> Dispatch implementation agents, review in-session, track completion.
> Do NOT implement code yourself. All implementation happens in leaf agents.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Root
- **Parent:** none (root)
- **Children:** 3 documents (1 test gate + 1 implementation + 1 bench)
- **Scope:** the NEXT tree gate from plans/kvq-followups: SC3 - ARC graded
  residency must improve resident hit-rate >= 2x at fixed VRAM (same
  resident_cap) vs arc-off, on a workload that overflows the resident set.
  Runs 1-3 established the filter never fires at cap 8192; this tree forces
  it with a tight-cap ladder and measures whether the policy earns its keep.

## Goal

Owner accepted ARC v1 opt-in with SC3 deferred. This tree closes SC3 or
stops with evidence. Design doc: docs/kvq-arc-residency-design.md
(success criterion SC3; D4 COLD-CODES stays deferred behind this data).

## The mechanism, stated precisely (read before authoring briefs)

- place() (src/llama-kvq-store.cpp ~:1829, arc-on branch) admits up to
  n_free misses and sets arc_overflow = (n_admit < n_miss). Denied misses
  bump their chunk's ghost_hits (design 4.3).
- With resident_cap 8192 and per-(layer,head) selection sizes in the
  hundreds, n_miss > n_free never fires - run3 measured delta 0
  (16,416 identical copy-hit decisions).
- The filter fires when cap < selection size. n_u (cut_request's kept
  request count) bounds n_miss per place() call; cap below n_u forces
  overflow. THE LADDER LEVER: --kvq-resident-cap at 512 / 256 / 128 vs the
  8192 control, arc off vs on, same cap both arms.
- VACUITY RULE (hard): a hit-rate claim counts ONLY in cells where denied
  admissions > 0 (the filter demonstrably fired). A PASS with denied=0 is
  vacuous and fails review. This is the owner's vacuity discipline applied
  to a measurement gate.

## Goal gate (SC3, normative from the design doc)

At the SAME resident_cap and VRAM, arc-on vs arc-off:
- SC3: resident hit-rate (rows served from slots without fetch / rows
  requested, per decode token) improves >= 2x, in cells with denied > 0.
- SC1': arc-on decode tok/s >= arc-off decode tok/s at the same cap
  (the policy must not cost speed where it wins capacity - absolute
  numbers at tight caps WILL be below the 8192 baseline; parity, not the
  39.6 absolute, is the gate at tight caps).
- SC4': identity re-proven at cap 8192 (the shipped default must stay
  inert-unless-env).
- Honest STOP: if overflow structurally cannot fire at any cap (denied=0
  everywhere), the verdict is STOPPED-WITH-EVIDENCE and the redesign
  question goes to the owner - do not force a pass.

## Architecture

- 00T writes the gate tests first (counter arithmetic, RED at link).
- 01 implements the stats surface: per-cell arc/pf counters aggregated and
  logged, CPU-reachable kvq_test_* helper for the gate cells. Files:
  src/llama-kvq-store.h/.cpp only.
- 02 authors + runs the socrates ladder: cap x arc grid, hit-rate metric
  from the counters + kvq-dbg copy-hit lines, verdict. No engine files.

## Interface Contracts

### C1: stats surface

```
// src/llama-kvq-store.h (names frozen; leaf 01 delivers):
//   struct kvq_arc_stats {  // per-store aggregate, reset per enable
//     int64_t pf_fires, pf_rows;      // rows served from slots (hit)
//     int64_t req_rows, miss_rows;    // requested / fetched rows
//     int64_t admitted, denied;       // admission filter outcomes
//     int64_t ghost_bumps;            // ghost_hits increments total
//   };
//   const kvq_arc_stats & arc_stats() const;
//   static kvq_arc_stats kvq_test_arc_stats_accum(...); // CPU cell helper
// log line at detach/summary (arc-on only):
//   kvq: arc stats pf=<fires>/<rows> miss=<miss>/<req> adm=<admitted>/<denied> ghost=<bumps>
```

### C2: hit-rate metric (normative formula)

```
// hit_rate = (req_rows - miss_rows) / req_rows   [rows served without fetch]
// SC3 multiple = hit_rate(arc-on) / hit_rate(arc-off), same cap, same
// workload; cells valid only when denied > 0 in the arc-on arm.
// pf_fires/pf_rows (existing counters, llama-kvq-store.h ~:139, RE-VERIFY)
// are the per-(layer,head) source; arc_stats aggregates them + the filter.
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 00T | 00T-test-gate.md | leaf (tests) | none | 30K | A |
| 01 | 01-arc-stats.md | leaf | 00T VALIDATED | 45K | B |
| 02 | 02-bench-overflow-ladder.md | leaf (bench) | 01 REVIEWED + merged | 55K | C |

## Dispatch Protocol

1. Wave 1: 00T alone. Validate RED in-session, commit, mark 01
   TESTS_VALIDATED.
2. Wave 2: 01. Review in-session (identity: stats off-path must not
   touch placement; env-off arc line absent). Commit.
3. Merge to looped-qwen35, push to socrates.
4. Wave 3: 02 on socrates (fresh worktree plan/kvq-arc-sc3, CUDA build
   with the FULL option mirror + canary engagement gate before the ladder -
   the run1 lesson; no ladder spend before CUDA0 memory + store-enabled
   proof).
5. Verdict to owner: SC3 PASS/FAIL/STOPPED-WITH-EVIDENCE with the grid.

Implementation agents: do NOT commit, do NOT git add; write files once;
never use read_file on existing sources.

## Review Checklist

- [ ] Counter arithmetic proven by CPU cells (not log-grep only)
- [ ] Env-off: zero stats lines, placement untouched
- [ ] Vacuity rule enforced in the bench verdict (denied > 0 per valid cell)
- [ ] Same cap both arms; VRAM reported per cell
- [ ] No scope creep; no cold-path symbols (grep stays 0)

## Coding Conventions

Repo style per AGENTS.md: ASCII, concise comments, no hard wrap. Env
surface: NO new env names beyond LLAMA_KVQ_ARC (reuse LLAMA_KVQ_FIT_PROFILE
pattern if a stats-print toggle is needed - presence-check, or print
unconditionally at detach like the existing kvq enable lines).

## Requirement Traceability

| Req | Source | Plan element | Verified by |
|-----|--------|--------------|-------------|
| R1 | SC3 >= 2x hit-rate at same cap | 02 grid + verdict | run results.json |
| R2 | vacuity: denied > 0 per valid cell | 02 + this master | verdict table |
| R3 | SC1' decode parity at tight caps | 02 | paired rows |
| R4 | identity at default cap 8192 | 02 (8192 control arm) | arc-off/on identical |
| R5 | counters CPU-testable | 00T + 01 | ctest green |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 00T-test-gate | COMPLETE | 0 | commit 6eb4f314e6; compile-stage RED proven (missing type/members); T6/T7/T8 appended, existing cells byte-identical |
| 01-arc-stats | COMPLETE | 0 | commit 19d613e9e7; gate 20/0; conservation exact by construction; summary line at destructor (driver greps shutdown); :139 counters correctly rejected as numerator source |
| 02-bench-overflow-ladder | COMPLETE | 0 | run CLEAN: SC3-VERDICT STOPPED-WITH-EVIDENCE - denied=0 at ALL caps (stats line zeros, arc_on cells); root cause: KIND_PREFETCH anchors never emit in ring mode (stat_pf_placed=0 everywhere, decode graphs reused from n_coarse=0), so place() arc branch unreachable - cap alone cannot create overflow. SC4' PASS, SC1' parity PASS at 8192/512/256 (+128 noise). Redesign question to owner: re-arm decode graphs post-publish / feed place() from publish boundary / re-scope SC3 |

## Execution Budgets

| Leaf | Wall | Tool calls | Thinking | Gate exceptions |
|------|------|-----------|----------|-----------------|
| 00T-test-gate | 25m | 60 | full | CPU build (~10m) |
| 01-arc-stats | 30m | 80 | full | CPU build (~10m) |
| 02-bench-overflow-ladder | 60m | 100 | full | cap-ladder GPU cells (~40m, detached) |

## Integration Test Plan

1. test-kvq-arc extended cells green; all existing suites stay green
   (arc 12/0, store 389/0, prefill-async 16/0, gate 14/0, lora 36/0, mtp
   33/0, pytest 20/0).
2. Socrates grid: 8192 control + 512/256/128 ladder, arc off/on, 128K
   prompt + decode 512, engagement + arc proofs per cell.
3. Verdict: SC3 multiple per cap with denied counts; SC1' parity; SC4'
   identity at 8192.

## Test Gate

| # | Feature | Source | Unit tests | E2E tests | Status |
|---|---------|--------|-----------|-----------|--------|
| F1 | arc_stats aggregates pf/req/miss/admit/ghost | C1 | 00T CPU cells | socrates stats line | PENDING |
| F2 | hit-rate formula | C2 | 00T arithmetic cell | verdict table | PENDING |
| F3 | stats line arc-on only; env-off silent | C1 | 00T | socrates log | PENDING |

Delta log: (none yet)

## Frozen Documents

Leaf documents freeze at dispatch; corrections ride dispatch context.

## Notes

- Metric source of truth: llama-kvq-store.h ~:139 n_pf_fires/n_pf_rows
  (RE-VERIFY line - the store moved repeatedly this campaign).
- socrates build config that WORKS: CUDA 12.8 + gcc-13 host, full option
  mirror from /home/caimlas/git/main-src/build86/CMakeCache.txt; nvcc 12.0
  + gcc-12/13 combos FAIL on internal-ops.cu (run1/run2 record in
  kvq-ladder/arc-v1/).
- socrates quiet hours: pre-cell load check (< 2), pgrep llama-server,
  nvidia-smi; foreign port-18095 server and GPU2 untouchable; ports 478xx.
- This tree does NOT touch D4/D5 (still deferred/rejected).
- Vacuity discipline is owner doctrine: green zero-diff results are
  suspect; denied > 0 is the activation proof for every claimed cell.
