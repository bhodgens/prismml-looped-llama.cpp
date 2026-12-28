# ARC SC3 fix - prefetch re-arm - Implementation Orchestrator

> **For the executing agent:** You are the orchestrator for this tree node.
> Dispatch implementation agents, review in-session, track completion.
> Do NOT implement code yourself. All implementation happens in leaf agents.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Root
- **Parent:** none (root)
- **Children:** 3 documents (1 test gate + 1 implementation + 1 bench)
- **Scope:** fix the SC3 STOPPED-WITH-EVIDENCE root cause (plans/kvq-arc-sc3,
  merged bf12559105): KIND_PREFETCH anchors never emit in ring mode because
  decode graphs reuse the build made while n_coarse == 0. Re-arm the packed
  graph on the first publish (n_coarse 0 -> >0) behind the
  LLAMA_KVQ_PF_REARM test knob, then re-run the SC3 overflow ladder with
  the filter actually reachable.

## Goal

Owner approved Option A (re-arm decode graphs after first publish). The
score machinery (kvq_arc_state, arc_pick_victim, arc_admit, stats surface)
is merged and identity-proven; it is wired to a producer (place() via
prefetch anchors) that never runs in the shipping mode. This tree wires
the producer and re-measures SC3.

## The mechanism, precisely (verified in code, 2026-12-27)

- build_decode_graph emits the KIND_PREFETCH anchor only when
  `seqs[cur].n_coarse > 0` at build time (src/llama-kvq-store.cpp ~:2835).
- Ring-mode decode graphs are built at the first decode steps, when
  n_coarse is still 0 (the first publish happens mid/after prefill); the
  graph-reuse gate (kvq_epoch, llama-graph.h:1167/1246, gh #114) sees no
  change afterward, so the anchor-free graph is reused for the whole run.
  stat_pf_placed = 0 in every SC3 cell log - the direct evidence.
- First successful publish moves n_coarse 0 -> >0 (finish_publish). The
  fix: on that transition, bump the packed epoch -> the next decode ubatch
  rebuilds its graph -> the n_coarse > 0 gate now passes -> KIND_PREFETCH
  anchor emits -> run_prefetch/plan_stream/place() become reachable ->
  arc_overflow can fire at tight caps.
- Cost: ONE graph rebuild per session at the first publish (rebuilds are
  routine; gh #114's per-token concern does not apply - the bump is
  transition-gated).
- Scope note (bigger than ARC): KIND_PREFETCH is the gh #40 lookahead
  prefetch design for ALL kvq ring-mode runs, not ARC-specific. Re-arming
  re-activates that pipeline for arc-off too. That is why the fix ships
  behind the LLAMA_KVQ_PF_REARM test knob (presence) and default-on is an
  owner ruling gated on the bench (decode parity + SC3).

## Interface Contracts

### C1: the knob + the transition bump

```
// src/llama-kvq-store.h/.cpp:
//   static bool kvq_test_pf_rearm();  // getenv("LLAMA_KVQ_PF_REARM") presence
//   bool pf_rearm_on = false;         // member, read once at ctor
// in finish_publish (after q.n_coarse = n succeeds):
//   if (pf_rearm_on && prev_coarse == 0 && n > 0 && is_packed) {
//       epoch++;  // gh#114 reuse gate: rebuild with anchors next ubatch
//       LLAMA_LOG_INFO("kvq: pf re-arm: n_coarse 0 -> %d, graphs rebuild\n", n);
//   }
// prev_coarse captured before the assignment; the bump happens ONCE per
// session (the transition), never per publish.
```

### C2: bench activation-proof (vacuity rule, carried from kvq-arc-sc3)

```
// a scored arc-on cell requires: denied > 0 in the shutdown stats line AND
// stat_pf_placed > 0 (grep 'pf anchor' / the existing counter) in the cell
// log. A denied=0 cell is reported, not scored. denied=0 at every cap with
// re-arm ON => STOPPED-WITH-EVIDENCE #2 (the producer hypothesis is wrong;
// escalate to owner with the run_prefetch trace).
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 00T | 00T-test-gate.md | leaf (tests) | none | 25K | A |
| 01 | 01-pf-rearm.md | leaf | 00T VALIDATED | 45K | B |
| 02 | 02-bench-sc3-rerun.md | leaf (bench) | 01 REVIEWED + merged + pushed | 55K | C |

## Dispatch Protocol

1. Wave 1: 00T. Validate RED in-session, commit, mark 01 TESTS_VALIDATED.
2. Wave 2: 01. Review (transition-gated single bump; env-off byte-identical;
   no per-publish rebuilds). Commit.
3. Merge to looped-qwen35, push to socrates.
4. Wave 3: 02 on socrates (fresh worktree plan/kvq-pf-rearm, CUDA 12.8
   toolchain, canary gate before ladder). SC3-VERDICT to owner.

Implementation agents: do NOT commit, do NOT git add; write once; never
use read_file on existing sources.

## Review Checklist

- [ ] The bump fires once (transition-gated), not per publish
- [ ] env unset: byte-identical behavior (no epoch bump, no log line)
- [ ] Re-arm log line present when the knob is set
- [ ] Gate cells: transition helper + knob helper, RED-first
- [ ] No scope creep; bench uses the vacuity rule from C2

## Coding Conventions

Repo style per AGENTS.md. Env: LLAMA_KVQ_PF_REARM presence-check
(LLAMA_ATTN_POS_MASK_DISABLE pattern). No new env beyond this one.

## Requirement Traceability

| Req | Source | Plan element | Verified by |
|-----|--------|--------------|-------------|
| R1 | Option A approved (re-arm after first publish) | 01 | transition bump code |
| R2 | shipped default unchanged until proven | C1 knob | env-off identity cells |
| R3 | SC3 re-measured with reachable filter | 02 | SC3-VERDICT |
| R4 | vacuity: denied > 0 per scored cell | C2 | verdict table |
| R5 | gh#40 prefetch parity quantified | 02 control rows | 8192 off/on rows |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 00T-test-gate | COMPLETE | 0 | commit 462102662a; RED proven (8 compile errors on frozen names); 20 existing checks byte-identical |
| 01-pf-rearm | COMPLETE | 0 | commit 3d0ac90e01; single edge-gated bump in finish_publish; arc 26/0 + all suites green (lora cell child-reported as fail was transient: 8x green re-run incl. stash-verify); pf_rearm_on public for gate cell (documented) |
| 02-bench-overflow-ladder | COMPLETE | 3 | run3 GRID COMPLETE (9 cells, socrates): SC3-VERDICT FAIL (measured) - arc-on costs 5x decode at 8192 (6.70 vs 33.23 tok/s) with hit-rate 0 both arms (pf_rows=0, 34.1M admissions denied=0 ghost=0); 512/256 cells void (1-token EOS, both arms); cap-128 parity holds (+0.3%) with no overflow; SC4' identity holds. Anchors live in ALL cells incl. rearm-off (il_sorted fix makes re-arm knob redundant in ring mode; 996 natural rebuilds/session). GH#40 cost signal: anchors-live decode -24% vs run1 anchor-less (unpaired; controlled confirm pending). Verdict + grid in pf-rearm/run3/BENCH-VERDICT.txt |

## Execution Budgets

| Leaf | Wall | Tool calls | Thinking | Gate exceptions |
|------|------|-----------|----------|-----------------|
| 00T-test-gate | 20m | 50 | full | CPU build (~10m) |
| 01-pf-rearm | 25m | 60 | full | CPU build (~10m) |
| 02-bench-sc3-rerun | 60m | 100 | full | grid GPU (~40m, detached) |

## Integration Test Plan

1. All existing suites stay green (arc 20/0, store 389/0, prefill-async
   16/0, gate 14/0, lora 36/0, mtp 33/0, pytest 20/0).
2. Socrates grid per leaf 02: 8192 re-arm off/on control + 512/256/128
   re-arm-on arc off/on; denied counts; SC3 multiples; SC1' parity.
3. SC3-VERDICT (PASS/FAIL/STOPPED-#2) + the gh#40 parity row.

## Test Gate

| # | Feature | Source | Unit tests | E2E tests | Status |
|---|---------|--------|-----------|-----------|--------|
| F1 | knob parse (presence) | C1 | 00T cell | socrates log | PENDING |
| F2 | transition helper (0->>0 fires once) | C1 | 00T arithmetic cell | run log | PENDING |

Delta log: (none yet)

## Frozen Documents

Leaf documents freeze at dispatch; corrections ride dispatch context.

## Notes

- Toolchain on socrates: CUDA 12.8 (/usr/local/cuda) + gcc-13; nvcc 12.0
  fails on internal-ops.cu (kvq-arc-sc3 run record). Full option mirror
  from /home/caimlas/git/main-src/build86/CMakeCache.txt.
- Ports 478xx; 47821/47832/47833 used by prior runs - use 47835.
- Host discipline: pre-cell load < 2; foreign port-18095 server and GPU2
  untouchable; kill only your own servers.
- If leaf 02's re-arm-ON run still shows stat_pf_placed = 0: STOPPED #2 -
  report, do not iterate blind.
