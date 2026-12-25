# kvq follow-ups - Implementation Orchestrator

> **For the executing agent:** You are the orchestrator for this tree node.
> Your job: (1) dispatch implementation agents, (2) review their work,
> (3) re-dispatch if incomplete, (4) track completion.
> Do NOT implement code yourself. All implementation happens in leaf agents.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Root
- **Parent:** none (root)
- **Children:** 4 documents (1 test gate + 2 implementation + 1 spike followup)
- **Scope:** ship the owner-accepted kvq-no-loop follow-ups: window=1 as
  the code default (one-line change + gate row), the sync-mode doc fix,
  and the ARC graded-residency v1 build lane (owner ruled D1/D2/D3/D6/D7/D8
  yes, D4 deferred, D5 no).

## Goal

Owner accepted (2026-12-24) the recommendations from the kvq-no-loop
completion report:

1. `KVQ_PREFILL_WINDOW` code default changes 2 -> 1 (measured: decode
   median 43.3 tok/s vs 15.4 at window 2; prefill 377.8 vs 334.4).
2. `LLAMA_KVQ_PREFILL_SYNC` doc row corrected (it no longer restores the
   pre-gh#64 blocking baseline; publish_chunks stays worker-async).
3. ARC v1 build: graded HOT/WARM residency with chunk-granular ghost
   state, fused signal update, adaptive-evidence cold threshold, opt-in
   env, tile-blind admission v1. D4 (COLD-CODES) deferred behind SC3
   data. D5 (COLD-ROWS) rejected for now.

Owner instruction: a hierarchical plan must exist before implementation;
implementation runs via subagents. This tree is that plan.

## Architecture

Two independent seams plus a research gate:

- **Quick wins (leaves 01+02):** the pacing default in
  `src/llama-kvq-store.h` (`kvq_test_prefill_window`, line ~660) and the
  dial-table row in `docs/looped-deployment.md` (~line 569). File-disjoint.
- **ARC v1 (branch 04/):** the graded residency policy inside
  `src/llama-kvq-store.cpp` (plan/place/cut_request paths) per
  `docs/kvq-arc-residency-design.md` sections 3-4. Gated by leaf 04/01T
  (test gate) and by the design doc's SC1 hard line: decode tg >= 39.6
  tok/s at the 128K tier-2 cell. Kill-switch equivalence (env unset =
  today's placement decisions exactly) is the identity contract.

## Interface Contracts

### C1: window default

```
// src/llama-kvq-store.h kvq_test_prefill_window():
//   env unset -> 1 (was 2). Negative -> 1 (was 2). Junk -> 0 (sync, unchanged).
//   Explicit env values read through verbatim (0/1/N unchanged).
// The enable log line (src/llama-kvq-store.cpp ~1219) needs no change -
// it prints whatever the helper returns.
```

### C2: sync doc row

```
// docs/looped-deployment.md LLAMA_KVQ_PREFILL_SYNC row (~:570):
// must state that sync restores the prefill_poll call path per-call
// (blocking join inside the call) but publish_chunks itself remains
// worker-async, so the pre-gh#64 blocking-prefill baseline is NOT
// restored; the sync env controls the decode-median shape only.
```

### C3: ARC opt-in env + identity

```
// env LLAMA_KVQ_ARC=1 (getenv-presence, LLAMA_ATTN_POS_MASK_DISABLE pattern),
// read once at store init like KVQ_PREFILL_WINDOW.
// Unset -> place()/cut_request() take the exact current code path
// (byte-identical placement decisions, kill-switch equivalence SC4).
// Set -> graded admission filter + score-then-LRU victim ranking per
// docs/kvq-arc-residency-design.md section 4 (hot/warm tiers, ghost
// counters at chunk granularity, admission filter on overflow only,
// hysteresis via ghost_hits >= 2, sinks + q.req + tail-window rows
// never evicted, cold actions only after join_publish).
// No COLD-CODES, no COLD-ROWS in v1 (D4 deferred, D5 rejected).
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 01 | 01-window-default.md | leaf | none | 20K | A |
| 02 | 02-sync-doc-row.md | leaf | none | 10K | A |
| 04/ | 04-arc-v1/ | branch | none (01/02 file-disjoint) | - | B |
| 04/01T | 04-arc-v1/01T-test-gate.md | leaf (tests) | none | 40K | B |
| 04/02 | 04-arc-v1/02-graded-placement.md | leaf | 01T VALIDATED | 65K | C |
| 04/03 | 04-arc-v1/03-ghost-state.md | leaf | 01T VALIDATED (02 REVIEWED for same-file order) | 55K | D |
| 04/04 | 04-arc-v1/04-enable-log-and-doc.md | leaf | 02, 03 REVIEWED | 20K | E |
| 04/05 | 04-arc-v1/05-bench-gate.md | leaf (bench) | 02, 03, 04 REVIEWED | 55K | F |

Wave plan: **Wave 1 = group A** (01 + 02 in one delegate_task wave,
file-disjoint). **Wave 2 = group B** (04/01T test gate; can overlap Wave 1
dispatch - different files). **Wave 3 = group C** (04/02) after 01T
VALIDATED. **Wave 4 = group D** (04/03) after 04/02 REVIEWED (same file,
serialized). **Wave 5 = group E** (04/04). **Wave 6 = group F** (04/05,
socrates bench). Research gate: the ARC lane additionally requires
`docs/photon-prefill-research.md` to exist only as contextual input - it
does not gate this tree.

## Dispatch Protocol

Full recipe: skill `hierarchical-plan-execution`. Summary:
- Isolation worktree `.hermes/worktrees/kvq-followups`, branch
  `plan/kvq-followups`, created before wave 1. Sibling sessions are live
  in the local clone (per kvq-no-loop history), so the worktree is NOT
  exempt even though it is small.
- Phase 0+1 combined: dispatch wave 1 (01, 02) and wave 2 (04/01T) in ONE
  delegate_task call (all file-disjoint). Review each return in-session,
  commit per leaf.
- 01T validation: run the gate tests, confirm RED for missing-implementation
  reasons, commit the tests, mark 04/02 and 04/03 TESTS_VALIDATED.
- Waves 3-6 serial per the concurrency groups. 04/05 runs on socrates
  (build86, the kvq-ladder protocol) and its gate is the SC1/SC2/SC4 set.
- Implementation agents: do NOT commit, do NOT git add; write files once;
  never use read_file on existing sources.

## Review Checklist

The orchestrator verifies each child in-session:
- [ ] All tasks from the leaf document implemented
- [ ] Interface contracts satisfied (C1 default, C2 doc wording, C3 env + identity)
- [ ] Files touched exactly as declared; no scope creep
- [ ] Gate tests pass GREEN; `git diff` shows no gate-test modification
- [ ] Code follows repo style (ASCII, concise comments, no emdash/arrows)
- [ ] No debug artifacts, no line-number corruption

Output: APPROVED or a list of specific gaps.

## Coding Conventions

- C++17, repo style per AGENTS.md: concise 1-2 line comments only where
  non-obvious, ASCII only, no hard-wrapped lines.
- Env kill-switches are getenv-presence based unless the leaf says
  value-based (KVQ_PREFILL_WINDOW and LLAMA_KVQ_ARC are value-based /
  presence-based respectively per contract).
- Tests: `tests/` registered in tests/CMakeLists.txt, llama_build_and_test
  pattern with the tiny looped fixture generator where an engine fixture
  is needed.

## Requirement Traceability

| Req | Source (owner words) | Plan element | Verified by |
|-----|----------------------|--------------|-------------|
| R1 | "accept recommendations" (window=1 default) | 01 | gate row: default returns 1 |
| R2 | sync doc caveat fix | 02 | grep the corrected row |
| R3 | ARC D1/D2/D3/D6/D7/D8 build | 04/02+04/03 | gate tests + socrates bench |
| R4 | D4 deferred, D5 rejected | 04/02+04/03 negative scope | grep: no cold-codes/cold-rows code paths |
| R5 | identity when env unset (SC4) | 04/01T | parity cell: env-off placement decisions identical |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 01-window-default | COMPLETE | 0 | commit 1619830ed1; 16/0; doc drift corrected (design doc, not deployment doc - plan anchor wrong) |
| 02-sync-doc-row | COMPLETE | 0 | commit 6d3721e6e3; one row, contract C2 wording |
| 04/01T-test-gate | COMPLETE | 0 | commit 40e33305a1; RED proof live (5 undefined arc symbols); TESTS_VALIDATED for 02/03; anchor drift: place() :1780, cut_request :1733 |
| 04/02-graded-placement | COMPLETE | 0 | commit 00834ca140; identity = pure branch; victim pool excludes sinks/trash/q.req; gate 12/0 + siblings green; one §50h fixture repair (band-rule simulation-proven, cell never ran RED) |
| 04/03-ghost-state | COMPLETE | 0 | commit d568e0ca3a; fused cut_request update (env-off untouched), denied-admission ghost feed, D6 bar from adaptive classes; determinism double-run proof; 12/0 + 389/0 + 16/0 + 14/0 |
| 04/04-enable-log-and-doc | COMPLETE | 0 | commit b981844da0; arc-on log line after the window line; dial row per C3 verbatim; 12/0 |
| 04/05-bench-gate | COMPLETE | 2 | run3 CLEAN: ARC-VERDICT PASS - SC1 40.75 >= 39.6; SC2 378.05 vs 377.8; SC4 byte-identical decisions (16416 hits, 0 per-layer diffs, verified by orchestrator); SC3 delta 0 (informational, no tuning). run1 CPU-build invalid, run2 contaminated by orphan chain (killed) |

## Execution Budgets

| Leaf | Wall | Tool calls | Thinking | Gate exceptions |
|------|------|-----------|----------|-----------------|
| 01-window-default | 10m | 25 | low | none |
| 02-sync-doc-row | 10m | 15 | low | none |
| 04/01T-test-gate | 30m | 80 | full | CPU build of the test targets (~10m) |
| 04/02-graded-placement | 35m | 100 | full | CPU test build (~10m) |
| 04/03-ghost-state | 30m | 90 | full | CPU test build (~10m) |
| 04/04-enable-log-and-doc | 10m | 20 | low | none |
| 04/05-bench-gate | 60m | 100 | full | 128K ladder cells (~40m GPU, detached, declared) |

Dispatch policy: one delegate_task call per wave over file-disjoint
leaves; build sweeps are declared gate exceptions, not hangs.

## Integration Test Plan

1. Full CPU build of the touched test targets: zero FAILED.
2. `ctest -R test-kvq-prefill-async test-kvq-gate` green (existing gates
   stay green; the new default shows in the window-knob rows).
3. ARC parity cell (04/01T): env unset reproduces placement decisions
   exactly (identity); env set moves decisions only where the filter fires.
4. Socrates bench (04/05): SC1 decode tg >= 39.6 tok/s tier-2 at 128K;
   SC2 prefill unregressed vs 377.8 tok/s; SC4 identity row; hit-rate
   delta reported honestly (SC3 is informational in v1 - the 2x target
   is the NEXT tree's gate, not this one's).
5. T>=2 loop behavior untouched (looped suites stay green).

## Test Gate

Test leaves: 04/01T-test-gate.md. Coverage matrix:

| # | Feature | Source | Unit tests | E2E tests | Status |
|---|---------|--------|-----------|-----------|--------|
| F1 | window default = 1 unset; negatives clamp to 1 | C1, R1 | test-kvq-prefill-async (new rows) | enable log line | DONE (gate 16/0 updated rows; run3 enable log shows window = 1) |
| F2 | sync doc row matches actual behavior | C2, R2 | none (doc) | grep | DONE (6d3721e6e3) |
| F3 | ARC env-off identity (placement decisions identical) | C3, R5 | 04/01T parity cell | socrates SC4 row | DONE (run3: 16416 copy-hit lines identical, 0 per-layer/kind diffs, zero arc lines env-off) |
| F4 | ARC env-on: admission filter + victim ranking + invariants | C3, R3 | 04/01T unit cells | socrates SC1/SC2 | DONE (run3: SC1 40.75 >= 39.6 PASS; SC2 378.05 vs 377.8 PASS) |
| F5 | no COLD-CODES / COLD-ROWS paths in v1 | R4 | grep (negative scope) | code review | DONE (grep 0 hits) |

Delta log: (none yet)

## Frozen Documents

Leaf documents freeze at dispatch. Corrections ride dispatch context as
dated addenda. Never edit a dispatched leaf document mid-execution.

## Notes

- The ARC design doc `docs/kvq-arc-residency-design.md` is the spec for
  branch 04. Its section 4 pseudo-code is normative; citations were
  verified at authoring time but leaves must re-verify anchors (the store
  moved: prefill_poll_async landed at :1690, window knob at :660).
- The socrates kvq-ladder protocol and baseline rows live in
  `/home/caimlas/kvq-ladder/` (VERDICT.txt + pipeline/BENCH-VERDICT.txt
  with the window table). Do not delete or edit existing rows there; new
  rows go in a new file set (arc-v1/).
- GPU discipline: GPU0 = 3090 via jobd or direct ssh with the shared-host
  claim board rules; GPU2 = 3060 OFF-LIMITS.
- The photon research report (docs/photon-prefill-research.md, parallel
  subagent) is context for a FUTURE decision, not part of this tree.
