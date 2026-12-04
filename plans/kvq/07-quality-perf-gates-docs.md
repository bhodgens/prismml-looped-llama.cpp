# KVQ quality band + perf gates + docs + default-off ruling - Implementation Leaf (07)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> This leaf RUNS the campaign's gate protocols and writes the ship docs.
> Scripted sweep: minimal deliberation on frozen contracts. Do NOT commit.

## Meta
- Parent: plans/kvq/master.md (all contracts; C5b numbers already frozen by 00T)
- Scope: scripts/kvq-* + docs/looped-deployment.md rows + NOTICE attribution + the ship matrix. No kernel edits.
- Dependencies: 02a, 02b, 04, 05, 06 COMPLETE (05 may be a NOT-NOW ruling - still satisfies this)
- Estimated Context: 80K
- **Budget:** wall 140m | tool calls 170 | thinking low (open brief: MECHANICAL GATE LEAF: run the declared
  matrix, tabulate, flag anomalies to orchestrator; do not re-derive pinned contracts)
- **Budget exceptions:** full ship matrix (2 hosts x {32K,128K,256K} x {off, q8-fa, vram, host} paired
  medians of 3 + idle-window waits, 60-90 min) - stall-watchdog exempt while driver alive and logging
- **Concurrency Group:** final
- **Audit references:** #9 rows 2-3; master Integration Test Plan

## Goal
Produce the evidence package answering #9 and the doc ruling:
1. Quality gates: scripts/kvq-quality-gate.sh - runs 00T's fidelity harness across ctx x {32K,128K,256K}
   on ship weights, both GPUs + CPU-simulated; every cell PASS/FAIL vs C5b + ACTIVATION PROOF (store log
   line + kc/vc bytes in -lv 4) - no-proof cell = FAIL, vacuous-parity lesson applied.
2. Perf gates: scripts/kvq-perf.sh final matrix -> the #9 table: decode ratio vs q8-KV at 32K (expect
   ~0/negative - RECORD IT, do not drop the row), 128K (bar >=1.15x R9700), 256K; VRAM/pinned byte deltas
   at -c 262144 vs today (the "500K-on-16GB claim shrinks to: attention-minority ~20x" honest version);
   LCB n=20 executed-test grading 128K kvq-host vs q8 (no LLM judges) with band applied to deltas.
3. Regression battery: WS47 ship-combo (kvq absent: 13/20 +-1, 0 pos-0 poisons), test-looped-config 58/58,
   ctest -R kvq|posmask all green, default-off byte identity on 4 prompts x 256 greedy both hosts (R8 gate).
4. Docs: docs/looped-deployment.md long-ctx rows updated with a --kvq section: what it is, default OFF,
   eligibility matrix (T=1 only / gate status from 05; multi-seq no; ctx-shift no; Strix host-tier
   downgrade from 06), measured numbers table with dates+hardware, revisit conditions per #9.
5. Ruling doc: a "Ship ruling" block for master Contract Amendments (amendment CA-4): recommend
   ship-mode = opt-in deep-context flag vs track-and-wait (if band/perf failed - escalate instead of
   writing a green doc).
6. Legal hygiene: NOTICE/attribution line(s) for JetBrains MIT portions in ported file headers verified
   present (grep sweep, findings s8).

## Context
You are the truth-teller leaf: numbers that contradict optimism are deliverables. If a gate fails, mark
GATE-FAIL in the report with the evidence path; the orchestrator decides STOP vs partial-land (e.g.
VRAM-tier lands, host tier tracked). Harness discipline: paired same-session, load-avg<1 before timing,
medians of 3, chat harness (/v1/chat/completions) cells LABELED separate from completion-harness (WS51),
unique ports, kill-discipline on exit.

## Verified Anchors
- [scripts/posmask-parity-gpu.sh] activation-proof + paired cell scripting to copy
- [00T artifacts] tests/test-kvq-fidelity.cpp CLI contract + scripts/kvq-fidelity.sh, kvq-band-sweep.sh
- [docs/looped-deployment.md] existing long-ctx rows section
- [master.md Integration Test Plan steps 1-10] the exact gate list
- [tests/CMakeLists.txt:441] llama_build(test-looped-config.cpp) target (verified)

## Interface Contracts (From Parent)
### What This Leaf Exposes
Gate tables (committed evidence under ~/git/kvq-eval/<date> on hosts + summary in docs), CA-4 ruling text,
final completion status of the tree's acceptance surface.
### What This Leaf Consumes
C5b frozen numbers; every prior leaf's exposed tools; 04 timeline counters; 05 ruling.

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | quality-gate script + run | Create: scripts/kvq-quality-gate.sh | `scripts/kvq-quality-gate.sh --matrix` | - | all cells PASS or GATE-FAIL escalated | Given ship weights; When run; Then C5b + proofs per cell |
| T2 | perf matrix + LCB | Create: scripts/kvq-perf.sh | `scripts/kvq-perf.sh` | - | 128K R9700 ratio >=1.15 or negative recorded; LCB band ok | Given paired protocol; When 3 medians; Then #9 table complete incl. 32K row |
| T3 | regression battery | run existing | `ctest; scripts/posmask-parity-gpu.sh; LCB` | - | all green | Given kvq merged in worktree; When default runs; Then byte-identical + WS47 combo holds |
| T4 | docs + ruling + attribution | Modify: docs/looped-deployment.md; Create: scripts/kvq-README.md (short); grep sweep report | markdown link check + grep -rn "JetBrains" ggml/src/ggml-cuda/kvq* | - | doc renders, attribution found in every ported file | Given gates done; When written; Then numbers cite evidence paths |

## Self-Verification Checklist
- [ ] Every table cell has an evidence path + activation proof
- [ ] No cell claims a GPU/arch that never ran (02a's sm_80-execution note respected: R9700 stands in per 06)
- [ ] Default-off identity proven BOTH hosts before anything else
- [ ] 32K negative/zero row present (honesty requirement of #9)
- [ ] CA-4 text matches gate outcomes exactly (no ship language on failed gates)
- [ ] files == scope; ASCII

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. Files touched 2. Full gate tables + evidence paths 3. Deviations 4. CA-4 ruling block

## Review Checklist (For Review Agent)
- [ ] Spot-recheck 2 random cells by re-running their commands
- [ ] Docs numbers == report tables == evidence files (three-way match)
- [ ] Revisit conditions from #9 verbatim-addressed
Output: APPROVED or specific gaps.

## Notes
- Longest wall leaf; sequence remote windows: borg first (success bar host), socrates V100 second.
- If 05 gated T=1: include one informational T=2-with-refusal row proving the refusal log fires (R7 trace).
