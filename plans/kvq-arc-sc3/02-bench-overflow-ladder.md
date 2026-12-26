# SC3 overflow ladder bench - Implementation Leaf

> **For the implementing agent:** You are the bench implementer. NO engine
> code - build, run the cap x arc grid on the socrates 3090, produce the
> SC3 verdict. Do NOT commit. Detach long jobs; short ssh.

## Meta

- **Parent:** ../master.md
- **Scope:** the cap x arc grid that forces admission overflow, the
  hit-rate verdict, and the honest stop if overflow cannot fire.
- **Dependencies:** leaf 01 merged to looped-qwen35 and pushed
- **Estimated Context:** 55K
- **Budget:** wall 60m | tool calls 100 | thinking full
- **Budget exceptions:** cap-ladder GPU cells (~40m, detached, declared)
- **Concurrency Group:** C

## Goal

Answer the owner's SC3 question with a measured grid or stop with
evidence: does ARC graded residency improve resident hit-rate >= 2x at
the same resident_cap, in cells where the admission filter demonstrably
fired (denied > 0)? VACUITY RULE: a PASS with denied = 0 in the arc-on
arm is vacuous and fails review - the filter must demonstrably fire in
every cell you score.

## Context

- Mechanism: place() arc-on sets arc_overflow when misses exceed free
  slots; at cap 8192 this never fires (run3: delta 0). Tight caps force
  it: cap 512/256/128 vs per-(layer,head) selection sizes in the hundreds.
- Leaf 01 landed: the `kvq: arc stats pf=../.. miss=../.. adm=../.. ghost=..`
  summary line + kvq_arc_stats (grep the merged branch for arc stats).
- Working socrates build config: CUDA 12.8 (/usr/local/cuda) + gcc-13 host,
  FULL option mirror from /home/caimlas/git/main-src/build86/CMakeCache.txt
  (GGML_CUDA=ON, GGML_CUDA_FA=ON, FA quants, sm_86, NATIVE=OFF,
  CUDA_GRAPHS=ON). nvcc 12.0 + gcc-12/13 FAIL on internal-ops.cu (run1/
  run2 record). The arc-v1-wt worktree may still hold build86-cuda128 -
  REUSE it if the binary matches the new tip; otherwise build fresh into
  a new dir (never delete existing dirs).
- Baselines (READ ONLY): kvq-ladder/VERDICT.txt, pipeline/BENCH-VERDICT.txt,
  arc-v1/run3/BENCH-VERDICT.txt (the inert-at-8192 record).

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
/home/caimlas/kvq-ladder/arc-sc3/results.json
// rows: {cap: 8192|512|256|128, arc: off|on, pp_tok_s, tg_tok_s,
//         vram_mib, pf_rows, miss_rows, req_rows, admitted, denied,
//         ghost_bumps, hit_rate, engagement_proof}
/home/caimlas/kvq-ladder/arc-sc3/BENCH-VERDICT.txt
// SC3-VERDICT: PASS / FAIL / STOPPED-WITH-EVIDENCE, per-cap multiples,
// denied counts per cell, SC1' parity rows, SC4' identity row
```

### What This Leaf Consumes

- Leaf 01's stats line; the merged branch; the arc-v1-wt CUDA build
  config knowledge.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Merge-check + build: branch tip has leaf 01 (grep arc stats in the tree); build CUDA with the full option mirror into a NEW dir under /home/caimlas/arc-v1-wt (or reuse build86-cuda128 ONLY if rebuilt at this tip); canary: CUDA0 memory, store enabled tier=host, arc stats line present with arc-on, absent arc-off | (build) | strings + canary launch | build broken => STOP | canary 4/4 | Given the tip; When built; Then binary carries the stats surface |
| T2 | Control arm: cap 8192, arc off vs on (SC4' identity re-proof at shipped default + stats-line check) | arc-sc3/results.json | rows present | missing rows => VOID | identity: identical copy-hit decisions, no arc line off | Given cap 8192; When both arms; Then decisions identical |
| T3 | Overflow ladder: caps 512/256/128, arc off/on, 128K prompt + decode 512, median of 3, warmup discarded, paired same-session; record denied per cell; VACUITY CHECK per arc-on cell (denied > 0) | arc-sc3/results.json | grid complete; denied counts recorded | denied = 0 everywhere => STOPPED-WITH-EVIDENCE | cells with denied > 0 are the scorable set | Given tight caps; When the ladder runs; Then overflow fires (or stop honestly) |
| T4 | Hit-rate verdict: per-cap SC3 multiple (arc-on rate / arc-off rate, formula C2), SC1' decode parity per cap, VRAM per cell | BENCH-VERDICT.txt | table complete | n/a | multiples + parity stated | Given valid cells; When compared; Then >= 2x PASS / < 2x FAIL / inconclusive named |
| T5 | SC3-VERDICT.txt: verdict + the grid + the vacuity disclaimers + cleanup proof | BENCH-VERDICT.txt | file present | n/a | honest verdict | Given all rows; When the owner reads it; Then the answer is yes/no/stopped with numbers |

## Self-Verification Checklist

- [ ] Same cap both arms per cell; VRAM recorded
- [ ] denied > 0 in every scored arc-on cell (vacuity rule)
- [ ] Load check pre-cell (< 2); no orphan servers at end (pgrep 0 foreign-only)
- [ ] Baseline dirs untouched; nothing committed; GPU2 + foreign pids untouched
- [ ] Run1/run2 lessons applied (CUDA 12.8 toolchain, canary before ladder)

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** /home/caimlas/kvq-ladder/arc-sc3/* (bench artifacts only)
2. **Verify command + output:** the grid table, verbatim
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Vacuity rule enforced (denied counts in the verdict, per cell)
- [ ] SC1' is parity-at-cap, NOT the absolute 39.6 gate (tight caps run below it - that is expected and stated)
- [ ] SC4' identity at 8192 re-proven
- [ ] No cross-protocol bars; every number carries cap+arc+card

Output: APPROVED or specific gaps.

## Notes

- Expected honest outcomes, all acceptable: (a) filter fires and ARC wins
  >= 2x at some cap -> SC3 PASS with the cap named; (b) fires but win
  < 2x -> FAIL with the multiples; (c) filter fires but decode parity
  SC1' breaks -> FAIL with both numbers (capacity that costs speed does
  not ship); (d) cannot fire at any cap -> STOPPED-WITH-EVIDENCE, redesign
  question to owner (D4 un-deferral becomes the question).
- Absolute decode numbers at tight caps WILL sit below 39.6 - that is not
  a failure; the SC1' gate is arc-on vs arc-off parity at the same cap.
- Host RAM at tight caps: more WARM rows stay host-side; MemAvailable per
  cell.
