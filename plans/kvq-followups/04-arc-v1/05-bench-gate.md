# Socrates bench gate - Implementation Leaf

> **For the implementing agent:** You are the bench implementer. NO engine
> code - build, run the measured cells on the socrates 3090, report. Do
> NOT commit. Keep ssh commands short; detach long jobs.

## Meta

- **Parent:** orchestrator.md
- **Scope:** measure ARC v1 against SC1/SC2/SC4 (SC3 informational) per
  the design doc's success criteria.
- **Dependencies:** 02+03+04 REVIEWED and merged to the bench branch
- **Estimated Context:** 55K
- **Budget:** wall 60m | tool calls 100 | thinking full
- **Budget exceptions:** 128K ladder cells (~40m GPU, detached, declared)
- **Concurrency Group:** F (alone)

## Goal

Prove the identity contract (SC4: env unset reproduces today's placement
exactly), the decode hard line (SC1: >= 39.6 tok/s tier-2 at 128K), and
prefill non-regression (SC2: vs 377.8 tok/s). Report the hit-rate delta
(SC3) as measured data only - do NOT tune to chase it.

## Context

- Baselines (do not modify): /home/caimlas/kvq-ladder/ VERDICT.txt,
  pipeline/BENCH-VERDICT.txt (window table + addendum; window=1 row:
  prefill 377.8, decode median 43.3, VRAM ~10970).
- Protocol: prompt_n=127561, decode 256, in-cell median of 3, warmup
  discarded, paired same-session, LLAMA_LOOPED_PASSES=1,
  LLAMA_ATTN_POS_MASK_DISABLE=1, -fa on, -c 135000, tier-2 K2V1 cap8192,
  port 478xx, CUDA_VISIBLE_DEVICES=0. GPU2 OFF-LIMITS. Driver pattern:
  /home/caimlas/kvq-ladder/pipeline/pipeline_ladder_fup.py (adapt; put
  your copy under /home/caimlas/kvq-ladder/arc-v1/).
- New worktree + build on socrates: mirror the 03i procedure (worktree
  add /home/caimlas/arc-v1-wt on the pushed branch, build86 native sm_86,
  mirror CMakeCache options; strings-check the binary for the arc marker).
- Engagement proofs per row: store enabled tier=host, prefill window = N,
  looped graph passes = 1, packed attn nodes, ZERO refused lines; arc rows
  additionally need the `kvq: arc graded residency enabled` line (leaf 04).

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
/home/caimlas/kvq-ladder/arc-v1/results.json
// rows: {config: arc-off | arc-on, prefill_pp_tok_s, decode_tg_tok_s,
//         decode_steady, vram_mib, engagement_proof, window: 1}
/home/caimlas/kvq-ladder/arc-v1/BENCH-VERDICT.txt
// ARC-VERDICT: PASS if SC1 AND SC2 AND SC4 hold; else FAIL with numbers
```

### What This Leaf Consumes

- The merged branch binary; the existing baseline dirs (read-only).

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Build the merged branch on socrates; binary carries the arc marker (strings grep) | (build only) | strings + grep; zero FAILED | build broken => STOP | clean build with marker | Given the branch; When built; Then links with arc code |
| T2 | SC4 identity row: default-depth tier-2 128K cell with LLAMA_KVQ_ARC unset; placement telemetry (kvq-dbg copy-hit lines) compared against the pre-ARC baseline shape (paired same-session; the numbers should match run-for-run within noise = byte-identical policy means identical decisions) | arc-v1/results.json | rows present | missing rows => VOID | identity argued from identical decisions + no arc log line | Given env unset; When the ladder runs; Then decisions identical to pre-ARC |
| T3 | SC1+SC2 rows: same cell with LLAMA_KVQ_ARC=1, window=1 (the shipped default): decode median >= 39.6, prefill vs 377.8 within noise | arc-v1/results.json | rows present | decode < 39.6 => FAIL | rows measured with proofs | Given arc on; When measured; Then decode holds, prefill unregressed |
| T4 | SC3 informational: hit-rate delta (kvq-dbg copy-hit counts per decode token, arc-on vs arc-off), reported as measured | arc-v1/results.json | delta computed | n/a | delta recorded, no tuning | Given both rows; When compared; Then hit-rate delta recorded honestly |
| T5 | BENCH-VERDICT.txt: ARC-VERDICT with the three gate numbers + the SC3 delta | arc-v1/BENCH-VERDICT.txt | file present | n/a | honest verdict | Given all rows; When compared to gates; Then verdict names the numbers |

## Self-Verification Checklist

- [ ] Paired same-session; warmup discarded; medians of 3
- [ ] Engagement + arc proof lines captured per row
- [ ] Baseline dirs untouched; every server killed and verified
- [ ] No tuning past budget; SC3 reported as-is

**DO NOT COMMIT.**

## Completion Report Format

1. **Files touched:** /home/caimlas/kvq-ladder/arc-v1/* (bench artifacts only)
2. **Verify command + output:** the ladder driver output, last 30 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Numbers reproduce the protocol (same prompt, flags, window)
- [ ] SC4 argument is decisions-based, not vibes
- [ ] Gate arithmetic correct (SC1 >= 39.6; SC2 vs 377.8)

Output: APPROVED or specific gaps.

## Notes

- If ARC-on regresses SC1: STOP tuning, report GATE FAIL with the numbers -
  the kill line exists exactly for this.
- Host RAM: arc state is tiny; MemAvailable check per row anyway.
