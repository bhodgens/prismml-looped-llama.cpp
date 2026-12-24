# Integration bench - tier-2 prefill ladder - Implementation Leaf

> **For the implementing agent:** You are the bench implementer. This leaf
> writes NO engine code - it builds, runs the measured ladder on the
> socrates 3090, and reports. Do NOT commit. Keep ssh commands SHORT;
> detach long jobs; never put url literals in visible commands.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** re-run the tier-2 prefill row of the 2026-12-24 kvq-ladder
  against the pipelined build and report the measured gate verdict.
- **Dependencies:** 01 + 02 REVIEWED and built
- **Estimated Context:** 55K
- **Budget:** wall 60m | tool calls 100 | thinking full
- **Budget exceptions:** 128K prefill ladder ~40m GPU (detached) - a
  declared bounded sweep
- **Concurrency Group:** D (alone)

## Goal

Prove (or refute) the gate: pipelined tier-2 prefill >= 2x over the
140-165 tok/s baseline, decode tg unchanged (>= 39 tok/s), with identical
engagement. Produce the paired same-session table the owner cites.

## Context

- Baseline (beat this): tier-2 K2V1 prefill 140-165 tok/s, decode 39.6
  tok/s, VRAM 10.9 GiB - /home/caimlas/kvq-ladder/ on socrates (VERDICT.txt,
  p1-results.json). Do not delete that directory.
- Rebuild the socrates worktree with leaves 01+02 landed before benching:
  `cd /home/caimlas/git/main-src && setsid nohup cmake --build build86 -j 12
  --target llama-server > /tmp/bench-build.log 2>&1 < /dev/null & disown`,
  poll `pgrep -c -x ninja`.
- The ladder protocol: prompt 127,561 tok, decode 256, median of 3,
  warm-up discarded, paired same-session, LLAMA_LOOPED_PASSES=1,
  LLAMA_ATTN_POS_MASK_DISABLE=1, -fa on, -c 135000, tier-2 K2V1 cap 8192.
- GPUs: 3090 = CUDA_VISIBLE_DEVICES=0 (sibling may hold ports 8182/18182 -
  leave alone), V100 = :1, 3060 = :2 OFF-LIMITS. Use ports 478xx.

## Verified Anchors

- /home/caimlas/kvq-ladder/p1_ladder.py - the existing ladder driver
  (reuse/adapt; record your copy under /home/caimlas/kvq-ladder/pipeline/)
- /home/caimlas/kvq-ladder/p1-results.json - baseline row to compare
- /home/caimlas/kvq-ladder/VERDICT.txt - the measured baseline text

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
/home/caimlas/kvq-ladder/pipeline/results.json
// rows: {config: pipelined-tier2, prefill_pp_tok_s, decode_tg_tok_s,
//         vram_mib, engagement_proof, window: N}
// plus BENCH-VERDICT.txt: GATE PASS/FAIL with the three numbers
```

### What This Leaf Consumes

- The pipelined build86 binary (leaves 01+02).
- The baseline rows in /home/caimlas/kvq-ladder/.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Rebuild build86 with 01+02; confirm zero FAILED and the kvq enable log shows `prefill window = N` | (build only) | `grep FAILED /tmp/bench-build.log` = 0; grep window line in server log | build broken => STOP and report | clean build | Given 01+02 landed; When rebuilt; Then binary links and logs the window |
| T2 | Paired tier-2 ladder: prefill pp (the 127,561-tok prompt) + decode 256 median-of-3, window default (2), and a second row window=4 | Create: /home/caimlas/kvq-ladder/pipeline/{run.sh,results.json} | results.json parses; rows present | missing rows => VOID | both rows measured with engagement proof | Given the pipelined build; When the ladder runs; Then pp/tg/VRAM recorded per window setting |
| T3 | Regression rows: decode-only tg (short prompt) tier-2 and tier-1 - must remain >= 39 and ~33 tok/s respectively (no decode regression from the pipeline) | Modify: results.json (add rows) | rows present and >= gate | decode < gate => GATE FAIL report | rows green | Given pipelined build; When decode measured; Then decode unchanged vs baseline |
| T4 | BENCH-VERDICT.txt: GATE PASS if pipelined tier-2 prefill >= 2x baseline (>= 280 tok/s) AND decode gate holds; else GATE FAIL with the numbers | Create: /home/caimlas/kvq-ladder/pipeline/BENCH-VERDICT.txt | file present with verdict | n/a | honest verdict | Given all rows; When compared to baseline; Then the verdict names the three gate numbers |

## Self-Verification Checklist

- [ ] Paired same-session (no cross-session comparisons)
- [ ] Warm-up discarded; median of 3
- [ ] Engagement proof lines captured per row
- [ ] Baseline directory untouched
- [ ] Every server you started is killed

**DO NOT COMMIT.** Orchestrator handles git after review.

## Completion Report Format

1. **Files touched:** /home/caimlas/kvq-ladder/pipeline/* (bench artifacts only)
2. **Verify command + output:** the ladder driver output, last 30 lines
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Numbers reproduce the protocol (same prompt, same flags)
- [ ] Gate arithmetic correct (>= 2x on the right baseline)
- [ ] No baseline contamination

Output: APPROVED or specific gaps.

## Notes

- If the pipelined tier-2 prefill lands between 165 and 280 tok/s: report
  GATE FAIL with the honest number and the best window value - partial
  wins are real data for the owner, do not tune past your budget.
- Watch for host RAM pressure with window 4 (host codes per in-flight
  chunk); nvidia-smi during decode + MemAvailable checks per row.
