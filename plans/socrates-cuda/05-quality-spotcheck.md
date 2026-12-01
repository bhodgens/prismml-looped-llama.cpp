# LCB Quality Spot Check — Implementation Leaf

> Implementer for this leaf. Work via ssh to socrates. Do NOT commit on the Mac.
> Do NOT use read_file.

## Meta

- **Parent:** ../master.md
- **Scope:** S7: run 5 LiveCodeBench problems at T=1/2/3 through llama-server or llama-cli on the V100; record pass/fail.
- **Dependencies:** 03 (S3)
- **Estimated Context:** 55K
- **Concurrency Group:** C

## Goal

The first real quality number for the port: does looping at T=2/3 improve or degrade Bonsai 2.5 code correctness vs T=1 (stock-equivalent)?

## Context

- House harness: `~/llm-benchmarks/` on socrates has v100 result dirs (`benchmarks/v100-2026-10`) - inspect for an existing LCB runner script and REUSE it if present (house pattern).
- LiveCodeBench: `~/LiveCodeBench/` exists (was empty in recon - verify; if empty, the problems live in `~/llm-benchmarks/benchmarks/`).
- The ternary cap: T<=3. LoopCD is NOT implemented in this port (no contrastive decoding) - this spot check measures raw loop depth only, which the reference data says is weaker than LoopCD but still >= +2pp on MBPP-style tasks.
- Statistical honesty: 5 problems is a smoke, not a verdict. Report per-problem results; do NOT aggregate to a single pp number without a confidence caveat.
- Deterministic: greedy (temp 0), fixed problem order, same prompt template for all T.

## Verified Anchors

- master.md C1/C2/C3
- `~/llm-benchmarks/` harness (structure to inspect first)

## Interface Contracts (From Parent)

### What This Leaf Exposes

- S7 evidence: per-problem x per-T pass/fail table + generation stats in `~/llm-benchmarks/results/looped-cuda-<date>.md`
- The exact problems used (so a later full run can reuse them)

## Tasks

| Task ID | Objective | Verify |
|---------|-----------|--------|
| T1 | Locate 5 LCB problems: check `~/llm-benchmarks/benchmarks/` and `~/LiveCodeBench/` for an existing problem set + runner. If none: pick 5 problems from the LiveCodeBench release dataset (check for a local copy first; download only if a runner expects it) | 5 problems + harness identified |
| T2 | Establish the eval loop: for each problem x each T in {1,2,3}: serve (llama-server -ngl 99 + LLAMA_LOOPED_PASSES=$T) or llama-cli -st; greedy; capture code output | 15 generations |
| T3 | Execute each generated solution against the problem's test cases (the LCB harness does this; reuse the existing executor if present) | 15 pass/fail results |
| T4 | Write the table + notes to `~/llm-benchmarks/results/looped-cuda-<date>.md` | S7 |

## Self-Verification Checklist

- [ ] Same prompt template + greedy for all 15 runs
- [ ] Per-problem results (not just aggregate)
- [ ] Results file on socrates

**DO NOT commit on the Mac.**

## Completion Report Format

1. Harness found/reused vs built
2. The 5x3 results table
3. Token counts per run (looping should reduce thinking tokens - verify)
4. Discovered issues

## Review Checklist (For Review Agent)

- [ ] Orchestrator spot-checks one generation via ssh
- [ ] Table is per-problem
- [ ] Caveats stated (n=5, no LoopCD)

Output: APPROVED or specific gaps.

## Notes

- Expected signal from reference data (BF16, LoopCD, T=2): +2-6pp on code tasks. At n=5, expect 0-2 problem swings - that is still informative directionally.
- Time estimate: each LCB problem at 8k max tokens ~2-10 min on V100 at T=3; total ~1-3 h for the full 15-run matrix. Run in background with nohup, poll.
- If llama-server is easier for the harness (OpenAI-compatible), use it: `llama-server -m looped.gguf -ngl 99 -c 16384` + LLAMA_LOOPED_PASSES env.
