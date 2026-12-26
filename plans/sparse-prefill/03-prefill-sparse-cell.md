# 03-prefill-sparse-cell: Quality gate for Quest-page-sparse prefill

## DISPATCH INSTRUCTION

Read this document. Run the quality gate. Do NOT commit. Report results.

## Meta

- Parent: plans/sparse-prefill/master.md
- Wall budget: 25 min
- Tool calls: 40-60
- Thinking tier: full (quality gate: the pre-registered bar is the deliverable)
- Base: the tree with 01+02 landed (branch: the feature branch from the orchestrator)
- Worktree: /Volumes/tmp/wt-sp3 (or the build tree from 02)
- Depends on: 01 + 02

## Goal

Run the pre-registered quality gate for Quest-page-sparse prefill at 128K:
5 needle-in-a-haystack prompts, sparse vs dense, on the 3090.

## Pre-Registered Gate (write these down BEFORE running)

| check | bar |
|---|---|
| needle recall | 5/5 prompts contain the correct needle answer |
| degenerate output | zero 3333-style loops or empty outputs |
| server stability | zero GGML_ABORTs across all cells |

FAIL = any needle lost vs dense. The approach does not ship.

## Tasks

### Task 1: Build the test prompts

5 needle prompts at ~128K tokens each (haystack filler + a needle fact near the
end). Use real text (not repeated tokens). The needle questions are simple
factual recall (e.g. "What is the code word mentioned in the document?").

If ~/llm-benchmarks/data/lcb_medium40.jsonl exists, use the longest prompts
from it instead. If not, construct from real text sources.

### Task 2: Run dense baseline

llama-cli (or llama-server + /completion) on the 3090:
- Model: looped-omega0-socrates.gguf (or Bonsai stock - whichever fits 128K f16 KV)
- 128K prompt, 64 output tokens, temp 0, seed 42, -fa on, dense (no sparse flag)
- Record: the needle answer from the output, correctness, tokens/s

Repeat for all 5 prompts. All must answer correctly.

### Task 3: Run sparse arm

Same 5 prompts with the sparse flag on (LLAMA_Q35_QUEST=1 or --sparse-prefill).
Record: needle answer, correctness, tokens/s, any aborts or anomalies.

### Task 4: Compare and report

5-row table: prompt | dense answer | sparse answer | needle recalled? | dense t/s | sparse t/s.
Verdict: PASS (5/5 recalled) or FAIL (any lost).

## Self-Verification Checklist

- [ ] 5 prompts at 128K, real text
- [ ] Dense baseline: 5/5 correct
- [ ] Sparse arm: all 5 run, results recorded
- [ ] Verdict stated (PASS/FAIL)
- [ ] No tolerance adjustments, no post-data amendments
