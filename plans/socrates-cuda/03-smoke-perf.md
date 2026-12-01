# Smoke + Perf on V100 — Implementation Leaf

> Implementer for this leaf. Work via ssh to socrates. Do NOT commit on the Mac.
> Do NOT use read_file.

## Meta

- **Parent:** ../master.md
- **Scope:** S3-S5: load the looped GGUF on the V100, verify T=1 identity vs stock, record t/s for T=1/2/3.
- **Dependencies:** 01 (build, S1+S2), 02 (artifacts)
- **Estimated Context:** 45K
- **Concurrency Group:** B

## Goal

Proof that the qwen35_looped port runs correctly on CUDA hardware with real Bonsai 2.5 weights, plus the first NVIDIA perf numbers.

## Context

- Binary: `~/git/bhodgens-llama.cpp/build-cuda/bin/llama-cli`
- Loop GGUF: `~/models/bonsai-looped-f32.gguf`; stock: `~/models/Bonsai-PTQ1_0-stock.gguf`
- Knob: `LLAMA_LOOPED_PASSES=<1|2|3>`; `-ngl 99` full offload; `-st --no-display-prompt` for clean capture
- T=1 identity: looped at T=1 must produce byte-identical output to the stock GGUF (same prompt, same seed, greedy)
- V100 32GB: weights ~7 GB + KV T=2 @8k ~1 GB + compute buffers -> fits with -ngl 99
- Known M2 result for comparison: 0.8 t/s gen at T=3 (Metal, unfused)

## Verified Anchors

- master.md C1 layout, C2 knobs, C3 criteria S3-S5

## Interface Contracts (From Parent)

### What This Leaf Exposes

- S3/S4/S5 evidence: commands + outputs + t/s table in `~/llm-benchmarks/results/looped-cuda-<date>.md`
- Any CUDA runtime errors verbatim (these are the Phase 4 work list)

## Tasks

| Task ID | Objective | Verify |
|---------|-----------|--------|
| T1 | Stock load smoke: `llama-cli -m stock.gguf -ngl 99 -st -p "The capital of France is" -n 32 --temp 0` -> rc=0, output captured | S-ref |
| T2 | Looped T=1: same prompt, `LLAMA_LOOPED_PASSES=1`, looped GGUF -> rc=0; output byte-identical to T1 (S4) | diff = empty |
| T3 | Looped T=2 and T=3: same prompt -> rc=0, output differs from T=1 (S3) | capture each |
| T4 | Perf: record prompt-eval t/s + generation t/s for stock, T=1, T=2, T=3 (from the timing lines llama-cli prints) | S5 table |
| T5 | Determinism: re-run T=2 once; outputs must be byte-identical | diff = empty |
| T6 | Write results to `~/llm-benchmarks/results/looped-cuda-<date>.md` | file exists |

## Self-Verification Checklist

- [ ] S3, S4, S5 each verified with actual command output quoted in the report
- [ ] T=1 identity diff is empty (this is the S4 gate - if it fails, STOP and report; do not debug on your own)
- [ ] Results file on socrates created

**DO NOT commit on the Mac.**

## Completion Report Format

1. Commands + rc for each T
2. The perf table (prompt t/s, gen t/s per stock/T1/T2/T3)
3. S4 result: IDENTICAL or the diff output
4. Discovered issues (CUDA-specific errors verbatim)

## Review Checklist (For Review Agent)

- [ ] Orchestrator re-runs T=1 identity diff via ssh
- [ ] Perf table numbers match llama-cli timing output
- [ ] Results file exists on socrates

Output: APPROVED or specific gaps.

## Notes

- First CUDA decode of the loop path: if a CUDA kernel errors (binary-op dtype abort, unsupported op), capture the error verbatim - it becomes the Phase 4 work item. F16-overlay GGUF has a known f32xf16 abort; use the F32 GGUF.
- If T=1 identity FAILS on CUDA (but passed on Metal): report immediately, STOP. That is a backend-parity bug, highest severity.
- Generation speed expectation: bare V100 Bonsai ~63 t/s; looped T=2 ~30 t/s, T=3 ~20 t/s before fusion. Slower than that indicates an avoidable re-read (note it).
