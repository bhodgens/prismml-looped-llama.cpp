# Phase 4 Profile — Implementation Leaf

> Implementer for this leaf. Work via ssh to socrates. Do NOT commit on the Mac.
> Do NOT use read_file.

## Meta

- **Parent:** ../master.md
- **Scope:** Profile the overlay cost on the V100: where do the extra pass cycles go, and what fusion work would recover them.
- **Dependencies:** 03 (S5 perf table)
- **Estimated Context:** 50K
- **Concurrency Group:** C

## Goal

Turn "T=3 is ~3x slower than T=1" into a ranked work list for Phase 4 (fusion), with measurements.

## Context

- Plan Phase 4 expectation: decode scales ~1/pass-count on bandwidth-bound GPUs. V100 bare Bonsai: ~63 t/s. T=3 expected ~21 t/s. Measured number comes from 03's S5.
- The overlay adds per extra pass: 1 workspace gate (2 matmuls rank-128 + norms + gates), 16 mixers (2 matmuls rank-128 each + norms), 16 full core-layer evaluations, LoopCD (elementwise), exit LoRA (small matmuls).
- Bandwidth-bound decode: the core layer evaluations dominate (they re-read the same ternary weights T times). The reference's answer is MTP drafting (Phase 5), not fusion, for the pass cost itself. Fusion targets the SMALL ops: gate+mixer elementwise chains (many small kernels -> launch overhead).
- Tools: llama-cli --log-bench or -v for per-op timing? No per-op timing in llama.cpp; use nsys/nsight if available on socrates, or estimate from t/s deltas T=1 vs T=2 vs T=3 (linear fit isolates per-pass cost).

## Verified Anchors

- master.md C2/C3; 03's S5 perf table (input)

## Interface Contracts (From Parent)

### What This Leaf Exposes

- A ranked fusion work list with measured per-component cost, written to `~/llm-benchmarks/results/looped-cuda-phase4-<date>.md`

## Tasks

| Task ID | Objective | Verify |
|---------|-----------|--------|
| T1 | Linear fit: from 03's t/s table (T=1/2/3), compute per-extra-pass cost in ms/token: cost = (1/t2 - 1/t1) vs (1/t3 - 1/t1); split core-layer cost vs overlay-op cost | 2 numbers |
| T2 | Check for nsight/nvprof on socrates: `which nsys ncu nvprof`; if present, profile a short T=3 decode (100 tokens) and capture kernel time breakdown (top 10 kernels) | kernel table or "not installed" |
| T3 | Check weight-cache behavior: the loop re-reads the SAME ternary weights per pass - on V100 (900 GB/s), ternary weights 6GB/pass * 2 extra passes at T=3: floor is ~2*6GB/900GB/s = 13ms/token for the re-reads alone. Compare against the measured per-pass cost | bound vs measured |
| T4 | Write the ranked Phase 4 work list: (1) MTP drafting recovers pass cost (already leaf 04), (2) fusion candidates ranked by measured cost, (3) anything anomalous | file written |

## Self-Verification Checklist

- [ ] Numbers derived from 03's actual measurements (cite them)
- [ ] Bandwidth floor computed and compared
- [ ] Ranked work list written to socrates

**DO NOT commit on the Mac.**

## Completion Report Format

1. Per-extra-pass cost (ms/token) split: core re-eval vs overlay ops
2. Kernel breakdown (if nsight available)
3. The ranked Phase 4 list

## Review Checklist (For Review Agent)

- [ ] Orchestrator checks the arithmetic against 03's table
- [ ] File exists on socrates

Output: APPROVED or specific gaps.

## Notes

- Expected result from the plan: core re-eval dominates (~80%+), overlay ops are ~5-10% -> fusion is LOW priority, MTP drafting is HIGH priority. Verify with data, do not assume.
- If nsight is not installed, the linear-fit numbers alone are sufficient for the ranking.
