# KVQ CUDA coarse kernel, sm_70 SIMT path - Implementation Leaf (02b)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> This is genuinely new kernel code (vendor has no Volta path). Follow tasks,
> self-verify, report. Do NOT commit.

## Meta
- Parent: plans/kvq/master.md (C1/C1b/C2/C5b/C6; you own ggml/src/ggml-cuda/kvq-coarse-sm70.cu(+.cuh))
- Scope: Volta SIMT coarse-scan + score kernels so the whole op runs on the ship V100.
- Dependencies: 02a COMPLETE (READ-ONLY consumer of kvq-attn.cuh seam + args struct), C5b frozen
- Estimated Context: 110K
- **Budget:** wall 80m | tool calls 140 | thinking full
- **Budget exceptions:** V100 debug bench loops on socrates (~25 min bounded sweep)
- **Concurrency Group:** C (with 04, file-disjoint: ggml-cuda vs src/)
- **Audit references:** findings s4; posmask precedent fattn-tile.cuh Volta small-batch path

## Goal
Implement `ggml_cuda_op_kvq_attn_sm70` (seam from 02a): the code-domain coarse branch WITHOUT cp.async and
without relying on their exact MMA staging. Design: keep 02a's kvq_args/table structs and the precise branch
(kvq_precise uses plain loads + mma m16n8k16 that Volta DOES support - verify by compiling their precise
kernel with the cp.async staging replaced; if it lands on sm_70 cleanly, REUSE it via the 02a header rather
than duplicating). The coarse kernel becomes: synchronous coalesced staging (or direct global reads) of
64-row packed tiles, code-domain logits via f16 MMA (Volta HMMA supported) or __half2 FMA fallback, online
exp2 softmax, code-space V accumulation, merge/combine/final identical to 02a (they are arch-neutral
elementwise kernels - call them through the 02a launcher where exposed; if not exposed, report the header
need instead of editing 02a's file - serialization rule).
Deliver correctness FIRST (allclose vs CPU oracle on V100), perf second: #9 defers V100 ("SIMT kernel
rewrite, defer") - if coarse-branch decode bandwidth on V100 still loses to q8, record the number honestly;
the ship bar is borg R9700.

## Context
Volta: no cp.async (sm_80+), mma.m16n8k16 f16 OK (volta_mma_available, common.cuh:391 - V100 = cc 7.0),
shared-mem static limits differ, __launch_bounds__(KVQ_D) patterns from their file must be checked against
Volta register pressure (spill = silent 3x slowdown; run with -Xptxas -v in your build log). The bit-unpack
LUTs (kpair/vfld) are built in kvq_prep (arch-neutral, reuse via 02a seam or copy the ~40-line prep math).
Fleet: socrates V100 32GB sm_70, CUDA 12/13, NO Triton; per-tree dir ~/git/kvq-eval; load-avg<1 cells.

## Verified Anchors
- [ggml/src/ggml-cuda/common.cuh:391-393] volta_mma_available(cc)
- [ggml/src/ggml-cuda/fattn-tile.cu / fattn-mma-f16.cuh:781] existing Volta branches in this fork (style reference)
- [ggml/src/ggml-cuda/kvq-attn.cuh] seam created by 02a (kvq_args, kvq_attn_supported_cc, sm70 entry)
- [ggml/src/ggml-cuda/kvq-coarse-sm70.cu] stub created by 02a T3 (this leaf's file)
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:625-989] coarse kernel reference (tile loop, resmap mask, online softmax)
- [ggml/src/ggml-cuda/cp-async.cuh] the sm80 dependency you must NOT call on sm70

## Interface Contracts (From Parent)
### What This Leaf Exposes
Working sm_70 execution of GGML_OP_KVQ_ATTN; flips the CUDA C6 marker true for cc==70 only (per-cc table
from 02a T2 - edit the ONE table entry in kvq-attn.cuh IF 02a exposed it as data; else edit ggml-cuda.cu
supports_op cc branch which 02a owns post-merge - orchestrator sequences this edit after 02a merge, it is a
2-line change recorded in your report).
### What This Leaf Consumes
02a seam (read-only), C1/C2/C5b.

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | Decide precise-branch reuse (compile their kvq_precise minus cp.async on sm70) | Modify: kvq-coarse-sm70.cu only (local copies allowed) | socrates build -Xptxas -v | n/a | decision recorded: reuse-or-copy, with spill report | Given their precise kernel; When arch-guard swap; Then runs or documented why not |
| T2 | SIMT coarse kernel (tile loop + unpack + f16 MMA + online softmax) | Modify: ggml/src/ggml-cuda/kvq-coarse-sm70.cu | ctest -R kvq-attn on socrates | stub GGML_ABORT | ATTN/SCORE/SCORE_TOPK modes allclose CPU oracle | Given D=128 chunk rows; When coarse scan; Then logits+V match ref |
| T3 | Marker flip + decline-table update | Modify: 2-line table per Exposes section | `ctest -R kvq` on V100 | - | F5 green; V100 no longer declines | Given V100; When kvq node; Then GPU executes (not CPU offload - posmask C3b guard via 03 probe) |
| T4 | Quick perf probe (not the gate) | run scripts/kvq-perf-probe.sh (create) | tg @128K one cell, paired, V100 | - | number in report (any sign) | Given q8 baseline; When host tier absent (VRAM tier only); Then coarse-scan cost visible |

## Self-Verification Checklist
- [ ] All modes (ATTN, ATTN_LSE, SCORE, SCORE_TOPK) pass F5 on V100 or mode decline documented
- [ ] No cp.async call reachable at cc<800; no smem overflow at launch (dynamic smem query used)
- [ ] Register spill acceptable (< their non-arch variants' or noted); -Xptxas -v log attached
- [ ] 02a files untouched (serialization rule; needed change = reported, not made)
- [ ] Perf numbers paired same-session medians of 3; no cross-session claims
- [ ] ASCII, provenance, files == scope

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. Files touched 2. Verify + output (ctest tail, ptxas tail, probe table) 3. Deviations 4. Reuse-vs-copy decision for precise branch

## Review Checklist (For Review Agent)
- [ ] Correctness precedes any perf claim; failing perf recorded, not hidden
- [ ] Activation proof on V100 cells (log line + packed buffers in -lv 4) - vacuous cells rejected
- [ ] Marker flip matches actual executed coverage (no true-before-green)
Output: APPROVED or specific gaps.

## Notes
- If __launch_bounds__(64) prep kernels underperform on Volta, retune thread-count locally in your file -
  do not touch 02a's configs.
- Worst case accepted outcome: SIMT coarse is SLOWER than q8 on V100. That does not fail the tree (R9700 is
  the #9 target) but must be written into 07's docs row + this tree's ship matrix as V100 = VRAM-tier-only.
