# KVQ HIP port: gfx1201 (R9700) + gfx1151 (Strix) - Implementation Leaf (06)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Remote-heavy: borg has NO github access - travel via git bundle + scp. Do NOT commit.

## Meta
- Parent: plans/kvq/master.md (C1/C2/C5b/C6; you own ggml-hip build surface + arch ifdefs inside
  kvq-attn.cu POST-MERGE only, serialized after 02a/02b land in the worktree)
- Scope: make GGML_OP_KVQ_ATTN execute + pass F9 cells on both AMD GPUs.
- Dependencies: 02a, 02b, 04 COMPLETE
- Estimated Context: 110K
- **Budget:** wall 120m | tool calls 160 | thinking full
- **Budget exceptions:** borg build/iterate sweep (~25 min per config; declared, stall-watchdog exempt
  while build logs); F9 matrix run (~30 min)
- **Concurrency Group:** D (with 05, file-disjoint: ggml side vs src/llama-kvq-lookahead)
- **Audit references:** findings s4/s5; posmask HIP precedent (cff1964 exists on vendor branch = their
  CUDA compiles on HIP; sparse-FA NVIDIA-only aborts stay OFF for kvq - aborts are fatal, declines are not)

## Goal
HIP globs ggml-cuda sources (ggml/src/ggml-hip/CMakeLists.txt:60-63) so kvq-attn.cu arrives hipified
automatically. Your work is the ISA gaps:
1. cp.async: their inline PTX (kvq-attn.cu:190-194) is NVIDIA-only. Our cp-async.cuh already guards
   CP_ASYNC_AVAILABLE (cp-async.cuh:7) - on RDNA, route staging through the SIMT sync path (02b's
   coarse kernel is your template: prefer building HIP with the sm70-style path if perf-neutral, else
   wmma/WMMA-style async equivalents per PT-planar experience).
2. mma.sync m16n8k16 f16: gfx1201 (RDNA4) has wave32 MFMA equivalents; if direct port stalls, map to
   the fork's existing HIP mma shim (grep how fattn-mma-f16.cuh handles HIP in this fork - same trick).
3. Fidelity of atomics/timing APIs: cudaEvent/cudaHostAlloc hipify clean (posmask lesson); their
   __cvta_generic_to_shared uses need the HIP macro equivalents (grep existing usage in fork).
4. C6 markers: HIP device supports_kvq_attn true only after F9 green per gfx target (two markers:
   gfx1201 and gfx1151 can differ; Strix = unified memory: the host tier is the SAME LPDDR5x - their
   own FAQ says no memory win there; STRIX RULE: enable VRAM tier + DISABLE pinned host tier by default
   on unified platforms, one-time init log explaining, --kvq-tier override stays).
5. Run F9 cells: test-kvq-attn vs CPU oracle (both GPUs), then 3 perf cells feeding 07 (32K/128K/256K
   tg decode, paired q8 baseline, medians of 3, load-avg<1, chat-harness-labeled vs completion harness -
   WS51 lesson; activation proof per cell or cell is vacuous).

## Context
The #9 success bar lives HERE: >=1.15x decode at >=128K on borg R9700 vs q8-KV. borg device order:
hip:0 = R9700 32GB, hip:1 = Strix iGPU (128GB unified). ROCm 7.2. Shared host - unique ports, eval dir
~/git/kvq-eval only. Expect the first full build to fail on 5-15 small ISA issues; budget is realistic
WITH that; if a class of issue recurs (e.g. shared-mem bank math), stop and escalate rather than burn
the window.

## Verified Anchors
- [ggml/src/ggml-hip/CMakeLists.txt:60-63] glob of ggml-cuda *.cuh/*.cu (no hipify step - posmask findings)
- [ggml/src/ggml-cuda/cp-async.cuh:7,24-25] CP_ASYNC_AVAILABLE guard (define false under HIP - verify)
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:171-194] mma + cp.async asm sites to shim
- [ggml/src/ggml-cuda/fattn-mma-f16.cuh] this fork's HIP/RDNA3 branch (style + macro reference)
- [plans/posmask master Completion row fe25cc4ac..+2] "AMD tile rows" precedent: HIP gate quirks land via amendments

## Interface Contracts (From Parent)
### What This Leaf Exposes
HIP execution of the op on both targets; per-gfx capability markers; F9 evidence table (correctness +
perf cells) consumed by 07.
### What This Leaf Consumes
02a/02b kernel files (edit ONLY arch-ifdef lines in kvq-attn.cu after they are merged in the worktree -
orchestrator serializes), C5b, C6.

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | build green both targets | Modify: ggml/src/ggml-cuda/kvq-attn.cu (+.cuh) ifdef/asm shims | bundle+scp; cmake -DGGML_HIP=ON on borg | ISA errors | compiles gfx1201+1151 | Given merged 02a/02b; When hipify; Then zero CUDA-only syntax remains reachable |
| T2 | correctness F9 | run ctest -R kvq on borg | allclose vs CPU ref | kernel divergence | green both GPUs incl. all 4 modes | Given fixtures; When hip run; Then band cells pass |
| T3 | Strix unified rule + markers | Modify: supports_op marker logic (hip path), store enable check (1 line; report if in src/: orchestrator applies) | init-log inspection | - | hip:1 logs tier downgrade; hip:0 full | Given unified device; When --kvq; Then no double-copy of RAM mirror |
| T4 | perf cells -> 07 | scripts/kvq-perf.sh borg rows | paired sweep | - | >=1.15x at 128K R9700 OR clean negative with timeline attribution | Given q8 baseline session; When kvq host tier; Then ratio + wait-ms recorded |

## Self-Verification Checklist
- [ ] No GGML_ABORT reachable on HIP (declines only)
- [ ] F9 cells all have activation proof lines (vacuous-cell rule)
- [ ] ifdef structure keeps CUDA path byte-identical to 02a/02b (diff review)
- [ ] bundle transport used (rsync denied); borg repo untouched outside ~/git/kvq-eval clones
- [ ] markers match executed coverage exactly

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. Files touched 2. Verify + output (per-GPU F9 table) 3. Deviations 4. Perf cells raw table for 07

## Review Checklist (For Review Agent)
- [ ] gfx1201 vs gfx1151 differences documented (not silently one-config)
- [ ] Strix downgrade rationale traceable (their DGX Spark analog + memory honesty)
Output: APPROVED or specific gaps.

## Notes
- If wmma throughput forces a different tile shape, the pack layout (C2) MUST NOT change - adapt kernels
  only; report if impossible (that is a contract-level escalation, tree pauses for ruling).
- 1GbE between Mac and hosts; bundle sizes small (docs+code only).
