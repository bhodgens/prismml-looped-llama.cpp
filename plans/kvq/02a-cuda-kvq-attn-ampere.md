# KVQ CUDA fused attention kernel, sm_80+ path - Implementation Leaf (02a)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Follow tasks, self-verify, report. Do NOT commit. Kernel port work: expect
> build loops on socrates remote; declare sweeps, kill your processes.

## Meta
- Parent: plans/kvq/master.md (C1/C1b/C2/C5b/C6; you own ggml/src/ggml-cuda/kvq-attn.cu + launcher)
- Scope: CUDA kernels for GGML_OP_KVQ_ATTN on sm_80+ (vendor port) + sm_70 fallback STUB (02b fills it).
- Dependencies: 01 COMPLETE, C5b frozen
- Estimated Context: 110K
- **Budget:** wall 90m | tool calls 150 | thinking full
- **Budget exceptions:** socrates build+test loop (~25 min bounded, stall-watchdog exempt while driver logs)
- **Concurrency Group:** B (with 03, file-disjoint: ggml/src/ggml-cuda/* vs src/*)
- **Audit references:** findings s2-s4

## Goal
Port the vendor fused two-tier attention (kvq-survey/kvq-attn.cu, 2309 lines: kvq_prep, kvq_prep_c,
kvq_coarse (code-domain f16 MMA + cp.async double-buffer, KVQ_T=64, KVQ_NBUF=2), kvq_precise
(Q8_0 resident KVQ_RROWS=256 + tail KVQ_PROWS=64), kvq_merge/combine/final, striped kvq_score + topk
(GGML_KVQ_SCORE_TOPK)) into our fattn.cu-dispatched ggml-cuda build, matching the CPU oracle bit-soft
(allclose per 00T harness cells). Replace their ggml_kvq_attn graph hookup with our op from 01 (their
launcher reads dst->src/op_params identically - the port is mostly file transplant + our includes).
The mma is `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (kvq-attn.cu:171-172) - available sm_70+
in principle, but the cp.async staging (kvq-attn.cu:190-194; cp-async.cuh) is sm_80+, so:
- sm_80+ path: verbatim-ish port under __CUDA_ARCH__ >= 800 (keep their config table).
- sm_70 path: DO NOT write here. Create the dispatch seam: `kvq_attn_supported_cc(cc)` + a
  GGML_ABORT-free decline (return false from supports_op for sm < 800) and a single file
  kvq-coarse-sm70.cu containing the documented TODO entry point `void ggml_cuda_op_kvq_attn_sm70(...)`
  that 02b implements. Flip CUDA C6 marker TRUE for sm_80+ only (per-cc, not per-device-static, so V100
  stays honest until 02b lands).
Also port their tests? NO - 00T's test-kvq-attn cells (F4) are the gate.

## Context
Their kernel computes code-space logits s = (c_K . q_t + q.mu_K) * scale * log2e with f16 MMA after
per-32-slice power-of-2 dynamic scaling (kvq_prep builds q_t, kpair/vfld LUTs, resmap bits,
max|qt|); disjointness via resmap -> -inf; V accumulated in code space; inverse transform applied once
per chunk in kvq_combine. Constraint surface (theirs-ggml.h:2634): D in {128,256}, L <= 8,
(n_head/G)*L <= 48, nwk/nwv <= 32 - our qwen35: D=128, G=4? verify n_head_kv at build (findings: ship
config GQA ratio; L<=8 covers decode + MTP verify). The launch config table (kvq-attn.cu:1951-1959)
picks KVQ_D/NG/NCOL variants - port the table, do not re-derive.
socrates: 2x V100 sm_70, CUDA 12/13 - the sm_80+ cells CANNOT run there. Build-verify sm_80+ code via
`-DCMAKE_CUDA_ARCHITECTURES=80` compile-only on socrates (arch-gated code compiles, doesn't launch) and
run correctness on borg R9700 (ROCm hipifies CUDA; their kernel is CUDA-only - so REAL sm_80+ execution
verification waits for 06's HIP port or a cloud box: until then F4 gate cells on our fleet = CPU oracle +
build-green + 06 runs them on gfx1201). State this plainly in your report; do not fake cells.

## Verified Anchors
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:23-30] KVQ_T/NBUF/RROWS/PROWS/LDP/LDR defines
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:171-172] kvq_mma m16n8k16 asm
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:190-194] cp.async inline PTX helpers
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:312,471,625,1021] kvq_prep / kvq_prep_c / kvq_coarse / kvq_precise kernels
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:1984-2002] kvq_launch orchestration (streams side/main)
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:2106-2111] mode decode incl. GGML_KVQ_NO_VGAIN
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/kvq-attn.cu:2272] ampere_mma_available gate to adapt
- [ggml/src/ggml-cuda/cp-async.cuh] ours exists (posmask-era); API names differ - grep before use
- [ggml/src/ggml-cuda/common.cuh:391-399] volta/turing/ampere_mma_available(cc) helpers
- [ggml/src/ggml-cuda/ggml-cuda.cu:2690,8369] op switch + supports_op - add case GGML_OP_KVQ_ATTN
- [ggml/src/ggml-cuda/fattn.cu] (no kvq dispatch needed - new op, own file; CMake globs *.cu)

## Interface Contracts (From Parent)
### What This Leaf Exposes
void ggml_cuda_op_kvq_attn(ggml_backend_cuda_context &, ggml_tensor *); sm_80+; the sm70 seam decl in
kvq-attn.cuh: `bool kvq_attn_supported_cc(int cc); void ggml_cuda_op_kvq_attn_sm70(...);` - 02b implements.
### What This Leaf Consumes
C1/C1b slot map, C2 layout, C5b (correctness vs CPU oracle only - no perf bar here), C6 markers.

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | Port kernels + launcher, compile sm_80+ | Create: ggml/src/ggml-cuda/kvq-attn.cu, kvq-attn.cuh; Modify: ggml-cuda.cu (case + supports) | socrates: `cmake --build build --target ggml-cuda -DCMAKE_CUDA_ARCHITECTURES=70;80` | missing symbols | compiles both arches; sm80 code inside arch guard | Given 01 op; When case added; then build green |
| T2 | cc routing + C6 marker per-cc | Modify: ggml-cuda.cu supports_op, kvq-attn.cuh | socrates run: kvq op on V100 must DECLINE (not abort) | - | supports false sm<800, dense fallback untouched | Given V100 device; When graph contains kvq node pre-02b; Then placement declines cleanly (03 sees it via probe) |
| T3 | sm70 seam file + TODO entry | Create: ggml/src/ggml-cuda/kvq-coarse-sm70.cu (stub GGML_ABORT with clear msg) | build | - | links; 02b replaces body | Given seam; When 02b implements; Then no header churn |
| T4 | correctness cells vs CPU oracle | run tests/test-kvq-attn F4 via CPU-op path on Mac + (sm80 runtime: document as deferred-to-06/cloud) | `ctest -R kvq-attn` | cells not run on GPU | CPU cells green; report which cells executed where | Given fixtures; When compare; then allclose |

## Self-Verification Checklist
- [ ] All tasks done; socrates build green (paste tail), no GPU cells claimed that did not run
- [ ] C1 slot reads byte-match 01's frozen C1b; NO_VGAIN flag honored
- [ ] supports_op cannot true-up for sm_70 pre-02b (silent-wrong-answer guard, posmask C3b lesson)
- [ ] Memory: no new per-launch cudaMalloc in hot path (workspace from buffer pool like fattn)
- [ ] ASCII, provenance header, no debug printf (LLAMA_LOG/ggml_log once per config max)
- [ ] Files touched == declared scope

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. **Files touched:** 2. **Verify command + output:** 3. **Deviations:** 4. **Which arch cells executed where**

## Review Checklist (For Review Agent)
- [ ] Kernel math == CPU oracle semantics (resmap -inf, combine order documented vs oracle tolerance)
- [ ] Online-softmax log-domain helpers identical constants (KVQ_LOG2E)
- [ ] Decline path returns, never aborts, on unsupported shapes (D not in {128,256}, L>8)
- [ ] Shared-mem carveout set (their kvq_set_smem:1906) - ported + queried per device
Output: APPROVED or specific gaps.

## Notes
- 2300-line transplant: keep their section comments as a top provenance block, trim inline to 1-2 lines
  where AGENTS.md demands; do not reformat wholesale (diff reviewability).
- If their cp_async wrapper names collide with our cp-async.cuh, prefer OURS (grep both first).
- Summation-order note (their :1997 comment): kvq_precise multi-partial variant changes float order -
  keep flag parity with CPU oracle tolerance; near-tie flips are handled by C5c margin rule, not here.
