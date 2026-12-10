# KVQ ggml codec core + op plumbing - Implementation Leaf (01)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Follow tasks, self-verify, report. Do NOT commit. You define C1b + CA-1 - the
> frozen constants every other leaf consumes. Blocks until 00T TESTS_VALIDATED
> and the C5b amendment line has real numbers.

## Meta
- Parent: plans/kvq/master.md (C1, C2, C3, C6; C1b/CA-1 authored by you)
- Scope: ggml op enum/plumbing + CPU reference forward + pack codec + C3 src files. No CUDA/HIP kernels.
- Dependencies: 00T TESTS_VALIDATED
- Estimated Context: 90K
- **Budget:** wall 50m | tool calls 110 | thinking full
- **Concurrency Group:** A (solo wave)
- **Audit references:** kvq-survey/theirs-ggml.h:2585-2700 (op contract), llama-kvq-codec.h/cpp

## Goal
1. C1 op: append GGML_OP_KVQ_ATTN to enum ggml_op immediately before GGML_OP_COUNT (ggml.h:616 - the
   append-last convention of GGML_OP_GATED_DELTA_NET_REPLAY at ggml.h:614), add
   ggml_kvq_attn()/ggml_kvq_attn_streams()/ggml_kvq_score_topk() constructors, tensor_alloc/free entries,
   ggml_check_node validation (shapes per C1: kc i32 [nwk,C,G,n_pages], tab i8 [D*D+3*D*4,2*G,n_pages],
   q8_0 k/v/rkv, ridx i32, mask f16 head-free, pt i32; D in {128,256}; contiguity asserts like vendor),
   op_desc name "kvq_attn".
2. Audit + freeze C1b: enumerate op_params you actually use ([0]=scale f32, [1]=n_coarse, [2]=mode,
   [3]=n_coarse_max, [4]=n_chunk_rows, [5..]=per-stream n_coarse for the streams variant - verify against
   GGML_MAX_OP_PARAMS=64/4=16 int32 slots, ggml.h:226). Append `C1b: KVQ_OP_PARAMS = {0:scale,1:n_coarse,
   2:mode,3:n_coarse_max,4:n_chunk_rows,5+:n_coarse_s}` to master Contract Amendments via your report.
   Freeze CA-1: chunk_rows default (8192 unless audit of vendor llama-kvq-store.h says otherwise -
   n_chunk_rows appears as a param there; confirm the constant lives in the store ctor, llama-kvq-store.h:107).
3. C2 pack codec (CPU, portable): src/llama-kvq-codec.{h,cpp} ported from vendor (gram/eigh/alloc_bits/
   fit_cov/fit_bits, llama_kvq_table struct fields frozen) + a pack/unpack pair
   (llama_kvq_pack_row/unpack per C2 bit-field layout; component sort by bits like vendor llama-kvq-pack.h)
   used by the CPU forward + 00T harness.
4. CPU reference forward for GGML_OP_KVQ_ATTN (ggml/src/ggml-cpu/ops.cpp): dequant-path implementation
   (codes -> f16 rows via C2 + tab, then standard FA math incl. resmap-style resident override + mask +
   tail) - CORRECTNESS ONLY, no perf claim. This makes ctest -R kvq green on Mac/CPU and is the oracle
   the CUDA/HIP leaves diff against. C6: register CPU device supports_kvq_attn = true for graph compute
   ONLY; llama never routes it at runtime (llama side is 03's job).
5. ggml_backend_dev_supports_kvq_attn (ggml-backend.h next to :200 posmask marker) + reg-dev default
   false + CUDA/HIP impl hooks returning compile-kernel markers (false until 02a/02b/06 flip them -
   posmask C2 marker pattern so tests never false-green).
6. Make 00T's KVQ_API_AVAILABLE flip: tests include real headers when symbols exist.

## Context
The op is the port's keystone: every tier leaf builds graphs against it, so its slot map and validation
must be exact. Vendor op doc is dense - read theirs-ggml.h:2585-2660 fully before writing signatures.
The resident-override semantics (a resident slot replaces its coarse row's contribution; coarse branch
must force -inf for resmap bits) belongs in the CPU forward too - later kernels rely on identical math.
All -inf row -> output 0 semantics: match vendor doc line ("an all -inf row of weights gives 0").

## Verified Anchors
- [ggml/include/ggml.h:580] GGML_OP_FLASH_ATTN_EXT - enum neighborhood
- [ggml/include/ggml.h:614-616] GGML_OP_GATED_DELTA_NET_REPLAY append-last precedent + GGML_OP_COUNT
- [ggml/include/ggml.h:224,226] GGML_MAX_SRC 10 / GGML_MAX_OP_PARAMS 64
- [ggml/src/ggml.c:5624] flash_attn_ext ctor pattern (op set, src attach, ggml_set_op_params)
- [ggml/src/ggml.c:7579,7721] FLASH_ATTN_EXT src[6] special-cases in graph utils - check no generic
  code path assumes src count; add KVQ_ATTN cases where switches require totality (grep GGML_OP_FLASH_ATTN_EXT)
- [ggml/src/ggml-cpu/ops.cpp] case GGML_OP_FLASH_ATTN_EXT - CPU forward placement pattern
- [ggml/include/ggml-backend.h:200] posmask capability marker - add kvq twin directly below
- [ggml/src/ggml-backend.cpp:793] dev_supports_flash_attn_posmask impl - mirror
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-codec.h:34-47] C3 exact signatures
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/tests/kvq-ref.h] reference math source (already ported by 00T to tests/)

## Interface Contracts (From Parent)
### What This Leaf Exposes
C1 concrete (enum entry, ctors, validation), C1b/CA-1 frozen values, C2 pack/unpack functions,
C3 codec (src/llama-kvq-codec.h), C6 CPU capability + backend marker hook names
(`kvq_attn_kernels_available` static per backend).
### What This Leaf Consumes
C1/C2/C3 verbatim from master.md; 00T's stub set + KVQ_API_AVAILABLE contract; C5b (frozen numbers, not
used directly but gate of dispatch).

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | enum + ctors + validation + op_desc | Modify: ggml/include/ggml.h, ggml/src/ggml.c | `ctest -R kvq-codec` (compile part) | RED-BY-API now gone | builds; case1-3 green | Given C1 slot map; When node built; Then ggml_check_node accepts valid / rejects each malformed shape class with GGML_ASSERT |
| T2 | C3 codec port + pack/unpack | Create: src/llama-kvq-codec.h, src/llama-kvq-codec.cpp | `ctest -R kvq-codec` | codec asserts | case4-10 green (roundtrip + gram/eigh/alloc_bits vs 00T synthetic) | Given synthetic anisotropic rows; When fit+pack+unpack; Then recon err < 2^-bits + step/12 |
| T3 | CPU forward of the op | Modify: ggml/src/ggml-cpu/ops.cpp, ggml/src/ggml-cpu/ops.h, ggml/src/ggml-cpu/ggml-cpu.cpp (supports + run switch) | `ctest -R kvq-attn` CPU cells | - | matches tests/kvq-ref.h bit-soft (allclose 2e-5 f32) | Given small graph q/kc/vc/tab/pt/k/v/rkv/ridx/mask; When graph eval CPU; Then equals reference attention with same math |
| T4 | C6 backend capability pair | Modify: ggml/include/ggml-backend.h, ggml/src/ggml-backend.cpp, ggml/src/ggml-cuda/ggml-cuda.cu (marker false), ggml/src/ggml-hip analog | `ctest -R kvq` | marker false | API present; CPU true, CUDA/HIP false (pre-kernel) | Given any device; When query; Then answer reflects kernel availability only |
| T5 | flip KVQ_API_AVAILABLE + record C1b/CA-1 | (macro in real headers) + amendment text in report | rebuild tests | stub path dead | 00T tests now assert GREEN-on-CPU, RED-on-GPU | Given 01 landed; When 00T tests run; Then no RED-BY-API remains |

## Self-Verification Checklist
- [ ] All tasks implemented; ctest -R kvq green on CPU (Mac build, no GPU)
- [ ] C1/C2/C3/C6 match master.md exactly; C1b + CA-1 values reported for amendment
- [ ] Files at exact paths; enum append did not shift any existing GGML_OP_* value (assert GGML_OP_COUNT
      grew by exactly 1; diff generated op-name tables)
- [ ] grad/backward: GGML_ABORT if kvq node used in backward graph (training unsupported; note it)
- [ ] No CUDA kernel code written; markers false; tests not weakened
- [ ] ASCII, MIT provenance headers on ported files, no debug leftovers
- [ ] Cross-refs resolve

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. **Files touched:** paths
2. **Verify command + output:** ctest -R kvq tail
3. **Deviations:** none / list
4. **Amendment block:** exact C1b + CA-1 lines for master.md

## Review Checklist (For Review Agent)
- [ ] Slot map byte-matches C1; validation covers every documented constraint
- [ ] CPU forward = oracle semantics incl. resident override + mask + all--inf-row = 0
- [ ] No existing op numbering changed (git diff of ggml.h enum region = one appended line)
- [ ] C3 struct fields frozen; 00T harness links against real header (not stubs) post-flip
Output: APPROVED or specific gaps.

## Notes
- Vendor llama-kvq-pack.h is 21 lines (component sort by bits) - port it into the codec file, not a new file.
- Do NOT port the GPU-side ggml_kvq_fit (kvq-fit.cu) here - that is 04's host store + later; C3 fit is CPU
  for now (00T measured it fast enough; if fit cost shows in 07 gates, file for follow-up).
- tab tensor dtype i8 vs f32: vendor stores bytes (i8) with f32 aux inside - keep i8 to match their kernel
  loaders; the CPU forward reinterprets - document endianness assumption (LE only, both ship targets).
