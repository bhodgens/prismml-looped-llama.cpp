# POSMASK CUDA/HIP vec kernel - Implementation Leaf

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Do NOT commit.

## Meta
- Parent: plans/posmask/master.md
- Scope: ggml/src/ggml-cuda/fattn-vec.cuh, fattn-vec-f16.cuh,
  fattn-vec-f32.cuh, fattn.cu, fattn-common.cuh (read-side only where
  possible; shared helpers go in NEW file fattn-posmask.cuh), new
  tests/test-flash-attn-posmask-vectors.cu (optional).
- Dependencies: 01 (C1b frozen, marker flipped per leaf-01 report)
- Estimated context: 90K tokens
- **Budget:** 40 min wall | 120 tool calls | thinking: full

## Goal
Decode-path posmask in the vec family:
1. NEW ggml/src/ggml-cuda/fattn-posmask.cuh: shared inline device helpers
   (visible(q,k) per C1, kpos/qpos loads, per-tile rb bounds +
   tile_visible() predicate) - 02b includes this READ-ONLY.
2. fattn-vec kernel: when src[6] (kpos) non-null, ignore kq_mask (assert
   NULL per C1 ordering), derive per-element visibility from qpos row +
   kpos col + n_window; fully-invisible K tiles skipped via bounds (their
   rb_q/rb_k scheme adapted).
3. Apply the same NULL-ordering fix in vec-f32 path + the sm_70
   fattn-vec-wkv/fallback branches that read kq_mask (01's branch list).
4. Flip the CUDA capability marker to true ONLY when vec path is complete
   for BOTH f16 and f32 templates actually instantiated in fattn.cu.
5. test-backend-ops FA cases still green; CPU/Metal untouched.

## Context
Batch-invariant routes small-batch FA to this vec family (fattn.cu:695) -
WS47 ships on it. No tile-skip decision may depend on batch width
(master Review item). Findings theirs: their vec also got GQA-3 fixes;
out of scope, note if you spot divergence.

## Verified Anchors
- fattn-vec.cuh:113/280 mask reads (findings ours).
- fattn-common.cuh:1296 BI split-free path.

## Interface Contracts (From Parent)
### What This Leaf Exposes
fattn-posmask.cuh helpers + vec path behavior for 02b and 04.
### What This Leaf Consumes
C1/C1b/C2 from 01; 01's NULL-mask branch list.

## Tasks
1. Read 01 report branch list + the three vec files.
2. Implement helpers + both template families + skip bounds.
3. Build CUDA (nvcc sm_70 target via existing cmake flags - local Mac has
   no CUDA: build with GGML_CUDA=ON is impossible on macOS! VERIFY: if
   compile-only is impossible locally, add a device-syntax check via
   clang -x cuda --cuda-device-only -fsyntax-only with stub headers or
   report BLOCKED-HOST and hand exact diff to 04 for remote compile).
4. Report: every changed hunk + which kernel instances now support posmask.

## Boundaries
- No llama/ edits. No mma-f16/tile edits (02b owns; your helper header is
  their only touchpoint).
- If syntax-check impossible on host, DO NOT claim green: report the gap.

## Self-Verification Checklist
- [ ] vec f16+f32 posmask branches compile-checked by SOME method (state
      which) and legacy NULL-bias path untouched.
- [ ] marker flip status stated.
- [ ] no mask reads left in vec when kpos!=null (grep output).

## Review Checklist (for orchestrator)
- Bounds math uses int64 intermediates per C1 (overflow at INT32_MAX-adjacent).
- Fully-masked tile produces identical output to dense-mask tile (sum=0
  softmax semantics) - cross-check 00T case.

## Do NOT commit
