# POSMASK ggml core - Implementation Leaf

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Follow tasks, self-verify, report. Do NOT commit.

## Meta
- Parent: plans/posmask/master.md
- Scope: ggml/include/ggml.h, ggml/src/ggml.c, ggml-backend.cpp,
  ggml-backend-impl.h. Blocks: none. Blocked-by: 00T.
- Dependencies: 00T TESTS_VALIDATED
- Estimated context: 70K tokens
- **Budget:** 30 min wall | 100 tool calls | thinking: full

## Goal
1. Add C1 API: ggml_flash_attn_ext_set_posmask/get_posmask storing
   kpos -> src[6], qpos -> src[7] (GGML_MAX_SRC check), n_window into a free
   FLASH_ATTN_EXT op_params slot. AUDIT existing param indices (grep all
   readers of FLASH_ATTN_EXT op_params incl. kernels) then APPEND the
   C1b amendment line to master.md "## Contract Amendments":
   `N_WINDOW_PARAM_INDEX = <k>`. Do not pick a used slot.
2. Graph-build validation in ggml_compute_forward_flash_attn_ext sizing
   path + ggml_check_node: if src[6] set then src[3] (mask) MUST be NULL,
   kpos/qpos dtype I32, shapes match dims[1]/nb rules (C1); else fail at
   build, not in kernels.
3. C2 capability hook: ggml_backend_dev_supports_flash_attn_posmask +
   reg_dev_iface extension (default false; CUDA/HIP backends return true -
   actual kernel support lands in 02a/02b; until then the support must be
   gated on a compile/impl marker so tests do not false-green on a
   capability claiming posmask the kernels ignore). Recommended marker:
   a static bool in the backend source that 02a/02b flip.
4. ggml_flush_attn_ext scratch-size + tensor_alloc unaffected when src[6]
   set (kpos/qpos are plain srcs; kernels must not assume src[4]/src[5]
   non-null - verify existing uses: sinks path).
5. Flip POSMASK_API_AVAILABLE macro (00T stubs) when headers expose C1/C2;
   keep 00T's op tests failing RED-BY-ASSERT until kernels (02a) exist,
   via the marker in task 3.

## Context
Findings digest plans/posmask-findings.md (slot layout differs from
JetBrains: kpos/qpos = src[6]/src[7], no rel_table). Mask NULL handling
already exists mechanically (all_cuda.cu fattn support fn tolerates
mask==nullptr; kernels gate on kq_mask != NULL) - READ those gates; a
posmask tensor must NOT be mistaken for the legacy bias-only use of
mask==NULL (current semantics!). That is the critical trap: today NULL
means "no mask at all / additive-only". Kernels must check src[6] FIRST.

## Verified Anchors
- ggml.h:2277-2310 FA ext API block; ggml.c flash_attn_ext forward +
  grad code (posmask must be grad-incompatible: GGML_ABORT if used with
  backward - training unused, keep contract).
- fattn-support.cu mask-NULL branch (findings ours).

## Interface Contracts (From Parent)
### What This Leaf Exposes
C1/C1b/C2 concrete signatures + NULL-mask semantics ordering, consumed by
02a/02b (kernel src indexing), 03 (llama graph build), 00T (macro flip).
### What This Leaf Consumes
00T assertions; master C1/C1b/C2.

## Tasks
1. Audit anchors + all kq_mask/NULL-mask branches in kernels (list them in
   your report for 02a/02b).
2. Implement tasks 1-5.
3. Build: cmake --build build (Metal/CPU on Mac OK). Run ctest -R posmask:
   ggml-level tests move RED-BY-API -> RED-BY-ASSERT or green for the
   API/shape/validation cases.
4. test-backend-ops -o ~flash still green (no regressions).

## Boundaries
- No kernel math changes (02a/02b territory).
- No llama/ files (03 territory).

## Self-Verification Checklist
- [ ] C1b written to master.md amendments (quote it in report).
- [ ] shape/dtype validation rejects: mask!=NULL+kpos, wrong dtype, wrong
      shape (show 3 negative test outputs).
- [ ] grad GGML_ABORT path present.
- [ ] ctest -R posmask status line pasted.

## Review Checklist (for orchestrator)
- Slot choice truly free (cross-check the kernel-param readers list).
- NULL-mask ordering trap handled per Context.

## Do NOT commit
