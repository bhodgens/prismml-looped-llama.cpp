# POSMASK CUDA mma-f16 + tile kernels - Implementation Leaf

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Do NOT commit.

## Meta
- Parent: plans/posmask/master.md
- Scope: ggml/src/ggml-cuda/fattn-mma-f16.cuh, fattn-tile.cuh,
  fattn-mma-queries.cuh/.cu (audit only), fattn-common.cuh shared bits NOT
  owned by 02a. Consumes 02a's fattn-posmask.cuh READ-ONLY (report-only if
  it needs changes - serialization rule).
- Dependencies: 01
- Estimated context: 110K tokens
- **Budget:** 55 min wall | 150 tool calls | thinking: full

## Goal
Prefill-path posmask (the perf headline: K-tile skipping):
1. fattn-mma-f16: replace mask load/apply at the two regions (load
   :601-689, apply :863-876 + RDNA3 :925-953 per findings) with derivation
   from kpos/qpos/n_window via fattn-posmask.cuh helpers; implement
   rb_q_min/rb_q_max/rb_k_lo precompute + tile_visible() skip so fully
   invisible K tiles cost zero loads (their main prefill win).
2. Replace BOTH mask scanners with analytic equivalents:
   sparse-KV compaction scan and KV_max tile-scan (findings ours item:
   kernels read the dense mask to find non-inf ranges; with posmask derive
   k-range from qpos + window + valid_len from kpos sentinel).
3. fattn-tile (sm_70 small-batch prefill fallback used with -fa on per
   WS47): same derivation.
4. mma-queries/accumulate/splitk (sparse compaction family): audit -
   either support posmask or make the support function (all_cuda.cu path
   from 01) DECLINE that instance when kpos set so graph falls back dense
   (never wrong-answer). Document choice.
5. RDNA3 scalar branch (HIP) included - same file compiles for HIP via
   glob (no hipify); keep #if RDNA3-specific code paths symmetrical.
6. HIP-only compile guard check: gfx1151/gfx1201 macro usage per existing
   file patterns.

## Context
01's report has the NULL-mask branch list + C1b index. This is the largest
leaf; if fattn-tile proves trivial, say so early and finish the other two.
Host is macOS - same compile-check caveat as 02a; remote compile happens
in 04 (socrates has CUDA). Do NOT claim kernel green without a compiler
pass somewhere; state exactly what you syntax-validated.

## Verified Anchors
- fattn-mma-f16.cuh :601-689/:863-876/:925-953; fattn-tile.cuh:639
  (findings ours).

## Interface Contracts (From Parent)
### What This Leaf Exposes
prefill posmask support status per kernel instance (consumed by 04 gates)
+ decline-list for mma-queries family.
### What This Leaf Consumes
C1/C1b/C2; 02a header.

## Tasks
1. Read 01+02a reports, anchor sites.
2. Implement mma-f16 (load/apply/scanners/skip) with INT32_MAX-aware
   bounds; then fattn-tile; then the mma-queries decision.
3. Syntax-validate by any host method; list exact commands.
4. Report per-instance support matrix.

## Boundaries
- No llama/ edits. No vec files. No editing 02a's header.

## Self-Verification Checklist
- [ ] support matrix stated (mma-f16 f16/f32 instances, tile, queries
      decision).
- [ ] scanners replaced with ANALYTIC bounds (show the diff hunk).
- [ ] zero dense-mask reads remain when kpos!=null (grep).
- [ ] RDNA3 branch symmetric.

## Review Checklist (for orchestrator)
- tile skip can NEVER hide a visible cell (bounds vs C1 rule).
- fully-masked-row degenerate semantics match dense (master Review item).
- BI independence holds (no batch-width reads in skip predicate).

## Do NOT commit
