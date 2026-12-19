## Goal

Reconcile this fork's looped-qwen35 line with current ggml-org/llama.cpp master so the fork regains ~50 days of upstream CUDA perf work while preserving looped/MTP passes, the kvq 2-bit KV op, and posmask FA hooks. This epic tracks the upstream reconciliation (rebranch); it does not scope new fork features.

## Current delta (quantified)

- Merge-base with ggml-org/llama.cpp master: d854d98bae ("cuda : use std::string instead of VLA for archName", 2026-10-26).
- At review time (.scratch/3090-fork-review.md, 2026-12-15): upstream 1473 commits ahead, fork 766 ahead.
- Live on 2026-12-16: upstream 1514 ahead, fork 775 ahead (git rev-list --left-right --count ggml/master...HEAD).
- kvq is ~3.8k LOC in separate files (kvq-attn*.cuh, kvq-coarse-sm70.cu); upstream has zero kvq files. Conflicts are hook-point only: fattn.cu ~691-710 (posmask dispatch gates), fattn-tile.cuh (predicate copy), fattn-posmask-{launch}.cuh (dense f16 K/V, ncols2==1), cp-async.cuh (SIMT staging shim), top-k.cu, ggml-cuda.cu (op dispatch/supports_op).

Full analysis: .scratch/3090-fork-review.md (ranked cherry-pick list section 4, conflict analysis, lineage survey).

## Strategy options

1. **merge-master**: single merge of ggml/master into looped-qwen35. One mega-conflict resolution in exactly the files where posmask/kvq hooks live; un-bisectable; review-hostile. Not recommended.
2. **re-branch-arcs** (recommended): replay the fork's arcs one at a time onto current master (looped/MTP, kvq op+kernels, posmask FA hooks). Each arc re-lands against the new fattn.cu dispatch and compact-mask regions; conflicts resolved once per arc at hook points. The [sync] items (11-12) arrive through the rebase itself.

Recommendation: re-branch-arcs. A cherry-pick-only strategy cannot converge at 1473+ commits of drift (review section 4 strategy note).

## Phased task breakdown

- [x] **Phase 0: correctness fix** - upstream 499cfcc9db (FA mask scan shared-mask correctness + OOB fix in flash_attn_mask_to_KV_max) already landed on this fork as 94a6fe0b9f. DONE.
- [ ] #127 Phase 1: rebranch - replay fork arcs onto current ggml-org master ([sync] items 11-12: flash_attn_ext_rows infra + kv_rows vec FA; tile-kernel q4_0/q8_0 KV + sparse q8 decode)
- [ ] #128 Phase 2: cherry-pick wave - ranked items 2-10 (mma L2 rotation, MMVF/MMQ/MoE wins, dp4a hint, acc gating, ncols2 selection, BF16 cluster)
- [ ] #129 Phase 3: re-seat kvq 2-bit op + posmask gates on the upstream tile-FA abstraction delivered by Phase 1
- [ ] #130 Phase 4: idea-ports - spiritbuun per-cc MMQ config table seam + llamAmpere bug-pattern audit (items 13-14)
- [ ] #131 Phase 5: verification battery on RTX 3090, incl. the #29935 protocol (correctness golden outputs, perf gates, multi-seq unified KV on 24 GB, build matrix)

Dependency order: Phase 1 -> Phase 2/3 -> Phase 4 -> Phase 5.

## PrismML-Eng sibling branch findings (checked 2026-12-16)

upstream remote PrismML-Eng/llama.cpp branch codex/upstream-perf-cuda (tip 7a209e7320, 2026-12-14) is a rolling rebased consolidation off the same d854d98bae base (482 PrismML-side commits, 1514 behind current ggml master):

- Carries NONE of the review's upstream SHAs verbatim; no flash_attn_ext_rows symbol; no kvq/posmask hooks (0 matches in its fattn.cu).
- Carries equivalents under rewritten SHAs: 5244ceade1 (in-place q4_0/q8_0 K/V flash attention integration checkpoint), 4c1004c492 (MMQ Stream-K block cap), 3aed882793 (ncols2=2 MMA FA at GQA 6), 1a24df1639 (DP4A MMQ tile height multiple), plus Hexagon 2.0 / Bonsai-side work (+12948/-684 over ggml master across 114 ggml-cuda files).

Verdict: do not merge that branch wholesale; scope stays "full rebranch of looped-qwen35 onto ggml master", mining codex/upstream-perf-cuda for conflict resolutions where it already solved the same upstream deltas. Its fattn.cu carries +267/-59 lines unrelated to us.

## Risks

- posmask/kvq dispatch conflicts: our gates sit inside fattn.cu kernel selection (vec/tile/mma) exactly where upstream ncols2-selection and sparse-quant commits land (786da85942, 9b2d8001a3, fe1563f36b). Medium-high conflict density; resolved per-arc in Phase 1/3.
- fattn.cu is the single largest conflict surface; 94a1e4b722's 75-file FA loading refactor rewrites regions around our hooks, so the kvq cp-async shim and posmask predicate copy need re-verification against it.
- flash_attn_mask_to_KV_max shape already differs between our tree and upstream/PrismML (ours: fastmodulo + uint3 ne33; theirs: direct sequence*s33) - Phase 3 must reconcile deliberately, not accidentally.
- MMQ churn (7ec7912a93 stream-k) touches our diverged mmq.cuh; kvq does not touch mmq but the churn is real.
- Perf-regression risk on the kvq path if upstream tile instances change shared-memory budget assumptions in cp-async.cuh.

## Related

- #119 - kvq upstream ROCm driver defect tracking (rocm-systems#18411/#17646/#16406/#14258 watch; rocm-systems#18411 is the pinned-range/SDMA family blocker)
- #116 - tiles fault family (resolved on both vendors)
- ggml-org/llama.cpp #29935 - verification protocol referenced by Phase 5
- .scratch/3090-fork-review.md - source review for all items above
