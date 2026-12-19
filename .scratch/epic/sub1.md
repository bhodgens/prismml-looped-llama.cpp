## Goal

Reconcile looped-qwen35 with current ggml-org/llama.cpp master. Merge-base is d854d98bae (2026-10-26); live delta as of 2026-12-16: upstream 1514 ahead, fork 775 ahead (review measured 1473/766 on 12-15). Deliver [sync] items 11-12 from .scratch/3090-fork-review.md section 4, which are too interlocked to cherry-pick:

- 1b6935b227 flash_attn_ext_rows: unified KV for multi-seq (49 files, +1205)
- 5b1ba66b59 + 386e41466b: kv_rows vec FA + faster f16 conversion
- fe1563f36b: q4_0/q8_0 K/V in the tile kernel (upstream-shaped version of what kvq does at 2-bit)
- 9b2d8001a3: sparse FA decode for q8_0 K/V cache
- 94a1e4b722: FA data-loading refactor/dedupe (enabler for the above)

## Strategy options

1. merge-master: merge ggml/master into looped-qwen35 in one shot. Fast but produces a single mega-conflict resolution in fattn.cu / fattn-common.cuh / ggml-cuda.cu where posmask and kvq hooks live. Hard to bisect, hard to review.
2. re-branch-arcs (recommended): replay fork arcs (looped/MTP, kvq op+kernels, posmask FA hooks) one at a time onto current master. Each arc re-lands against the new fattn.cu dispatch and compact-mask regions; conflicts get resolved once per arc at the hook points (fattn.cu ~691-710, fattn-tile.cuh predicate copy, cp-async.cuh shim, top-k.cu, ggml-cuda.cu wiring).

Recommendation: re-branch-arcs. kvq total is ~3.8k LOC in separate files (zero upstream file overlap); only the hook points conflict, and arc order controls which upstream refactor lands first.

## PrismML-Eng sibling branch (checked 2026-12-16)

upstream/codex/upstream-perf-cuda (tip 7a209e7320, 2026-12-14) is a rebased consolidation off the same d854d98bae base: 482 PrismML-side commits, none of the upstream SHAs above verbatim, no flash_attn_ext_rows symbol, no kvq/posmask hooks. It does carry equivalents under rewritten SHAs, e.g. 5244ceade1 (in-place q4_0/q8_0 K/V FA integration checkpoint), 4c1004c492 (MMQ Stream-K block cap), 3aed882793 (ncols2=2 MMA FA at GQA 6), 1a24df1639 (DP4A MMQ tile height). Mine it for conflict resolutions during arc replay; do not merge it wholesale (its fattn.cu carries +267/-59 lines of Hexagon/Bonsai-side work unrelated to us).

## Exit criteria

- looped-qwen35 rebased onto current ggml/master with looped/MTP, kvq, posmask arcs re-landed
- flash_attn_ext_rows + kv_rows infra present and exercised by fork workloads
- fattn.cu dispatch compiles for all FA families with posmask gates intact

Parent epic: #<epic>

Related: #119, ggml-org upstream tracking rocm-systems#18411
