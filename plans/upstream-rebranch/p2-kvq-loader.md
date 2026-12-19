# P2: kvq 2-bit loader port onto upstream tile-FA template abstraction

## Meta
- Parent: plans/upstream-rebranch/master.md
- Type: leaf (kernel adaptation). Deps: P1 COMPLETE. Est wall: 6-12 h (kernel-debug retry tax
  30-50% per plans/kvq budget doctrine). Tool calls: ~150. Thinking tier: full.
- Contracts in force: C-R1, C-R2 (kvq behavior preservation).

## Why this phase exists
Upstream `fe1563f36b` (12-14) added q4_0/q8_0 K/V support to the TILE FA kernel via new
template instances, and `9b2d8001a3` added sparse-FA decode for q8_0 caches (review section 1,
items marked [sync] 12). These are the upstream-shaped versions of what kvq does at 2-bit:
after the merge they define the tile-FA template-instance seam (template params + compact-mask
path + dispatch rows in fattn.cu) that kvq's quantized-KV attention should coexist with or
borrow from. The merge (P1) keeps kvq compiling with the OLD wiring; P2 re-homes the kvq
2-bit loader onto the new abstraction so the fork stops carrying a parallel dispatch shape.

## Entry Criteria
- P1 merged tip builds and smokes green; Resolution Log shows fattn-tile.cuh taken as
  upstream-reshape + minimal posmask patch (the seam is upstream-shaped).
- kvq kernels compile and pass ctest on the merged tip (old wiring intact).

## Tasks
### T2.1 Map the seam
1. Read upstream fattn-tile.cuh post-merge: identify the template parameter set the new
   quant-KV instances use (K/V type dispatch, kv_rows handling from `1b6935b227` family,
   compact-mask input) and the fattn.cu instance-registration rows for fe1563f36b.
2. Map kvq's loader surface (kvq-attn-launch.cuh permute adapter CA-26c, cp-async staging shim,
   packed-code decode) onto that parameter set. Output: a short map doc in the P2 report -
   which template axis carries kvq's 2-bit codes (likely a new K/V-type-like instance axis),
   which pieces stay kvq-internal (codec tables, page tables, score-topk), which get dropped
   as duplicated by upstream (mask plumbing, kv_rows staging if applicable).

### T2.2 Port, preserving determinism
1. Re-express the kvq tile-side loader as an instance/adapter over the upstream template
   seam. Keep kvq's determinism contract: fixed summation orders, bitwise-identical repeat
   runs, shuffled-page identity (plans/kvq CA-5; test-kvq-attn is the oracle).
2. Keep the SIMT coarse path (sm_70, R9700) and the CUDA mma path (sm_86) both compiling;
   the port targets the TILE family seam only - fattn-mma-f16.cuh and kvq-attn.cu internals
   are NOT restructured in this phase.
3. Do not change C1/C2 op or codec contracts (ggml.h op params, packed-code layout): byte
   format stays frozen; this is a kernel-side re-plumbing only.
4. Any needed change to a file another fork subsystem owns (ggml.c op plumbing, store) =
   report, do not edit (serialization rule, plans/kvq convention).

### T2.3 Verify at kernel level
1. `ctest -R kvq` fully green (10/10 suite at CA-72 posture incl. test-kvq-f16tiles).
2. test-kvq-attn equivalence cells on the socrates 3060 (sm_86): nmse <= 2e-5 vs CPU ref,
   bitwise repeat identity, shuffled-page identity - same bars as pre-merge.
3. Determinism A/B: packed route md5s on a small fixture must equal the pre-merge values;
   if the template move legitimately changes summation order, STOP and surface it - that is
   a C-R2 breach needing an owner ruling, not a silent re-baseline.
4. Default-path spot check (cheap C-R1 subset): one CPU greedy dump vs P0 baseline.

## Conflict Hotspots (kernel-side, P1 residue)
- fattn-tile.cuh template axis vs kvq packed-code decode: worst spot; keep kvq decode in its
  own translation unit, adapt via launcher only.
- cp-async.cuh shim vs upstream CP_ASYNC_AVAILABLE guard: if upstream reshaped the guard,
  re-derive the shim's guard rather than ifdef-stacking.
- fattn.cu dispatch: kvq/posmask hook rows must not shadow upstream's new quant-KV instance
  selection; dispatch precedence test required (posmask ON must still preempt kvq per CA-2
  unless the ring-mode override from CA-45 applies).

## Exit Criteria
- [ ] Seam map doc written (template axes, kept/dropped/dropped-as-duplicated)
- [ ] kvq tile loader running over upstream template abstraction; old parallel wiring removed
- [ ] kvq ctest 10/10 + sm_86 equivalence cells green with PRE-MERGE bars
- [ ] Packed-route determinism md5s equal pre-merge (or owner ruling recorded if legitimately changed)
- [ ] Default-path spot check clean (C-R1)
- [ ] Work branch pushed to origin

## Rollback
P2 commits land as a small series on the P1 work branch; revert the series
(`git revert <p2-range>`) to return to the P1 tip, which is independently green.
