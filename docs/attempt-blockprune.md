# Attempt record: PHOTON-derived prefill block pruning (NOT-PHOTON / blockprune)

Status: ATTEMPTED, MEASURED, FAILED - closed 2026-12-20 as MEASURED-NOT-WORTH-IT.
Branch: `not-photon` on origin (squash tip 02f3cb697e; full multi-commit history
kept locally as `not-photon` = plan/blockprune lineage: 8122fbaa75 + aca722d4c8
+ 9aff1656a4). Epic: #140 (audit #141, harness #142, prototype #143, gates #144,
non-portable record #145).

## The idea

"PHOTON" (Fujitsu, arXiv 2512.20687) trains a hierarchical model whose prefill
never reads the full context. The portable, inference-time analogue - proven at
1.5-2.2x prefill on third-party Vulkan iGPU rigs - is block-pruning: score every
64-token KV block per query tile (Hopfield atom centroids + exact interval-hull
upper bound, max(P_hop, P_hull)), keep top-R blocks plus a 256-token sink and a
2048-token causal window, and punch pruned tiles to -inf in the FlashAttention
mask. Zero FA kernel edits. Ship-side name scrubbed to "block prune" for patent
optics (Fujitsu caveat recorded on #141; MIT covers the reference code, not the
method).

## What we built (all green on Mac, then on CUDA)

- Clean-room host-side implementation: src/llama-blockprune.{h,cpp},
  --prefill-block-prune RATIO, LLAMA_BLOCKPRUNE_DISABLE kill switch.
- Full gate ladder passed on CPU/Metal before GPU: build, T=1 byte-identity 5/5,
  zero-alloc flag-absent, activation proofs, 16K smoke needle.
- Along the way, fixed real defects: #138 CUDA mmvq/mmq ABI crashes
  (root-caused; hardened in fa5c1c4868), CUDA build breaks (aca722d4c8), and the
  MRoPE engagement-gate bug (9aff1656a4 - the flag was dead on qwen35_looped
  because MRoPE ubatches always look "2D" to a pos-gated check).

## The measured failure (#144 attempt B, socrates 3090 sm_86 + V100 sm_70, median of 3)

| Depth | 3090 OFF -> ON | V100 OFF -> ON |
| --- | --- | --- |
| 8K | 379.76 -> 274.55 (-27.7%) | 283.15 -> 220.64 (-22.1%) |
| 32K | 289.77 -> 128.87 (-55.5%) | 220.15 -> 112.17 (-49.0%) |
| 64K | 218.22 -> 75.26 (-65.5%) | 168.99 -> 68.62 (-59.4%) |
| 128K | not engaged (q8_0 type gate) | 115.55 -> 38.06 (-67.1%) |

- Cause (measured): the host-side scorer re-reads and dequantizes every K row of
  all 29 KV layers per ubatch - CPU-scalar, linear in context; GPU util was 0%
  during ON prefill. The pruned-attention savings never recover the scoring cost.
- tg128: 0.0% delta (only passing axis). Needle recall 0/5 everywhere INCLUDING
  the dense control - the base model fails the 32K greedy needle identically, so
  the gate could not even assess quality.
- Under pure ship flags (-ngl 999, device-resident KV) the feature never engages:
  the host gate refuses GPU K storage (725.81 vs 725.62 = dense).

## Why it failed structurally (deck takeaway)

The third-party wins that motivated the port score blocks ON the GPU. Our v1
scored on the host because that avoided new kernels - and the measurement shows
host scoring costs more than pruning saves at every depth. The design is not
salvageable by tuning; only device-side scoring (O(blocks kept), via cpy_k or a
device reduction) changes the cost shape. Revisit trigger (recorded on epic
#140): prefill remains a charter bottleneck after the rebranch lands and no
cheaper lever wins first.

## Honest ledger

Feature: dead. Diagnostics that survived: #138 root-cause + hardening, CUDA
build repairs, the MRoPE gate fix, a GPU-validated activation-proof harness
pattern (activation line + rows-differ + differing-dump, dense negative control).
Process note: the pre-set owner bar (>=10% pp win at 64K+ with 5/5 needles and
no tg regression) stopped the deeper 2-4 h wave the moment attempt B missed.
