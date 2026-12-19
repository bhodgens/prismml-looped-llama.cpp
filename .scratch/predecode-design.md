# Pre-decode-at-publish architecture: resident f16 tiles for kvq (issue #67, round 3)

Status: design doc for owner decision. Base: looped-qwen35 @ 702d41e02.
Inputs: .scratch/predecode-cost.md (cost analysis), .scratch/wmma-r2-report.md
(RDNA WMMA probe, validated fill maps), issue #67 (post-#66 AMD floor).
Note: lane 1's f16-tiles implementation report (.scratch/f16-tiles-report.md)
was not available when this doc was written; engineering-size figures below
are estimates against the probe/code structure and should be reconciled with
the lane 1 diff when it lands.

## 1. Problem

The kvq packed coarse tier stores K as pair-packed 2-bit words and V as 1-bit
words plus f16 gains. Every attention launch must decode these codes into
fragment values on the hot path. The wmma-r2 probe showed the RDNA WMMA
kernel is FILL-bound, not mma-bound: each lane does scalar integer decode
work for 128 packed values per tile, in both WMMA and SIMT paths
(WMMA ~88-90 us vs SIMT ~63-67 us per launch on a 95-100% contended
gfx1201; equivalence itself was exact, nmse 0.0). Swapping the mma cannot
give the 5x-class win; removing the decode from the hot path can.

## 2. Tile layout (validated)

Use the probe's empirically validated fill map unchanged. Device builtin:
`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` (w32, f32 accumulator).

- Fragment element addressing (U map): element (lane L, elem f) = logical
  cell [8*(L/16)+f][L%16]. Row runs along f, column is the lane.
- D fragment reads through the SAME map: acc[f] of lane L = D[8*(L/16)+f][L%16].
- A operand: TRANSPOSED feed (elem (i,j) <- X[j][i]); B operand: DIRECT feed
  (elem (i,j) <- Y[i][j]); semantics D = A*B (not A*B^T).
- Because the resident tiles are stored PRE-DECODED as f16 in exactly the
  fragment-consumable order, the fill recipes in wmma-r2-report.md collapse
  to plain f16 loads: the per-lane `decode(word, shift)` loop disappears and
  the A feed becomes a coalesced half8-style load keyed to the U map.

The probe validated this map at nmse 0.0 (stage L, stage V, full kernel F);
tile-store layout must be chosen so fragment loads hit the U map directly -
i.e. tile[i][j] stored at logical cell i (kv row / dim) and j (lane column),
which is what the fill recipes already assume.

## 3. Write path (publish/refresh)

Where: `src/llama-kvq-store.cpp` publish path. The fit pass ALREADY
dequantizes every published row - `kvq_test_fit_unit` (llama-kvq-store.h:287-315)
reads each q8_0 row and decodes to f32 x[] for the covariance fit. The tile
write is one extra f16 store while x[] is already hot:

- Per (layer, head, K/V) unit: 8192 rows x 256 dims x 2 B = 4.0 MiB written.
- Cost: ~0.6 ms/page on V100-class HBM2, ~21.5 ms/page over pinned PCIe.
  Against a measured 53.5 s fit per page (v47-t2.log) this is ~0.001-0.04% -
  publish-time marginal cost is negligible.

Triggers:
- publish_fit_range: for each newly fitted page, additionally upload f16
  tiles for the rows that intersect the resident set (the gh #64 fit uploads
  plus the 4096+4 sink/resident tail, cap_tot = 4101).
- resident-set change (eviction of an old row / admission of a newly
  published row): invalidate the affected tile rows and re-materialize them
  from the packed codes+tables. This is a per-row decode identical to what
  the hot path does today, moved off the attention-critical launch - it can
  ride the same stream as the cache-shift / eviction work.
- K tiles store the PRE-pair-packed scale application (f16 value per dim);
  V tiles store the gain-applied f16 value per (row, dim). Both are exactly
  what `decode(word, shift) * gain` produces today.

Invalidation rules:
- Any event that mutates packed codes or tables for a row (repack, re-fit,
  table refresh) invalidates that row's tiles.
- Cache shift / context rollback invalidates the shifted range.
- Tile generation counter per page; consumer checks the counter against the
  codes it would otherwise read, falls back to packed decode on mismatch.

## 4. Memory accounting

- Resident-only tiles: cap_tot 4101 rows x 256 dims x 2 B x 2 (K+V)
  = 4.0 MiB per (layer, head), 16.0 MiB per layer, 256 MiB across 16 layer
  slots. CONSTANT - does not grow with context depth.
- Explicitly rejected: whole-chunk f16 tiles = 512 MiB/page, 2.50 GiB across
  5 pages, 8.8x the current 58.4 MiB/page device payload (292 MiB total),
  a 42.7x row blowup vs the published 96.00 bits/row. Defeats the tier's
  purpose; VRAM-hosted it is a non-starter.
- Placement: VRAM by default. The R9700 cell has 12 GB and the current
  payload is 292 MiB; +256 MiB is affordable but should be confirmed against
  the measured free VRAM at 127K context on that card. On 32 GB-class cards
  (V100 leg) the same 256 MiB is trivial and a larger sliding window of
  recently-published rows (bounded, e.g. +1 page = 512 MiB) becomes viable -
  make the window size env-tunable, default 0 (resident set only).
- Pinned host mirror exists today at 2*G*cap_tot*ROW = 8.5 MiB/layer; the
  tile buffer may sit beside it or on-device - recommend device-resident
  with a pinned-host staging copy only if VRAM headroom on the 12 GB card
  demands it (fallback placement, same env knob).

## 5. Kernel consumer

- Primary: WMMA tile path. Same block/warp structure as wmma-r2 cell F
  (one 4-warp block per kv block, grid = NBLK), A/B fragments fed by f16
  loads per the U map; D read per the U map; online softmax keeps the
  GLOBAL running max fix (mxg) from r2 - logit scales at QS=32768 reach
  +-1.6e6 and a tile-local max poisons z with nan.
- Fallback: the existing SIMT packed kernel, per-block, unchanged. The
  consumer checks a per-page tile-generation counter; on mismatch (stale or
  missing tiles) it decodes from packed codes exactly as today. This keeps
  the dense path bit-identical when the feature is off or mid-refresh.
- Precision note: f16 tiles quantize the de-coded values to the same f16
  the packed format's gains already target; equivalence gate is the probe's
  nmse 2e-5 tolerance vs the packed-decode reference, verified in the cell
  below.

## 6. Dispatch gates

- Env gate, default OFF: `GGML_KVQ_PREDECODE_TILES` (0 = off, 1 = resident
  tiles, 2 = resident + sliding window rows if implemented). All new code
  paths gated; dense path identity guaranteed when off.
- Runtime gates: gfx12 (gfx1201) WMMA builtin available; kvq coarse tier
  active (n_coarse > 0); VRAM headroom check at enable time (require the
  256 MiB + margin free, else refuse and log, stay on packed path).
- The gate in kvq-attn.cu chooses per launch: tiles valid -> tile path;
  else packed SIMT path. No mixed-tile launches within one block.

## 7. E2E verification plan (R9700 cell + probe timing with f16 tiles)

1. Probe extension: add a tile-fed variant to wmma-cal.cu (f16 fragment
   loads replacing the decode loop), measure on borg gfx1201 with the card
   IDLE (rocm-smi --showuse < 20% first - all r2 timings were 95-100%
   contended upper bounds). Gate: tile path >= 2x over the r2 WMMA number
   before any repo integration work proceeds.
2. Equivalence: tile path vs packed SIMT path on the same inputs,
   nmse <= 2e-5 (probe tolerance), plus bit-identity of the dense path with
   the gate off.
3. R9700 e2e cell (127K context, tier-2): baseline 6.4 t/s packed; expect
   the fill removal to move the measured ratio toward the q8 20.4 t/s
   reference. Honest caveat: the fill-bound conclusion is stable but the
   MEASURED 5x-class ratio is NOT yet demonstrated end-to-end - that is
   exactly what this cell measures. Report wall t/s and ms/token at
   p512/p2048/p4096, 3 reps.
4. VRAM check on the 12 GB card at 127K: confirm +256 MiB is free; record
   free VRAM before/after with tiles enabled.
5. Publish-path timing: one page fit with tile write vs without; confirm
   the <25 ms delta predicted by the cost analysis.

## 8. Non-goals

- NO whole-chunk tiling (2.50 GiB, 8.8x payload - rejected in
  predecode-cost.md).
- NO CUDA / sm_80+ mma.sync path changes; the 02a Ampere kernels are
  untouched.
- NO sm_70 (V100) kernel changes; that leg stays VRAM-tier-only (CA-27).
- NO change to the K2V1 packed bulk tier format, tables, or fit algorithm -
  codes and tables remain the source of truth; tiles are a derived cache.
- NO capacity-model change; the resident cap stays 4096+4.
- NO NVIDIA bar-claim work in this round.

## 9. Rollout / rollback

- Rollout: default-off env gate; enable in the R9700 cell first, then flip
  per-deployment. The feature is a pure derived-cache addition - no format,
  no capacity, no fit changes - so any tier of the system can ignore it.
- Rollback: unset the env gate. Buffers are freed on disable; the packed
  path is untouched and remains the fallback at every point (per-page
  generation counter means a torn or stale tile set silently falls back).
- Dense-path identity: with the gate off, no allocation, no extra publish
  work, no kernel change - verified by step 2 above.

## 10. Engineering size (estimate, pending lane 1 diff)

- Tile store + publish hook + invalidation in llama-kvq-store: the
  dominant chunk (buffer management, generation counters, upload path).
- Tile-fed kernel consumer + gate in kvq-attn.cu.
- Env plumbing + VRAM headroom check.
- Probe extension + e2e cell scripts.
Estimated at the scale of the wmma-r2 port (probe + kernel integration,
hundreds of lines, not thousands); reconcile against lane 1's actual diff
when its report lands.
