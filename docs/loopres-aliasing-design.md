# sealkv-fold leaf 02: loop-residual aliasing layout (issue #68 phase 3 design)

Branch: plan/sealkv (worktree .hermes/worktrees/sealkv). Design only - NO engine
code in this leaf. The implementation-leaf decision is gated on #89 (why is the
kvq tier-2 host path 0.31x) because the store stack that would carry this layout
is the same stack #89 is forensicing.

Evidence base: phase-1 probe (/Users/caimlas/kvq-audit/loopres-probe.md),
phase-2 32K cells (/Users/caimlas/kvq-audit/loopres-phase2.md), phase-3 128K
replay cells (/Users/caimlas/kvq-audit/loopres-phase3.md, G0-G6 on the frozen
cap128k.bin). Phase-3 depth results sharpen this doc:
- un-shaped: residual holds 0.9741-0.9746 at 128K vs 0.9717 for identical-bits
  full copies (+0.27 pt, -343 flips, degradation slope 32K->128K -0.42 pt vs
  the copy family's -0.62 pt) - residual planes are measurably MORE
  depth-stable than full planes;
- shaped (G4 = R3 + sink-exact 128 + window 256): 0.9759 / 3155 flips at
  1.803 avg b/v - within 39 flips of the F2 absolute bar (0.9762/3124, which
  also carries bms and cannot stack with resid), and better KLD (0.006813 vs
  0.006862) at effectively equal bits. Sink/window shaping stacks with the
  residual scheme as designed (row bypasses, no basis transform).

## 1. The problem this layout exists to solve

The looped model's capacity tax (charter 421219ea8, #26 ceiling math): the core
attention span is replayed T times per token (T=3 today), and every pass keeps a
FULL plane of K and V rows for every position. Measured ceiling: 113-slot cache,
0.113 MiB/token, P=8 x 131K needs ~116 GB on a 32 GB card. The Option-B ship
tier (K2 + V-exact/q8 per pass) sums to ~30-54 b/v across T=3.

Phase 2 proved the quality half: code later-pass planes as low-bit DELTA rows
against the pass-0 anchor plane and the model-level fidelity HOLDs (R3 at 32K:
0.9786 top-1, 701 flips, at 1.794 b/v/plane - strictly better than plain K2V1's
0.9779/723 at identical bits). It also proved the win is NOT banked in the
current sim: later passes still live in separate physical slot groups (capture
slots 6-9 / 10-13 / 14-17), each paying its own capture accounting. In per-slot
accounting R1 measures 1.961 vs R0 1.794 b/v capture-wide - the scheme is only a
quality win until the delta planes ALIAS the anchor footprint.

## 2. Bit accounting primitives (harness-frozen formulas)

Per chunk of C rows, D=256 channels, K+V planes (from the bits-account emitter
in tests/test-kvq-fidelity.cpp, validated against every phase-2 cell):

```
payload  = (bits_k + bits_v) / 2                    b/v
V-gain   = 16 / (2*D)      = 0.03125 @ D=256        b/v
table    = 2*(D^2*8 + 3*D*32 + D*8) / (2*C*D)
         = 0.2627 @ D=256, C=8192                   b/v  (K table + V table)
total    = payload + V-gain + table
```

Measured/derived per-plane costs (avg_bits on the C2 grid; the harness reports
bits-capacity per group, these are those numbers):

| plane kind                  | payload | V-gain | table | total  |
|-----------------------------|---------|--------|-------|--------|
| anchor K2V1 (pass 0)        | 1.500   | 0.031  | 0.263 | 1.794  |
| full-row K2V1 copy (today)  | 1.500   | 0.031  | 0.263 | 1.794  |
| delta 2b K + 2b V (R1/R2)   | 2.000   | 0.031  | 0.263 | 2.294  |
| delta 1b K + 2b V (R3)      | 1.500   | 0.031  | 0.263 | 1.794  |
| delta 1b K + 1b V (G3)      | 1.000   | 0.031  | 0.263 | 1.294  |
| delta, anchor-table reuse, 2b/2b | 2.000 | 0.031 | 0.000 | 2.031 |
| delta, anchor-table reuse, 1b/2b | 1.500 | 0.031 | 0.000 | 1.531 |
| delta, anchor-table reuse, 1b/1b | 1.000 | 0.031 | 0.000 | 1.031 |

Read honestly: with per-delta tables (what phase 2/3 cells actually measure), the
R3 configuration's T=3 sum equals K2V1-everywhere (5.382) - a pure QUALITY win at
equal bits, zero capacity cut. R1 costs MORE than copies. The capacity cut only
appears in two places:

1. Thin deltas (1b/1b - the G3 cell): 1.294 or 1.031 per later plane.
2. Table amortization (option B, section 4.3): the 0.263 table tax is paid once
   per chunk per plane today; a delta plane that reuses its anchor's fitted
   basis pays nothing.

Against the tier that a depth-passing ship actually needs (V-exact 16 b/v or
q8 8 b/v per pass, Option-B math from #61), any of these is 4-10x cheaper.
The honest headline is therefore: residual coding is the mechanism that lets
later passes live at ~1-1.8 b/v while the band at ship DEPTH (>= 0.9762) is the
one K2V1 full copies miss (F1 at 128K: 0.9717). Phase-3 cells decide whether
that survives depth.

## 3. Aliasing semantics (what "reuse the anchor footprint" means)

Three separable levels; a real store wants all three, the sim proved level 3:

- L1 addressing alias: the store exposes ONE physical slot group per attention
  layer instead of T. Pass p's row at position i is not a row in slot-group p;
  it is the tuple (anchor_row i, delta_rows 1..p at i). The cache's visible row
  count and slot map stay at 1 group; pass selection is a kernel-side index.
- L2 page co-residency: within a C2 chunk page, delta sub-planes live beside the
  anchor's codes in the SAME pinned buffer, addressed by the same (chunk, row)
  index. No separate chunk pages, no separate eviction unit: a page is
  resident/evicted as one unit, anchor + all its deltas (section 5).
- L3 reconstruction alias (proven in phase 2): decode forms row_hat(p) =
  dequant(anchor) + dequant(delta_p) in f16; the decoder never holds the exact
  pass-0 row, so encoder and decoder agree bit-for-bit. The sim codes exactly
  this; it is the correctness anchor for any store implementation.

## 4. Store layout change (design for a future impl leaf)

### 4.1 Page format (extends C2, no new GGML op)

```
chunk page (one attention layer-group, C rows):
  anchor (pass 0), unchanged C2:
    q8_0 rows [G][C][K,V]   (fit-time mirror; dropped at publish)
    kc [G][C][nwk(2)]       vc [G][C][nwv(1)]      tab [2G][tab_slot]
  delta planes p = 1..T-1 (NEW, appended to the same pinned buffer):
    dkc[p][G][C][nwk(bk')]  dvc[p][G][C][nwv(bv')]
    dtab option A: per-plane tab[p][2G][tab_slot]   (measured cost, 0.263)
    dtab option B: none - reuse the anchor tab rows (0.000, needs re-fit test)
```

C2 bit-packing is width-agnostic (row bits = D x bits), so nwk/nwv shrink with
the delta grid: 1b -> 8 words (32 B), 2b -> 16 words (64 B) at D=256. The packed
row / table byte layout of the anchor is byte-for-byte unchanged, so tier-1
unpack paths, the CPU oracle, and 02a/02b fine kernels keep working on the
anchor untouched.

Shaping interaction (phase-3 harness gate: bms/rht are barred with resid coding
because the delta is taken in the stored basis and bms/rht transform the rows
first): sink-exact and window-exact rows are row bypasses, not basis
transforms - a real store applies them per sub-plane (an exact row has no
delta). The residual scheme therefore stacks with the sink/window half of the
shaping stack (measured: G4 0.9759 vs G6 0.9735 - the residual delta is
preserved under shaping), and the bms half would need a phase-4 codec question
(delta in the BMS-shifted basis), not a layout change.

### 4.2 Cache surface

- One slot per looped attention layer x head-group replaces T slots: slot map
  for the core span collapses from {6-9, 10-13, 14-17} to {6-9} + in-page delta
  appendices. On the attention KV axis the looped core planes are half of all
  plane-visits per token at T=3 (24 of 48: 8 looped planes x 3 passes vs 16
  single-pass planes x 1), so the residual scheme attacks ~50% of the total
  attention KV bytes, cutting that half from the Option-B-class ~8-16 b/v per
  pass to ~1.0-1.8 b/v per pass. What remains above the scheme is the
  single-pass-plane mix, reported per run by the harness
  bits-capacity line (single-pass layers(0-5,18-23)); the whole-cache GB number
  must be recomputed from that line plus the ship tier, not from this doc.
- seq_rm per-pass slot lifecycle (original leaf-3 question) DISSOLVES: removal
  of a position range is one row-range removal on the page; every sub-plane of
  the page shares the row index space, so there is nothing to reconcile across
  T physical slots. Defrag/compaction moves pages, not (slot, pass) pairs.
- rs_rollback interaction: rollback truncates to a position; with aliasing the
  page keeps a single n_rows counter (already true in the C2 page model) and
  truncation is a counter decrement - deltas truncate with their anchor by
  construction. The hazard class (a delta whose anchor was truncated away) is
  structurally impossible under L1/L2 addressing because deltas are not
  independently addressable.

### 4.3 Decode path (the engine cost of aliasing)

Attention fine-kernel reads for pass p > 0 fetch TWO packed rows per component
(anchor + delta_p) and add before the C2 unpack. That is +1 code-word fetch per
row on the packed-KV read path (bandwidth ~1.5-2x on the K/V code traffic for
later passes; anchor-only reads for pass 0 unchanged). No new ops; unpack is
already a table-driven bit-slice. CPU reference does the same today in the sim.

Option B (anchor-table reuse for deltas) requires the delta fit to be
re-measured against a FIXED anchor grid instead of its own C2 fit; if the delta
distribution fits inside the anchor's step/inv basis to within the flip budget,
the 0.263 table tax per delta plane collapses and thin deltas reach 1.031 b/v.
This is a phase-4 measurement, not a phase-3 claim.

Phase-4 measurement (32K, harness --resid-tab, /Users/caimlas/kvq-audit/
loopres-phase4.md): STRICT reuse (anchor widths, zero new table bits) is
rejected - the anchor's water-filling widths mis-size the rotated delta rows
(top-1 0.9568, below the 0.97 absolute floor, and WORSE bits than the basis-
reuse variant because payload rides the anchor allocation). The usable option
is anchor-BASIS reuse with bits/step refit at the delta's own avg_bits: later
planes land at 1.0361 b/v (the 1.031 row + a 0.005 refit-rows charge), T=3 sum
3.8662 vs 4.3818 with per-plane tables. So the doc's 1.031 row becomes 1.036
and the table is amended below.

The bms-basis delta question (phase-3 gate) resolved the same way: with resid
coding the anchor's per-block offsets are shared by the later planes and cancel
in the difference, so they are stored once anchor-side (BMS cost halves for the
looped group) and the G4-shape cell clears the F2-32K bar strictly (0.9813/612
vs 0.9803/647); the 128K replay decides the ship claim.

### 4.4 Gating on #89 (why no impl leaf ships from this doc yet)

- If #89 kills or defers the tier-2 host path (sync-staging / prefetch-inert
  findings), the alias page lands in the TIER-1 VRAM-packed store first (03):
  same page format, no H2D interaction, and the capacity win still applies to
  the 116 GB ceiling story. Impl leaf then attaches to 03's publish path.
- If #89 rehabilitates tier-2, the page rides 04's pinned-pool layout and the
  prefetch gather must fetch whole pages (anchor + deltas) - one extra sub-array
  per page, no new transfer kinds.
- Either way the attention-kernel double-read (4.3) is 02a/02b territory and is
  the only code change outside the store; scope it as its own leaf, not a
  bolt-on, so #9's t/s envelope can A/B it (the double-read costs decode
  bandwidth exactly where #9 says the floor already binds).

## 5. What this layout buys, in one table (T=3, looped core planes)

| scheme                            | sum b/v | avg b/v | band status        |
|-----------------------------------|---------|---------|--------------------|
| T full copies K2V1 (today, sim)   | 5.382   | 1.794   | FAILS at 128K (F1 0.9717) |
| Option-B tier (K2 + V-q8 x 3)     | ~30-54  | 8-18    | passes, that is the point |
| R3 alias, per-plane tables        | 5.382   | 1.794   | phase-3 cells decide |
| G3 alias (1b/1b deltas), tables   | 4.382   | 1.461   | phase-3 cells decide |
| G3 alias + anchor-table reuse     | 3.856   | 1.285   | phase-4 candidate  |
| R3 alias + anchor-table reuse     | 4.856   | 1.619   | phase-4 candidate  |

Phase-4 amendment (32K measured): anchor-table reuse ships as anchor-BASIS
reuse with refit widths (0.005 b/v charge), so the reuse rows read 3.8662/1.2887
(measured, P4T1 cell) - and the strict anchor-widths reading of the option is
rejected (0.9568 top-1, below the floor). The bms-basis delta composes with no
per-pass offset bits; the G4-shape bms cell measured 5.4106/1.8035 at 32K
strict-clearing the F2-32K bar (0.9813/612).

Bandwidth to Option-B-class fidelity at depth: 6-12x cheaper per looped plane if
and only if the phase-3 depth cells hold. That is the flagship capacity-axis
claim of #68; everything above is design, the cells are the evidence.

## 6. Phase-4 acceptance criteria (pre-registered here)

1. Real store integration behind a --kvq-loopres flag, kill switch to today's
   per-pass-slot behavior, default OFF.
2. Byte-for-byte: the alias store's reconstructed pass-p rows must equal the
   sim's anchor_hat + delta_hat rows at the same tables (CPU oracle test).
3. Band re-run at ship depth on the engine path (not sim): top-1 >= 0.9762-class
   at 128K, flips under the F2 budget (3124 at 131072 positions).
4. Decode t/s A/B vs the same tier without aliasing: the double-read must not
   push the attention pass below the #9 envelope; if it does, ship L1/L2 for the
   capacity story only (VRAM headroom), keep the per-slot quality tier.
5. rs_rollback + ctx-clear + seq_rm unit cells on the new page format
   (04's test-kvq-store pattern extended to sub-planes).
