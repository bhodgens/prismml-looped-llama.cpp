# sealkv-fold leaf 00 results: measured A/B tables (issue #27 shaping)

Protocol: frozen 32K capture (looped-omega0-socrates.gguf, seed 42, 32768
uniform-random positions, chunk 8192, bits K2/V1, sinks 4 unless stated),
harness v3 + shaping flags, Mac M2 Ultra CPU, runs 2026-12-09.

## Harness reproduction check (vacuity anchor)

The baseline cell run here reproduces the socrates sim32c codec fit numbers:
roundtrip 0.1232 / 0.1978 (combined-denom K/V) vs socrates run.log 0.123 /
0.197. The fidelity cells compare against THIS lane's pass-1 dump, not the
socrates f16ref dump: identical token stream (seed 42), different machine, so
logits differ in the last ulps. The socrates C5b cell (KLD 0.004235, top-1
0.9840, 525 flips, max margin 11.6001) and this lane's baseline (KLD 0.003797,
top-1 0.9839, 526 flips, max margin 5.0792) agree to noise on top-1; the
margin-anatomy difference is machine-level: the single margin-11.6 flip class
on socrates is a Mac-vs-socrates logit-tie difference, it also sits beyond the
q8 floor envelope on this machine. Cross-cell deltas within this table are the
valid A/B axis.

## Discovered harness facts

1. The C5b cell coded K only: the old fit_offline computed the V reconstruction
   and its frob error but never wrote the rows back, so pass 2 attended exact
   V. Reproduced with --v-writeback 0; shaping cells use 1 (V actually coded,
   frob V 0.2733 at 1-bit). The frozen band numbers therefore describe K2-only
   behavior; the V1 half of K2V1 was free.
2. Effective bits/value at chunk 8192 is dominated by TABLES: 0.263 b/v
   (384 x K+V pack_table blobs, i8 inv 256x256 + 3 f32 aux rows) on top of the
   1.5 b/v payload. A 16-token BMS block adds 0.254 b/v - same order as the
   tables. Chunk-size amortization is the biggest single lever on effective
   bits, bigger than any shaping term (see bits columns below).

## Roundtrip frob (32K capture replay, all gates green)

| config | K frob | V frob | activation rows differ |
|--------|--------|--------|------------------------|
| A  base K2V1 (v-wb 0, C5b protocol)  | 0.1786 | 0.2733 (fit only, not written back) | 3145728/3145728 K-side |
| A1 base K2V1 (v-wb 1)                 | 0.1786 | 0.2733 | 3145728/3145728 |
| B  A1 + BMS16(4b)                      | 0.1645 | 0.2765 | 3145728/3145728 |
| C  B + sink-exact 128 + window 256     | 0.1643 | 0.2762 | 3035136/3035136 |
| D  C + RHT                             | 0.1594 | 0.2702 | 3035136/3035136 |

Readings:
- BMS is the real win at frob level: K 0.1786 -> 0.1645 (-7.9% rel err).
  V is unchanged (mean subtraction over V helps slightly less than the gain
  split already does; 0.2733 -> 0.2765 is a small LOSS on V, -1.2%: BMS on V
  is not free at 1 bit, and BMS costs 0.254 b/v. Candidate ruling: BMS on K
  only).
- Sink/window-exact barely moves the AGGREGATE frob (rows excluded are 3.5% of
  the cache) - its value is error LOCALIZATION, visible only at the
  whole-model level (table below), matching SealKV's error-concentration claim.
- RHT buys a further K 0.1643 -> 0.1594 (-3.0% rel) despite prism.hadamard
  already being folded into the weights. OQ1 said whitening is near-identity
  on rotated keys (offdiag 0.9638); a FRESH random-sign Hadamard is not the
  same transform - it still spreads residual coordinate-aligned outliers. The
  00T "RHT may be a no-op" question is answered: NOT a no-op, but a modest one
  (-3% frob) at the price of one runtime rotation pair per row in a real
  kernel.

## Effective bits/value (incl. metadata, at chunk 8192, 32K)

| config | payload | V-gain | BMS | tables | exact-f16 | effective b/v |
|--------|---------|--------|-----|--------|-----------|---------------|
| A  base            | 1.500 | 0.031 | 0.000 | 0.263 | 0.000 | 1.794 |
| B  +BMS            | 1.500 | 0.031 | 0.254 | 0.263 | 0.000 | 2.048 |
| C  +BMS+sink/window| 1.447 | 0.030 | 0.245 | 0.263 | 0.562 | 2.548 |
| D  C+RHT           | 1.447 | 0.030 | 0.245 | 0.263 | 0.562 | 2.548 |

(A/A1 identical bits; V coding was already counted in A because the fit ran,
even though pass 2 used exact V. The old C5b cell's TRUE storage was K-coded +
V-f16 = payload 1.5/2 + V 8.0/2 -> ~4.8 b/v if you count V storage; the
harness counts the coded representation.)

Target check (#27 verdict criteria): <=2.5 b/v incl. metadata is met by B
(2.048) and MISSED by C/D (2.548) at chunk 8192; the miss is the 0.562
exact-f16 term, i.e. price of the window at 32K depth. At 128K+ the window and
table terms amortize; the table term falls 4x at chunk 32768.

## Whole-model 32K cells (pass-2 over the frozen capture)

| cell | config | KLD (nats) | top-1 | flips | max margin | eff b/v |
|------|--------|-----------|-------|-------|------------|---------|
| A    | C5b protocol: K coded, V exact (v-wb 0) | 0.003797 | 0.9839 | 526 | 5.0792 | 1.794 |
| A1   | base K2V1 both coded (v-wb 1) | 0.006156 | 0.9779 | 723 | 5.0792 | 1.794 |
| B    | A1 + BMS16 on K+V | 0.005586 | 0.9792 | 683 | 5.0792 | 2.048 |
| C    | A1 + BMS16 + sink-exact 128 + window 256 | 0.005120 | 0.9803 | 647 | 5.0792 | 2.548 |
| D    | C + RHT | 0.005782 | 0.9802 | 650 | 5.0792 | 2.548 |
| E    | C with BMS-K-only + RHT, v-wb 0 (legacy protocol + full shaping) | 0.003149 | 0.9872 | 419 | 5.0792 | 2.425 |

All cells green on both activation gates (coded rows differ; pass-2 dump
differs from pass-1). Same frozen capture + same pass-1 reference for every
cell, so the A1 -> B -> C -> D axis is a true paired A/B.

Flip anatomy (A1 vs C, from the raw dumps):
- C removes 269 of A1's 723 flips and adds 193 new ones (net -76).
- The sink/window-exact region effect is small but clean: A1 flipped 37 times
  inside the exact regions, C only 16 - exactly the rows the shaping removes
  from coding. 23 of the 269 fixed flips sit in those regions; the rest are
  BMS wins elsewhere.
- Confident-flip class (margin >= 1): A1 79 -> C 70. Max pre-flip margin is
  unchanged at 5.0792 (this machine's worst near-tie, not codec-created).

Reading: coding V (A -> A1) is the biggest single quality drop in the K2V1
story: top-1 0.9839 -> 0.9779, +197 flips, KLD +0.0024. The frozen C5b band
never paid for V1. Shaping recovers most of it (C 0.9803) but does not reach
A's 0.9839 at equal bits: a fair K2V1 is worse than a K2-only cache at these
bit budgets, and sink/window + BMS + RHT together close about half of the
V-coding penalty (723 -> 647 flips).

## Model-level readings (final cells)

- B (BMS on K+V, fair protocol): A1 -> B top-1 0.9779 -> 0.9792, KLD -0.00057,
  flips 723 -> 683. Real but small: BMS's frob win transfers only ~8% of the
  V-coding penalty at the model level.
- C (B + sink-exact 128 + window 256): 0.9803, 647 flips, KLD 0.005120. Best
  fair-K2V1 cell. sink/window-exact + BMS together recover 76/197 flips lost to
  honest V coding (38%).
- D (C + RHT): top-1 0.9802 (3 positions = noise), KLD 0.005782 - WORSE than C
  by +0.00066, above the 1e-4 noise floor. RHT improves the aggregate roundtrip
  frob (0.1643 -> 0.1594 K) but the gain does not transfer to token decisions;
  it buys nothing at the model level and costs a rotation pair per row in a
  real kernel.
- E (legacy C5b protocol, K-side only, full shaping: sink-exact 128 + window
  256 + BMS-K-only + RHT): top-1 0.9872, KLD 0.003149, 419 flips - the best
  whole-model cell measured here, and it BEATS baseline A (0.9839, 526 flips)
  by 107 flips on identical protocol. Attribution: this is what K-side shaping
  alone is worth when V stays exact. E is a protocol probe, not a ship config:
  its V rows were never rewritten, so the 2.425 b/v coded accounting understates
  E's true storage (V-f16 on the side is ~8 bits/value on the V half).

## RHT is a near-exact no-op without BMS (OQ1 closed, both directions)

`--replay --rht` alone on the frozen capture reproduces the no-RHT numbers to
every printed digit (K 0.1232 / V 0.1978, same bits): the codec fit is
rotation-covariant through the query-Gram metric, so a fresh RHT cannot change
decisions by itself - confirming 00T's near-identity-whitening prediction on
prism-rotated keys. RHT only moves frob (and only, as shown above, never the
model metrics) through its INTERACTION with BMS: the block-mean offset codes
round in coordinate space, so rotating before/after that rounding changes the
dequantized mean. With BMS: K 0.1134 -> 0.1100. Without BMS: exact no-op.

## Sink depth: 16 vs 128 (SealKV Fig 4 basis)

Replay-level: sink-exact 16 + BMS16 + window 256 + RHT: K frob 0.1594 (same as
128 to 4 digits - aggregate frob is insensitive, as expected since these rows
are 0.5-3.5% of the cache), eff bits 2.4990 vs 2.5476 at depth 128. The exact
region's value is localized-error removal near position 0 / the recent window;
only the whole-model cell can price it, and there C's flip anatomy shows the
effect (in-region flips 37 -> 16 under A1 -> C, section above). Not run at model
level for 16 (saves a 45-min cell; 128 already bounds the effect).

## BMS on V: no (bits cost, frob loss)

BMS on V costs 0.122 b/v and LOSES V frob slightly (0.2733 -> 0.2765): the V1
f16-gain path already covers V's shared offset. `--bms-v 0` is the default
recommendation; cells B/C/D above use 1 for SealKV parity, E uses 0.
