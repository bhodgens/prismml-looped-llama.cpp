# sealkv-fold leaf 00: K2V1 codec shaping in the fidelity sim (issue #27)

Branch: plan/sealkv (worktree .hermes/worktrees/sealkv), forked from plan/kvq
@ 3540d9f96 (CA-38, code tree complete). CPU codec + sim harness only: no
store/graph/kernel changes. Handover to plan/kvq is a cherry-pick decision by
the owner after the 128K ruling; this branch is the transport.

## Scope (issue #27 items 1-3 + #26 item 2 accounting)

1. RHT (randomized Hadamard) on the coded basis, codec-side in the sim:
   the fit encodes rows through R = H D_s (fresh deterministic signs per sim,
   independent of the prism.hadamard basis the keys already carry), the metric
   is transported M' = R M R^T, and the decode rotates back before the pass-2
   rewrite. No graph change: attention still runs on the stored basis.
2. BMS (block-mean subtraction): per-channel mean over completed --bms N row
   blocks, quantized once per block as one bf16 scale + D x 4-bit offset codes
   (kvq_bms_block), subtracted before the per-chunk codec fit. The decoder adds
   back the DEQUANTIZED mean, so encoder and decoder agree bit-for-bit.
3. Sink/window-exact rows: --sink-exact keeps the first --sinks rows of chunk 0
   (position sinks) uncoded; --window W leaves the last W rows of every other
   chunk uncoded. Uncoded rows stay exact f16 in g_cap, so the pass-2 rewrite
   writes originals back there for free - ship semantics.
4. Effective bits/value incl. metadata (feeds issue #26 item 2): payload codes,
   V f16 gains, BMS blocks, and per-chunk table blobs (pack_table layout:
   i8 inv + 3 f32 aux rows + bits, K and V) are summed per fit and printed.

## Harness mechanics added

- `--replay --loadcap cap.bin`: fit-only replay over a frozen pass-1 capture
  (rows + query-Gram + layer map, chunk-checked at load). Roundtrip frob +
  bits table, no model, no pass 2. This is the cheap A/B axis for shaping.
- `--savecap` on a sim run freezes the capture for replays.
- `--sim --loadcap cap.bin --pass1 ref.ndjson`: pass 2 only over a loaded
  capture. The differing-dump proof compares against --pass1 (the pass-1 dump
  the capture was taken with). Pass-1 dump of an exact-cache run IS the f16ref
  dump for compare purposes (same seed 42 stream, nothing rewritten).
- `--v-writeback 0` reproduces the frozen C5b protocol: the pre-fix harness
  computed the V reconstruction but never stored it, so pass 2 attended exact
  V. Shaping cells default to 1 (V actually coded); the legacy-mode table
  keeps the K-only shaping delta separable.

## Vacuity discipline

Every claim below is backed by the two permanent gates (rows-differ at fit
time via k0f byte compare; pass-2 dump differs from pass-1) plus a roundtrip
frob A/B at the frozen capture before the whole-model cell. KLD deltas < 1e-4
with unchanged flip anatomy are reported as noise, not wins. No band PASS /
FAIL is declared here; the owner ruling on the frozen C5b bars is pending the
128K cells (c5b-evidence.md section 5).

## Cells and findings

Measured tables live in 01-results.md. Headline findings:

- The C5b cell coded K only (V rows were reconstructed but never written into
  the capture; pass 2 read exact V). Discovered while wiring the V shaping
  path; recorded as a harness finding, not a band correction - the ruling
  inputs stay valid, they just describe K2-only behavior.
- OQ1 (whitening near-identity on rotated keys, 00T finding) stands: a fresh
  RHT changes the roundtrip frob only via the outlier-spreading term; measured
  deltas in 01-results.md.
