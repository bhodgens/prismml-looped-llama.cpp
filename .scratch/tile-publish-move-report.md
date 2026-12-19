# kvq f16-tile decode moved to the publish path (CA-63 round 2) - report

Date: 2026-12-13. Branch `looped-qwen35` @ 0bc9e91cf, changes UNCOMMITTED in the
primary checkout /Users/caimlas/git/prismml-looped-llama.cpp for parent review.
ASCII only, comments 1-2 lines STE. No GitHub writes, nothing pushed.

## Root cause (recap, .scratch/tile-dbg3-correction.md)

The sched JOIN copy callback fired exactly ONCE in a 126K-token prefill: it only
runs when the scheduler SPLITS the graph at the trigger tensor, which depends on
the split layout, not on data flow. A tile writer living in that callback is
unreliable by construction.

## What moved (file:line)

1. NEW shared helper `kvq_test_publish_tile_rows` (src/llama-kvq-store.h:171-195,
   static inline): decodes the covered window of one page rows section
   ([G][C][2*ROW], q8_0 K then V) into the tile slots the resident scan reads -
   slot = p below the sinks, ring order (p - n_sink) % cap above - via the SAME
   `kvq_test_write_tile_row_pair` the JOIN refresh and the CPU tests use (one
   write path, no drift).
2. PUBLISH WIRE (deterministic trigger): in `publish_fit_range`
   (src/llama-kvq-store.cpp:2127-2150), after each page's fit units and before
   the device upload loop: for every layer, decode the page's covered rows
   (positions [(pub_c0+ci)*n_crow, ...) clamped to [n_sink, n_sink + cap)) plus
   the sink slots (page 0, rows 0..n_sink) into the layer's tk16/tv16 slices.
   The decode rides data flow - the fit pass touches every row anyway, so rows
   are decoded ONCE at publish instead of per-token scalar decode in the WMMA
   kernel. Counter: `stat_tile_rows +=` here (teardown line already prints it).
   New member `pub_c0` (llama-kvq-store.h:953, set at publish_chunks
   llama-kvq-store.cpp:2053) keeps the chunk -> position base exact.
3. LOG: `kvq: tile refresh [p0, p1): f16 tile rows decoded at publish` in
   `finish_publish` (src/llama-kvq-store.cpp:2176-2178).
4. JOIN DOWNGRADED to refresh-only complement (src/llama-kvq-store.cpp:1739-1757):
   the once-per-epoch sink + ring decode moved out (publish owns it now); the
   block keeps only `refresh_tiles_from_ring(n_sink, min(ub_hi, n_sink + cap))`
   for layer 0 plus the base-upload re-issue. Fires whenever the sched splits at
   the trigger; never the sole writer. `layer_seq::tiles_ok` stays as the JOIN
   refresh marker (re-armed by reset_resident; ll 1088, 1749).

Judgment call (kept, not dropped): the JOIN writes stay. They refresh the TAIL
rows each ubatch just wrote, which publish never touches (publish covers only
whole chunks below the ubatch). Dropping them would leave the newest cap rows
stale between publishes.

## ridx / slot mapping check (runtime consideration)

The WMMA resident scan (ggml/src/ggml-cuda/kvq-attn-wmma.cuh:144-159) reads tile
row = slot (tk16 [D, cap16] row-major; tv16 dim-major), gated by
`ridx[slot] in [0, ncs)`; ridx is uploaded from q.ridx (fill_ridx :1663) where
sinks are pinned (slot = row < n_sink) and the ring-mode rows land at slot
n_sink + (p - n_sink) % cap - the SAME mapping kvq_test_publish_tile_rows uses
(identical formula to refresh_tiles_from_ring :1209). So publish-time tile rows
map to exactly the slots the scan reads for published rows, and the ridx gate
keeps any not-yet-covered slot dead. Sink tiles: reset_resident pins
ridx[slot] = slot for [0, n_sink) (:1118), publish writes those slots from the
page-0 rows section (rows 0..n_sink are the sinks by layout).

## Tests (tests/test-kvq-f16tiles.cpp)

New cell T20c `test_tile_publish_write` (:188-280): writes packed q8_0 rows into
a page rows section (chunk 2, p_page0 = 16, per-block scales, distinct content
per row pair so a mix-up cannot pass), runs the publish decode over the chunk x
resident window, asserts every tile cell equals the decoded page row at the
mapped position (0/4096 mismatches), asserts exact row-pair count (8 = window
[16,20) x G=2), poison-cell accounting (26104 unwritten cells exact - rows
outside the window / resident slots untouched), and a fully-clamped window
writing nothing. Runs through the same static code the store's publish compiles.

## Proof lines (Mac CPU build .scratch/build-merge)

- `cmake --build .scratch/build-merge -j 10` -> `[100%] Built target llama-app`, 0 errors.
- `ctest -R kvq` -> `100% tests passed out of 8` (all green: attn, attn-n16,
  quality-band, codec, f16tiles, fidelity, store, eligibility).
- test-kvq-f16tiles: T20 mismatches K 0/2048 V 0/2048 gains 0/8; T20b join-path
  0/8208; T20c publish-path 0/4096, 8/8 row pairs, poison 26104/26104; T21 nmse
  0.000e+00; T22 bitwise 1; OK.

## Corrected e2e cell (described, NOT run)

R9700 (gfx1201), T=1, 14063-token prompt, `--kvq -c 33024 -v`, binary built
with KVQ_HIP_F16_TILES_PROVEN defined. Expect in the log:
- `kvq: store enabled` + the `kvq f16 tiles:` allocation line;
- one `kvq: published N chunk(s)` line per publish, EACH followed by the new
  `kvq: tile refresh [p0, p1): f16 tile rows decoded at publish` line -
  tile_rows must grow at every publish regardless of whether any JOIN fired
  (the tile-dbg3 failure mode is gone by construction: publish is data-flow,
  not split-dependent);
- teardown residency line `tile_rows=<N> tile_stale=...` with N >= the covered
  rows (>= 8188 per 8192-row publish: n_sink + cap covered chunk rows + sinks);
- tile-vs-packed t/s: two arms, same flags +- the proven gate (or +- tile alloc
  via a no-tile build), same prompt; compare generation t/s and the prefill
  wall time. The tile arm's resident scan (WMMA, f16 loads) vs the packed arm's
  scalar q8_0 decode; the delta on the resident-scan portion is the payoff,
  publish cost rises by the one-time tile decode (~ms per chunk, CPU-side).
- JOIN tile block lines may still appear (tail refresh complement); their
  absence no longer implies dead tiles.

## Discovered issues

1. T21 (V-feed cell) showed nmse 0.8725 in two runs during this session; ~3400
   subsequent A/B runs of the same binaries (clean, thread/malloc-jitter, CPU
   burn) never reproduced it, including 600 runs of the pre-change binary.
   One-off environment anomaly, not reproducible, no code action taken. Flag
   for the parent: if it ever recurs, suspect the host (macOS 26.7) f16
   conversion path under memory pressure before suspecting the cell.
2. The publish tile decode runs on the worker thread under
   LLAMA_KVQ_ASYNC_PUBLISH (it is inside publish_fit_range), writing tk16_all /
   tv16_all host-side data while the decode thread may run issue_base uploads
   of the same buffer. In async mode the pre-existing hazard window widens by
   the tile decode time. The ship config does not set ASYNC_PUBLISH; if it is
   ever enabled, the base upload re-issue ordering needs a review pass.
3. cap16 vs resident window: publish covers at most n_sink + cap positions of
   tile slots, but cap16 = cap_tot + 1 leaves the trash slot (cap_tot) tile row
   permanently zero - fine (ridx gate), noted for whoever touches the layout.
4. The non-ring (vendor-shape residency) KIND_JOIN branch still has no tile
   write - unchanged, still the 05 target.
