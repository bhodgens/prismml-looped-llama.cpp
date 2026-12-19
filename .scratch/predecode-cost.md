# Pre-decode-at-publish: decode 2-bit codes to f16 tiles at publish - cost at inference

Owner question: "decode 2-bit codes to f16 tiles at publish time - what is the cost at inference time?"
Answer up front: publish-time marginal cost is negligible (tens of ms against a 53.5 s measured
fit); the real bill is memory - full-chunk f16 tiles cost 8.8x the current codes+tables per page
(2.50 GiB across 5 pages) - so the net-positive form is resident-set-only f16 tiles (256 MiB),
not whole-chunk tiles, unless host RAM is free to spend.

## Code constants (src/llama-kvq-store.h / .cpp, ctor line 432-497)

- `ROW = (D/32)*34` = 272 B for D=256 (q8_0 row); `TAB_SLOT = D*D + 3*D*4` = 68608 B
- `nwk = 16` words (K, 2-bit), `nwv_row = 9` words (V, 1-bit + per-row f16 gain word)
- n_crow (chunk_rows) = 8192 (llama-kvq-params.h:22, frozen by 01), n_rows = 33024 -> 5 pages
- Geometry from the actual run (v47-t2.log): D=256, n_head_kv G=4, 16 kvq-registered layer
  slots ("gather on 4 threads, 16 layer slots", log 0.04.471.580), n_sink=4, resident cap=4096.

## Publish-time cost

The fit pass ALREADY dequantizes every published row: `kvq_test_fit_unit`
(llama-kvq-store.h:287-315) reads each of the C=8192 q8_0 rows per (layer, head, K/V) unit
(8192 x 272 B = 2.1 MiB read) and decodes to f32 x[] for the covariance fit (writes 8192x256x4
= 8.0 MiB f32, plus 537M cov MACs per unit). Adding an f16 tile store is one extra 4.0 MiB
write per unit while x[] is already hot:

- f16 tile per unit = 8192 x 256 x 2 B = 4.0 MiB; per page (16 layers x 4 heads x K+V):
  512 MiB. Extra write time at V100 HBM2-class bandwidth: 512 MiB / ~900 GB/s ~= 0.6 ms per
  page; even over a ~25 GB/s pinned-PCIe path it is ~21.5 ms per page.
- Measured whole-page fit costs: 53525 ms per 8192-row page on the V100 (v47-t2.log
  1.39.029.593, 12 fit threads), 84-90 s per chunk on the 3060, ~86-116 s across cells.
  The extra pass is ~0.001-0.04% of the measured fit - invisible.

## Memory bill (where the tiles live)

Current per-page device payload (llama-kvq-store.cpp publish_fit_range uploads, lines
1970-1977): kc 16Lx4Gx8192x16x4 = 32.0 MiB + vc = 18.0 MiB + tab = 8.4 MiB = 58.4 MiB/page;
292 MiB across 5 pages.

- Full-chunk f16 tiles: 512 MiB/page, 2.50 GiB for 5 pages = 8.8x current
  (4096 bits/row vs the published 96.00 bits/row, a 42.7x row-blowup on the coarse tier).
  This defeats the compression the tier exists for; VRAM-hosted it is a non-starter.
- Resident-only tiles (the gh #64 fit uploads + the 4096+4-slot resident set, cap_tot=4101):
  4101 x 256 x 2 B x 2 (K+V) = 4.0 MiB per (layer, head), 16.0 MiB per layer,
  256 MiB across all 16 layers. Constant, not growing with context depth.
  (For scale: the existing pinned host mirror is 2xGxcap_totxROW = 8.5 MiB per layer.)

## Decode-time benefit

The wmma-r2 probe (.scratch/wmma-r2-report.md, borg gfx1201, GPU 96-100% contended):
stable final runs WMMA ~88-90 us vs SIMT ~63-67 us per launch; the report's verdict is the
kernel is FILL-bound, not mma-bound - "each lane decodes 128 packed 2-bit values per tile with
scalar integer work in both paths" and "a 5x port win requires moving the K/V decode OFF the
hot path (pre-decoded f16 fragment tiles ...)". With f16 tiles the per-lane scalar decode
disappears from every attention launch; the probe's fill maps
(element (L,f) = cell 8*(L/16)+f, j = L%16) are already validated at nmse 0.0 and are ready
for exactly this layout.

## Net verdict

- At publish: net-positive trivially - <25 ms extra per page against 53.5-116 s measured fit.
- At inference: net-positive whenever attention launches are decode-bound, which the probe
  says they are (88-90 vs 63-67 us is fill-dominated; removing the fill is what unlocks the
  mma). The benefit applies at every context depth where the packed coarse kernel runs
  (n_coarse > 0, i.e. any prompt past the resident tail) - the deeper the context, the more
  launches per publish cycle, the bigger the win.
- Recommended form: pre-decode ONLY the resident set (256 MiB, fixed) and optionally a
  sliding window of recently-published rows; do NOT tile whole chunks (2.50 GiB, 8.8x the
  current page payload). Whole-chunk tiles are only sane as host-side (pinned, ~25 GB/s
  upload ~= 21.5 ms/page) with device tiles fetched per-publish - a separate decision.
- Caveat: all probe timings were taken on a 95-100% contended GPU (step-9 run); absolute
  us/launch numbers are upper bounds, the fill-bound structure conclusion is stable.
