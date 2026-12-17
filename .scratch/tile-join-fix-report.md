# kvq f16-tile write moved to the JOIN/publish path (CA-63 fix) - report

Branch: fix/kvq-tile-join @ 352f09ae3 (from looped-qwen35 @ 3e08aa386). Not pushed.
Note: the working tree carried two commits on top of fb4a28252 (3e08aa386 N%16 gate,
2695c5bc4/01ea7adab textual-include fixups) - the branch starts from the tip, not fb4a28252.

## Root cause (confirms the task brief)

The f16 pre-decode tile write (issue #67 round 3, 19ecb31a5) was wired into the
prefetch worker's mirror-write block (src/llama-kvq-store.cpp:390,
`if (st.tk16_all && !l->fetch.empty())`). The resident rows the WMMA scan reads
come from the ring cells (filled by the graph's cpy nodes + publish), not from
prefetch; and the prefetch trigger arms only at graph rebuild, so past the first
publish of a single-request run it never places (pf_placed=0) - tile_rows=0, the
tiles were never written.

## What moved where (file:line, fix/kvq-tile-join)

1. REMOVED the prefetch-path tile write: the `if (st.tk16_all && !l->fetch.empty())`
   block after `st.write_mirror(*l)` in the worker loop is deleted
   (src/llama-kvq-store.cpp, worker lambda, was :386-397). Removed, not kept:
   dead when prefetch never places, and it decoded from a mirror that (in ring
   mode, the only shipped mode) is never refreshed with the resident rows.
2. ADDED `refresh_tiles_from_ring(seq, p0, p1)` (src/llama-kvq-store.cpp:1177-1207,
   decl llama-kvq-store.h:964-966): for each position in [p0, p1) - memcpy the
   q8_0 K/V row from the pinned ring cells into the layer's mirror slots (slot =
   p for sinks, LRU-linear over the evictable slots otherwise), then decode the
   pair into the tk16/tv16 tiles via the new shared `kvq_test_write_tile_row_pair`
   (llama-kvq-store.h:158-171; write_tile_rows now calls it too - one write path,
   no drift). stat_tile_rows increments here and in write_tile_rows.
3. WIRED the ring-mode KIND_JOIN branch (src/llama-kvq-store.cpp:1735-1765):
   - first join of the residency epoch (`layer_seq::tiles_ok == false`, re-armed
     in reset_resident at :1088): write_tile_rows of the sinks (slots [0, n_sink));
   - layer 0's join every ubatch: refresh_tiles_from_ring(n_sink,
     min(ub_hi[0], n_sink + cap)) - the rows that just became tail/resident;
   - re-issue issue_base when l.own && l.base_rec so the device tile copy
     carries the freshly decoded rows.
4. Counter: stat_tile_rows already printed in the teardown residency line
   (:763-766, `tile_rows=%lld tile_stale=%lld`) - now fed by the JOIN-path writes,
   so tile_rows > 0 after the first join proves activation.

## Test proof (Mac CPU build .scratch/build-merge)

- cmake --build .scratch/build-merge -j 10 -> [100%] Built target llama-app, 0 errors.
- ctest -R kvq: `100% tests passed out of 8` (all green, incl. test-kvq-f16tiles).
- tests/test-kvq-f16tiles.cpp, new cell T20b (publish-join write path,
  kvq_test_write_tile_row_pair over a [G][cap_tot] K-then-V mirror):
  `join-path mismatches: 0/8208 cells (K 0, V 0, gains 0)`. Existing prefetch-path
  cell T20 kept: `mismatches: K 0/2048, V 0/2048, gains 0/8`. T21 nmse 0.000e+00,
  T22 bitwise 1, `OK`.

## e2e GPU cell (NOT run, recipe)

R9700 (gfx1201), T=1, 14063-token prompt, --kvq, -c 33024, -v, binary built with
KVQ_HIP_F16_TILES_PROVEN defined. Expect in the log: `kvq: store enabled`,
`published N chunk(s)` (publish fit at the 8192-row boundary), then after the
first JOIN (first decode graph past the publish) `tile_rows` climbing in the
teardown line (`residency stats: ... tile_rows=<N> tile_stale=...`, N > 0),
pf_placed likely still 0 (CA-63 - the JOIN path must not depend on it), then
WMMA activation proof: the resident scan swap line / tile-path timing once the
gate is flipped (grep for the tile-path markers under -v).

## Discovered issues

1. The tile tensors are ONE shared buffer indexed by l.li only; my JOIN write
   runs on layer 0's join and writes the shared slices - correct for the ship
   S=1, all-kvq-layers-same-geometry config, but a per-layer-geometry build
   would need per-layer refresh.
2. refresh_tiles_from_ring writes ring rows into mirror slots at a
   position-derived slot (sinks first, then (p - n_sink) % cap). Prefetch's
   placement (plan/assign) uses LRU stamps; in ring mode today prefetch never
   reaches the mirror (join undoes the plan), so the two slot orders cannot
   disagree now - if ring-mode scatter (leaf 05) lands, this slot mapping must
   be reconciled with assign().
3. T20's tk fixture only allocated ONE [D, cap16] tile but the test (and the
   store) writes the V rows at tk16 + cap16*D - i.e. past that buffer end
   (heap corruption; it self-healed under most allocators, and the checks
   passed because K/V cell reads only touched rows [0, C)). Fixed: tk now
   spans 2*D*cap16 words (both tiles), matching the store's single
   [D, cap16(+V rows), G, n_lay] allocation. Note the V-row writes are legal in
   the store: tk16_all is [D, cap16, G, n_layers] with cap16 = cap_tot + 1 and
   the V gain row at tile row cap16, all inside one allocation.
4. The non-ring KIND_JOIN branch (vendor-shape residency, "unreachable in the
   CA-29 wiring") still has no tile write - left as the 05 target, unchanged.
5. Two pre-existing commits sit between fb4a28252 and the branch point
   (2695c5bc4, 01ea7adab, 3e08aa386 - the textual-include + N%16 gate chain);
   the fix branch includes them. Nothing pushed; no GitHub writes.
