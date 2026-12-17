# f16-tile e2e cell: VOID - tile write rides the wrong path (2026-12-13)

## Result
Tile arm + packed arm both completed at 33024 ctx on R9700 (build with
KVQ_HIP_F16_TILES_PROVEN compiled in - verified the WMMA kernel is in
libggml-hip.so). Teardown: tile_rows=0 tile_stale=0, pf_placed=0 - THE TILE
PATH NEVER EXECUTED. Output coherent both arms; 6.5 t/s tile arm = packed
identical (VOID, not a measurement).

## Root cause
The lane wired the tile write to the PREFETCH worker job
(store.cpp:390 `if (st.tk16_all && !l->fetch.empty())`). The resident rows
the WMMA scan reads are filled by the JOIN/publish mirror write
(write_mirror), not by prefetch. And the prefetch never placed this run
(residency stats: pf_placed=0, chunks_fit=1) - consistent with CA-63: the
trigger arms only at graph rebuild, and decode graphs are reused, so the
trigger never fires past publish in a single-request run.

So: no placed prefetch -> no worker job -> no tile write -> tk16/tv16 all
zeros -> the WMMA scan would read garbage (correctly avoided by the ridx
liveness gate) -> packed scan runs. The system degraded exactly as designed
(G9 rule) - the wiring target was wrong, not the safety logic.

## Fix (round 3b, small)
Move the tile write from the prefetch worker job to the JOIN/publish path:
after write_mirror(*l) in the JOIN copy callback (where published rows land
in the ring), write the f16 tiles for the rows that just became resident
(the mirror rows are already hot there). Scope: the resident set + recently
published rows - exactly the CA-67 design. Estimated: ~40 lines, one file.
Then re-run this cell: expect tile_rows>0 after first publish and a
Generation t/s delta.

## Evidence
- cells-e2e-tiles/tile-arm.log (R9700): pf_placed=0, tile_rows=0, EXIT=0,
  coherent 6.5 t/s - VOID as a tile measurement.
- Code anchors: store.cpp:390 (wrong gate), write_mirror call in JOIN
  callback (right place), CA-63/CA-67 for the trigger arming notes.
