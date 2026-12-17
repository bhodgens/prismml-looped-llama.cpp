# TILE-JOIN E2E VOID - ROOT CAUSE: kvq refused at T=3 (missing LLAMA_LOOPED_PASSES=1)

2026-12-13. Build 352f09ae3 (the tile-join fix). Cell cells-tile-join/tj.log.

The tile-join e2e cell (job 190) ran at the DEFAULT loop depth T=3 - the job command
omitted LLAMA_LOOPED_PASSES=1. At T=3 the #78 refusal fires (109 'kvq refused' lines:
'kvq refused, loop passes = 3 (T=1 only until leaf 05)'), which clears kvq.enabled -
so the ENTIRE kvq machinery was off: no packed graph, no join triggers, no tile
writes, tile_rows=0, and the generation ran the plain packed/dense path. The earlier
pf2/pf3/pf4 and tile-arm cells explicitly set LLAMA_LOOPED_PASSES=1 - only the
tile-join cell and dbg2 (job 192) forgot it. dbg2 confirmed at -v: 'looped graph
passes = 3' + 67 'packed path refused' lines.

So the tile-join FIX is still unproven - the cell measured the refusal path, not the
fix. Also caught on the way: an unused-variable HIP -Werror break (f0, left by the
lost r2 edits) and a .get() on a raw pointer in the debug log - both fixed en route
(4e57ad1d6, 4901646eb).

## The corrected e2e cell (rerun)
Same command + `LLAMA_LOOPED_PASSES=1` env var. Expect: 'looped graph passes = 1',
JOIN tile block lines firing, tile_rows > 0 after publish, and the tile-vs-packed
t/s comparison.
