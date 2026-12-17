# Tile e2e dbg3: one JOIN fired, then server stuck at wait_ready -> EXIT 134 (2026-12-13)

Build 0bc9e91cf (all fixes in: mode-decode, N%16 gate, LLAMA_LOOPED_PASSES=1 forced).
Log: borg ~/git/kvq-fix-eval-clone/cells-tile-dbg3/dbg3.log (11591 lines).

Observed:
- Exactly ONE 'kvq-dbg: copy hit layer 0 kind 1 ring 1 tk16 1' - the tile block ran
  once (join tile block: layer idx 0, ub_hi 2, tk 1; refresh skipped p0 4 > p1 2).
- Then the CLI's embedded server never became ready: the client thread spent the
  whole run in cli_server::wait_ready -> nanosleep, and the process aborted
  (EXIT=134) inside wait_ready teardown. The llama-server embedded thread shows a
  GPU nanosleep wait. No GGML_ASSERT, no kernel error - the server just never
  finished loading/initializing to ready, or the readiness poll never saw it.

Reading: with LLAMA_LOOPED_PASSES=1 + tiles, the FIRST copy callback ran during
model-load warmup or the first graph (layer 0 kind 1 = KIND_JOIN), enqueued work
on the copy stream, and then the server init deadlocked (likely waiting on a
stream/event our early-callback path left pending - the tile re-issue path adds
an issue_base on backend_cp inside the callback, which the sched's early-copy
phase may not tolerate, or the tile alloc (464.7 MiB) raced the KV allocation).

The one-JOIN-then-stall signature is consistent across dbg2/dbg3: after the first
join tile block, the server stops progressing.

## Next diagnostic step (small)
Run the same cell WITHOUT -v but with GGML_KVQ_PREDECODE_TILES... no. The right
split: same command but WITHOUT --kvq (dense, tiles irrelevant) to prove the
server init is fine on this build; then --kvq WITHOUT tiles is impossible (same
define)... Actually the cleanest split: build without KVQ_HIP_F16_TILES_PROVEN
(define off = tiles off entirely) and run --kvq T=1 - if that also stalls at
wait_ready, the stall is from the looped+kvq server init itself (possibly the
known 'enable: 4096 resident slots, fewer than max_batch x prefetch_n' config +
WIP graph-rebuild interplay), not the tile code. Record which arm stalls.

Note: previous successful cells (pf2/pf3/pf4, tile-arm r2) used -c 33024 on the
SAME binary lineage and reached Generation fine. Differences here: T=1 forced,
-V, and the debug build. dbg2 (T=3, no loop passes) reached Generation fine.
So T=1 + tiles + this build = the stall combo.
