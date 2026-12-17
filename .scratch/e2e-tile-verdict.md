# kvq f16-tile e2e cell - GO/NO-GO verdict (issue #67, R9700 borg)

## Verdict: NO-GO - tile path never activated; cell is VOID as a tile measurement

The WMMA f16-tile resident scan did NOT execute. Both runs (tile-arm and packed
baseline) ran the identical proven SIMT packed resident scan, so no tile-vs-packed
ratio can be quoted. This is an ACTIVATION failure, not a kernel failure.

## What ran

Original jobd job 167 never started: it sat queued ~30 min behind a backfill guard
that compared its est (5400 s) against unrelated CPU-only build jobs 145/157 on
socrates (job 167 is pinned to borg; no real resource conflict). It was cancelled
and re-submitted as job 176 (tile arm) + 177 (packed baseline, depends_on 176),
both done rc=0 on borg:card0, build 12586 @ 3e08aa386 (build-hip-step9).

Two latent command bugs had to be fixed first, either of which would have killed
167 had it ever been admitted:
- binary path `../../build-hip-step9/...` from cells-e2e-tiles/ resolves to
  /home/caimlas/git/build-hip-step9 (does not exist); the build lives at
  ../build-hip-step9. EXIT=127 in seconds.
- /tmp/gh71-prompt.txt did not exist on borg (it was a socrates /tmp file);
  restored byte-identical (72046 B) via the Mac.

## Activation evidence (tile arm, job 176)

- Present: `enable: kvq f16 tiles: 4102 slot rows + gains per (layer, head),
  464.7 MiB` (store-side tile allocation OK), `kvq: store enabled, tier=host,
  pages=5, pinned=3256 MiB`, `kvq: published 1 chunk(s), n_coarse = 8192 of
  33024 rows, 20056.6 ms (96.00 bits/row)`, EXIT=0, Generation completed
  (6.5 t/s, 64 tokens).
- ABSENT: zero `wmma` / `kvq_attn_wmma` / tile-kernel markers in the whole log;
  teardown stats show `tile_rows=0 tile_stale=0` - the tile consumer never ran.

## Root cause of non-activation (report only, no code touched)

1. `KVQ_HIP_F16_TILES_PROVEN` is a COMPILE-TIME preprocessor gate
   (ggml/src/ggml-cuda/kvq-coarse-sm70.cu:922 and kvq-attn.cuh:36,
   `#if defined(...)`, no getenv). The build-hip-step9 binary was built WITHOUT
   the define: disassembly of the shipped
   `ggml_cuda_kvq_tile_wmma_enabled()` is `xor %eax,%eax; ret` - returns false.
   So the launcher policy always selects `kvq_launcher_simt`
   (`tile_call = kvq_attn_tile_wmma_ready_cc(cc) && src[10] != nullptr` is
   false on both terms).
2. `GGML_KVQ_PREDECODE_TILES` does not exist anywhere in the tree
   (git grep across ggml/src/common: zero hits). It is a no-op env var.
3. The device gate itself would pass: R9700 reports gfx1201 (cc 0x1201) and
   GGML_CUDA_CC_IS_RDNA4 is cc >= 0x1200. Only the compile-time flag blocked it.

Fix belongs to the owner (not applied per protocol): rebuild libggml-hip with
KVQ_HIP_F16_TILES_PROVEN defined at compile time (e.g. -DKVQ_HIP_F16_TILES_PROVEN
on the HIP TU), then re-run this cell WITHOUT either env var.

## Tile vs packed numbers (both effectively packed - included for completeness)

- Generation: tile arm 6.5 t/s vs packed baseline 6.4 t/s = 1.02x. Meaningless
  as a tile ratio: both arms executed the same SIMT packed resident scan; the
  delta is run-to-run noise.
- Publish fit: 20056.6 ms (tile arm) vs 20856.6 ms (packed) for 1 chunk of
  8192 rows; same store path both sides.
- Prompt eval: 284.6 vs 278.9 t/s; task.n_tokens = 14063 confirmed in both.

## Burst check (reasoning_content integrity)

- reasoning_content: 61 streamed deltas, 568 chars in BOTH logs; SHA-256 of the
  concatenated reasoning channel is identical tile vs packed
  (04b7cca982950461... prefix) - bit-exact parity, expected since both ran the
  same kernels greedy (--temp 0).
- Burst gate `We3{4,}`: 0 hits in both logs. The two bare `3{10,}` grep hits are
  timing floats (`predicted_per_token_ms:154.31233333333333`), the known
  false-positive class. CLEAN.

## Discovered issues

1. job 167 command had a wrong binary path (../../ vs ../) and a missing prompt
   file (/tmp/gh71-prompt.txt existed only on socrates) - it would have failed
   EXIT=127 immediately had the scheduler admitted it.
2. The tile gate is compile-time; the step-9 build dir (build-hip-step9) ships
   with the WMMA tile path compiled OFF. No current borg binary can run this
   cell; a rebuild with the define is required before any tile e2e retry.
3. jobd backfill guard blocks a borg-pinned job behind unrelated socrates CPU
   builds on static est estimates (167 stuck ~30 min, 400+ no_fit events).

Logs: borg:~/git/kvq-fix-eval-clone/cells-e2e-tiles/{e2e-tile,e2e-packed-baseline}.log
Jobs: 176 (tile arm), 177 (packed baseline); 167 cancelled unrun.
