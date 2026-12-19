# kvq f16-tile SIGSEGV fix: pinned-host staging + async device upload

Branch: `fix/kvq-tile-pinned` @ 9954cc837 (local Mac + pushed to borg `kvq-fix-eval`).
Base: looped-qwen35 @ 818c66f86.

## What changed

### 1. Tile allocation split: host staging + device tensors (store.cpp:996-1059, store.h:830-846, 93-98)
- `tk16_all`/`tv16_all` now allocate on `buft_host` (pinned host, `ggml_backend_dev_host_buffer_type`) - written by the CPU decode with plain stores. This removes the SIGSEGV (host store into hipMalloc memory).
- New `tk16_dev`/`tv16_dev` (+ `ctx_tiles_dev`, `buf_tiles_dev`) allocate on `buft` - the only tensors the WMMA kernel ever sees. `layer::tk16/tv16` now point at the device tensors.
- Device buffer zero-cleared (stale tiles stay 0, the ridx gate keeps them dead); host staging is not cleared (every write overwrites).
- Allocation failure at either stage degrades to the packed path (G9) exactly as before.

### 2. Device uploads replace host stores (all three write sites)
- `issue_base` (store.cpp:1286-1294): unchanged pattern - `ggml_backend_tensor_set_async` per-layer slice of tk16/tv16 from staging -> device; now also sets `l.tiles_up = true` (new per-layer flag, store.cpp:169).
- `refresh_tiles_from_ring` (JOIN branch, store.cpp:1774-1790): writes the staging tiles only; the re-issue of the base upload now fires only when `!l.tiles_up`, so the JOIN refresh no longer doubles the upload when issue_base already covered the decodes.
- `publish_fit_range` (store.cpp:2218-2246): the CA-63 publish decode writes staging, then a blocking `ggml_backend_tensor_set` per layer (same blocking style as the kc/vc/tab sets already there) uploads the slice; sets `l.tiles_up`.
- The non-ring sink branch (store.cpp:1826-1836): staging decode + `tensor_set_async` on backend_cp; sets `tiles_up`.
- `reset_base` clears `tiles_up` (store.cpp:1188) - upload coverage re-arms with every residency epoch, so stale-device-after-decode races cannot skip an upload.

### 3. Defect B fixed: WMMA V-stage stride (kvq-attn-wmma.cuh:213)
- `kvq_tile_feed_a<KVQ_D>` -> `kvq_tile_feed_a<a.tv_cap>`: the dim-major tv16 row stride is `cap16`, not D. This is the garbage-V-read fix; LD is now a runtime template argument carried from `tv16->ne[0]` (launch.cuh:1239, already correct).

### 4. Defect A fixed: the pair-write OOB (store.h:149-173)
Verified against the real shapes first: the old code wrote the V mirror at `+cap16*D` and the gain at `[cap16*D + slot]`, both past the per-head slice of `D*cap16` words -> real OOB (clobbered the next head / past tensor end for the last slice).
Fix: one tile per head, nothing leaves the slice:
- tk16 [D, cap16] = K rows [0, cap16) + the V gain words at row `cap16-1` (`kvq_test_write_tile_gain` -> `tk16[(cap16-1)*D + slot]`; cap16 = cap_tot+1 so the gain row exists and slot < cap16 always).
- tv16 [cap16, D] dim-major carries the V rows (unchanged shape, the layout the kernel feeds).
- The kernel gain pointer moved to `tk16 + g*tk_nb2 + (tk_cap-1)*KVQ_D` (kvq-attn-wmma.cuh:144, launch.cuh comment updated).

### 5. Tests (tests/test-kvq-f16tiles.cpp)
- New cell T23 `test_staging_upload_roundtrip`: 2 layers x 2 heads, decodes mirror rows into HOST staging tiles, per-layer blocking `ggml_backend_tensor_set` into separate DEVICE tile tensors, reads the device side back, checks all 16384 cells == the decoded values. On CPU this exercises the real staging+layout+copy logic; on the GPU build the same call is the pinned -> device upload (HIP-only half: staging in host-buffer-type memory, kernel never touches it).
- T20/T20b/T20c/T21 fixtures updated to the new per-head tile layout (gain at row cap16-1; T21's tk fixture doubled to 2*D*cap16 - it was silently OOB-writing the V rows past its own buffer under the old layout, now caught at the right place).
- CPU proof: ctest -R kvq 8/8 green on .scratch/build-merge (Mac), T23 round-trip 0/16384 mismatches, T21 V-feed nmse 0.0, T22 bitwise identity preserved.
- GPU proof cell described in "Borg cell" below.

## Memory accounting
Per registered layer view (S=1 ship config): tk16 = D*cap16*G*2 B, tv16 = cap16*D*G*2 B -> 2 tiles = 2*D*cap16*G*2 B. Total resident tiles = 2 x 2*D*cap16*G*layers: at the ship geometry (D=256, cap16 ~ 2001, G=8, 32 kvq layers) = 2 x ~256.7 MiB = ~513 MiB. Where it lives now: ~256.7 MiB pinned host (staging) + ~256.7 MiB VRAM (kernel mirror). The e2e log line prints the split: `tiles (host staging) X MiB` inside the pinned total and `device Y MiB (incl. tile mirror)` (store.cpp:1082-1085, 1093).

## Borg rebuild + tile cell
- Branch pushed: `git push ssh://caimlas@borg/home/caimlas/git/kvq-fix-eval +fix/kvq-tile-pinned:fix/kvq-tile-pinned` (new branch on borg; looped-qwen35 there untouched = still 818c66f86).
- `kvq-fix-eval-clone` checked out to fix/kvq-tile-pinned @ 9954cc837 (verified via git log).
- build-hip-step9 exists with `-DCMAKE_HIP_FLAGS=-DKVQ_HIP_F16_TILES_PROVEN` already in its cache; the rebuild was NOT run and the tile cell was NOT executed: the borg command staging a run script was denied by the user mid-flow.
- GPU cell recipe (to run when approved): on borg, `cd ~/git/kvq-fix-eval-clone && cmake --build build-hip-step9 -j16` (cache carries the flag; gfx1201), then the cells-e2e-tiles protocol: llama-cli, model looped-omega0-socrates.gguf, prompt 14063 tokens (the cells-e2e-tiles prompt file), `--kvq -c 33024`, `LLAMA_LOOPED_PASSES=1` (T=1), `-v`, HIP device per the GPU-own.log protocol. PASS = `kvq f16 tiles:` alloc line shows host+device, `kvq: published` + tile decode lines, teardown `tile_rows > 0`, no SIGSEGV, coherent generation, no burst.

## Discovered issues
1. (documented, unfixed) Defect C: the probe declines the packed node on real-prefill graphs (0.03.318 in wg2.log) - pre-existing, separate from this fix, untouched here.
2. T21's old fixture `tk(D*cap16)` silently OOB-wrote the V rows via `kvq_test_write_tile_row(..., tk + cap16*D, ...)` - a test-only cousin of defect A; now sized correctly. Any other out-of-tree caller of the tile helpers must move to the per-head layout.
3. The publish-path tile upload is blocking `tensor_set` (not async) to match the existing kc/vc/tab style there; if publish fit shows up in a profile, switch those two calls to `tensor_set_async` on backend_bu - the staging tensor layout is already async-ready.
4. The non-ring sink branch of `copy()` is unreachable in the CA-29 wiring (documented in-tree); its new upload path compiles but is unproven on hardware, same status as before this change.
5. `LLAMA_KVQ_ASYNC_PUBLISH=1` runs the tile decode + upload on the worker thread while decode graphs may run on the main stream; the blocking set makes this safe but serializes. Not exercised in this lane.
