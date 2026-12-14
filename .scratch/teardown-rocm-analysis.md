# kvq teardown ROCm illegal-access analysis (f16-tile worktree)

Worktree: .scratch/wt-f16fix, HEAD 94d560715 (detached, on top of fb6450102 = f16-tile
gate default ON). Tree clean except this doc. No code changes made.

## Symptom

Process exit AFTER a fully completed, correct generation aborts with an async HIP
"illegal memory access" (hipErrorIllegalAddress). Generation output is fine; the
error surfaces only during teardown, at the first error-checking HIP call of the
shutdown chain (stream destroy / buffer free). Reproduces with the f16 tiles OFF
(LLAMA_KVQ_F16_TILES=0), so the trigger predates the tile work.

## Repro env

- borg, AMD Radeon AI Pro R9700 (gfx1201, RDNA4), HIP backend, ROCm 7.x.
- llama-cli / server with --kvq packed two-tier mode; tiles ON (default at
  fb6450102) and OFF via LLAMA_KVQ_F16_TILES=0 (packed resident scan).
- Not reproduced/reported on CUDA (V100, 3060) cells in plans/kvq/master.md runs;
  AMD-only so far.

## Teardown path as built (evidence)

1. llama_context::~llama_context (src/llama-context.cpp:645) body calls
   synchronize() (llama-context.cpp:1108): syncs the sched and, CA-29, all three
   kvq streams via kvq_store->synchronize() (backend_main + backend_cp +
   backend_bu, llama-kvq-store.cpp:790-800). On HIP, llama_sync_trim() is 0, so
   the trim shortcut does not skip the sched sync.
2. Members destroyed in reverse declaration order. `backends` (llama-context.h:444)
   is destroyed BEFORE `kvq_store` (:346) and `memory` (:342): the main HIP backend
   (streams, cublas handles, compute pools) dies first; the KV cache buffers and
   the store's buffers are cudaFree'd afterwards, at device scope, with no live
   stream ordering around them. CA-16 comment at :344-345 covers only the
   cache-vs-store order, not backends-vs-buffers.
3. llama_kvq_store::~llama_kvq_store (llama-kvq-store.cpp:752-767) body: logs
   stats, work.reset() (worker joins; queued prefetch jobs still run their CPU
   plan/gather, but stop=true suppresses further issue_base/issue_tail device
   uploads, llama-kvq-store.cpp:355-380), pool.reset(), then synchronizes ONLY
   backend_cp and backend_bu. It never synchronizes backend_main itself; it
   relies entirely on step 1 having happened.
4. Remaining members destroyed in reverse declaration order (llama-kvq-store.h):
   backend_bu (1072) and backend_cp (1071) first, THEN the buffers they wrote
   to/from: buf_stage (1070), buf_pin (1068), buf_host (1067), buf_dev (1066),
   buf_codes (1062), tiles_stage (1043), buf_tiles (1040), ctx_tiles (1039), and
   only then `layers` (1032), whose ggml_backend_event_ptr members (events ev_sel,
   ev_read, ev_up, ev_base, ev_tb, ev_cpy, ev_rb; llama-kvq-store.cpp:181-199) are
   freed after the streams they were recorded on are already gone.

Git blame for the teardown-order surface:

- Store dtor + member layout + "shutdown order (CA-16)" comment: cd53bc3e6,
  2026-12-06 (kvq(04) host-tier store/pool). Unchanged since.
- llama_context member placement (kvq_store after memory): 2602a0ec8, 2026-12-08.
- Tile work: 19ecb31a5 (2026-12-12) through ae76de550/fb6450102/94d560715
  (2026-12-14). The teardown order predates the tiles by ~6 days, consistent with
  the tiles-OFF repro.

## Candidate root causes, ranked

1. Sticky async fault from generation time, first CHECKED at teardown (most
   likely). HIP errors are sticky and asynchronous: nothing between the faulting
   access and exit calls CUDA_CHECK. A fault fired mid-generation in a side path
   whose result is not consumed (copy-engine op, selection readback, one lane of a
   scan) leaves outputs correct, and the error is reported only when teardown's
   first checking call runs. This matches "completed fine, dies at exit" and is
   tile-independent if the faulting access is in the common packed path (SIMT
   resident scan, join/tail uploads, ridx/scatter, or kernels reading the pinned
   host ring). The in-tree history shows this class on this GPU: "HSA
   invalid-allocation -> illegal memory access" (plans/kvq/master.md CA-2/gh #65)
   was an OOB in exactly such a side path. Test: HIP_LAUNCH_BLOCKING=1 (or
   AMD_SERIALIZE_KERNEL=3 / AMD_SERIALIZE_COPY=3); if the crash moves into
   generation with a real stack, this is confirmed and the teardown code is
   innocent.
2. R9700 pinned-memory driver quirk at bulk teardown. The tree itself documents
   the driver faulting on host-pinned accesses beyond the first part of a
   pinned buffer ("mapping ends at the pointer", llama-kvq-store.cpp:1086-1090,
   gh #67 round 3). Exit frees GiB-scale pinned allocations at once (buf_pin,
   per-seq mirrors buf_mir, the host ring inside the KV cache, tiles_stage is
   plain malloc). The known ROCm 7.2 SDMA/page-table race (TheRock #9189, fixed in
   amdgpu-dkms 31.60; kernel fix in 7.2.10 / 7.3-rc4; also the WSL2 illegal-access
   class in ROCm release notes) produces exit/idle-time page faults of exactly
   this shape. Tile-independent. Test: dmesg [gfxhub] fault addresses vs the
   buffer bases printed at enable; A/B the amdgpu-dkms 31.60 driver on borg.
3. Teardown-order fragility introduced with the store (cd53bc3e6, predates
   tiles). Three anomalies, all harmless when the device is fully idle (which
   step 1 normally guarantees) and hostile if anything is ever pending:
   a. The store dtor never synchronizes backend_main; it relies on
      ~llama_context's earlier synchronize(). Any future path that queues work on
      the main stream after that point (or a destruction route that skips the
      context dtor body) frees device buffers with work in flight.
   b. Store member order destroys backend_cp/backend_bu BEFORE the buffers those
      streams wrote (buffers declared earlier -> destroyed later), and destroys
      the layer events after the streams they were recorded on. hipStreamDestroy
      does not wait for pending work, so between stream destruction and buffer
      free there is no ordering at all.
   c. At the llama_context level, `backends` is destroyed before `memory` and
      `kvq_store`, so every kvq device/pinned buffer is cudaFree'd with no live
      backend or stream context.
   If candidate 1 is ruled out (fault really is at exit with a clean generation),
   this ordering is the prime suspect and the fix below removes it.

Tile-specific paths were checked and are NOT implicated while tiles OFF
reproduces: tile_upload (llama-kvq-store.cpp:1272-1281) uses synchronous
ggml_backend_tensor_set; the tile uploads in issue_base (:1285-1300) ride
backend_bu, which the dtor syncs; tiles_stage is plain malloc freed before
buf_tiles; tk16_all/tv16_all die with ctx_tiles after buf_tiles. All safe even
with tiles ON, given a synchronized teardown.

## Recommended fix

Code hardening (small, no behavior change when healthy; NOT applied per task):

- In ~llama_kvq_store: synchronize backend_main (when set) alongside backend_cp /
  backend_bu - make the store self-contained instead of depending on
  ~llama_context having synchronized first.
- In the same dtor body, AFTER the syncs, explicitly reset the buffers and
  layers: buf_tiles, tiles_stage, ctx_tiles, buf_stage, ctx_stage, buf_pin,
  buf_host, buf_dev, buf_codes, ctx_codes, ctx_dev, pages, bufs/tbufs contexts,
  and layers (frees the events). This pins the free order: events -> buffers ->
  streams/backends, regardless of member declaration order, and removes
  anomaly 3b/3c without touching llama-context.h.
- Optional: assert is_enabled == false or drop_pending() ran, to catch a pending
  prefetch at teardown.

Diagnostics before any code change (do these first):

- HIP_LAUNCH_BLOCKING=1 A/B on borg: distinguishes candidate 1 (fault moves into
  generation, real stack) from candidates 2/3 (still at exit).
- Capture dmesg gfxhub page-fault addresses and compare against the enable-time
  buffer base prints (tk16ptr, pinned budget print at enable, llama-kvq-
  store.cpp:1129-1146).
- Record borg's exact ROCm + amdgpu-dkms versions; if pre-31.60 dkms / pre-7.2.10
  kernel, A/B the driver fix before blaming llama.cpp code (candidate 2).

If candidate 1 confirms, the real bug is a generation-time OOB/race in the packed
path and should be hunted with the faulting stack, not in the teardown code.
