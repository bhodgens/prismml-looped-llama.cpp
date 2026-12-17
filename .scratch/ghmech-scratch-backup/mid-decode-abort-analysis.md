# tiles-ON mid-decode abort analysis (pub.log / job 256) + jobs 287/288 update

Worktree .scratch/wt-f16fix, doc not committed. Evidence (all grepped over ssh, no scp):
- borg:~/git/kvq-merge-check/cells-publish-e2e/pub.log (job 256, tiles ON, 12036 lines)
- borg:~/git/kvq-merge-check/cells-ab-n16k/ab-off.log (job 287)
- borg:~/git/kvq-merge-check/cells-ab-lb/ab-lb.log (job 288, HIP_LAUNCH_BLOCKING=1)
- borg:~/git/kvq-merge-check/cells-teardown-repro/td.log (build fb6450102)
- borg:~/git/kvq-merge-check/cells-merge-e2e/e2e{,2,3,4,-notiles}.log (build ae76de550)
- ~/.gpu-jobd/logs/256.log, 287.log, 288.log (wrapper tails only)
- /tmp/pub-e2e.sh, /tmp/ab-off.sh, /tmp/ab-lb.sh (job scripts)
Compared against .scratch/teardown-rocm-analysis.md and the worktree source
(src/llama-kvq-store.cpp, src/llama-graph.cpp at fb6450102 lineage).

## CORRECTION to the 287 verdict: job 287 did NOT run tiles OFF

/tmp/ab-off.sh line 9 does `unset LLAMA_KVQ_F16_TILES`. At fb6450102 the gate
(src/llama-kvq-store.cpp:1061-1067) defaults tiles ON and only `env[0]=='0'`
disables them; unsetting leaves them ON. ab-off.log line 9732 proves it:

    0.02.110.588 I enable: kvq f16 tiles: 4102 slot rows + gains per (layer, head),
    464.7 MiB (resident-set only) tk16ptr 0x70bdb8182920

plus `kvq-dbg: copy hit ... tk16 1` and `refresh_tiles_from_ring` lines. The same
banner is present in td.log (line 9782) and even e2e-notiles.log (line 9732, named
"notiles" but tiles enabled). NO valid tiles-OFF log exists anywhere in this
corpus. The "287 proves tile-independence" conclusion is therefore NOT proven by
the log evidence. What IS proven (see (a) below) is that the WMMA tile kernel
itself never executes in decode in any failing run, which exonerates the tile
KERNEL but not tile buffers as a DMA mis-target.

## Full failure inventory (every captured long-generation run on this stack)

| log | build | tiles | LB | decode start | death | into 1st decode | surfaced in |
|---|---|---|---|---|---|---|---|
| pub.log (256) | fb6450102 | ON | no | 0.2190 | 0.3184 | 9.9 s | set_tensor hipMemcpyAsync s2 |
| ab-off.log (287) | fb6450102 | ON (unset bug) | no | 0.2850 | 0.3878 | 10.3 s | set_device hipGetDevice |
| ab-lb.log (288) | fb6450102 | ON | YES | 0.3764 | 0.4853 | 10.9 s | set_device hipGetDevice |
| td.log | fb6450102 | ON | no | 0.2027 | 0.3021 | 9.9 s | set_device hipGetDevice |
| e2e3.log | ae76de550 | ON | no | 0.5205 | 1.0802 | ~16 s | set_device hipGetDevice |
| e2e4.log | ae76de550 | ON | no | 1.1595 | 1.3223 | ~16 s | set_device hipGetDevice |
| e2e-notiles.log | ae76de550 | ON | no | ~1.2 | 1.3997 | ~16 s | set_device hipGetDevice |

Every one: prefill completes (progress 1.00), init_sampler logs, the FIRST decode
graph starts, and the process aborts ~10-16 s later with
hipErrorIllegalAddress and ZERO sampled/output tokens (no SSE chunk, no
generated text; ab-off/ab-lb show server SSE pings at ~5 s intervals then death;
pub.log never even got one ping). The "teardown-only, completed-generation"
pattern from teardown-rocm-analysis.md does NOT appear in any of these logs; the
archived td.log itself died mid-decode. Short-generation runs (16/128 tokens,
per the earlier OFF repro and the surviving 128-token run) do reach teardown -
consistent with one nondeterministic mid-decode fault whose probability grows
with decode time, not with two distinct bugs.

## (a) Did the WMMA tile kernel run before death?

YES during prefill, NO during decode - and decode is where the fault fires.
- `packed attn node built on ROCm0 (layer 3)` at lines 11511/11533 (t=0.0380,
  0.0399): the packed KVQ attention node - with GGML_KVQ_F16_TILES in its mode
  (llama-kvq-store.cpp:2513 passes the flag whenever l.t.tk16 is set, and the
  enable banner proves tk16 is set) - was scheduled and executed during the
  first two prefill graph builds. The kvq-dbg copy-hit lines (32 total, layers
  0-15 x2) and the 788 tok/s prefill prove the packed path ran correctly.
- Line 11642 (t=0.04.086, the FIRST decode graph build):
  `kvq: the probe declined the packed attn node of layer 3 ... the graph runs
  dense` (src/llama-graph.cpp:3633; the probe is
  ggml_backend_dev_supports_op(kvq_dev, nd.attn) - it accepts the prefill-shape
  node but declines the decode-shape node). From that point the packed kernel -
  and with it the WMMA tile reads - NEVER executes again. There are ZERO
  kvq-dbg / copy-hit / join-tile / refresh-tiles / publish lines after line
  11552, across the whole remaining prefill and all of decode.
So the fault fires in a decode graph that contains no kvq packed node and no
tile kernel. The tile KERNEL is exonerated for this crash. Tile device buffers
(tk16/tv16, 464.7 MiB, tk16ptr 0x7c865416d320) remain resident, so a stray DMA
landing in them is not excluded by this - only a real OFF run can exclude it.

## (b) Tiles-ON-only activity in the log

Three line types exist only when tiles are enabled: the
`enable: kvq f16 tiles ... tk16ptr` banner (llama-kvq-store.cpp:1114),
`copy: kvq join tile block` and `refresh_tiles_from_ring: kvq tile refresh skip`.
Plus the `tk16 1` field in kvq-dbg copy hits. All of them are host-side
bookkeeping from the first two prefill builds; none occurs near death. Caveat:
since no valid OFF log exists, this is derived from the code gate, not A/B.
LLAMA_KVQ_TILE_VERIFY=1 produced no verify/tile_rows/publish lines at all -
the publish path (kvq_test_publish_tile_rows, llama-kvq-store.cpp:2308) never
fired, consistent with the crash landing before the resident window crossed.

## (c) Timing vs the sticky-async-fault candidate

MATCHES, and the new data sharpen it. The teardown-analysis candidate 1 was
"sticky async fault fired during generation, first CHECKED later". The new
inventory shows the check happens ~10 s after the first decode step in every
fb6450102 run and ~16 s in every ae76de550 run - i.e. the check interval equals
the execution time of the first decode graph (dense FA over 14063 keys with
host-pinned KV is slow), and the fault fires INSIDE that first decode graph's
execution. HIP_LAUNCH_BLOCKING=1 (job 288) did NOT localize it: if a compute
kernel were at fault, serializing launches would trap at the faulting launch
with its stream context. Instead 288 still survived 10.9 s and died at
ggml_cuda_set_device/hipGetDevice - the first checking call of the step. Launch
serialization does not serialize the copy engine: the evidence now points at an
async DMA / SDMA or pinned-host access fault, not a kernel launch.
pub.log is the only run that surfaced inside the copy itself
(ggml_backend_cuda_buffer_set_tensor -> hipMemcpyAsync H2D on stream 2, the
decode-step input upload - plausibly the posmask kpos/qpos tensors). The other
six logs surfaced one checking call earlier/later - same sticky state.

## Revised ranked causes

1. Async copy-path (SDMA) or pinned-host buffer fault, tile-independent
   (STRONGEST). Three independent lines converge: launch-blocking negative
   (288), surfacing inside hipMemcpyAsync on the main stream (256), and the
   known platform defects - the ROCm 7.2 SDMA/page-table race (TheRock #9189,
   fixed amdgpu-dkms 31.60 / kernel 7.2.10) and the in-tree documented driver
   fault on host-pinned accesses beyond the first part of a pinned buffer
   (llama-kvq-store.cpp:1086-1090, gh #67 r3). The kvq ring mode re-homes the
   KV cells to ROCm_Host pinned memory (move_bufs line 9738); decode then runs
   dense FA against gigabytes of pinned host ring - a configuration the CUDA
   cells never exercised (fault is AMD-only per plans/kvq/master.md).
2. Posmask-declined dense-mask FA fallback interacting with the pinned ring
   (see suspect note below) - a specific shape of cause 1, not a separate one.
3. Real OOB in a non-launch device path (copy-engine descriptor, event wait,
   host-mapped read). Cannot be excluded without dmesg fault addresses.
4. Kernel OOB (DEPRIORITIZED). Launch blocking would have caught a kernel at
   its launch; it did not. The one kernel family that did run (packed KVQ with
   tiles, prefill) completed correctly twice.

## Posmask 'declined layer 3' dense-fallback suspect assessment

The warning at line ~3993 of EVERY log, at t=0.00, before any execution:

    W build_attn_mha: flash-attn posmask declined for layer 3 on ROCm0
    (node shape not accepted by the dispatch gate) - node runs dense-mask FA
    (src/llama-graph.cpp:3494-3511 probe; issue #16 degradation)

Facts:
- Present in all seven failing logs AND in the ae76de550 e2e logs; the 16/128
  -token survivors presumably shared it (same model/shapes), so it is common
  context, not a discriminator. Nobody has a failing-vs-passing A/B on it.
- It compounds with the kvq probe decline (11642): decode runs dense
  FLASH_ATTN_EXT with an explicit [n_kv, n_batch] f16 mask over KV that lives
  in pinned host memory. That dense-mask + host-pinned-KV combination is the
  distinctive device-side configuration of every failure, and the first decode
  step's input copies for it (kpos/qpos set_tensor on stream 2) are exactly
  where 256 caught the fault. The mask input is ~50176 rows wide in prefill
  graphs ([50176, 512] f16 uploads visible at log lines 5000+).
- Verdict: LEGITIMATE SUSPECT as the trigger context, but unproven - it is
  plausibly the vehicle (huge mask copies / dense FA gathers over the pinned
  ring) rather than the root cause, and it cannot explain the short-run
  teardown-only deaths by itself. It deserves a dedicated A/B (below) before
  being convicted.

## (d) Recommended next diagnostics (revised order)

1. REAL tiles-OFF run: `export LLAMA_KVQ_F16_TILES=0` (explicit, never unset -
   fix ab-off.sh line 9), same prompt/-c, verify the enable banner is ABSENT.
   If it still dies ~10 s into decode, tile buffers are exonerated too and the
   fault is pinned-ring/copy-path.
2. AMD_SERIALIZE_COPY=3 (+ AMD_SERIALIZE_KERNEL=3) A/B on borg: serializing
   SDMA should localize a copy-path fault the way launch blocking failed to.
3. Capture `dmesg -T | grep -i gfxhub` page-fault addresses right after a death
   and compare against the enable-time bases (tk16ptr 0x7c865416d320 in
   pub.log, the pinned-budget print at llama-kvq-store.cpp:1129-1146). A fault
   address inside the pinned ring with no relation to tk16ptr = driver/SDMA
   class; inside tile buffers = tile-related after all.
4. Posmask A/B: re-run with the dense-mask fallback disabled (force the posmask
   node accepted, or disable posmask via its env/code switch) - if deaths stop,
   the dense-mask-over-pinned-KV configuration is the trigger.
5. Record borg's exact ROCm + amdgpu-dkms versions; if pre-31.60 dkms, A/B the
   driver fix before blaming llama.cpp code (teardown-analysis candidate 2).
6. Only after 1-3 exonerate/incriminate: consider HIP transfer hooks or
   hipMemcpyAsync-logging around the decode-step set_tensor calls to identify
   the exact buffer being uploaded when the sticky state is caught.

## Files touched

- This doc only (.scratch/mid-decode-abort-analysis.md in the worktree).
  Nothing committed. No code changes.
