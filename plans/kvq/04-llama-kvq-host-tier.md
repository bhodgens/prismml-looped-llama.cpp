# KVQ host tier: pinned Q8_0 mirror + write-through + LRU + N-2 prefetch (T=1) - Implementation Leaf (04)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Follow tasks, self-verify, report. Do NOT commit. Thread/event-heavy: prove
> no main-stream stalls with the timeline log before reporting done.

## Meta
- Parent: plans/kvq/master.md (C4, C6, C7 your contract, CA-3 your amendment)
- Scope: src/llama-kvq-store.{h,cpp}, src/llama-kvq-pool.{h,cpp}, pinned host mirror, prefetch state
  machine (T=1 assumption), copy-callback-early API. Extends (wraps) 03's llama_kvq_vram.
- Dependencies: 03 COMPLETE, 02a COMPLETE
- Estimated Context: 120K
- **Budget:** wall 100m | tool calls 160 | thinking full
- **Budget exceptions:** borg paired timing sweep (~30 min) - must show >=1.15x signal or a clean negative
- **Concurrency Group:** C (with 02b, file-disjoint)
- **Audit references:** findings s6; kvq-survey/llama-kvq-store.h:33-108 (layout), kvq-algorithm.md s2/s5

## Goal
1. C7 store: port the reusable parts of vendor llama-kvq-store/pool onto OUR cache. Pinned host pool of
   8192-row chunk pages, each page = {q8_0 rows [G][C][K,V], kc, vc, tab slot} per vendor pool layout
   (store.h doc comment); allocate via cudaHostAlloc/hipHostMalloc (or ggml buft_host +
   cudaHostRegister path like ggml-cuda.cu:7681 - verify which our fork uses for the existing host KV
   buffers, prefer existing infra). OOM degradation chain: host tier -> VRAM tier -> dense, each with one
   LLAMA_LOG_ERROR line, never a crash.
2. Write-through: every new KV row lands exact in the pinned q8_0 mirror (the graph's KV write already
   targets device cells; add an async D2H mirror copy on a side stream, batched per ubatch - never a
   per-token sync). Chunk close = async fit via C3 on host from the mirrored rows (03's trigger moves into
   the store).
3. Resident LRU: rkv device tensor [D, cap_tot, G, 2S] (cap_tot = 4 sinks + 4096 + 1 trash), ridx table,
   pinned host mirror of resident rows (store.h:334 mirror pattern); branchless scatter set_rows-style
   (fork already has ggml/src/ggml-cuda/set-rows.cu - reuse its pattern or the op via graph).
4. N-2 lookahead prefetch (T=1 only; 05 owns replay): at layer il-2 build the early query
   W_q,il * norm(h) as an extra graph node, run mode=SCORE_TOPK on kvq op to get top prefetch_n per
   (g, token), D2H indices on copy stream (KIND_PREFETCH), CPU worker dedups vs ridx (union across the
   <= max_batch tokens; truncate by score if union > resident_cap), gathers misses from pinned pages into
   staging (KIND_JOIN H2D ~300 KiB/layer), main stream scatters + runs layer il fused attention. Wire via
   CA-3: add ggml_backend_sched_set_copy_callback_early to ggml-backend (minimal: fire callback BEFORE
   performing the copy; keep old callback semantics untouched) and the per-hook trigger tensors
   (host f32[1], store.h:93 trig pattern).
5. Sinks + tail: rows [0,4) resident-pinned, excluded from scoring (op contract); unfitted recent tail =
   exact rows via 03's cache views (k/v srcs).
6. Prefetch OFF fallback flag (--kvq-no-prefetch: every coarse row compressed, resident cap sinks-only)
   so 07 can A/B the machinery itself.
7. Tests: test-kvq-store unit (eviction LRU order, sink pinning, dedup union, mirror/ridx consistency
   after rollback + ctx-clear), a 2-server-request repeated-load cell proving graph-reuse epoch safety
   (mirror stays truth across reused graphs - posmask C4 hazard class).

## Context
This is the piece that makes VRAM ~constant vs context length. Their decode timeline (algorithm doc s5.3)
is the design you are reproducing; the numbers that matter on our fleet: prefetch transfer ~300 KiB/layer
x 16 attn layers x tokens/s - well inside PCIe headroom on borg; on socrates V100 (gen3 x8, shared host)
measure, don't assume. The fitter runs BETWEEN ubatches (their poll() model, llama-kvq-fit.h:47), never
on the decode hot path.

## Verified Anchors
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-store.h:74-80,93,107-108,334,365] kinds, trig tensors, ctor params, mirror, n_sink
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-pool.h:30-45] layout struct (page = rows+codes+tab per layer)
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-fit.h:47,64,105,162-163] poll(), shared_min(), tab [D,2D+3,2G*n_grp], n_grp
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-store.cpp:2133] topk bound assert n_top*G*L <= prefetch_n*G*max_batch
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-store.cpp:1171] init log fields max_batch/prefetch_n/resident/lead
- [ggml/include/ggml-backend.h:331,380] existing copy_callback (your early-variant twin)
- [ggml/src/ggml-cuda/set-rows.cu] scatter pattern to reuse
- [ggml/src/ggml-cuda/ggml-cuda.cu:7681] cudaHostRegister usage precedent
- [src/llama-kv-cache.cpp:1361] set_input_kpos host-fill pattern (per-ubatch input refresh)
- [plans/posmask/master.md C4 + 00T graph-reuse hazard] the epoch trap you must not reintroduce

## Interface Contracts (From Parent)
### What This Leaf Exposes
llama_kvq_store per C7 (enable/build_decode_graph/poll + kind enum), --kvq-no-prefetch, CA-3 API,
timeline counters (per-layer prefetch wait ms, exported via --kvq-stats log - 07 gates on it).
### What This Leaf Consumes
C1 op modes (SCORE_TOPK/ATTN), C2 page layout, C3 fit, 03's vram tier + eligibility, C6 probe.

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | pool + pinned pages + degradation chain | Create: src/llama-kvq-pool.{h,cpp} | unit: reserve/allocate/free counters | - | pages pinned; OOM->VRAM tier log | Given n_rows 262144, C 8192; When enable; Then ~8.5 GiB class pinned accounted (scaled to our 16 layers) |
| T2 | store + write-through + resident LRU | Create: src/llama-kvq-store.{h,cpp} | ctest -R kvq-store | - | rows mirrored; sinks pinned; eviction LRU | Given decode append; When chunk closes; Then codes fit + q8 mirror exact (bit-check vs cache readback) |
| T3 | CA-3 early-copy callback | Modify: ggml/include/ggml-backend.h, ggml/src/ggml-backend.cpp (~small diff) | existing backend tests green | - | old callback semantics unchanged | Given sched; When early hook; Then callback runs pre-copy |
| T4 | N-2 prefetch pipeline (T=1) | Modify: src/llama-kvq-store.cpp (+ wiring into 03's build path via the store's build hook) | kvq-perf-probe.sh borg: 128K tg off/VRAM/host | - | wait-ms near 0; host tier usable | Given decode at 128K; When prefetch on; Then misses/layer < 50% of prefetch_n and main-stream stall < 2 ms p50 |
| T5 | rollback/clear/defrag correctness | Modify: store + tests | ctest -R kvq-store + rs_rollback smoke | - | mirror/page tables consistent after every cache mutation | Given seq rm / context shift refused / rollback; When poll; Then ridx never points at stale page (unit + fuzz loop) |

## Self-Verification Checklist
- [ ] No cudaStreamSynchronize on main stream per token (timeline log proves overlap; paste)
- [ ] Pinned bytes + device bytes printed at init; matches budget table in report
- [ ] Prefetch OFF == pure two-tier compressed mode (T4 flag) and band still C5b
- [ ] T=1 enforced: 05 not landed -> any T>=2 graph keeps dense/VRAM-tier behavior per 03 gate
- [ ] posmask coexistence: cells re-run with posmask on where CA-2 allowed
- [ ] files == scope; ASCII; thread-sanitizer run on store unit once (borg build -fsanitize=thread, note result)

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. Files touched 2. Verify + output 3. Deviations 4. Budget table (pinned/device per 1K ctx) + timeline excerpt

## Review Checklist (For Review Agent)
- [ ] Degradation chain tested (simulate pinned alloc fail)
- [ ] LRU/dedup worker cannot race graph rebuild (join before graph launch asserted)
- [ ] CA-3 diff minimal + default-path untouched
Output: APPROVED or specific gaps.

## Notes
- Vendor's layer_bufs rotating rkv buffers: start with one resident set per attn layer (n_layer 16 x
  4096 x D=128 x q8 x K+V ~ 32 MiB total - cheap) before porting buffer rotation; record the simplification
  as deviation note, it does not change contracts.
- Their n_gate/kind trigger tensors ride CUDA graphs; our graph reuse at 93% duty means the trigger host
  flags MUST re-upload per set_input (same epoch hazard class as posmask kpos - own a test).
