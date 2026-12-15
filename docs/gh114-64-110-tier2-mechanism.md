# gh #114 + #64 + #110 mechanism memo (tier-2 PERF cluster)

Static/analysis lane, no GPU. Tree: prismml-looped-llama.cpp @ looped-qwen35 b42f1f11b.
Line numbers are this worktree unless noted. All numbers traced to a measured artifact
(plans/kvq/master.md CA-xx, /Users/caimlas/kvq-audit/*.md) or computed from code constants
(D=256, G=4 KV heads, 16 kvq layers, chunk rows = 8192, q8_0 ROW = 272 B, K2V1).
Scope note per steering: #113 (async publish join) is de-emphasized here - the parallel
lane owns it; only its measured data point (CA-44 3x) is cited as #64 calibration.
#102 analysis + impl-issue draft appended (unique deliverable of this lane).

Calibration table (all measured, medians of 3 unless noted):

| cell | arm | number | source |
|---|---|---|---|
| R9700 tg128 shallow | q8 / kvq t2 / kvq t1 | 56.02 / 55.80 (0.996x) / 55.68 (0.994x) | CA-55, master.md:940 |
| R9700 tg128 @127.5K | q8 / kvq t2 | 20.5 (48.8 ms/tok) / 6.2-6.4 (156-161 ms/tok) = 0.30-0.31x | CA-52 :756, CA-45 :654 |
| R9700 3060-era pp pre-publish | kvq t2 pp | 0.91-0.93x of q8 (no chunks published yet) | #66 re-measure (dispatch ctx) |
| 3060 pp @31K post-publish (1 chunk) | q8 / kvq t2 | 566 / 213 t/s = 0.376x; cold rep 160 t/s | gh96-comment.md:18, gh80-pinned-cells.md:61 |
| 3060 tg256 @31K (1 chunk) | q8 / t1 / t2 | 39.39 / 35.20 (0.89x) / 28.41 (0.72x) | gh80-pinned-cells.md:54-56 |
| 3060 graph builds per 256-tok rep | t2 | 259 packed-attn builds = 1.01 per token | gh96-comment.md:9 |
| publish fit per 8192-row chunk | R9700 serial -> fanned | 146-166 s -> 10.7-13.1 s (15x) | gh #64 body; d88e97a9b; CA-43 |
| publish fit per chunk | 3060 | 28.6-45.3 s (cold 45.3) | gh80-pinned-cells.md:61 |
| fit phase profile (R9700, thread-us) | cov/vshape/encode/eigh | 74.6 / 75.1 / 90.6 / 4.2 s | d88e97a9b commit msg |
| dense-fallback ring slope | per 1K ring cells | 4.1-4.9 ms/token -> 152 ms/token @31K | CA-44 :634, CA-45 :648, gh #66 |
| packed coarse-scan floor @127.5K | 16 launches | 16 x 8.24 ms = 132 ms GPU-busy = 0.37x kernel-only | gh89-forensics (H2), 102-decision :65 |
| op-level launch floor | 3060 MMA vs R9700 SIMT | 0.94 ms vs 13.38 ms per launch (12-14x) | CA-44 :637, CA-45 :655 |
| H2D staged bandwidth | R9700 PCIe | 7.2 GB/s | CA-28, looped-deployment.md:601 |
| async publish join | 31K decode | 3x worse than sync (1.7 vs 5.6 t/s) | CA-44 :636 |

Shared flow (what every token does on the packed path):

  decode step -> llama_context::decode (llama-context.cpp:2072-2076)
    kvq_store->packable(ubatch) then poll(ubatch, kv)      [store.cpp:1531]
      poll: tail-window watermark, publish_chunks(seq)     [store.cpp:1599]
      poll: is_packed = true; epoch++                      [store.cpp:1602]
  graph_params embeds kvq_epoch = packed_epoch()           [llama-context.cpp:3489, store.h:894]
  allow_reuse() rejects when kvq_epoch changed             [llama-graph.h:1128-1130]
  -> miss branch: model.build_graph + sched_alloc_graph    [llama-context.cpp:2106-2136]
    per kvq layer: build_decode_graph                      [store.cpp:2409; call site llama-graph.cpp:3598]
      trig node + prefetch anchor (views over n_coarse)    [store.cpp:2481-2529]
      tail views [D, n_tail, G, 1], offset n_coarse*nb0    [store.cpp:2548-2561]
      ggml_kvq_attn(..., n_coarse, n_crow, tiles)          [store.cpp:2577]

===========================================================================
#114 - graph-rebuild-per-token cost (graphs-reused = 0 in all tier-2 cells)
===========================================================================

Mechanism (file:line):
- The invalidator is NOT a posmask-style input and NOT the ubatch diff. It is the
  CA-29 epoch gate itself: poll() bumps `epoch` on EVERY accepted packed ubatch
  (store.cpp:1602), packed_epoch() carries it into graph_params
  (llama-context.cpp:3489), and llm_graph_params::allow_reuse returns false on any
  epoch change (llama-graph.h:1128-1130). One accepted poll = one epoch = graphs
  reused = 0 every token. The perf printer confirms the counter
  (llama-context.cpp:5566); the gh96 cell shows 259 builds per 256 tokens = 1.01
  rebuilds/token (gh96-comment.md).
- The gate is conservative because three per-token-changing shapes are baked into
  the graph, so a reuse WOULD be wrong today:
  (1) tail views [D, n_tail, G, 1] over the ring buffers with n_tail =
      ub_hi - n_coarse (store.cpp:2549-2561): n_tail grows by 1 EVERY token, so
      even without the epoch gate this view's ne[1] forces a rebuild every token;
  (2) op_params[1] = n_coarse in ggml_kvq_attn / ggml_kvq_score_topk
      (ggml/include/ggml.h:643; store.cpp:2577, 2521): moves once per publish
      (every 8192 tokens), harmless alone;
  (3) the prefetch anchor rebuilds its k_pf/v_pf views with the current
      n_coarse/n_tail (store.cpp:2514-2519).
- The posmask input class would NOT invalidate: kvq runs posmask-off (CA-2/gh #66
  ring override, llama-graph.cpp:3570-3596), and llm_graph_input_posmask::can_reuse
  (llama-graph.cpp:254-281) keys on n_kv which is pad-stabilized
  (llama-kv-cache.cpp:1564-1567 "pad the n_kv value so that ... the graph ... can
  be reused").

Quantification:
- What a rebuild re-does: full model.build_graph for the whole 64-layer graph
  (48 GDN linear layers + 16 attention layers, plus 16 kvq node clusters) +
  ggml_backend_sched re-planning + re-allocation + set_inputs. Node count does not
  scale with depth; cost is a per-token constant.
- Bound from measurements: CA-55 shallow-ctx parity 0.996x (delta 0.22 ms/token
  for ALL packed overhead incl. rebuild); #66 pre-publish pp 0.91-0.93x bounds
  rebuild + ubatch-side overhead at 7-9% of a 64-token prefill ubatch
  (~0.13-0.30 ms/token). At 127.5K the token period is 156-161 ms, of which the
  scan alone is 132 ms GPU-busy (gh89 H2) - the rebuild term is < 0.2-0.3 ms,
  i.e. < 0.2% of the tier-2 token period.
- Verdict on the issue's suspicion: graph-rebuild is NOT a significant fraction of
  the 127.5K slowdown (< 1%). The 0.36x pp figure often attributed to "rebuild
  overhead" decomposes as: prompt-eval t2 = 10452/213 = 49.1 s vs q8 18.5 s;
  delta 30.6 s ~= one publish fit (28.6-45.3 s measured in the same cell) plus
  the small per-ubatch overhead. The pp crash is a #64 (fit-in-poll) symptom, not
  a #114 symptom. The pre-publish 0.91-0.93x row is the clean rebuild-only bound.

Dominant cost term: none at depth (sub-0.3 ms/token constant). The real depth
costs are #110's scan term (132 ms) and the join/wait residue (~20-30 ms).

Fix options ranked:
1. Pad the tail view + narrow the epoch bump (cheap, no semantics). Pad n_tail to
   a build-time constant (cap-aligned, e.g. round ub_hi to 1024 or mask inside the
   kernel past the valid rows) so the kvq_attn topology is stable per
   (n_coarse, ubatch-shape); bump epoch ONLY when n_coarse actually moved or the
   pad bucket changed (CA-52's stable-op_params cache). Rebuilds drop from
   1/token to 1/publish (16 per 127.5K sequence). Expected recovery: <= 0.3
   ms/token - real but immaterial vs the 1.15x bar; worth doing only as part of a
   sweep, not as a standalone perf issue. Risk: the prefetch anchor's
   place/callback state machine must survive skipped rebuilds (the gh #109
   build-site join at store.cpp:2501-2509 already handles the pending case).
2. Cached per-layer node template with per-publish view rebind (medium, ~300 LOC):
   same recovery ceiling as (1); only justified if (1) shows the pad bucket
   changes often in practice.
3. Do nothing / defer: after the #67-class mma scan path lands (~15 ms/token
   projected at 127K), a 0.2 ms rebuild becomes 1%+ of the token period and the
   priority inverts. Re-rank then.

===========================================================================
#64 - publish fit pass, synchronous in poll (decode stall at chunk boundaries)
===========================================================================

Mechanism (file:line):
- publish_chunks runs INSIDE poll() on the decode thread (store.cpp:1599 ->
  2183). When the ubatch crosses a chunk boundary (kvq_test_publish_boundary,
  store.h:151: floor(ub_lo/n_crow)*n_crow > n_coarse), the whole publish runs
  before poll returns:
  (a) synchronous rows memcpy ring->page: 16 layers x 8192 rows x 4 heads x
      2 x 272 B = 285 MB per chunk (store.cpp:2209-2225) - ~30 ms class, minor;
  (b) publish_fit_range (store.cpp:2269): the fit, fanned over
      kvq_test_fit_threads (store.h:636, default auto = hw concurrency) across
      n_work = layers*G*2 = 128 units, each unit = kvq_test_fit_unit
      (store.h:430);
  (c) per-page device uploads kc/vc/tab: 16 layers x 3.83 MB = 61 MB per chunk
      (store.cpp:2377-2382) - ~8.5 ms at the 7.2 GB/s CA-28 ceiling, minor.
- What dominates inside the fit unit (d88e97a9b phase profile, R9700):
  cov 74.6 s + vshape 75.1 s + encode 90.6 s thread-us vs eigh only 4.2 s.
  The "150 s ridge fit" is NOT the eigensolver (llama_kvq_eigh is Householder
  tred2/tql2, llama-kvq-codec.cpp:141; llama_kvq_fit_cov, codec.cpp:469 - 2.5%
  of the pass). The cost is the three O(C*D^2) CPU passes over C=8192 rows:
  covariance accumulation C*D^2/2 (~31% of unit flops), the V shape rotation
  C*D^2 (~62%), and row encode; ~0.86 Gop per unit, ~110 Gop per chunk,
  ~0.7 Gop/s effective scalar-double throughput in the serial era = the
  measured 146-166 s.
- Current state: the fan fix (d88e97a9b, same day as the issue) parallelizes the
  128 units and hoists perm/scratch: 162-166 s -> 10.7-11.0 s on R9700 (CA-43:
  11.3-13.1 s/chunk), 28.6-45.3 s on the 3060 host. The stall is still
  SYNCHRONOUS by default: LLAMA_KVQ_ASYNC_PUBLISH is opt-in env
  (store.cpp:2230) and hands fit+upload+finish to the store worker via the
  pub_state machine (submit_publish store.cpp:407/2246; worker loop
  store.cpp:339-357; join_publish cv-wait store.cpp:2437-2443).
- Why async does not currently save decode: join_publish is called from
  publish_chunks itself when a previous publish is still in flight
  (store.cpp:2191), from set_n_coarse (store.cpp:1207) and release_from
  (store.cpp:2126); while pub_state==1 the worker also serializes the publish
  behind that round's prefetch jobs (store.cpp:340-342). CA-44 measured the
  async join serializing decode 3x WORSE than sync at 31K (1.7 vs 5.6 t/s,
  pre-CA-45 tree - cite as directional). The graph-side tolerance for late
  publish EXISTS (fetch_state reads the old n_coarse; unpublished rows ride the
  precise tail; store.cpp:2189-2191 returns early while pub_state==1), so the
  stall is policy, not structure.
- Ship-geometry exposure: 127.5K prompt = 15 publishes; at 11-13 s each that is
  165-195 s of decode-thread stall per pass-1 sequence on R9700 (7-11 min on
  the 3060 host). Prefetch (gh #40 e2e, verified CA-59) masks nothing here: it
  fetches resident rows, it does not fit chunks.

Dominant cost term: the O(C*D^2) CPU fit passes (cov+vshape+encode = 97.5%),
fanned 15x already; the remaining stall is their serialized placement on the
decode thread at boundary crossings.

Fix options ranked:
1. Make async publish the default AND decouple the join from the decode path
   (~150 LOC): drop the join_publish call from publish_chunks' in-flight branch
   (it already returns early correctly), move the join to a point that is
   already off-critical-path (the worker's own next-job boundary), and order
   pub_job ahead of prefetch jobs instead of behind (store.cpp:340-342). The
   correctness contract is already in place: n_coarse moves only in
   finish_publish after all sections are device-visible (store.cpp:2394-2396),
   and mid-publish graphs see armed-state. Expected recovery: chunk-boundary
   decode stall 11-13 s -> ~0 inline (the 285 MB memcpy stays, ~30 ms); decode
   continues on the precise tail during the fit. This is the single highest
   leverage item of the three issues for pp at published depth: it alone
   explains most of the 0.376x pp gap (the 30.6 s delta ~= one fit).
2. Cut the fit work itself (band re-arm required, ~200-400 LOC): skip or
   downsample the V vshape pass (62% of unit flops) - OQ1 measured whitening
   near-identity on Hadamard-rotated keys (master.md:957, 0.9787 offdiag mean),
   and GGML_KVQ_NO_VGAIN is already an op flag (ggml.h:635); or fit the
   covariance on a 2048-row subsample (cov sums are order-fixed per unit, the
   CA-40 bitwise contract is per-unit row order, so subsampling keeps
   determinism but changes codes). Expected: 3-4x on the fit term (11 s ->
   ~3 s/chunk R9700). Codes change -> C5b band re-arm per CA-51.
3. Device-side fit (leaf-02a direction, parked): ggml_kvq_fit COV/ROT/GAIN
   modes exist with CPU-forward semantics (ggml.h:680+); the CUDA kernels were
   descoped. Largest ceiling (fit -> ~ms class) but new kernels + a worker
   that can drive device graphs; only worth it if (1)+(2) still leave the fit
   visible at 256K (32 chunks x 3 s = 96 s per sequence).

===========================================================================
#110 - depth-scaled host-ring traffic (the 127K tier-2 slowdown mechanism)
===========================================================================

Mechanism (file:line) - what actually moves, per token, per pass:

1. Tail-window H2D (issue_tail, store.cpp:1408-1433; watermark armed in poll,
   store.cpp:1584-1598): uploads ring rows [tb_lo, p1) for each layer to the
   device tail buffer. Post-gh66 watermark, steady state uploads exactly the
   one new row per layer: 16 layers x 2 (K+V) x G*ROW = 16 x 2176 B = 34.8 KB
   per token = 0.005 ms at 7.2 GB/s. Negligible. The OLD pre-watermark cost
   (re-upload of the whole window each token, "4.1 ms/token per 1K ring cells",
   store.cpp:1588-1590 comment) is gone.
2. Resident LRU fetch (plan_stream/gather/upload, store.cpp:1719/1762/1798):
   n_req = min(cap, n_top*L) = min(4096, 1024) = 1024 rows requested per
   (layer, head) per token (store.cpp:1498); each miss row moves 2 x 272 B over
   PCIe. Worst case (full LRU churn): 16 x 4 x 1024 x 544 B = 35.7 MB/token =
   ~5.0 ms at 7.2 GB/s; typical steady state is a fraction of that. Bounded by
   the resident cap - does NOT scale with depth.
3. The historical "ring traffic" that priced the 0.072x era: the DENSE
   FALLBACK route (posmask-preempted graphs, pre-CA-45) ran stock FA over the
   q8 cache living in pinned host memory (move_bufs, llama-context.cpp:897+),
   re-reading the full context over PCIe EVERY token. Scaling law: 2.176 MB
   per 1K cells per layer x 16 layers... measured as 4.1-4.9 ms/token per 1K
   ring cells (CA-44 :634, CA-45 :648, gh #66) => effective ~0.44-0.53 GB/s,
   i.e. 6-7% of the 7.2 GB/s staged ceiling (unpinned-read path, small
   transactions). At 122880 published rows that projects to ~500-600 ms/token;
   the measured 152 ms/token figure is the 31K-cell dense-route cell. This
   route is now gated off (kvq_ring_override, llama-graph.cpp:3570-3572) and
   only returns via LLAMA_KVQ_DENSE_FALLBACK=1.
4. The CURRENT 127K cost is NOT PCIe: the packed coarse scan reads kc/vc/tab
   from DEVICE memory (kvq_coarse grid scales with n_chunk x cbpc,
   kvq-attn.cu:98-127, launcher kvq-attn-launch.cuh:1156-1186). Per coarse row
   per layer: K codes G*nwk*4 = 256 B + V codes/gain G*nwv_row*4 = 144 B =
   ~400 B; at 122880 rows x 16 layers = ~746 MB/token of code reads, plus
   tables 2*G*TAB_SLOT x 15 chunks x 16 layers = ~132 MB/token (TAB_SLOT =
   D*D + 3*D*4 = 68.6 KB). Total ~880 MB/token of VRAM traffic = ~0.5 ms at
   RDNA3 bandwidth - yet the measured scan is 8.24 ms per launch, 132 ms per
   token. The scan is ~260x above its bandwidth floor: it is SIMT
   compute/occupancy-bound (gh89 verdict H2; CA-67 measured WMMA NO-GO on
   gfx1201 timing), NOT bandwidth-bound and NOT PCIe-bound.

Answer to the issue's direct question ("every-token full-tail scan, or bounded
by resident cap?"): the PCIe side is bounded (watermark tail + cap-resident
fetch, items 1-2). The depth-scaling term is the coarse-scan compute over
n_coarse packed rows in VRAM, linear at ~1.07 ms/token per 1K published rows
across 16 layers - which extrapolates to ~270 ms/token at 256K.

Dominant cost term: coarse-scan SIMT compute, 132 of the ~156 ms tier-2 token
period at 127.5K (85%); PCIe per token < 40 MB (~1-5 ms worst case).

Fix options ranked:
1. Reduce scan WORK, not bytes (arch-neutral, big): two-level coarse selection -
   use the existing SCORE_TOPK striped path (kvq-attn.cu:1140-1183) to score
   chunks cheaply first (e.g. per-chunk mean/quantized score over 8192 rows)
   and scan only the top-M chunks' rows exactly in kvq_attn. At 127K with M=16
   of 15... (M ~ 4 chunks) the scan term drops ~4x (132 -> ~35 ms/token) at a
   bounded recall risk (needs a band cell; recall hit list already exists as
   pf_sel filtering, store.cpp:1729). This is the only option that changes the
   depth slope itself.
2. mma hardware path (NVIDIA): 02a launcher already lands on sm_86; the 3060
   floor 0.94 ms/launch projects ~15 ms/token at 127K (~10 ms over tier-1) -
   the 1.15x bar becomes plausible there (3090 cell pending owner install,
   CA-51 Q3). No new code, hardware-gated.
3. WMMA on RDNA (gh #67): measured timing NO-GO on gfx1201 (CA-67) - closed;
   do not re-plan without new hardware data.
4. Bit-budget scaling (cheap lever, wrong direction for speed): 2/1 -> 4/4
   measured 0.56x speed (master.md:758) - doubles code bytes AND compute;
   relevant only to quality, cite as a known trade.
5. PCIe-side mitigations named in the issue (finer tail windows, readahead,
   cap growth) are ALL already landed (watermark store.cpp:1593; prefetch
   #40/#91; cap 4096) - they address items 1-2 which are no longer the
   bottleneck. Record as closed sub-items.

Overall gating verdict for the tier-2 perf impl issues:
- The bar-killer is the scan term (#110 item 4 / #67): 0.37x kernel-only floor
  on AMD SIMT regardless of everything else (gh89). impl issues should target,
  in order: (1) async-publish default + join decoupling (#64 opt 1 - recovers
  the pp collapse and boundary stalls, no band impact); (2) two-level coarse
  scan (#110 opt 1 - the only AMD-viable slope fix, needs a quality cell);
  (3) #114 epoch/pad hygiene as a rider, not a standalone issue; (4) mma path
  cells when the 3090 lands. Per-#102-decision logic: overlap/scheduling work
  cannot beat a compute-bound scan - quantify the scan first on any new cell.

===========================================================================
#102 - one-token-late TIER-CORRECTION consumption (analysis + impl-issue draft)
===========================================================================

Status: issue CLOSED as superseded (91+68), decision record at
plans/shared-prefix/102-late-correction-decision.md (d8a11a6f8). Comments read
in full (3): verdict comment, one-line dup, 2026-12-15 state refresh confirming
it stays CLOSED with unchanged reopen trigger. No prior analysis beyond the
record exists. This lane's unique deliverable per steering: the scheduling-
defect analysis + a draft impl issue honoring the reopen conditions. Nothing is
filed (no-GitHub lane).

The scheduling defect, restated precisely from source:
- The tier-2 correction (coarse-pass partials m/z/O over n_coarse packed rows,
  merged with the precise partials in kvq_launch_final, kvq-attn.cu:1116-1125)
  is produced INSIDE the fused ggml_kvq_attn node of token t
  (llama-graph.cpp:3598-3626: cur = reshape(nd.attn) feeds t's residual stream
  directly). Whatever the node waits on is on token t's critical path:
  - prefetch-inert era: wait_mirrors + ggml_backend_synchronize + fill_ridx per
    layer per token (the #89 region; ~45 ms/token measured inert);
  - prefetch-firing era (current): the join trigger callback chain ends in
    upload() + ggml_backend_event_wait(backend, l.ev_up / ln.ev_tb)
    (store.cpp:1953-1964) - the main stream blocks on the copy stream before
    attention, per layer, per token.
- One-token-late consumption splits the fused node: token t runs precise-only
  (resident + tail, no coarse join), and the coarse delta computed for t is
  applied as an additive correction to token t+1's input. The wait relocates
  off the critical path; the WORK does not move.

Why it stays superseded (the record's bound, confirmed by this memo's #110
decomposition): the scan is compute-bound work (132 ms GPU-busy at 127K), not a
wait; late consumption hides waits only. Upper bound = tier-1 ratio minus the
scan delta ~= the current 0.30x vs a 1.15x bar. The three reopen conditions
(product need >= 100K past #68; > 15% idle share in a post-#67 mma trace; the
frozen-replay misattribution cell passing the #68 gate) all remain unmet - and
this memo adds a fourth factual gate: the fit-pass boundary stall (#64) and the
scan term (#110) must be fixed first or any late-consumption speed cell measures
a stall-dominated baseline.

Draft impl issue (hold unfiled until the reopen trigger fires):

  Title: kvq: one-token-late TIER-CORRECTION consumption cell (reopen of #102,
  gated)
  Body:
  - Gate (ALL must hold before any code): (1) a >= 100K-context product need
    forces an offloaded tier past the #68 residuals verdict; (2) a kernel trace
    on mma-class hardware post-#67 shows > 15% of the tier-2 token period as
    join/upload idle rather than scan-busy; (3) the frozen-replay
    misattribution cell passes the #68 owner gate (LCB >= baseline-1, top-1
    >= 0.97); (4) gh #64 async default and the #110 coarse-scan fix have
    landed, so the baseline is scan-dominated, not stall-dominated.
  - Mechanism: split ggml_kvq_attn into precise-only (ATTN over resident+tail)
    for token t and a SCORE pass for the coarse delta; persist one
    n_embd-wide delta row per (layer, stream) in pinned scratch; add it to
    token t+1's attention input pre-residual (scheduling only, no weight or
    training change). Sites: build_decode_graph (store.cpp:2409) grows a
    delta-consumer input; llama-graph.cpp:3598 call site re-orders; the join
    event chain (store.cpp:1953-1964) moves off the t critical path.
  - MTP/reject caveat (from the record sec 3c): multi-token verify ubatches
    pass packable() (n <= 64); per-token delta placement under reject/recompute
    must be defined or the wrong token's delta folds. Packed path is T=1-only
    today (llama-graph.cpp eligibility) so ship MTP (T>=2) is disjoint - keep
    it that way in the cell.
  - Acceptance: (a) idle-share reduction >= the trace's 15% floor;
    (b) LCB/top-1 band gates pass; (c) determinism: deterministic delta buffer
    preserves the fixed-order contract (kvq-attn.cu:30); (d) default-off
    identity gates unchanged (kvq opt-in doctrine).
  - Cost: 800-1500 LOC graph surgery + one quality cell + one speed cell.
  - Refs: #102 decision record, #101, #74, #91, #68, #67, #9; this memo's
    #110/#64 decompositions.

===========================================================================

Summary ranking of expected recovery (tier-2 @ 127.5K, R9700 baseline 156 ms/token):
1. #64 async default + join decouple: removes 15 x 11-13 s boundary stalls and
   most of the pp 0.376x anomaly; decode token period unchanged (~156 ms) but
   sequence wall time drops ~3 minutes per pass-1; pp recovers toward ~0.9x.
2. #110 two-level coarse scan: 132 -> ~35 ms/token if 4x scan reduction holds
   with acceptable recall => tier-2 ~0.45-0.6x on AMD SIMT (still sub-bar;
   bar needs mma hardware).
3. #114 epoch/pad hygiene: <= 0.3 ms/token; rider only.
4. mma path (3090): scan 8.24 -> ~1 ms/launch class => tier-2 ~0.9-1.1x @127K;
   the only current route to the 1.15x bar (with #1+#2 stacked).
