# gh #110 mitigation design: depth-scaled host-ring traffic (the 127K tier-2 slowdown)

Status: DESIGN ONLY, no code. Tree: looped-qwen35 @ fb4a28252 (origin tip).
Scope: two mitigations named in gh #110 - (M1) publish chunks during prefill
instead of at decode-time chunk boundaries, (M2) tail-window capping of the
resident scan. Numbers marked PENDING(#100) / PENDING(#67) change when those
land; re-quote before implementation.

## 0. Measured facts this doc stands on (do not re-derive)

- Depth slope (packed path, tier-2 gen t/s, clean build b12553-a64fcf0a8):
  31K = 29.35, 65K = 20.26, 127K = 15.66 -> ~4.5 t/s lost per 32K published
  rows, ~140 us/token per 1K coarse rows (gh #110 comment, 2026-12-12).
- Publishes happen at chunk boundaries DURING decode only: chunks_fit 0/1/3
  at 31K/65K/127K; 127K published 3 of ~14 chunks because generation only
  advances ub_lo across 3 x 8192-row boundaries in a short gen.
- Publish fit cost already reduced 166 s -> ~11 s/chunk by the gh #64
  parallel fan (CA-41, d88e97a9b), but the fan still runs at decode time,
  on the decode thread, inside poll().
- LLAMA_KVQ_ASYNC_PUBLISH (the #113 cv-wait join) measured 3x WORSE than
  sync at 31K: 1.7 vs 5.6 t/s (CA-44, gh #113).
- Tier-2 kernel path is parity at shallow ctx: 55.80 vs 56.02 t/s q8
  (CA-55). The slowdown is depth/paging, not kernel or store overhead.
- Memory: pages = 16 pinned = 9843 MiB at ship shape (CA-68 activation
  proofs, job 115, 126K prompts, 15 chunks published per arm).
- OPEN mechanism question: the kvq-diag dtor counters never printed, so the
  exact per-token H2D byte split (tail upload vs coarse read-back) is
  unconfirmed; the wall-time slope above is the ground truth gh #110 acts on.

## 1. Code map (file:line anchors @ fb4a28252)

### 1.1 Publish trigger sites (decode-time, stalls on fit)
- src/llama-context.cpp:2066-2072: process_ubatch polls the store per ubatch;
  comment states the packed path engages only for decode shapes; prefills
  stay dense.
- src/llama-kvq-store.cpp:1388-1452: poll() - accepts one sequence, one
  consecutive run of positions, n <= 64 (line 1415). Any prefill ubatch
  (n > 64) declines -> is_packed = false -> NO publish during prefill.
- src/llama-kvq-store.cpp:1428-1447: ring branch sets rg_ok/st_ok, computes
  the incremental tail-upload window (gh #66, lines 1435-1443), then calls
  publish_chunks(seq_id) at line 1447 - once per accepted (decode) ubatch.
- src/llama-kvq-store.cpp:1978-2051: publish_chunks(). Boundary =
  kvq_test_publish_boundary(ub_lo[0], n_crow) (line 1989); the static
  function (src/llama-kvq-store.h:123-126) floors ub_lo to the whole chunk
  BELOW the ubatch - rows this graph writes stay precise. A publish whose
  worker is still fitting is skipped (lines 1983-1986, gh #64 rule: new rows
  ride the precise tail). Sync path runs the fit INLINE on the decode thread
  (lines 2043-2050) - this is the decode stall; async path hands to the
  worker (lines 2023-2041) and decode joins later.
- src/llama-kvq-store.cpp:2058-2098: publish_fit_range() - the gh #64
  (layer, head, K/V) fit fan + per-page device uploads of kc/vc/tab.
- src/llama-kvq-store.cpp:2101-2119: finish_publish() - n_coarse moves to
  the bound ONLY here, after every section is on the device.
- src/llama-kvq-store.cpp:2122-2137: join_publish() - the decode thread's
  pub_cv.wait (line 2127) - the #113 serialization point.

### 1.2 Fetch/join path (per decode token)
- src/llama-kvq-store.cpp:2143-2242: build_decode_graph(). Join trigger at
  2166; gh #40 prefetch anchor for layer il+lead at 2170-2214 (score_topk
  over the coarse tier + tail view, 2191-2205); the op tail views at
  2222-2231: n_tail = min(ub_hi, n_cell) - n_coarse (line 2226) - the tail
  the packed attention scans grows as n_coarse lags p1; kvq_attn wired at
  2236-2239 with n_coarse_cur and the f16 resident tiles (CA-70).
- src/llama-kvq-store.cpp:1256-1280: issue_tail() - occupied-cells-only
  incremental tail upload over the host ring (gh #66).
- src/llama-kvq-store.cpp:1560-1597: plan_stream() - the prefetch plan: top-k
  selected coarse rows not already resident become misses (1591-1594) and
  are placed into free slots (place(), 1496+).
- src/llama-kvq-store.cpp:1600-1658: gather() + upload() - fetched rows from
  the pinned ring into staging, then ridx + rows to the device in one block.

### 1.3 Resident-set selection (what is resident today)
- src/llama-kvq-store.h:20-24: resident slots of a (layer, kv head) =
  [0, n_sink) pinned sinks, [n_sink, n_sink + cap) LRU slots. cap comes from
  llama_kvq_resident_slots() = params.resident_cap.
- src/llama-kvq-params.h:23-26: resident_cap = 4096, n_sink = 4,
  prefetch_n = 1024.
- src/llama-kvq-store.cpp:1098-1106: on use_seq, slots [0, n_sink) are
  pre-assigned row = slot (sinks pinned, never requested, not in the
  bitmap). Everything else enters residency only via place() after a
  score_topk request. Rows below n_coarse that are neither sink nor
  requested stay in the coarse tier only; rows in [n_coarse, p1) ride the
  precise tail window (scanned every token by kvq_attn, 1.2 above).

### 1.4 Graph-build eligibility
- src/llama-graph.cpp:80-133: llama_graph_kvq_eligible() - default-off,
  tier VRAM/HOST, flash + causal, n_seq_max == 1, loop_passes == 1,
  head 128/256, non-CPU device with kvq-attn support.
- src/llama-graph.cpp:140-145: llama_graph_kvq_build_gate() - live-cparams
  re-check at build time (gh #78; store registration alone never enables
  the packed path).
- src/llama-kvq-store.cpp:2161-2216: the ring branch of build_decode_graph
  additionally needs backend_main; the prefetch anchor gates placement via
  kvq_test_pf_place + kvq_test_pf_bounds.

## 2. M1: publish-during-prefill

### 2.1 Mechanism being fixed
Today the ONLY publish trigger is poll() on a decode ubatch
(1.1). The whole-chunk-below-ubatch boundary means a generation of G tokens
publishes at most G/8192 chunks. At 127K: 3 of ~14 chunks published, so
~104K rows stay precise for the whole generation - every token scans a
six-digit-row tail window, and the decode thread additionally stalls ~11 s
(on the sync fan) at each of the 3 crossings.

### 2.2 Design
Pre-publish chunk k during prefill of chunk k+1; publish everything below
the prompt frontier before the first decode token.

- Trigger: a second publish call site keyed on the PREFILL ubatch frontier.
  poll() currently declines n > 64; add a prefill-frontier path that does
  NOT set is_packed (prefill stays dense - the packed graph shape must not
  change) but still performs the ring bookkeeping (rg_ok/st_ok = p1,
  tb watermark) and calls publish_chunks with ub_lo[0] = the frontier.
  Alternative (simpler, picked): one upfront publish fired at the LAST
  prefill ubatch (or first decode poll) with bound = chunk-floor(prompt
  length): known prompt length, one reserve, one fan. Per-chunk pipelining
  (publish chunk k during prefill of k+1) only matters when the fit cannot
  keep up with prefill; at ~11 s/chunk post-#64 vs multi-minute 127K
  prefills it can. Keep the pipelined variant as the fallback if a future
  codec fit gets slower.
- Fit stays the gh #64 fan: publish_fit_range() is reused unchanged. What
  changes is the calling context (prefill, not decode poll) and the join
  discipline below.
- Async handoff + join discipline: keep the existing worker handoff
  (2023-2041) but NEVER join from a decode step. Joins happen (a) at the
  next publish start (lines 1983-1988 already do this), (b) at
  set_n_coarse (line 1123 already does this), (c) at teardown. While the
  worker fits, decode proceeds with rows riding the precise tail (the
  1983-1986 skip rule). This is the deliberate inversion of #113: the
  cv-wait made the decode thread wait per token; here the decode thread
  never waits at all - the only waiters are the next publish and teardown.
  The existing async mode is NOT flipped on by default; LLAMA_KVQ_ASYNC_
  PUBLISH stays as-is until #113 is re-tested after this lands (CA-44
  caveat: not re-tested post-#109).
- Upfront bound vs pool capacity: reserve(seq, bound) (line 1993) must
  cover bound/n_crow pages. 16 pages x 8192 rows = 131072 rows -> the
  full 127K prompt fits exactly (CA-68 saw 15 chunks per arm). Prompts
  beyond pool capacity: publish the lowest chunks that fit, leave the rest
  precise, and log the split (reserve failure already warns, 1994-1996).
  NO new pinned RAM: the 9843 MiB / 16-page pool is allocated at init
  regardless (CA-68); M1 only moves WHEN pages are touched (prefill instead
  of decode). Pinned headroom risk shifts earlier in the run - verify the
  pool allocation still happens before prefill, not lazily at first
  publish (check at implementation time; if lazy, force it at store init).
- Correctness ordering: publish memcpy sources are the q8_0 cache cells
  (lines 2007-2019), so the upfront publish must run AFTER the prefill
  ubatches wrote those rows into the cache (post-prefill hook satisfies
  this trivially; per-chunk pipelining must publish only rows below the
  completed-ubatch frontier - the same whole-chunk rule, with ub_lo = the
  last COMPLETED prefill frontier).
- Graph shape: n_coarse moves before the first packed graph is ever built,
  so the first decode graph is built once with the final tail geometry -
  fewer graph rebuilds, direct relief for the #114 graphs-reused = 0 churn
  during generation (the mid-gen publish -> rebuild -> 130-build pattern in
  the gh #110 comment). The score_topk prefetch anchor and kvq_attn views
  read n_coarse at build time (2192, 2224) - no new tensor shapes, just an
  earlier, stable value.

### 2.3 Invalidation / rollback interaction
- set_n_coarse (1122-1146) is the only rollback path and already joins any
  in-flight publish first (1123, gh #64: never roll back past an in-flight
  publish), forgets non-sink slots holding rows >= n (1133-1143), resets
  base/tail records, and synchronizes. Upfront publishing does not add a
  new rollback path; it makes rollbacks cross MORE published rows, so the
  forget loop and the device page-table rebuild must be exercised at depth
  (gate cell G4 below adds a seq_rm-after-upfront-publish unit cell).
- Prompt-cache hit: on a cached prefix, positions resume at p0 > 0. The
  upfront bound must be recomputed from the RESUMED frontier (never assume
  p0 = 0); rows below p0 that the ring no longer holds must not be
  republished - the reserve/bound arithmetic keyed on ub_lo handles this
  as long as the trigger reads the live frontier, not the prompt length.
  Published rows are pure functions of ring cells, so a stale page after
  rollback is dropped by set_n_coarse + buffer clears; no refit needed for
  rows that never changed.
- seq_rm below n then regenerate: same path as prompt-cache hit; the
  PENDING(#100) pending-assert family lives exactly on this
  publish-vs-build interleave - the upfront design removes the mid-gen
  publish that trips it, but the fix must land first (dependency, section 5).

### 2.4 Expected effect
- Decode-time publish stalls: 3 x ~11 s at 127K -> 0 (fits run during
  prefill, which already costs minutes at that depth).
- Tail window at decode start: [n_coarse, p1) shrinks from ~104K rows to
  gen tokens only -> the per-token tail scan and incremental tail uploads
  (issue_tail) stop scaling with depth.
- The coarse-tier scan over ~122K published rows remains (that cost moves
  to #67's WMMA port, not here). Expected 127K t/s: recover the boundary
  stalls + the depth-scaled tail term; the residual slope is the coarse
  scan. Honest bound: M1 alone should not be credited with flattening the
  full 140 us/token/1K rows slope - the re-measure cell (G2) splits the two
  terms (with vs without M2).

### 2.5 Cost / risk / gates
- Cost: 4-6 eng-days (prefill trigger + frontier bookkeeping, join
  discipline audit, prompt-cache/seq_rm cells, docs).
- Risks: (R1) lazy pool allocation moves the 9843 MiB pinned commit into
  the timed region - audit allocation site; (R2) prompts > pool capacity
  publish a prefix - document + log; (R3) the #100 pending-assert class
  resurfaces on the new prefill-time publish if the fix has not landed -
  hard dependency; (R4) interaction with tb watermark logic (1435-1443) if
  the first decode poll sees a much larger n_coarse - the discontinuity
  branch (re-upload window once) must be unit-tested.
- Gates: G1 kvq ctest suite incl. test-kvq-store.cpp publish-boundary +
  new prefill-frontier cells (G4 rollback cell); G2 the CA-55-style cli
  depth cells (31K/65K/127K tg128, chunks_fit + t/s + graphs-reused with
  the #114 instrumentation); G3 test-kvq-fidelity sim unchanged-green;
  band gate INFO-ONLY per s4.2 unless the shaped-sim row lands.

## 3. M2: tail-window capping of the resident scan

### 3.1 Mechanism being fixed
kvq_attn's tail view (2226-2230) spans [n_coarse, p1). With M1 the window
starts small, but ANY path that leaves rows unpublished (pool exhaustion,
2.2 R2, or a pre-M1 config) re-grows it without bound; the per-token scan
and the gh #66 incremental uploads then scale with depth again. M2 makes
the window structurally bounded instead of best-effort bounded.

### 3.2 Design
Bound the precise tail window at W rows: invariant p1 - n_coarse <= W +
n_ubatch_slack at every packed graph.

- New knob: kvq tail_cap (default W = 4096 rows; the ship-shape sink+window
  point is 128 + 256 = 384 - see 3.3 - but 4096 keeps one-chunk slack at
  n_crow = 8192; final default PENDING the shaped-sim quality row).
- Enforcement changes the publish trigger from "whole chunks below ub_lo"
  to "keep the tail under W": effective bound = min(chunk-floor(ub_lo),
  chunk-floor(p1 - W)). When p1 - W crosses a chunk boundary DURING decode,
  publish fires mid-generation exactly as it does today at ub_lo crossings -
  same code path, same worker fan, same join rules (never per token).
  With W = 4096 < n_crow the trigger fires once per 4096 gen tokens at
  minimum; a sub-chunk (rows-not-chunks, the CA-16 direction) publish would
  fire sooner but needs row-granular pages - OUT of scope here; chunk-level
  capping plus M1 is sufficient to stop unbounded growth, and the residual
  window is then a constant (<= W + n_crow), not a depth term.
- Scan bound: the tail view naturally caps because n_tail <= W + slack;
  the resident scan (sinks + LRU cap 4096 + prefetch_n 1024) is already
  depth-independent; the coarse scan is unchanged (again #67's cost).
- Skip-rule interaction: if the worker is still fitting when the cap
  boundary crosses (1983-1986), the window transiently exceeds W. Cap the
  overshoot by preferring sync fan for cap-triggered publishes when
  p1 - n_coarse > 2W (the fan is ~11 s/chunk; overshoot is bounded and
  rare). Alternative: let it ride and document the transient bound
  2W + n_crow. Pick the ride-and-document option first - it keeps decode
  off the fit thread entirely (the #113 lesson), and the transient is
  self-healing at the next boundary.
- Memory: no new buffers. The window cap only moves n_coarse EARLIER, so
  it consumes pages earlier - same pool, same 9843 MiB ceiling; combined
  with M1 the upfront publish already owns the pages, and cap-triggered
  publishes reuse them in address order.

### 3.3 Quality interaction with the shaped row
Capping the precise window means rows older than W are served ONLY by the
coarse tier (plus sinks + resident LRU). Quality therefore rests on the
shaped-attention evidence: sink 128 + window 256. The existing sim evidence
is partial-depth; the parallel shaped-sim lane will land the full-depth row.
[PENDING CITATION: shaped-sim lane full-depth KLD/top-1 row - insert when
the lane lands; until then M2's quality claim is provisional and the band
gate cannot be credited.] If the full-depth row fails the band, W must grow
(or M2 is capped to depth bands with measured band parity), which trades
slope flattening for publish frequency - the G2 cell measures exactly this
tradeoff curve.

### 3.4 Expected slope change
Measured: ~140 us/token per 1K coarse rows (29.35 -> 15.66 t/s across
31K -> 127K). Mechanism decomposition is pending the diag counters (0 OPEN),
so the split below is an expectation, not a claim:
- The depth-proportional term attributable to the tail window (scan views +
  uploads scaling with p1 - n_coarse) -> flattened to a constant by M2;
  with M1 it starts flat.
- The term attributable to the coarse-tier packed scan over published rows
  is NOT addressed by either mitigation; it is #67's WMMA port (PENDING
  #67: the kvq_coarse 13.38 ms/launch @122880 rows SIMT floor vs the MMA
  projection - numbers move when the e2e cell lands).
- Success criterion: after M1 + M2, 127K t/s >= 65K t/s measured today
  minus the coarse-scan residual, i.e. the depth slope vs published rows
  flattens measurably in the G2 cell; the absolute 127K number is quoted
  only after #67 lands.

### 3.5 Cost / risk / gates
- Cost: 5-8 eng-days (trigger change + transient-bound docs + rollback
  cells + quality re-runs).
- Risks: (R5) quality regression beyond the shaped row - gated on the
  PENDING shaped-sim citation; (R6) cap-triggered publishes during decode
  re-introduce stalls if the ride-rule is violated - the join discipline is
  the same audit as M1 R3; (R7) W too small floods the worker with
  cap-triggered publishes (one per W gen tokens) - W = 4096 bounds this at
  ~1 publish per 32K tokens of early-gen, tapering; (R8) interaction with
  the gh #66 tb watermark discontinuity branch - same unit cell as M1 R4.
- Gates: same suite as M2 needs: G1 ctest + new cap-invariant cells
  (p1 - n_coarse <= W + slack after every poll, incl. skip-rule transients);
  G2 cli depth cells (slope measurement, chunks_fit, graphs-reused);
  G3 fidelity sim; G4 rollback (seq_rm below a cap-published bound);
  band gate PENDING the shaped-sim row.

## 4. Dependency order

1. #100 pending-assert fix - HARD prerequisite for M1 (its repro is the
   publish-vs-build interleave M1 reshuffles). PENDING(#100): the V100 cell
   numbers quoted anywhere in the G2 gates change when it lands.
2. M1 publish-during-prefill (section 2) - independent of kernel work;
   lands first; re-measure G2.
3. M2 tail-window capping (section 3) - builds on M1's trigger/join
   machinery; quality claim gated on the shaped-sim full-depth row.
4. #67 WMMA e2e (CA-70 landed the tiles + kernel, ship-gated; the e2e cell
   is the remaining GO proof) - addresses the coarse-scan residual neither
   mitigation touches. PENDING(#67): the 127K absolute t/s targets and the
   coarse-floor numbers in 3.4 are provisional until it lands.
5. #113 async-publish redesign - after M1, re-test LLAMA_KVQ_ASYNC_PUBLISH
   before touching it again; the M1 join discipline may close it as
   won't-fix-need-gone.
6. #114 graphs-reused instrumentation - M1 should collapse the mid-gen
   rebuild churn; the counter must exist to prove it (small, land before
   the G2 cells).

## 5. TL;DR gate matrix

| Mitigation | Eng-days | Top risk | Proven by | Blocked by |
|---|---|---|---|---|
| M1 prefill publish | 4-6 | #100 assert class, lazy pool alloc | ctest + cli depth cells + fidelity sim | #100 fix |
| M2 tail cap | 5-8 | shaped-row quality | ctest cap cells + cli depth cells + band (pending sim row) | M1, shaped-sim row |
| Re-measure | 1-2 | - | CA-55-style 31K/65K/127K cells + #114 counter | #100, #67 for absolute numbers |
