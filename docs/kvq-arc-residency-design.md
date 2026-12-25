# kvq ARC-style graded KV residency - design (owner-gated, no code)

Status: DESIGN ONLY. Nothing here is implemented. Every owner decision point
at the end must be ruled before any implementation leaf is planned.

Plan tree: plans/kvq-no-loop, leaf 04 (plans/kvq-no-loop/04-arc-residency-spike.md).
Composes with branch 03 (prefill write-path pipelining); this document covers
the READ/PROMOTION path only.

## 1. Current state (all claims cited)

### 1.1 The three stores of a kvq row

The store keeps a row of one position in up to three forms at once:

1. VRAM resident precise row: `rkv` (q8_0 [D, cap_tot, G, 2]) with the slot
   table `ridx` (src/llama-kvq-store.h:86-88). Optionally a pre-decoded f16
   tile copy (`tk16`/`tv16`, src/llama-kvq-store.h:97-101, issue #67 round 3).
2. Host q8_0 mirror row: every published chunk's rows live in a pool page,
   section `rows: q8_0 rows [G][rows][K row, V row]` (src/llama-kvq-pool.h:15).
   They are copied there at publish (src/llama-kvq-store.cpp:2295-2302) and
   read back by the gather path via `h_rows_ptr` (src/llama-kvq-store.h:1240-1242).
3. Fitted codes: per-chunk K codes `kc`, V codes `vc`, codec tables `tab`
   (src/llama-kvq-pool.h:16-18; device tensors src/llama-kvq-store.h:83-85).
   The fit fan reads the q8_0 `rows` section and writes codes
   (src/llama-kvq-store.cpp:2367-2374).

Compressed-vs-recomputable, answered from the code: the store keeps BOTH the
q8_0 rows and the codes. Consequences:

- Codes are recomputable from the retained q8_0 rows (re-fit) at any time;
  the re-fit path exists (`dkc`/`dvc`/`dtab` delta tables,
  src/llama-kvq-store.h:105-108, and the adaptive re-fit budget,
  src/llama-kvq-store.cpp:2358-2410).
- The q8_0 rows themselves are NOT recomputable by the codec. They enter only
  from the cache write path (the pinned host ring, src/llama-kvq-store.cpp:1639-1650).
  Once a page is released, its rows are recoverable only by re-running the
  model over the source tokens (prefill), never by re-fitting.

So "cold" has two distinct levels, and any graded design must name them:
codes-dropped (cheap, host-side re-fit from rows) and rows-dropped (expensive,
model recompute).

### 1.2 Residency and eviction today

- Slot layout per (layer, kv head): `[0, n_sink)` hold the 4 pinned sinks,
  then `cap` evictable slots, then one trash slot; the unit of residency is
  one position's q8_0 K/V row, ROWS not chunks (CA-16)
  (src/llama-kvq-store.h:18-23). Defaults: resident_cap 4096, n_sink 4,
  chunk_rows 8192, lead 2, prefetch_n 1024 (src/llama-kvq-params.h:16-22).
- Sinks are pinned and never requested, so they never enter the eviction
  bitmap (src/llama-kvq-store.cpp:1247-1253); a coarse rollback keeps their
  slots (src/llama-kvq-store.cpp:1280-1290).
- The plan path per ubatch: the device score/topk op (`ggml_kvq_score_topk`,
  ggml/include/ggml.h:497-500, wired at src/llama-kvq-store.cpp:2623-2624)
  reads the packed coarse codes of [0, n_coarse) plus the precise tail and
  produces top-k ids + scores, read back into `h_sel`/`h_val`
  (src/llama-kvq-store.cpp:168-169). `plan_stream` unions the selections over
  the ubatch positions into the request bitmap `q.req`
  (src/llama-kvq-store.cpp:1794-1821), computes `miss = req & ~res`
  (src/llama-kvq-store.cpp:1822-1831), then `place` assigns free slots.
- Overflow handling: when more distinct rows are requested than slots,
  `cut_request` keeps the `n_req(n_top, L) = min(cap, n_top*L)` rows with the
  largest max score over the positions, ties by row
  (src/llama-kvq-store.cpp:1684-1730; `pf_scores` at
  src/llama-kvq-store.h:1300; `n_req` at src/llama-kvq-store.cpp:1554-1556).
- Eviction today is implicit LRU on slot stamps: a slot whose row is not in
  the current request is free; free slots are taken oldest-stamp first, then
  by slot order (src/llama-kvq-store.cpp:1732-1786, the `free_age` histogram
  over `q.slot_stamp`, src/llama-kvq-store.h:1050-1059). There is no writeback
  on eviction: the host q8_0 mirror already holds the row, so dropping a slot
  loses nothing (see 1.1).
- Everything runs on the worker thread (`plan_prefetch`/`run_prefetch`,
  src/llama-kvq-store.cpp:1789-1830, 1901-1903; submit path
  src/llama-kvq-store.cpp:404-417), off the decode thread. One in-flight
  prefetch per layer (GGML_ASSERT at src/llama-kvq-store.cpp:2077).

### 1.3 The coarse-region contract

"The smallest coarse region is one chunk; the prefetch selects prefetch_n rows
that are not sinks" (src/llama-kvq-store.h:55-57). Publish granularity is the
chunk (8192 rows); residency granularity is the row. `n_coarse` is the bound
the graphs read and only moves in `finish_publish` after every page section is
on the device (src/llama-kvq-store.cpp:2341-2344 comment, 2496-2502).

### 1.4 The prefill write path (branch 03 territory, read path must compose)

- Today: `prefill_poll` is synchronous - gate check, device `synchronize()`,
  then `publish_chunks` on the poll thread
  (src/llama-kvq-store.cpp:1668-1684).
- gh #64 async publish: the rows are copied into the pages synchronously; the
  fit fan + upload + `n_coarse` bump run on the worker via `pub_job`
  (declared src/llama-kvq-store.cpp:328, worker loop src/llama-kvq-store.cpp:344-401,
  handoff src/llama-kvq-store.cpp:2309-2325, fit fan `publish_fit_range`
  src/llama-kvq-store.cpp:2347+). `join_publish` applies or clears the result
  on the decode thread (src/llama-kvq-store.cpp:2537-2551); `set_n_coarse`
  joins before rolling back (src/llama-kvq-store.cpp:1270).
- Branch 03 paces this with `KVQ_PREFILL_WINDOW=<N>` (default 1, 0 = the old
  synchronous join-before-return behavior; `LLAMA_KVQ_PREFILL_SYNC=1` takes
  precedence) (plans/kvq-no-loop/master.md:87-93; plans/kvq-no-loop/03/02-ubatch-pacing.md:31-35).

### 1.5 Host-side cold storage exists in embryo

The pool already has the mechanisms a cold tier needs: per-page `want`/`drop`
flags (src/llama-kvq-pool.h:152-153), `give()` to release a page, and
`trim()` which frees host memory of free pages beyond `keep_bytes`, highest
page ids first (src/llama-kvq-pool.h:82-87). Nothing today decides WANT/DROP
by access temperature; pages live while `page_tab[c] >= 0`
(src/llama-kvq-store.h:1253-1255 asserts a chunk without a page cannot serve
its tables - so dropping a page also drops the chunk's codes and its
attention participation).

### 1.6 The baselines this design must not regress

- Decode: tier-2 (host codes) decode tg 39.6 tok/s on the kvq-ladder harness
  (socrates, VERDICT.txt; the +21% over dense q8 decode of the 2026-12-24
  ladder; plans/kvq-no-loop/03/03-integration-bench.md:28-29 and
  plans/kvq-no-loop/master.md:251-252: "Decode must stay >= 39 tok/s").
- Prefill: the pipelined build's gate is >= 2x the 140-165 tok/s tier-2
  prefill baseline, i.e. >= 280 tok/s (plans/kvq-no-loop/master.md:128-129,
  03/03-integration-bench.md:70-71). This design must be prefill-neutral.
- Engagement floor: resident_cap < chunk_rows (8192) means the packed path
  never engages (gh80 dense no-op; docs/looped-deployment.md section 7.7.1
  dial table, "resident cap" row). Any graded policy that delays admission
  can recreate this no-op at shallow ctx on 12 GB cards.

## 2. ARC concept mapping (explicit)

ZFS ARC keeps recently-referenced (MRU) and frequently-referenced (MFU)
pages, plus ghost lists holding identities of recently EVICTED pages to
detect scan patterns and re-tune admission. Mapping to kvq:

| ARC concept | kvq analog today | graded-design role |
|---|---|---|
| cached object | one position's q8_0 K/V row per (layer, kv head) (src/llama-kvq-store.h:22) | same object |
| MRU/L1 list | resident slots, recency = `q.slot_stamp` (src/llama-kvq-store.h:1054-1056) | hot tier |
| MFU signal | per-row max score over the readback `h_val` (src/llama-kvq-store.cpp:1700-1717) | score EWMA feeds victim choice and admission |
| Ghost list (T2) | NONE as a per-row structure; the nearest thing is the coarse score machinery: chunk codec tables (`tab`, src/llama-kvq-store.h:85) let `ggml_kvq_score_topk` produce approximate scores for EVERY row of the published region, resident or not (ggml/include/ggml.h:497-500) | the ghost signal already exists for free: score_topk sees non-resident rows every step. What is missing is a persistent per-chunk hit counter over those readbacks |
| Admission control | none - `place` admits every requested miss (src/llama-kvq-store.cpp:1822-1831); overflow only truncates via `cut_request` | new: filter which misses enter VRAM |
| Eviction target | oldest free slot (src/llama-kvq-store.cpp:1760-1786) | new: victim = lowest (score, recency) among non-requested residents |
| Scan resistance | weak: empty/old slots get age 255 (src/llama-kvq-store.cpp:1747-1750), otherwise a long scan flushes the set | ghost counters absorb sequential chunk sweeps |
| Writeback on eviction | not needed - the host q8_0 mirror persists (section 1.1) | demotion is free; this is why the design is cheap |
| Compressed vs recomputable | codes re-fit-able from q8_0 rows (src/llama-kvq-store.cpp:2367-2374); rows NOT re-fit-able (section 1.1) | two cold levels; only rows-dropped costs model recompute |

Key honesty point: a true ARC needs reference counts on everything. kvq only
has top-k score evidence (n_top ids per position per step,
`pf_scores(n_top, L)` at src/llama-kvq-store.h:1300 gates when the request
overflows). Scores for rows never surfaced by top-k are unknown. The design
below is therefore score-approximate ARC, not a faithful ARC, and says so.

## 3. Graded-tier design

### 3.1 Tiers

- HOT: the row occupies a VRAM resident slot (`q.ridx[o+s] >= 0`), optionally
  with its f16 tile fresh (`q.tiles_ok`, src/llama-kvq-store.h:1059). Exactly
  today's resident set, same cap, same sinks, same trash slot.
- WARM: the row lives in a pool page (`page_tab[chunk] >= 0`): q8_0 rows AND
  fitted codes present (device kc/vc/tab sections on device). Any WARM row is
  admissible to HOT by one gather + upload (existing fetch path,
  src/llama-kvq-store.cpp:1840-1900). This tier is the whole published
  region today; the design adds no new storage here.
- COLD-CODES: the page's codes are dropped (or never re-fit after some
  event); q8_0 rows kept in the page. Row re-enters WARM by a host-side
  re-fit from `rows_ptr` (the fit unit already works this way,
  src/llama-kvq-store.cpp:2367-2384). Cost: host CPU fit fan only.
- COLD-ROWS: the page is released (`give()` + `trim()`,
  src/llama-kvq-pool.h:79-87). Row re-enters WARM only by re-running prefill
  over the source tokens through the branch-03 pipeline.

Tier numbering caveat: COLD-CODES and COLD-ROWS are a PROPOSAL (decision D4).
The minimal design is HOT/WARM only, which is already a strict upgrade over
today because today's policy is a fixed cap with implicit LRU and no
admission control; graded HOT/WARM changes victim choice and admission under
the same cap and the same memory.

### 3.2 Why this is a strict upgrade over the fixed 4096 cap

Today: cap rows, oldest-stamp victim, every miss admitted, no temperature
signal beyond recency. Graded: same cap, same sinks, same trash slot, but

1. victims are chosen by (score, recency) instead of recency alone;
2. admission is filtered by ghost evidence, so one cold sweep cannot evict
   the whole hot set;
3. the effective hit rate of the resident set rises at equal VRAM.

Nothing removes a capability: pf cap, lead, bits, tiles all keep working; a
`LLAMA_KVQ_ARC=0`-style kill switch restores today's placement exactly
(decision D7 covers the default).

### 3.3 Invariants (hard)

- I1: sinks stay pinned: slots [0, n_sink) are never victims, never
  admitted-through the graded path (they bypass it exactly as today,
  src/llama-kvq-store.cpp:1247-1253).
- I2: never evict a row the current decode window needs: a row in `q.req`
  (the request bitmap of the ubatch being planned) or inside the precise tail
  window [n_coarse, ub_hi) (src/llama-kvq-store.cpp:1643-1650, tail views at
  2647-2653) is never a victim.
- I3: decode tier-2 tg >= 39.6 tok/s (section 1.6). Any measured regression
  stops the design (gate, not a goal to trade against).
- I4: never touch state an in-flight publish owns: any COLD action (page
  release, code drop) runs after `join_publish` (src/llama-kvq-store.cpp:2537)
  exactly as `set_n_coarse` already does (src/llama-kvq-store.cpp:1270), and
  honors `pub_state == 1` by deferring (the same defer the poll does,
  src/llama-kvq-store.cpp:2266-2271). The branch-03 window knob
  (`KVQ_PREFILL_WINDOW`, default 1) bounds how many publishes can be in
  flight; the cold path joins at most that many, bounded.
- I5: codes stay a pure function of cache contents (the determinism contract
  of the adaptive fitter, src/llama-kvq-store.cpp:2341-2344): residency
  decisions must not alter which codes are fitted, only which pages hold
  them. A COLD-CODES drop followed by a re-fit must reproduce byte-identical
  codes from the same q8_0 rows.

## 4. Algorithms (pseudo-code against real names)

### 4.1 New persistent state (proposal; decision D2 sizes it)

```
// per (layer-seq), chunk-granular, alive for the sequence lifetime:
struct arc_state {
    // ghost hits: times score_topk surfaced a row of this chunk while the
    // chunk had no resident row (the ARC T2 analog, fed by h_sel/h_val)
    std::vector<uint16_t> ghost_hits;   // [n_chunk], saturating
    // resident hits: times a requested row of this chunk was already resident
    std::vector<uint16_t> resid_hits;   // [n_chunk], saturating
    // decayed score EWMA per chunk, updated from h_val maxima
    std::vector<float>    score_ewma;   // [n_chunk]
};
```

Chunk granularity is chosen because the coarse-region contract makes the
chunk the unit the score machinery already speaks
(src/llama-kvq-store.h:55-57) and because per-row counters over
n_rows x G x L would be megabytes of new state (decision D2 can revisit).

### 4.2 Signal update (rides the existing plan pass, no new passes)

```
// inside plan_stream(l, st), after the req union loop per head g
// (src/llama-kvq-store.cpp:1794-1821):
for each selected (row, val) in l.h_sel/l.h_val that passed
        kvq_test_pf_sel_ok:
    c = row / n_crow
    if q.res bit row set:  arc.resid_hits[c] = min(resid_hits[c]+1, 65535)
    else:                  arc.ghost_hits[c] = min(ghost_hits[c]+1, 65535)
    arc.score_ewma[c] = a*score_ewma[c] + (1-a)*val_max_over_positions
```

Cost: O(n_top*L) per head per stream - the same loop `cut_request` already
runs (src/llama-kvq-store.cpp:1695-1717), so it is fused there, on the
worker thread, off the decode path.

### 4.3 Admission control (replaces unconditional place-miss)

```
// misses are currently admitted unconditionally (plan_stream -> place).
// graded: order the misses and admit the strongest first; the rest stay
// WARM (they remain servable via the coarse codes - today's cut path).
misses = req & ~res                                  // unchanged, :1822-1831
if |misses| <= free_slots:
    admit all                                        // today's behavior
else:
    rank misses by (score_ewma[c] + w*ghost_hits[c]) desc, row asc  // cut_request tie rule
    admit the first min(|misses|, free_slots)
    for the rest: ghost_hits[c] += 1                 // denied admission IS ghost evidence
```

Note the fallback keeps today's contract: when the request overflows slots,
`cut_request` (src/llama-kvq-store.cpp:1684-1730) still bounds the request to
`n_req(n_top, L)` before placement. Admission grading changes WHICH rows win
the slots, not how many.

### 4.4 Victim selection (replaces oldest-stamp-only)

```
// inside place(l, q, g, now), the victim side of the free-slot computation
// (src/llama-kvq-store.cpp:1732-1758):
for s in [n_sink, n_sink+cap):
    row = q.ridx[o+s]
    if row in q.req:      keep (I2)                  // stamp refreshed, as today
    else:
        victim_key[s] = (score_ewma[row/n_crow], now - q.slot_stamp[o+s])
        // lowest key wins: cold score first, LRU breaks ties - so pure
        // LRU is the special case score_ewma == const, the kill-switch
        // behavior
free the min(|misses|) victims by victim_key, oldest-first among equals
```

Demotion is a no-op write-wise: the row already lives in the host page
(section 1.1), so the victim just frees its slot (the existing
`layer::forget`, src/llama-kvq-store.cpp:216-230). No new copy path.

### 4.5 Cold levels (PROPOSAL, decision D4/D5)

```
// background, worker thread, AFTER join_publish (I4):
for chunk c in published chunks, oldest publish first:
    if page_tab[c] < 0: continue                     // already cold
    if score_ewma[c] < cold_thresh and ghost-only for K ubatches:
        if ruling allows COLD-CODES:
            drop the device kc/vc/tab sections of page c; mark refit-needed
            // page rows section STAYS (q8_0 mirror = the re-fit source)
        if ruling allows COLD-ROWS and score_ewma[c] < rows_thresh:
            pages->give(page_tab[c]); page_tab[c] = -1
            // recovery = re-prefill those positions via the branch-03 path
```

Bounds: at most `KVQ_PREFILL_WINDOW` (default 1) publishes can be in flight
(plans/kvq-no-loop/master.md:87-93); the cold sweeper joins before touching
any page the sweeper's snapshot lists, so it can never race a fit unit
reading `rows_ptr` (src/llama-kvq-store.cpp:2367). Sweeper cadence is a dial,
off by default until ruled.

Recovery of a COLD-ROWS row: a top-k hit on a chunk with `page_tab[c] < 0`
currently cannot happen (the tables are gone with the page,
src/llama-kvq-store.h:1253-1255 asserts). Under the proposal, such a hit
enqueues a targeted re-prefill of that chunk's positions through the
existing prefill path (the same ring + publish machinery, now async via
branch 03) - it does NOT invent a new fetch mechanism.

## 5. Interaction with the prefill pipeline (branch 03) and the window knob

- Branch 03 owns the WRITE path: rows land in pages, fit + upload + n_coarse
  run on the worker behind the prefetch jobs (section 1.4). This design owns
  the READ/PROMOTION path: which rows occupy the cap slots and which pages
  survive. The two meet only at the pool and at `pub_state`, and both sides
  already serialize on `join_publish` (src/llama-kvq-store.cpp:1270, 2537).
- The window knob is respected, not changed: I4 defers cold actions behind
  in-flight publishes, and the in-flight count is bounded by
  `KVQ_PREFILL_WINDOW` (default 1, 0 = sync). The design reads the knob once
  at store init like every other kvq env (the env read pattern,
  src/llama-kvq-store.h:644-650 class of knobs).
- Prefill scan resistance is the concrete win: a long prefill publishes many
  chunks in a burst; today nothing stops that burst from dominating the
  ghost-side picture at the next decode (there is no ghost side). With
  ghost counters, the burst raises ghost_hits for its own chunks without
  evicting decode-hot residents (admission filter, 4.3), and victims prefer
  low score_ewma (4.4).

## 6. Measurable success criteria

All rows measured on the existing kvq-ladder harness (socrates, same prompt
set and protocol as the 2026-12-24 ladder; paired same-session, medians of 3).

- SC1 (decode invariant, HARD): tier-2 decode tg >= 39.6 tok/s, the measured
  tier-2 baseline (plans/kvq-no-loop/03/03-integration-bench.md:28-29). Any
  build below this is a GATE FAIL regardless of other wins.
- SC2 (prefill unregressed): prefill tok/s >= the pipelined build's recorded
  row (branch 03's BENCH-VERDICT row; the branch gate is >= 280 tok/s,
  03/03-integration-bench.md:71). The graded design alone must move this
  row by less than run noise (r3 spread, cf. the +-0.05 t/s W1 spread,
  docs/looped-deployment.md section 7.4).
- SC3 (capacity multiple, stated): at the SAME resident_cap and VRAM as the
  baseline, resident hit-rate - rows served from slots without a fetch,
  measurable from the existing T=1 counters (`n_pf_fires`/`n_pf_rows`,
  src/llama-kvq-store.h:139-141) plus one new ghost-hit counter - must
  improve by >= 2x at 128K ctx (i.e. pf_rows per decode token halves). The
  honest framing: graded residency buys effective capacity, not VRAM; the
  claimed multiple is hit-rate multiple at fixed VRAM, reported as measured,
  not projected.
- SC4 (identity): default-off byte-identity holds (parity cell P4 doctrine,
  docs/looped-deployment.md section 7.2), and the env-off path of the graded
  policy reproduces today's placement decisions exactly (kill-switch
  equivalence of 4.4).
- SC5 (footprint): pinned-RAM ceiling printed at enable (existing budget
  print, docs/looped-deployment.md section 7.3 OOM paragraph) must not grow
  beyond the stated ghost-state size (chunk-granular: ~3 arrays x n_chunk
  x 2-4 bytes; hundreds of KiB at 256K ctx - to be stated exactly in any
  implementation plan, not now).

## 7. Top 5 risks

1. Decode regression via plan-path latency: the signal update (4.2) fuses
   into the same worker pass as `cut_request`; the worker also carries the
   branch-03 async publish. Worst case: prefetch jobs queue behind a publish
   fit (the ordering hazard the worker loop already manages,
   src/llama-kvq-store.cpp:346-349) and the lead=2 lookahead window is
   missed, dropping hit rate below SC1. Mitigation: the signal update is
   O(n_top*L) integer work, orders of magnitude below the fit fan; gate on
   SC1 measured first.
2. Score evidence is top-k-truncated: scores exist only for rows score_topk
   surfaced; a hot row that falls out of every top-k list for K steps has a
   stale score_ewma and can be evicted wrongly (cold-row churn). This is
   the fundamental approximation vs true ARC. Mitigation: recency tie-break
   (4.4) and the ghost counter only grows via explicit evidence.
3. Chunk-boundary thrash: n_coarse advances in chunk steps
   (src/llama-kvq-store.cpp:2268-2273); admission ranking by chunk-level
   EWMA can oscillate at boundaries when two chunks straddle the attention
   focus, re-admitting/evicting in turns. Mitigation: hysteresis on
   admission (a denied chunk needs ghost_hits >= 2 before it outranks a
   resident one) - a dial, default conservative.
4. Race with async publish / pool trim: COLD-ROWS release (`give` + `trim`,
   src/llama-kvq-pool.h:79-87) racing a worker fit that reads `rows_ptr`
   would corrupt the fit. Mitigation is structural (I4: join_publish before
   any cold action; the sweeper runs on the same worker that fits, so the
   ordering is total) but must be proven by a dedicated test cell before
   any COLD ruling.
5. Engagement-floor interaction (gh80): a policy that delays admission at
   shallow ctx can leave chunks_fit == 0-style no-ops on 12 GB cards where
   cap is already at the 8192-row chunk floor (docs/looped-deployment.md
   section 7.7.1, resident cap row). Mitigation: admission filter activates
   only when |misses| > free_slots, which at cap >= chunk_rows stays rare
   at shallow ctx - the filter is structurally inert exactly where the
   floor bites.

## 8. Owner decision list (each answerable yes/no)

- D1: Adopt the graded HOT/WARM scheme (victims by score-then-LRU, admission
  filter on overflow) as described in sections 3-4, keeping the resident cap
  and sinks exactly as today?
- D2: Ghost/score state at CHUNK granularity (section 4.1) rather than
  per-row?
- D3: Signal update fused into the existing `cut_request`/plan pass on the
  worker thread (section 4.2), adding no new device work?
- D4: Build the COLD-CODES level (drop device code sections, keep q8_0 rows,
  re-fit on demand) at all?
- D5: Build the COLD-ROWS level (page release + re-prefill recovery through
  the branch-03 path) at all, or defer behind a separate ruling?
- D6: Tie the cold threshold to the existing adaptive-bits class evidence
  (sink/window/aged classes and the frob budget, src/llama-kvq-store.cpp:2352-2360)
  rather than a new standalone EWMA dial?
- D7: Ship the graded policy behind an opt-in env (`LLAMA_KVQ_ARC=<policy>`,
  unset = today's placement byte-for-byte) rather than as the default
  placement?
- D8: Exclude the f16 tile refresh cost from the admission ranking in v1
  (tiles treated as a pure accelerator of whatever is resident,
  src/llama-kvq-store.h:97-101), adding tile-awareness only if SC3 misses?

End of design. Implementation sizing and leaf breakdown happen only after
these rulings.
