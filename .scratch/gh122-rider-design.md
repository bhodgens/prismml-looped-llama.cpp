# gh #122 rider design: pad tail views + publish-gated epoch bump

Status: DESIGN ONLY, no code applied. Tree: looped-qwen35 (Mac worktree,
/Users/caimlas/git/prismml-looped-llama.cpp). Line numbers verified at tip this
worktree. Handoff: the sibling session owns llama-kvq-store.cpp (CA-72 rounds);
the sibling applies these hunks when store.cpp frees up. NO store.cpp edit was
made by this lane.

## 1. Problem recap (file:line at tip)

The CA-29 epoch gate invalidates every decode token:

- poll() runs `is_packed = true; epoch++` on EVERY accepted packed ubatch
  (store.cpp:1609-1610; `epoch++` at 1611 in the ring branch of poll()).
- packed_epoch() rides graph_params (llama-context.cpp:3489,
  `kvq_epoch = kvq_gstore->packed_epoch()`, store.h:894).
- llm_graph_params::allow_reuse hard-fails on any kvq_epoch change
  (llama-graph.h:1128-1130) -> graphs reused = 0, one full rebuild per token.

The gate is conservative because three per-token-changing shapes are baked into
the graph:

1. Tail views `[D, n_tail, G, 1]` with `n_tail = max(0, min(ub_hi, n_cell) -
   n_coarse)` (store.cpp:2556-2561): ne[1] grows by 1 every token.
2. op_params[1] = n_coarse in ggml_kvq_attn (store.cpp:2577-2580) and
   ggml_kvq_score_topk (store.cpp:2521): moves only at publish (every 8192
   rows), harmless alone.
3. The prefetch anchor's k_pf/v_pf views re-derive n_tail/n_coarse
   (store.cpp:2514-2519).

CAUTION (from the second analysis lane, gh #114 comment 4): the epoch bump is
LOAD-BEARING today. A naive NO_EPOCH_BUMP freeze yields WRONG NUMERICS because
the tail views still move. The only correct fix shape is: pad the views to a
fixed extent (Cause 1+3) AND gate the bump on the publish boundary (Cause 2),
together, in one rider.

## 2. Hunk 1 - pad the tail views (store.cpp:2556-2561, ring branch of
   build_decode_graph)

Current:

```cpp
const int64_t n_tail = std::max<int64_t>(0, std::min<int64_t>(ub_hi[cur], n_cell) - n_coarse_cur);
ktail = ggml_view_4d(ctx, tb.k, D, n_tail, G, 1, nb0, ROW, tb.k->nb[1]*n_cell, (size_t) n_coarse_cur*nb0);
vtail = ggml_view_4d(ctx, tb.v, D, n_tail, G, 1, nb0, ROW, tb.v->nb[1]*n_cell, (size_t) n_coarse_cur*nb0);
```

Change: pad n_tail up to a build-time constant bucket:

```cpp
static int64_t kvq_pad_tail(int64_t n_tail) {
    // fixed extent so the graph topology is stable between publishes
    return (n_tail + KVQ_TAIL_PAD - 1) / KVQ_TAIL_PAD * KVQ_TAIL_PAD;
}
const int64_t n_tail_raw = std::max<int64_t>(0, std::min<int64_t>(ub_hi[cur], n_cell) - n_coarse_cur);
const int64_t n_tail = kvq_pad_tail(std::min<int64_t>(n_tail_raw + KVQ_TAIL_PAD, n_cell - n_coarse_cur));
```

with `KVQ_TAIL_PAD = 1024` (a new store.h constant next to the other test
params, store.h ~:20-30 region). Clamp to `n_cell - n_coarse_cur` so the view
never leaves the ring buffer.

Where the padding is masked: the packed attn kernel already receives n_coarse
and reads tail row r as `coarse + r`; rows past n_tail_raw are garbage-after-tb
watermark but never valid. Two mask options, pick (a):

(a) Kernel-side row bound (preferred, no new tensor): pass the VALID row count
    alongside the padded view. The kvq_attn CUDA kernel iterates tail rows
    against its existing per-stream bounds; add `n_tail_valid` to op_params
    (C1b reserved slots [13..15] in ggml.h:643-646 are free; use [13]).
    Kernels read it at runtime - no kernel topology change, only a bound.

(b) Mask tensor: f16 mask [n_tail, 1] set per ubatch via set_inputs. Rejected:
    adds an input tensor class and per-token H2D for a row bound a scalar
    covers.

The same padding applies to the prefetch anchor views (store.cpp:2514-2519):
identical k_pf/v_pf construction, same kvq_pad_tail, same valid-row param on
the score_topk op (reserved slot [14] per the C1b comment).

Max extent bound: n_tail_raw can reach n_cell - n_coarse (full ring below the
watermark between publishes). At ship shape n_cell = 33024 rows; the pad
bucket caps view growth at +1024 rows per bucket crossing, i.e. the topology
changes at most (n_cell/1024) times per publish interval instead of every
token.

## 3. Hunk 2 - publish-gated epoch bump (store.cpp poll(), ring branch)

Current (store.cpp:1609-1611):

```cpp
    is_packed = true;
    epoch++;
    return true;
```

Change: bump only when the graph topology actually changed - the publish
boundary (n_coarse moved) or the pad bucket moved:

```cpp
    is_packed = true;
    const int64_t n_tail_raw = std::max<int64_t>(0, std::min<int64_t>(ub_hi[0], n_cell) - q.n_coarse);
    const int32_t pad_bucket = (int32_t) kvq_pad_tail(n_tail_raw);
    if (q.n_coarse != epoch_n_coarse || pad_bucket != epoch_pad_bucket) {
        epoch++;
        epoch_n_coarse  = q.n_coarse;
        epoch_pad_bucket = pad_bucket;
    }
    return true;
```

New seq_state members (store.h seq_state struct): `int32_t epoch_n_coarse = -1;`
and `int32_t epoch_pad_bucket = -1;` (sentinels force the first bump after
use_seq). These live per-sequence because n_coarse is per-seq; the packed path
is single-seq (OQ4) so one field pair suffices, but keeping them in seq_state
keeps release_from/use_seq correct. Reset both sentinels in use_seq (store.cpp
:1098-1106 region) so a sequence switch always re-bumps.

finish_publish (store.cpp:2405-2410) sets `seqs[pub_seq].n_coarse = bound` -
the NEXT poll() then sees q.n_coarse != epoch_n_coarse and bumps once. No
change needed at the publish site itself: one rebuild per publish, at the
first token after publish (correct: the views must re-derive their n_coarse
offset and op_params[1] then).

Discontinuity safety: context shift / resubmit goes through use_seq /
release_from, which resets the sentinels -> epoch bumps. The tb_lo fallback
path (discontinuity re-upload, store.cpp:1602) does not change graph topology
(only the upload watermark), so no bump there.

## 4. Hunk 3 - the semantics guard the rider cannot skip

The sibling lane's correction stands: without Hunk 1, Hunk 2 is wrong numerics.
Gate the rider with a build-time assert in build_decode_graph:

```cpp
GGML_ASSERT(n_tail == kvq_pad_tail(n_tail)); // padded: epoch may hold across tokens
```

plus the existing graph_params kvq_epoch comparison (llama-graph.h:1128)
left untouched - reuse is safe exactly because the baked shapes are now
publish-stable.

Byte-identical-output gate (from the issue): run the CA-41 md5 recipe pre/post;
the padded rows must be masked (Hunk 1 option a) so the compute result is
unchanged. T20 + test-kvq-store green; graphs-reused > 0 at steady-state
decode is the pin.

## 5. Cost bound for the <= 0.3 ms/token claim

Direct measurement (this lane, socrates:0 RTX 3090, kvq-3090-verify build
c4d940b39 + a 1-line kvq-diag timer inside the miss branch of
llama_context::decode, model looped-omega0 T=1, -c 33024, 20352-tok prompt,
-n 64, LLAMA_LOOPED_PASSES=1, GPU idle):

- graphs reused = 0, 64 eval runs -> 1.00 rebuilds/token confirmed on tip.
- model.build_graph CPU wall per rebuild: median 1.41 ms, max 1.93 ms,
  n=107 (log: .scratch/gh114-counters/buildtime2.log).
- decode period in the same run: 23.7 ms/token -> rebuild is ~5.9% of the
  3090 cell period (GPU not saturated in that short cell).

Why the rider claim stays <= 0.3 ms/token (and does NOT inflate to 1.4):

1. The 1.41 ms is the 3090 HOST (desktop Threadloper-class, 12 threads) and a
   short-cell decode where GPU queues are shallow; the recovery claim is
   written against the R9700 127K ship cell (156-161 ms/token, CA-52).
2. On the ship cell the decode thread is GPU-bound: the scan term alone is
   ~132 ms GPU-busy (gh89 H2). The build runs on the CPU ahead of
   graph_compute_async and overlaps the previous token's GPU work except at
   the sync points; the recoverable share is the CPU portion that actually
   delays dispatch - bounded by the CA-55 parity anchor (t2 55.80 vs q8 56.02
   t/s at shallow ctx = 0.07 ms/token for ALL packed overhead incl. rebuild)
   and the pre-publish pp bound 7-9% of a 64-token prefill ubatch
   (~0.13-0.30 ms/token, memo docs/gh114-64-110-tier2-mechanism.md:81).
3. The 3090 direct measurement therefore reads as the CPU COST of a rebuild
   (1.4 ms), not the recoverable WALL share; on R9700 the wall share is what
   the rider claims (<= 0.3 ms/token). Where the queue is deep (127K), build
   hides; where it is shallow (31K on 3090, 27 ms period), rebuild is 5.9% -
   that is the post-mma regime where the issue says priority inverts to 1%+.

Rebuild-rate arithmetic (the denominator, see gh #114): rebuilds drop from
1/token to 1/publish = 16 publishes per 127.5K pass (resub cellA logs: 15
chunks) plus <= 32 pad-bucket crossings at KVQ_TAIL_PAD=1024 - call it <= 48
rebuilds per 127.5K instead of 127,500. Recovered CPU time = (127500-48) x
rebuild_wall_share.

## 6. Risk register

- Prefetch anchor state machine across skipped rebuilds: the gh #109 build-site
  join (store.cpp:2501-2509) already completes a pending anchor host-side
  before re-placing; with reuse the anchor simply is not rebuilt - the placed
  trig fires in the reused graph. The `tt.pf_ids` last-built marker (store.cpp
  :2530) keeps pointing at the reused node. Add to the gate: pf_placed/pf_fires
  counters unchanged vs tip in a 31K cell.
- Tile pointer wiring (gh #116, store.cpp:2563-2574): tiles_up gates whether
  tile pointers enter the args; a skipped rebuild keeps the graph's baked
  choice. If an upload races a reused graph the tile-free path was baked -
  conservative and safe (matches today's behavior for that ubatch class).
- KVQ_TAIL_PAD bucket churn: with n_tail growing 1/token, a bucket crossing
  every 1024 tokens still reuses > 99.9% of tokens. No additional knob needed.

## 7. Handoff note for the sibling

All three hunks touch llama-kvq-store.cpp (2556-2561, 2514-2530, 1609-1611),
llama-kvq-store.h (seq_state members + KVQ_TAIL_PAD), ggml/include/ggml.h
(C1b reserved slots [13]/[14] comment), and the CUDA kernel bound read (op
dispatch + kernel arg, leaf 02a territory). The llama-graph.h gate (1128) and
llama-context.cpp graph_params (3489) are UNCHANGED. Apply order: Hunk 1 then
Hunk 2 in one commit; Hunk 3's assert rides along. Never ship Hunk 2 alone.
