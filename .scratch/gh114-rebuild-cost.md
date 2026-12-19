# gh #114: graph-rebuild-per-token cost at depth - quantified

Status: analysis + one cheap measurement cell. Tree: looped-qwen35.
Evidence: existing tier-2 logs (resub-gh71-results cells, gh110 mitigations
depth slope, gh96 3060 cell, diag-binary run), plus ONE new counter cell on
socrates:0 (3090) this lane, GPUs verified idle before/after (jobd probes
433/468; foreign pid waited out, not killed).

## Headline table (rebuilds/token and where they land)

| ctx | source | rebuilds/token | publishes | token period | rebuild wall share |
|---|---|---|---|---|---|
| 31K (3090, new cell) | c31k-T1.log: graphs reused=0, 256 eval runs | **1.00** | 2 | 27.19 ms | build CPU 1.41 ms = 5.2% of period |
| 130K ctx (3090, new cell) | c130k-T1.log: graphs reused=0, 256 eval runs | **1.00** | 2 | 23.87 ms | same build cost, GPU-bound cell |
| 31K (3060) | gh96: 259 packed-attn builds / 256-tok rep | 1.01 | 1 | 35.2 ms (tg256) | unsplit |
| 31K (R9700) | gh110 slope: 29.35 t/s | 1.00 (tip) | 3 | 34.1 ms | bounded <= 0.13-0.30 ms (below) |
| 65K (R9700) | gh110 slope: 20.26 t/s | 1.00 (tip) | 7 | 49.4 ms | bounded, same |
| 127.5K (R9700) | CA-52: 6.2-6.4 t/s | 1.00 (tip) | 15 | 156-161 ms | <= 0.2% of period (below) |

Rebuild rate is DEPTH-INDEPENDENT: exactly one rebuild per accepted decode
ubatch at every depth (epoch bump is per-poll, store.cpp:1611). What scales
with depth is only the period around it.

## Direct build-cost measurement (new, this lane)

Cell: socrates:0 RTX 3090, kvq-3090-verify @ c4d940b39 + a 2-line kvq-diag
timer in the miss branch of llama_context::decode (reverted after the run;
tree clean). Model looped-omega0.gguf T=1, -c 33024, 20352-tok prompt,
-n 64, LLAMA_LOOPED_PASSES=1.

- graphs reused = 0; 64/64 decode tokens rebuilt (counter pin for the pin
  the issue asks for: logs in .scratch/gh114-counters/).
- model.build_graph wall (CPU graph construction only, excludes
  sched_alloc_graph and set_inputs): **median 1.406 ms, min 1.256, max
  1.930, n=107** builds across the run.
- Same-run decode period 23.7 ms/token -> the CPU build is ~5.9% of a shallow
  GPU-shallow cell, and it OVERLAPS GPU work when the queues are deep.

Reconciliation with the memo's 0.13-0.30 ms/token bound: the 1.4 ms is the
CPU cost of a rebuild, not the wall-clock share it can recover. On the R9700
127K ship cell the decode thread is GPU-bound (scan term ~132 ms GPU-busy,
gh89 H2; period 156-161 ms, CA-52); the build runs ahead of
graph_compute_async and hides in the GPU-bound stretch. The recoverable share
is bounded by the anchors the memo already cites: CA-55 shallow parity 0.996x
= 0.07 ms/token for ALL packed overhead including rebuild, and the pre-publish
pp 0.91-0.93x bound = ~0.13-0.30 ms/token. The 3090 cell confirms the ORDER:
rebuild cost is a per-token CONSTANT (1.4 ms at every depth - see table), it
does not grow with n_coarse.

## Translation to ms/token at depth (R9700 ship shape)

- rebuilds/token = 1.00 everywhere on tip; under the #122 rider it becomes
  1/publish + rare pad-bucket crossings: 15 publishes per 127.5K pass (resub
  cellA t2 logs) + <= 32 bucket crossings at 1024-row pad -> <= 48 rebuilds
  per 127,500 tokens (0.04%).
- Recovered CPU time at 127K: (127500 - 48) x [0.13..0.30] ms ~= 16.6-38 s
  per 127.5K generation ~= 0.10-0.24% of the ~5.6 h generation wall.
- Per-token: <= 0.3 ms of the 156-161 ms period, i.e. < 0.2%.

## Verdict (unchanged from the memo, now counter-pinned)

graphs-reused = 0 costs a constant, depth-independent CPU term whose wall
share at 127K is < 0.2% - it is NOT a significant fraction of the 127.5K
tier-2 slowdown. The depth slope is the coarse-scan SIMT compute (#110/#64:
~1.07 ms/token per 1K published rows, ~260x over bandwidth floor) plus the
join/wait residue. The rebuild fix is exactly what #122 scopes: a rider at
<= 0.3 ms/token, priority inverting to 1%+ only after the mma scan path
lands.

Caveats: (1) the direct build timer is 3090-host; R9700 host CPU differs, so
the 1.4 ms CPU number should be re-quoted on borg before any post-mma re-rank
(one cell, same recipe). (2) The short-cell decode (23.7 ms period) has
shallow queues; the 5.9% share is an upper-class bound, not the ship share.
(3) LLAMA_KVQ_NO_EPOCH_BUMP was never run (env does not exist and would be
numerically wrong without the #122 padding - see gh #114 comment 4).

Raw artifacts: .scratch/gh114-counters/{c31k-T1,c130k-T1,buildtime2}.log
(socrates /tmp/gh114-counters/, jobd jobs 469-495, submitter
gh114-rebuild-cost-lane).
