# gh #121 design: two-level coarse selection via SCORE_TOPK striping

Status: DESIGN + CPU PROTOTYPE. No GPU cell was run; every ms/token number
below is an extrapolation from the measured campaign slope, with assumptions
stated in section 4. Prototype: tests/test-kvq-stripe-proto.{h,cpp} on
feat/kvq-stripe-proto (ctest target test-kvq-stripe-proto, 20/20 green).

## 1. Problem recap (from the #121 body + gh114 memo)

The tier-2 coarse scan is SIMT compute over n_coarse packed rows in VRAM:
132 ms/token at the 127.5K cell (122,880 published rows, 16 layers, 16
launches of 8.24 ms), ~260x above the ~0.5 ms bandwidth floor, linear at
~1.07 ms/token per 1K published rows. The existing SCORE_TOPK path
(kvq-attn.cu stripe loop :1140-1183, kvq_score in kvq-attn-launch.cuh:884)
already stripes the scan but FULL-SCORES every row of every chunk on every
token. The fix shape: score chunks cheaply first, full-score only candidates.

## 2. Two-level structure

Level 1 (cheap, all chunks): a per-chunk statistic over a strided subsample
of the coarse rows - l1_stride = 64 visits 128 of 8192 rows per chunk
(1.6% of rows). Kernel form: a kvq_score variant with score_rows stepped by
l1_stride and a per-chunk mean reduction instead of per-row score writes.
It reads the SAME published weight rows (scp/mt/scs planes) as the existing
score kernel - no second pass over the packed codes, no new memory traffic
class. Cost model: proportional to rows visited, same per-row slope.

Level 2 (exact, candidates only): the top-M chunks by the level-1 statistic
(M = 4 at the 127.5K cell, 15 chunks) go through the EXISTING exact path -
full kvq_score + topk over their rows, i.e. the current stripe loop with
n_chunk replaced by the candidate list. Selection semantics are unchanged
for candidate rows (same kernels, same fixed-order contract kvq-attn.cu:30).

Prototype result (fixture scores, deterministic):
- work: 122,880 rows full-scored today -> l1 1,920 rows + l2 32,768 rows
  = 34,688 row-visits (3.54x fewer); reduction matches the n_chunks/M
  work model exactly at every depth (8/15/30/60 chunks tested).
- recall vs the exact full scan: 1.00 on the hot-chunk fixture; 0.00 on the
  adversarial wide-vs-narrow fixture (see R2 - this is the real risk).

## 3. Extrapolation table (assumptions explicit)

Slope: 1.07 ms/token per 1K published rows (gh114 memo, R9700, tier-2, 16
layers - the measured campaign number, not re-derived here).

Assumptions:
A1. Level 1 pays the same per-row slope as the full scan (it reads the same
    weight rows). Kernel launch-count savings (fewer level-2 stripe
    launches) are NOT credited - conservative on the fixed side.
A2. The 8.24 ms/launch stripe overhead at M=4 shrinks proportionally with
    rows per stripe (16 launches -> 1 l1 launch pass + ~4 l2 stripes); the
    table below credits only the per-row term, the launch term is listed
    separately as upside.
A3. CPU-side selection bookkeeping (candidate list build, top-k merge) is
    assumed < 0.1 ms/token (pool-allocated, same buffers as today).

| cell                     | rows full-scored | ms/token (A1/A3) |
|--------------------------|------------------|------------------|
| baseline (today)         | 122,880          | 131.5            |
| two-level, M=4, l1=64    | 34,688           | 37.1             |
| two-level, M=8          | 66,848           | 71.5             |
| two-level, M=4, 256K     | 69,344 (30 ch)   | 74.2 (vs 263.0)  |

Headline shape: 132 -> ~35 ms/token at M=4, i.e. the issue's projection
reproduced by the prototype's work counter at the measured slope. The
prototype proves the SHAPE (work reduction); it does not measure the
launch-overhead term A2, which only a GPU cell can.

## 4. Recall: the mean statistic is NOT good enough (R2)

T-S3 (wide-vs-narrow fixture) is the honest negative result: a chunk whose
top 32 rows are extreme (0.95) but whose mean is cold loses the level-1
mean comparison to a uniformly-warm chunk (0.60), and the two-level
selection misses ALL of the true top rows on that fixture. The prototype
pins this as a regression baseline; the real kernel needs the bar in the
score domain, not the mean domain. Candidate level-1 statistics, in order
of preference:

R1. Per-chunk MAX of sampled rows (not mean): catches narrow-hot chunks;
    the sample stride bounds the miss probability (32 top rows in 8192
    hit a 128-row strided sample with p ~ 1 - (1-32/8192)^128 ~ 39% per
    chunk - so pair the max-stat with a larger sample or overlap windows).
R2. Score-domain bar with budget: rank chunks by their sampled-row max,
    admit chunks until the candidate row budget (M*n_crow) is spent.
R3. Two-round adaptive: l1 at coarse stride, re-sample survivors at finer
    stride before committing the candidate set.

Quality gate unchanged from the issue: the exact scan (top-M superset) must
not change selection vs the full scan on a real-prompt dump (kvq fidelity
harness, symmetrized KLD basis per #103); any recall loss is a C5b-band
event, not a tuning knob. The CPU fixture recall numbers here do NOT
satisfy that gate - they only size the risk.

## 5. Interaction with #120 (async publish) and #113 (geometry)

- #113 (.scratch/gh113-async-publish.md): async publish loses today because
  overlapped tokens pay the PRE-publish geometry (tail view spanning the
  unpublished region = maximum n_coarse = maximum scan term). Striping
  changes the SIZE of that penalty: at M=4 the worst-case overlapped token
  pays ~37 ms of scan instead of ~132 ms, so the async overlap window costs
  ~3.5x less per token. Striping does not fix the async mechanism (n_coarse
  still moves only at finish_publish; contention unchanged), it shrinks the
  cost of its failure mode. Sequencing: land striping first, then re-test
  the async default on the striped tree - the #113 verdict ("dominated by
  sync") must be re-derived, not assumed, because its cost model changes.
- #120 (async publish default + join decoupled from decode): the striped
  scan makes the per-token scan term small enough that a decode-side join
  stall amortizes differently; the #120 measurement gate (token period
  156 -> <=90 ms at 127.5K tier-2 x3 on R9700) should be evaluated with
  BOTH landed: striping alone projects 156 - 132 + 37 = ~61 ms/token
  period at M=4 (assuming the ~24 ms non-scan residue from the memo
  unchanged), which already beats the <=90 gate without async; async then
  targets the boundary stalls, not the scan.
- Dependency order per the gh114 ranking: #121 striping is the slope fix;
  #120/#113 are scheduling. The #121 issue body's own gate ("requires #116
  and the #64 async default else publish stalls dominate the measurement")
  predates the gh113 refutation - with striping landing first, the scan no
  longer dominates the measurement, which weakens that requirement.

## 6. Real-kernel integration plan (not in this branch)

1. kvq_score variant `kvq_score_l1`: grid over chunks, thread strided by
   l1_stride, per-chunk atomic/max reduction into [n_chunk] floats.
   Placeable in the shared op body (kvq-attn-launch.cuh), arch-neutral.
2. Candidate list: small host-visible buffer [n_chunk]; top-M by the l1
   stat with the R2 score-domain rule. Determinism: stable order, fixed
   tie-break by chunk index (fixed-order contract).
3. Reuse the existing stripe loop with the candidate list as the chunk
   iterator (kvq-attn.cu:1140-1183 shape unchanged, stripe_chunks smaller).
4. Gates before any default flip: fidelity-harness recall cell on a real
   dump (section 4), 127.5K tier-2 x3 on R9700 (156 -> <=90 ms/token),
   determinism gates unchanged.
5. Risks: sample-stride aliasing on periodic score layouts (mitigate: two
   coprime strides), n_chunk < M at shallow depth (degenerate to the
   current path), sink rows (mask_sinks semantics preserved in l1).

## 7. What this lane did NOT do

- No GPU cell, no R9700 measurement, no real-prompt recall dump.
- The prototype's "recall" is on synthetic fixtures only; the C5b gate
  needs the fidelity harness on real data.
- No production kernel code; the branch carries the prototype, its tests,
  and this doc only.
