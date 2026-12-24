# Issue #88: why loop depth taxes prefill - mechanism and options memo

Static lane. Repo `bhodgens/prismml-looped-llama.cpp`, branch `looped-qwen35`,
worktree `.hermes/worktrees/gh88` (commit range as of 3e3141308). All source
citations verified in that tree. All node/FLOP numbers come from CPU graph
dumps of the tiny looped fixture (no GPU numbers in this memo).

---

## 1. Mechanism (verified at file:line)

### 1.1 The loop core runs over the whole ubatch, prompt included

`src/models/qwen35-looped.cpp` builds one graph per ubatch. There is no
prefill/decode branch in the loop region:

- Prelude: lines 774-778 run layers `0..core_start-1` over `cur`, sized by
  `ubatch.n_tokens`.
- Pass 0: lines 781-787 run the frozen core (`span = core_end - core_start`
  layers) over ALL tokens of the ubatch.
- Extra passes: lines 790-822. `for (int p = 1; p < passes; ++p)` re-runs the
  full core span over all tokens again, once per extra pass. Each extra pass
  first applies the workspace gate (line 795, builder at 960-989), then, before
  every core layer, the cross-pass mixer (line 799, builder at 993-1017), then
  the core layer itself via the same `run_layer` lambda (lines 720-764, called
  at 812) that pass 0 used. The lambda's attention writes KV into the per-pass
  cache slot at virtual `il` (`inp->get_attn()`, `build_layer_attn`, lines
  731-735), so pass p reads pass p's own causal KV rows and writes its own.
- LoopCD: lines 824-832 (`build_loopcd_hidden`, 1020-1037) runs once when
  `passes >= 2`, again token-width.
- Exit layers: lines 834-858 run `core_end..n_phys-1` (the coda).

The pass count comes from `passes` (lines 633-646): clamped GGUF `cfg.count`
with the `LLAMA_LOOPED_PASSES` runtime override. Nothing in the builder keys
off "prompt vs new token". `build_inp_out_ids` (line 715) only narrows the
FINAL logits row (`crop_before_nextn`/`crop_after_nextn`, lines 890-892); the
core itself never narrows.

Why prefill cannot skip passes under today's semantics (matches the issue's
expected answer, now confirmed):

1. Attention across positions inside a pass. Each extra pass attends over the
   full token axis at its own cache slot (spec `docs/looped-qwen35-spec.md`
   lines 343-350: same positions, fresh causal mask per pass). Token i in pass
   p reads pass-p K/V rows of tokens < i. If earlier prompt tokens have no
   pass-p rows, token i's attention in pass p reads garbage or misses context.
2. The mixer reads pass-(p-1) hidden AT THE SAME POSITION.
   `build_cross_pass_mixer(cur, m_prev, ...)` (line 799) consumes `m_prev` =
   the previous pass's output tensor for every token (`u =
   build_norm_overlay(m_prev, ...)` line 998; `delta = mix_a/mix_b x u` lines
   999-1000; `out = cur*(1+dk) + g*delta` lines 1013-1014). A pass-0-only
   prefill means positions never produced m_prev at passes 1..T-1.
3. The workspace gate reads `anchor` and `m_prev` token-wide (lines 960-988);
   LoopCD extrapolates `m_prev - m_ref` per token (lines 1030-1033). Both are
   per-position functions of the hidden stream; there is no state that lets a
   late-arriving position "catch up" for free.
4. The GDN (recurrent) slots carry per-pass conv/ssm state. Spec lines 325-329
   and 355-358: pass p's GDN state starts from the pass-p slot at the pass's
   first token. A lazily-expanded pass>1 row for a prompt position would need
   to replay the GDN scan from sequence start, not just compute one token.
5. MTP interaction: the sidecar head consumes `res->t_h_nextn` staged from the
   looped hidden (lines 873-883). With `LLAMA_MTP_STAGED` set, the published
   row is the PRE-norm final-pass hidden `h_pre` (line 883). If prompt rows
   stop at pass 0, the draft head's conditioning basis diverges from what the
   sidecar saw in training for the prompt region; the issue text's "MTP
   final-pass conditioning" concern maps exactly here. The MTP head also runs
   a full prompt catch-up pass (llama-context.cpp line 2453; head pass is
   depth-independent, +2-6% pp measured).

### 1.2 Per-token pp work at T vs stock - CPU graph dump accounting

Harness (built in the worktree, CPU-only, `build-cpu`, `-DGGML_METAL=OFF`):

- Env-gated dump hook in `src/llama-context.cpp` (decode loop, ~line 2577):
  `LLAMA_DOT_DUMP=<prefix>` writes `ggml_graph_dump_dot` .dot plus a TSV of
  (op, cb-name, ne[]) for every node of the executed graph.
- `tests/test-gh88-dump.cpp` (new file in the worktree; CMake target added in
  `tests/CMakeLists.txt` under a "gh88" comment) loads a GGUF, sets
  `LLAMA_LOOPED_PASSES=T`, and preffills N=4/16/32 token batches, then two
  decode steps.
- Model: `build-cpu/tests/tiny-looped-nonzero.gguf` - the test fixture from
  `tools/loopedqwen-convert/make_tiny_gguf.py`: 8 physical layers, core
  [2,6) (span 4), T_max 4, GDN layers with full attention every 4th slot,
  LoRA families loaded (so T>=2 graphs include the real adapter hooks). Ship
  geometry is n_phys=112 + MTP, core [24,40) (span 16); the ratio structure
  below carries over because the extra-pass construction is identical
  (qwen35-looped.cpp lines 790-822) and independent of span.

Node counts and FLOP-weighted totals (N=32 prefill, all three N values give
the same counts: the graph is per-ubatch, node count is token-count
invariant, work is linear in tokens; the N-sweep was run to prove this):

| graph        | nodes | flop-units | vs T=1 | vs stock |
|--------------|-------|------------|--------|----------|
| stock        | 400   | 895,320    | -      | 1.00x    |
| looped T=1   | 401   | 859,672    | 1.00x  | 0.96x    |
| looped T=2   | 988   | 1,813,182  | 2.11x  | 2.03x    |
| looped T=3   | 1517  | 2,602,915  | 3.03x  | 2.91x    |

(T=1 vs stock: identical op mix except the last-layer crop point - the
looped graph narrows to output rows before the final layer's FFN tail
(nodes 388-389 GET_ROWS, ~35.6k flop-units saved on the tiny fixture), the
stock graph keeps full width there. Per-token trunk work is equal; this
matches the measured pp ladder: T=1 is within -1.3% of stock, so the tax is
the extra passes, not the overlay wiring at T=1.)

Decode-step graphs scale the same way: 409/999/1531 nodes at T=1/2/3. The
depth tax is per-token and depth-linear at BOTH phases; prefill just pays it
on 2048 tokens at once.

Layer-slice accounting (T=2 dump, per-core-layer segment between
`attn_norm-<slot>` markers; slots 2..5 = pass 0, 8..11 = pass 1):

```
pass-0 GDN core layer (slot 4)  : 51 nodes   107,012 flops
pass-1 GDN core layer (slot 8)  : 127 nodes  184,714 flops  (1.73x)
pass-0 full-attn layer (slot 3) : 43 nodes   120,320 flops
pass-1 full-attn layer (slot 9) : 119 nodes  201,094 flops  (1.67x)
```

An extra pass costs ~1.7x the same physical layer at pass 0. The split of the
+110.9% T1->T2 jump by category (flop-weighted):

```
mul_mat (core weights + LoRA/mixer matmuls) +382,848  (40% of the delta)
other (eltwise, views, GLU, casts, kv set/get)        +384,998  (40%)
mixer + ws-gate + loop_lora_delta hook nodes           +87,040  (9%)
norms (per-layer attn/post/ffn + overlay norms)        +66,368  (7%)
gdn / attention / rope recompute                       +32,256  (3%)
embed (model.input_embed get_rows)                         +0  (single node set, shared by all passes)
```

Per-token work by pass-invariance (what option B would reuse):

- Token embedding + `build_inp_embd`: 1 node set, computed once (line 706).
  NOT duplicated.
- Position tensor `inp_pos_m` and rope sections: built once (lines 630-631),
  shared by all passes. The rope ROTATE op itself runs per pass on that
  pass's Q/K (different vectors) -> pass-DEPENDENT, not reusable. Dump: rope
  delta T1->T2 = +2,560 flop-units (0.3%; tiny head dims understate the ship
  ratio, ship q width 12288, spec line 283).
- Per-layer input RMS norms inside `run_layer` (lines 726, 745): normalize
  each pass's DIFFERENT hidden state -> pass-dependent, not reusable.
- The anchor (line 779): computed once, read by every workspace gate. Good.
- Causal-mask / KV bookkeeping: `build_inp_mem_hybrid` (line 714) is built
  once per ubatch and reused across passes; per-pass KV row WRITES scale with
  T because each pass keeps its own cache slot rows (lines 19-24 slot math;
  spec 343-350: each pass re-attends the same positions with a fresh causal
  mask in its own slot). The write volume is intrinsic to the per-pass cache
  semantics, not a duplicate of a pass-invariant compute.
- `build_cvec` (line 754) runs per pass but emits 0 nodes for non-KV-conditioned
  batches (dump confirms).
- FWHT: the qwen35 GDN path in this repo builds NO FWHT graph nodes (no
  Hadamard ops in any dump; the Hadamard site is the KV-cache quant rotation,
  `src/llama-kv-cache.cpp:26,379-414,2372`, applied at cache write/read, not
  in the looped block builder). Nothing to reuse there for pp.
- LoRA attach sites (`loop_lora_apply` hooks, lines 801-818; dump shows
  `loop_lora_delta-<slot>` nodes, 6 per extra-pass layer plus pass/rem delta
  views, and ~14-17 extra mul_mats per extra-pass layer vs pass 0):
  pass-gated by design (spec section 5, lines 290-297; core LoRA only on
  passes p>=1, T=1 stays LoRA-free, tests/test-looped-lora.cpp header note
  lines 9-11). Intrinsic extra-pass work, not duplicated pass-invariant work.


### 1.3 Static model vs measured tax

Static model: pp work(T) ~= 1 + (T-1)*r per token, where r = extra-pass cost /
pass-0 total cost. Dump (tiny): pass-1 marginal 953,510 flops vs T=1 total
859,672 -> r ~= 1.11 including mixer/gate/LoRA hooks. With only the raw core
layers (no hooks), r_core ~= 0.96.

Measured pp ladder (issue #88, V100 pp2048 ub2048): stock 1043, T=2 875
(-22%), T=3 701 (-35%). Pure compute would predict T=2 ~= -52%, T=3 ~= -67%.
The observed tax is SMALLER than the FLOP model. Explanation: at pp2048 the
GPU is not purely compute-bound per node; the extra passes add linear work on
the compute roof, and measured t/s tracks (pass-0 work)/(total work) only
loosely when kernel efficiency differs between the fat pass-0 matmuls and the
skinnier LoRA/mixer matmuls. The direction and monotonicity match. The
recovered-pp estimates below are therefore percentages of the observed -22% /
-35% tax, not of the theoretical -52% / -67%.

Also verified: depth does NOT change what the lm_head evaluates per position
at prefill (narrow at 890-892), and does NOT change prelude/coda pass counts
(both run exactly once; dump confirms identical prelude/coda segments at T=1/2/3
except coda LoRA hooks at T>1: coda segment grows from 45->67/70 nodes because
coda_lora is gated on `passes > 1`, line 660 and 840).

---

## 2. Options

### Option A - pass-0-only prefill, lazy pass>0 expansion at decode

Idea: prefill writes only pass-0 rows/KV; when decode first needs pass-p
context for a prompt position, expand that position's pass-p rows then.

What breaks (from 1.1):

- Mixer/gate/LoopCD read the PREVIOUS pass's hidden at every position the
  graph touches (lines 795, 799, 831). At the first decoded token under T>1,
  pass 1 must have m_prev for the whole prefix: you need pass-1 hidden for
  every prompt position before you can run pass 1 on the new token. "Lazy"
  expansion is therefore not lazy at all: the dependency is the full causal
  cone, so the first decode step would reschedule the entire prompt through
  passes 1..T-1 anyway. Net pp saving = you moved the work, and paid it in
  one giant first-decode step (bad p99 TTFT).
- KV slotting: extra-pass attention reads pass-p KV rows for prefix tokens
  (per-slot cache rows are part of the slot model, llama-kv-cache slot math
  via `looped_n_slots`, lines 19-24). Lazy expansion needs random
  back-writes into pass-p KV of a region the cache considers sealed.
- GDN state scan (spec lines 325-329, 355-358) cannot be lazily seeded mid-sequence.
- MTP: the staged/legacy draft head conditioning assumes final-pass hidden
  over the prefix (873-883 + `LLAMA_MTP_STAGED` path); rows that stop at
  pass 0 change the draft basis -> acceptance risk on top of pp risk.
- The wall-attractor history: ws32 showed T>=2 repetition attractor reports
  were an FA artifact, corrected by the FA-off policy (docs/looped-deployment.md
  216, docs/adapter-recal-plan.md 82,103). Any prefill semantics change
  re-opens that certification path: quality must be re-gated with the FA-off
  policy, not the old numbers.

Verdict on mechanism: A is architecturally the wrong cut unless it degrades
to "the first decode step replays the prompt through passes anyway", which is
a wash plus latency spike. Only a TRUNCATED form is sane: expand pass>0 rows
for the LAST W prompt positions (sliding window of prior-pass context), keep
pass 0 for the rest. That is a real semantics change (attention over a
shorter pass-p prefix), needs its own design.

Quality gate that decides: T=2/T=3 greedy A/B, n=20 prompts, ship model,
FA-off policy, vs pass-0-full baseline - acceptance (tau), LCB score,
repetition-attractor spot check (8-prompt repro set), MTP acceptance if the
sidecar is in scope. pp gate: time-to-first-token + pp2048 t/s on one CPU/GPU
pair. Cost: HIGH (cache, mixer, GDN, MTP all touched). Expected recovered pp
if full A worked: ~all of the -22/-35 tax; but it does not work; truncated A:
maybe 40-60% of the tax (prefix-dominated pp keeps most pass work), at HIGH
quality risk. RECOMMEND: do not open an impl issue for A as stated; if
truncated-A is ever pursued, it belongs behind a new spec section, not as a
speed patch.

### Option B - cross-pass reuse of pass-invariant sub-computes

From 1.2, the genuinely duplicated pass-invariant per-token work in an extra
pass is small: rope angle application, position/mask construction, and embed
are either shared already (inp_pos_m, anchor, embed) or tiny in the dump
(rope +0.3% of T1 flops; mask/position nodes are shared ggml inputs). The
extra-pass core is dominated by REAL pass-dependent matmuls (40% mul_mat) and
eltwise on new hidden states (40% other) - not reusable across passes by
semantics.

Static estimate of the recoverable share: the ONLY genuinely duplicated
pass-invariant op found in the dump is `na = rms_norm(anchor)` inside the
workspace gate (line 965): `anchor` is fixed across passes, but each extra
pass rebuilds the norm + its overlay mul, ~2 nodes, ~8.2k flop-units over
both extra passes at T=3 = ~0.3% of total T=3 prefill work (tiny fixture;
ship-geometry share is the same order since the gate is small vs the core).
Mixer/ws/loopcd/LoRA-hook nodes are otherwise pass-DEPENDENT (they are the
point of the loop). Everything else that scales (per-pass matmuls, per-pass
norms of different hidden states, per-pass rope rotations) is real
loop-computed work, not reuse-able. Estimate: <2-3% of the -22% pp tax,
likely under measurement noise at pp2048. Hoisting `na` (and the tanh/add
ladder of the gate scalars, which are [S] vectors computed once but re-added
per pass) is a safe, bit-neutral micro-optimization if anyone touches the
gate builder; it is not a pp-tax fix.

Gate: none needed beyond a re-dump after any claimed reuse (node count must
drop). Cost: LOW effort, LOW payoff. RECOMMEND: capture the analysis in the
issue thread as the answer to "why reuse won't fix it"; do NOT open an impl
issue.

### Option C - ubatch tuning per depth

The pp ladder was measured at fixed ub2048 for every depth (issue text).
Depth multiplies per-token compute, so per-ubatch GPU utilization differs:
at T=3, a 2048-token ubatch carries ~3x the work of the stock batch of the
same size; kernels are already large, so the optimal ub at T=3 is unlikely to
be higher, and may be lower (cache footprint per pass scales with slot count:
113+ slots, docs/looped-deployment.md 33-35). Realistic win: a few percent
from fitting ubatch to L2/VRAM and wave quantization, NOT recovery of the
22-35% structural tax. Also note `-ngl 999` is already a deployment rule.
Gate: cheap - one pp ladder at ub {512, 1024, 2048, 4096} x T {1,2,3} on one
device (kernels-engine or CPU pool per issue #88 note; static lanes allowed
on jobd cpu_pool, but the useful grid needs the GPU owners' windows). Cost:
LOW. RECOMMEND: worth a measurement-only follow-up (not a code issue) folded
into whatever runs the next pp ladder.

### Option D - workload routing: prefill-heavy requests stay T=1

Fold into issue #35 (oracle-bound routing; title verified live: "Dynamic loop
depth (per-request T routing)..."). Interface only, per instructions:

- The per-request depth knob already exists at inference time
  (`LLAMA_LOOPED_PASSES`, lines 636-644, read per graph build, 645-646). What
  #35 needs is a per-REQUEST depth in the server/session layer: depth carried
  on the request, applied at context/graph-build granularity, since `passes`
  is read per build the mechanism is compatible with alternating depths on
  one context IF each build's env is set before decode of that ubatch.
- Decision input: pp:tg ratio of the request. pp-dominant -> T=1 (the -1.3%
  identity cost is near-free); generation-dominant with thinking value ->
  T=2/3. The oracle side of #35 already frames acceptance-vs-latency; add a
  pp_tax term: tax(T) ~= (T-1) * r * pp_tokens, r ~ 1.1 from section 1.
- Quality caveat: depth is a per-SEQUENCE property under the current
  semantics (KV slots + mixer chain). Routing must not interleave depths
  inside one context/sequence; per-request = per-connection is safe.
Gate: none new - inherits #35's gates. Cost: LOW (policy, not engine).
RECOMMEND: yes, as the primary rectification: it removes the tax exactly
where the user-visible cost lives (long prompts, RAG, summarization) with no
semantics change.

---

## 3. Verdict

Ranked by expected recovered pp / risk:

1. D (routing, folds into #35) - recovers 100% of the tax for routed
   prefill-heavy traffic; zero engine risk. WORTH the follow-up: state the
   per-request depth interface in #35 (this memo's 2D section is the input).
2. C (ubatch per depth) - a few percent at best; cheap measurement only.
   Fold into the next ladder run; no impl issue.
3. B (cross-pass reuse) - <5% of the tax is genuinely duplicated
   pass-invariant work (1.2 accounting); document and close. No impl issue.
4. A (pass-0 prefill + lazy expansion) - full tax recovery is blocked by the
   causal-cone dependency (2A): the first decode step would replay the
   prompt anyway. Truncated-prefix variants carry real quality risk against
   the mixer/GDN/MTP conditioning verified above. No impl issue from this
   memo; if the owner wants the truncated variant, it needs a spec section
   first.

Bottom line for the issue thread: prefill pays the depth tax because the
graph builder runs passes 1..T-1 of the core over EVERY token (qwen35-looped.cpp
790-822), and the mixer/gate/LoopCD chain makes those rows a hard dependency
of later passes at 795/799/831. CPU dump: per-token prefill work scales
1.00x / 2.11x / 3.03x at T=1/2/3 (tiny fixture, N=4/16/32 identical), and an
extra pass costs ~1.7x the same physical layer at pass 0 (184,714 vs 107,012
flop-units per core-layer segment). The measured -22/-35% tax is consistent
with (smaller than) the FLOP model; the only cheap, risk-free recovery is
routing depth per workload (D).

## Appendix: reproduction

```
git worktree add .hermes/worktrees/gh88 -b docs/gh88-memo looped-qwen35
# dump hook: src/llama-context.cpp, in llama_context::decode after process_ubatch
#   if getenv("LLAMA_DOT_DUMP"): ggml_graph_dump_dot(res->get_gf()) + node TSV
# harness: tests/test-gh88-dump.cpp (worktree-only; CMake target test-gh88-dump)
cmake -B build-cpu -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j8 --target test-gh88-dump looped-lora-fixtures
build-cpu/bin/test-gh88-dump build-cpu/tests/tiny-looped-nonzero.gguf \
    build-cpu/tests/tiny-stock.gguf /Volumes/tmp/gh88-dumps/g
# classify nodes by op+cb-name; FLOP weight = MUL_MAT 2*n0*n1*n2,
# FLASH_ATTN 4*d*sq*h*sk, else numel.
```

No GPU numbers were produced or used. No ssh, no jobd, no GPU-own.log access.
