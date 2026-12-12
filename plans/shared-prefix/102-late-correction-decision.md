# #102 decision record: one-token-late TIER-CORRECTION consumption

Status: DECIDED - superseded-by-91+68. Issue #102 closed with this record.
Repo/branch: prismml-looped-llama.cpp, looped-qwen35 (kvq code cited here exists on
this branch and on origin/plan/kvq; line numbers are HEAD of looped-qwen35 unless
the origin/plan/kvq region is named).
Inputs: #101 assessment (/Users/caimlas/kvq-audit/async-attn-review.md),
#89 forensics (kvq-audit/gh89-forensics.md), #80 sm_86 cell
(kvq-audit/gh80-3060-e2e.md), CA-59 multi-GPU verification (plans/kvq/master.md
@ 66b31bd4c), #74 phase-3 design (plans/shared-prefix/phase3-design.md, 6281100ad),
#68 phase-3 cells (kvq-audit/loopres-phase3.md), #9 (closed, kvq stopped),
#91 (closed today, STALE - superseded by CA-59), c5b quality evidence
(kvq-audit/c5b-evidence.md).

## 1. Mechanism, defined for OUR tier

The "correction" is the coarse-pass contribution to the current token's attention
output inside the fused kvq node. Per attention layer per token,
build_decode_graph emits one ggml_kvq_attn node over (packed coarse rows, resident
slots, device tail) - src/llama-kvq-store.cpp:2116 - and the kernel family merges
the two tiers in the final kernel: coarse partials (m, z, O) over n_coarse packed
rows of the host ring, precise partials over resident + tail rows, summed in
"final" (ggml/src/ggml-cuda/kvq-attn.cu:18-26). The fused result IS this token's
attention output: src/llama-graph.cpp:3598 (call), src/llama-graph.cpp:3626
(`cur = reshape(nd.attn)`).

"Consumption-late" means: token t's attention runs tier-1-fresh only (resident +
tail precise pass, no host join); the coarse packed-row scan result for token t's
query is folded into token t+1's Q prep as an ADDITIVE delta, so the main stream
never waits on the host join/upload chain mid-token. Today that chain sits on the
critical path either way:
- prefetch-inert fallback: wait_mirrors + ggml_backend_synchronize + fill_ridx per
  layer per token - src/llama-kvq-store.cpp:1624-1630 (origin/plan/kvq:1601-1610,
  the #89 region);
- prefetch-firing path: worker join + upload, then the main stream waits on the
  upload event before attention - src/llama-kvq-store.cpp:1659-1661
  (`event_wait(backend, l.ev_up)` / `ln.ev_tb`).
Persisting the delta is small (one row of n_embd floats per layer per live slot,
KBs; #101 sec 5 phase-0 estimate). Prefill/packable contract unchanged
(src/llama-kvq-store.cpp:821, src/llama-context.cpp:2069-2070).

This is NOT the paper's blanket attention shift (#101 sec 2, Eq 4): tier-1 fresh
attention stays on the residual stream on time; only the offloaded-tier delta is
late. Paper-style full-attention delay is training-free-fatal (their Fig 8
84.2 -> 44.8 longctx, quoted in #101 sec 4); ours bounds the perturbation to the
correction delta plus a one-token misattribution (sec 3).

## 2. What it buys - bounded honestly

Claimed target: the #89 profile's ~45 ms/token join-fallback serialization
(28% of the 160 ms tier-2 token period, hipStreamSynchronize clusters,
gh89-forensics.md cell 1), plus the in-token event-wait share of the 0.37x sm_86
gap (gh80-3060-e2e.md; tier-2 10.97 vs q8 29.32 t/s at 33K on 3060, WITH prefetch
firing, pf_placed=11520).

Bounds, all quoted from existing artifacts:
- The 45 ms figure was measured with prefetch INERT (pf_placed=0). #91's fix
  landed without any semantics change (#109, commit 72f5ec10f); CA-59 verified
  prefetch firing on all three backends (pf_placed=1920 pf_fires=1920) and the
  ratios did not move: R9700 0.30x @127K, V100 0.16x @31K, 3060 0.44x @31K
  (plans/kvq/master.md CA-59 @ 66b31bd4c). Consistent with the wait relocating
  from the fallback branch to the firing path's ev_up event-wait - exactly the
  chain late-consumption removes.
- The dominant term is the scan itself, which late-consumption CANNOT remove:
  16 x ~8.24 ms coarse launches = 132 ms GPU-busy per token on R9700
  (gh89-forensics.md cell 1; verdict H2 CONFIRMED, "~82% of the gap"; the inert-
  prefetch serialization is the secondary ~18%). #89's own floor: 132 ms
  kernel-only = 7.6 t/s = 0.37x even at 100% utilization, vs the 1.15x bar;
  "the bar is unreachable on AMD SIMT fallback even with (2) fixed".
- Honest upper bound of the scheme: tier-2_late ~= tier-1 ratio MINUS the
  scan-work delta (work-conservation; overlap only helps where the GPU has idle
  slack). On the AMD fallback that is ~= today's number (0.30x vs the 0.37x
  kernel-only floor, nowhere near bar). Only on native-mma hardware AFTER #67
  ports the fast scan path - where scan cost is ~12-14x lower op-level (gh89
  op-bench cross-check; #80 note that the AMD->NV op advantage did NOT
  translate to an e2e win) - could the scan possibly fit under the FFN stream
  time and hide fully. No artifact yet sizes idle-vs-scan on the 3060 cell, so
  even there the recoverable fraction is unmeasured.

Do not overclaim: late-construction cannot beat a slow scan. It removes a wait,
not work; the wait is ~18-28% of one measured cell and the work is the bar-
killer on the same box.

## 3. Correctness for this model family

3a. Mid-think stale context (additive delta, not full-attention delay).
The perturbation = (i) delta magnitude: bounded by the tier-2 codec error vs
fresh, which c5b measured whole-model at 32K: KLD 0.004235, top-1 agreement
0.9840, every flip inside the q8 floor's own worst margin 11.6001
(/Users/caimlas/kvq-audit/c5b-evidence.md:22); plus (ii) ONE-TOKEN
MISATTRIBUTION: delta_t is added to token t+1's residual stream, i.e. the
attention output of a different query. (ii) is NOT bounded by any existing
artifact, and the looped model amplifies cross-token state through the pass-to-
pass channel (looped_cross_pass_mixer, src/models/qwen35-looped.cpp:85-87; #19 /
docs 0.3 FA-wall is the precedent that sub-percent state errors become
repetition walls). Acceptance
item if ever built, MEASURE-FIRST: one cell, frozen dump replay, apply t-1
correction vs t correction, diff logits; gate = #68 owner gate (LCB >=
baseline-1, top-1 >= 0.97). Note CA-59 already reports tier-2 output
BEHAVIORALLY incoherent on V100 at 2/1 bits (rambles while q8/tier-1 coherent;
#82 bits ladder is the fix direction) - speed work on a quality-failing tier is
moot until that passes.

3b. Determinism / T=1 byte-identity.
Unaffected when off, by construction: the entire engine tier is opt-in -
--kvq flag only (common/arg.cpp:2531-2540), default-OFF doctrine
(src/llama-graph.cpp:83), env kill-switch (:94), store never registers without
the flag (src/llama-context.cpp:828-867). Identity gates run kvq-off; the packed
node is never built there. When on, kvq is already an approximation tier (no
identity claim; c5b band) and the fused kernels keep a fixed-order determinism
contract (ggml/src/ggml-cuda/kvq-attn.cu:30) - a deterministic late-consumption
buffer preserves that class but voids nothing new.

3c. MTP interaction - verified in code for the looped ship config.
#101 sec 8 Q7 asked whether verify-reject breaks when target attention is
stale. For looped ship config, MTP does not read the kvq tier at all:
- the draft is a separate context with ctx_type = MTP
  (common/speculative.cpp:4356);
- its memory is a PLAIN per-layer llama_kv_cache holding only the nextn layer -
  mtp_on_hybrid_qwen deliberately excludes qwen35_looped from the hybrid
  wrapper (src/llama-model.cpp:3156-3159);
- that cache's type is speculative.draft.cache_type_k, default f16
  (common/common.h:615; inherited at common/speculative.cpp:4287 - --kvq forces
  q8_0 only on the MAIN params, common/arg.cpp:2537);
- the kvq store refuses registration on a non-q8_0 cache
  (src/llama-context.cpp:862-867), so the draft context stays dense.
Residual surface (open, not a blocker for this decision): target-side verify
re-evaluation arrives as multi-token ubatches that pass packable()
(src/llama-kvq-store.cpp:821 allows n <= 64 consecutive positions); a late-fold
design must define per-token correction placement under reject/recompute, or
it silently folds the wrong token's delta. The packed path is also T=1-only
today (src/llama-graph.cpp:114 refuses loop_passes != 1) while ship MTP cells run
T>=2 (docs 0.3b), so the tier and the ship MTP config are disjoint anyway.

## 4. Alternatives it must beat

(a) Fix #91 prefetch + batch the join - NO semantics risk, and it LANDED:
#109 (72f5ec10f) + CA-59 (prefetch fires e2e on R9700/V100/3060). Outcome: ratio
unchanged (0.30x/0.16x/0.44x) - which is the strongest available evidence that
the remaining tier-2 gap is scan cost (#67's problem), not the join wait
(#102's problem). What late-consumption could still add over (a) is exactly the
firing path's in-token ev_up/ev_tb wait (src/llama-kvq-store.cpp:1659-1661) -
unquantified on mma hardware, capped by the sec 2 bound.

(b) Skip the host tier entirely: q8 + loop-axis residuals (#68) - the strongest
current line. Phase-3 128K replay: top-1 0.9744 (G1), 0.9746 (G2), 0.9759 (G4,
sink-exact + window shaping) at 1.79-2.13 avg bits/vs, bit-stable across reps
(/Users/caimlas/kvq-audit/loopres-phase3.md cell table) - VRAM-resident capacity
at codec-noise-class error with NO packed scan, NO host join, NO cross-token
staleness. If residuals clear the owner bar, the host tier (and therefore the
problem late-consumption schedules) is unnecessary at the 128K class; #74's
phase-3 boundary ring is likewise host-side and VRAM-zero
(plans/shared-prefix/phase3-design.md sec 1.2-1.3) - it does not create a
per-token tier-2 fetch to hide.

## 5. Verdict

SUPERSEDED (superseded-by-91+68).

Rationale: the no-semantics-risk fix (4a) has landed and verified; it did not
move the ratio because the gap is scan compute, which one-token-late consumption
cannot remove (sec 2 bound: on the box with a full profile, upper bound ~= the
current 0.30x vs a 1.15x bar - dead regardless). The capacity need behind any
host tier is being answered by a line that has no per-token host fetch at all
(4b, #68), #9 stopped the kvq prototype, and the quality precondition for even
measuring the speed win is currently failing (CA-59 V100 tier-2 incoherence;
c5b band). Adopting an 800-1500 LOC graph-surgery scheduling change (#101 sec 5
phase-1 cost) on top of both is not justified by any number on the board.

Revisit trigger (leave it here, not on an open issue): reopen a late-consumption
cell ONLY if ALL of: (1) a >=100K-context product need forces a host/offloaded
tier past the #68 residuals verdict; (2) a kernel trace on mma-class hardware
post-#67 shows >15% of the tier-2 token period is join/upload idle (not scan
busy) - i.e. the sec 2 bound is actually loose on that box; (3) the sec 3a
frozen-replay misattribution cell passes the #68 owner quality gate.

## 6. Disposition

- This file is the design decision record for #74 phase-3/4 scheduling (issue
  #102 acceptance item 1).
- #102 commented with the verdict + cross-refs (#101, #74, #91, #68, #67, #9)
  and CLOSED (decision recorded = issue served; per its own acceptance text,
  a reject-with-reason is a served outcome).
- No engine code touched; gates N/A (doc-only).
