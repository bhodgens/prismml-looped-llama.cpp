# KVQ leaf 05 RULING: looped T>=2 prefetch - NOT-NOW

Ruling: NOT-NOW. The kvq host tier ships gated to T=1 via leaf 03's eligibility refusal
(T>=2 + --kvq -> clean refusal, dense path). Leaf 05 closes with this ruling; no code lands
in src/llama-kvq-lookahead.{h,cpp}. Revisit triggers below.

## Justification (every claim cited)

1. Empirical gate 1 (per-pass recall@1024 >= 0.9 for pass1/pass2) CANNOT be evaluated: no
   instrument measures per-pass lookahead recall on our engine. Leaf 05's T1 measurement
   (scripts/kvq-lookahead-recall.sh over 00T fidelity dumps) was never run - stage-1 data
   has no per-pass recall table. The residual-similarity premise (h_{N-2} ~ h_N) has never
   been measured ACROSS a pass boundary (memo s4 item 2): pass p's clone of core attn layers
   27/31/35/39 is computed after the FULL previous pass, so the premise degrades unevenly in
   a way no T=1 measurement bounds. An unevaluable mandatory gate rules NOT-NOW by the leaf's
   own decision rule (leaf doc DECISION; memo RULE-T1).

2. Empirical gate 2 (pipelining cost < 30% of step time) is unmeasured. Leaf 04's timeline
   counters cover T=1 stall (< 2 ms p50 target), not a replay-vs-T1 paired sweep. The
   arithmetic: at T=3, 24 prefetch rounds/token vs 16 at T=1 = +50% worker + copy-stream
   work per token; step time at the measured 17.7 t/s (Strix, docs/looped-deployment.md s2)
   is 56.5 ms/token, so the 30% budget is ~17 ms/token of serialization headroom - plausible
   on paper, unmeasured (memo s4 item 3). Unmeasured gate -> cannot take the redesign branch.

3. Structural cost is the decider and it is large. Under the only vendor-compatible design
   (per-visit virtual slots, design (a) - our loop overlay already builds it,
   qwen35-looped.cpp:154-163, 390-397, clone derivation :176-181), T=3 turns 16 into 24
   single-request per-layer state machines, each with ONE trigger / ONE pending prefetch
   (!l.pending, vendor store.cpp:2140) / 9 events / one select() scan per layer, plus rebuilt
   base_next/tb_next rotation chains over 24 slots with N_TBUF=4 possibly too few for the
   unrolled graph (store-digest items 1-9, 11-13; H7/H8). Design (b) (true multi-visit of one
   slot) is DEAD: the vendor ring cell index pos % n_cell means a second visit overwrites its
   own K/V history (digest item 12, H6) - the replay would change its own history.

4. The measured benefit being protected is +1-2 LCB problems. Deck record (n=20 LCB, ship
   policy, docs/looped-deployment.md s0.3b/1): 15/20 at T=1, 15/20 at T=2, 15/20 at T=3
   (-fa off, no MTP); Metal reference 15/14/17. Only the WS47 experimental combo
   (GGML_CUDA_BATCH_INVARIANT=1 + -fa on + MTP) reaches 17/20 at T=3 (vs bar 13+-1). So the
   quality delta deep-context T>=2 serving would add is 1-2 problems of 20 - while kvq at
   T=1 already answers #9's memory question (16 attn layers, ~7.6x device-side win per slot
   unchanged with T, memo s2). Redesign cost >> measured benefit at current data.

5. Bandwidth explicitly does NOT gate, so NOT-NOW forfeits nothing on the wire: worst-case
   T=3 gather+upload demand 3.61-3.62 GB/s (L=8) / 0.90 GB/s (L=1) vs ~22 GB/s assumed
   achievable pinned H2D on the R9700 = 0.16-0.26x (memo s3/s6 headline table). VRAM is also
   not binding: resident rkv 136 -> 204 MiB at T=3; host pages 10.07 -> 15.11 GiB at 256K
   (fits borg's 128 GB; CA-18 confirms all kvq cells fit at 128K/256K). The gate closes on
   structure + unmeasured empirical gates, not on bandwidth - and the ~22 GB/s figure is
   itself an assumption (H2D probe deferred per CA-18 one-process rule), pending 04's
   counters.

## What ships instead

T=1-only kvq (03's gate): the T=1 machine keeps the full #9 memory answer and the 1.15x
deep-context bar path at T=1. The per-pass recall instrument (scripts/kvq-lookahead-recall.sh,
leaf T1) remains PERMANENT measurement tooling to author when the revisit fires - recommended
as a small follow-up item for leaf 07 or a wave-2 leaf, not scoped into this one (leaf Notes
anticipate a 05b in wave 2 if the redesign branch is ever taken).

## Verification done

- Leaf 03 eligibility suite: 12/12 green incl. T>=2 + --kvq refusal (test-llama-kvq-eligibility).
- kvq ctest 4/4 green; test-kvq-store direct run 152 passed / 0 failed (now 100/100 clean
  after the pool trim-race fix 69967415c).
- No files created; no tree edits.

## Revisit triggers (ANY one fires a wave-2 leaf 05b)

1. RECALL INSTRUMENT LANDS AND PASSES: when scripts/kvq-lookahead-recall.sh exists, runs on
   00T stage-1 fidelity dumps at T=2/T=3, 128K, and shows per-pass recall@1024 of true top-64
   >= 0.9 for BOTH pass1 and pass2 at lead=2.
2. SHIP DEMAND MATERIALIZES: a concrete product request for T>=2 + --kvq serving at >= 128K
   ctx (the only regime where the 1.15x bar and the VRAM win coexist).
3. REAL PIPELINING COST EXISTS: leaf 04's timeline counters + a replay-vs-T1 paired sweep
   measure prefetch pipelining cost < 30% of step time at T>=2 (this also replaces the
   assumed ~22 GB/s with a measured borg H2D number; CA-18 deferred the probe).
4. LEAD-1 VARIANT SHOWS THE RECALL CLIFF GONE: if the instrument shows pass-boundary recall
   failing specifically at lead=2 but a lead=1 (or same-pass-trigger) variant clears 0.9 per
   pass, the state-machine cost shrinks (lead window halves) and the redesign re-prices.
5. HOST-TIER HARDWARE CHANGE: any discrete-GPU host change (PCIe gen5 or CXL-attached host
   tier) that moves memo s3 bandwidth by > 2x.
