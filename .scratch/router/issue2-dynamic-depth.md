## Question

Is per-request dynamic loop depth (choose T at request time instead of process-wide `LLAMA_LOOPED_PASSES`) worth building? This issue records the oracle-router replay result and the three implementation tiers, with an explicit revisit condition.

## Mechanism status (exists today, at graph-build time)

- `LLAMA_LOOPED_PASSES` env is read per model build: `src/models/qwen35-looped.cpp:620` (ternary clamp, hard cap 3; warn-and-reject on bad values, see `looped_clamp_passes`).
- Because it is read at graph construction, one process = one T. Changing T per request needs either separate processes/servers or a graph-cache variant mechanism.
- T=1 is bit-exact stock behavior (established in the socrates-cuda smoke plan, `plans/socrates-cuda/03-smoke-perf.md` S4).

## What the measured wins actually are (ws63)

ws63 medium-40 (LiveCodeBench, lcb-harness-v2): X1=T1-loraoff 28/40, X2=T3-lora 29/40, X3=T2-lora 30/40.
Key finding from the replay: **every failure in every arm is a truncation at the 8192-token cap** (12/12, 11/11, 10/10 fails respectively at n_gen=8192). T3's wins over T1 (abc307_c, 3297) are cap-truncation conversions - deeper loop finishing within budget - **not capability T1 could never express**. Deeper loops so far buy budget-extension, not new reasoning.

## Oracle-router replay numbers (from /Users/caimlas/loopedqwen-router-replay.md)

- Perfect-oracle any-arm router: **32/40** = +2 over best single arm (T2), +3 over fixed T3. 8 qids fail on all arms - unrouterable.
- Cost (compute ~ tokens x T, prompt identical across arms): oracle uses **29% of fixed-T3 prefill compute** (23.7k vs 80.5k token-equivalents; T1 arm serves 28/32 problems) and ~29% of fixed-T3 total compute on matched problems.
- Token economics: T=3 does NOT save output tokens - mean n_gen on pass is 3,126 (T3) vs 3,374 (T1), -7%, while each token costs 3x passes. One problem (3759) T3 LOSES to over-generation truncation where T1 stopped early.
- **Realistic router proxy fails**: best static prompt-token-threshold router = fixed-arm performance (29 with T1/T3 split, 30 with T1/T2). Prompt length has zero routing signal on this cell; the disputed qids interleave by length. Any real gain needs confidence/uncertainty signals, not request features.

## Implementation tiers

1. **Two-server split (zero code)**: run llama-server per T (existing env knob), route by external proxy. Cost: one model load per arm + per-arm KV; on a single V100 this is memory-tight; as a rig for real-router experiments it is the honest baseline. Zero code today.
2. **Per-request T (days)**: runtime graph-cache variants keyed by T, so one server serves any T. Needs a memory check: each T variant adds a compute graph (and the graph-cache already holds one per batch-size bucket); verify against 16k ctx KV budget on socrates GPU0 before committing.
3. **Confidence-gated early exit (research)**: escalate T mid-request based on a calibrated signal, or draft-at-low-T / verify-at-high-T. Prior art to read: Floodgates (low-depth drafting / high-depth verification) and Think-at-Hard difficulty-aware escalation - both cited in the reference repo, `loopedqwen/docs/TO_EXPLORE.md:85-86`, which also requires paired per-problem win/loss reporting at equal mean compute. Token-level escalation needs correct pass-specific KV/GDN state handling.

## Revisit condition (owner-set)

Pursue dynamic-depth work when a router replay shows **gain > 2 problems at < half the fixed-T3 prefill cost**. Current status: oracle-bound meets it (+3 problems at 29% of T3 prefill) but only in perfect-oracle form; no cheap feature captures it. So: **stays backlog; next trigger is a confidence-signal router replay (early-exit logits or self-consistency probe), not more of this.**

Related: ws72 quality arm (thinking vs non-thinking x depth ladder) will add the datapoint of whether non-thinking requests are the routable population.
