Title: Adaptive thinking stop: end the thinking block on evidence, not a fixed token count (confidence gate at the reasoning-budget sampler seam)

Labels: enhancement, research

## Why this exists (measured)

The campaign's first significant quality result is a deadline, not a model change:
--reasoning-budget 4096 at T=1 scores 37/40 on LiveCodeBench medium-40 vs 28/40
free-thinking (+9 wins / 0 losses, p=0.0039, ws72/ws79). But a fixed number is a blunt
instrument, and the data says exactly where it is blunt:

1. The floor effect: budget 2048 scores 30 - WORSE than thinking fully off (33).
   A too-early stop truncates reasoning AND rushes synthesis. Getting the cut
   timing wrong actively hurts.
2. Work type does not select the budget: leetcode-class and atcoder-class problems
   have opposite natural thinking lengths (median 5.8k vs 1.9k) yet both PEAK at
   the same 4096 cap (ws79 tag table). Per-problem need varies; per-category
   routing does not help.
3. A fixed 4096 pays a tax in both directions: easy problems that finish thinking
   in 500 tokens are unaffected (good), but the 7-9 medium problems whose natural
   length exceeds the cap take a forced-synthesis shortcut whether or not they
   were close to done (some win, some presumably lose - the sweep curve bounds
   this at plateau level).

The right mechanism is not "a better number" - it is stopping when the model is
done thinking, per problem, per token.

## Proposal

Extend the reasoning-budget sampler (common/reasoning-budget.h state machine) with
an evidence-based stop as an ALTERNATIVE predicate to the token count:
stop thinking when a cheap confidence signal says the derivation is converging,
or when the hard budget hits, whichever comes first. The hard budget stays as a
safety net; the adaptive signal usually fires earlier.

Candidate signals, cheapest first:
(a) Close-token probability: track the model's own probability mass on the
    think-block-close token each step; stop when it exceeds a calibrated
    threshold with a minimum run length. Zero extra forward passes - the logits
    are already computed.
(b) Top-1/top-2 margin or entropy collapse over a sliding window of thinking
    tokens (model has stopped generating new information).
(c) Small trained gate (later): a few-head LoRA probe on hidden state predicting
    "answer-ready", trained from our existing ladder data where natural stops
    succeeded vs cap-forced stops failed.

Prior art to cite and differentiate: Think-at-Hard (adaptive recurrent depth for
looped models), Floodgates (low-depth draft / high-depth verify; the reference
repo lists it as an open direction in its TO_EXPLORE.md), Kangaroo
(confidence-based draft termination), LayerSkip (trained exits). None ship in
llama.cpp as a thinking-block stop as of 2026-12.

## Design rules (hard, from this campaign's lessons)

1. Lossless discipline: the stop only truncates the thinking block; answer
   generation proceeds as normal. No verifier changes, no distribution cheating.
   Determinism gates must hold (same seed -> same output; the gate decision must
   read model state only, never wall-clock).
2. Ship-safe default OFF; opt-in flag (reasoning-budget-adaptive=N or a mode on
   the existing flag). The fixed 4096 default stays until the adaptive version
   BEATS it on measured ladders.
3. Calibration-first: fit thresholds on medium-40, validate on easy-75, then
   one unseen set. The 2048 floor failure is the cautionary tale: a mis-set
   early-stop is worse than no stop.
4. Quantization noise caveat: published work (arXiv:2606.00206) shows quantized
   reasoning models over-think; entropy/margin signals on a PTQ1_0 ternary model
   may be noisier than on BF16. Signal (a) is likely the most robust to start.

## Evaluation protocol (pre-registered style)

Baseline arms: fixed 4096 (37/40), think-off (33), free (28) - all measured.
Success bar: adaptive arm >= 36/40 on medium-40 AND mean output tokens at least
15% below fixed-4096 (it must buy latency or it buys nothing), p < 0.05 on the
vs-free comparison at minimum; seed-43 replicate.
Regression gates: easy-75 no worse than 70; zero wall cells; cap-rate < 5%.

## Effort estimate

Prototype (a): 1-2 dev-days (the state machine seam exists; close-token id is
known from the vocabulary; no engine surgery). Calibration + two ladders: 4-6
GPU-hours, fits the GPU-own.log booking protocol. Signal (b): +1 day. (c): only
if (a)/(b) plateau below the bar.

## Dependencies / inputs

ws79 sweep curve (budgets 1024-12288) sets the fixed-budget baseline to beat and
shows where the plateau is; if the plateau starts at ~6144 with 37-38 scores, the
adaptive target is "match 37 at 3-4k mean tokens". Revisit condition: ws79
report lands.
