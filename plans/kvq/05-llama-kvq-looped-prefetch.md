# KVQ looped-replay prefetch redesign - Implementation Leaf (05, conditional)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Decision first, code only if the data justifies it. Do NOT commit. Closing
> this leaf as a NOT-NOW ruling with evidence is a fully valid completion.

## Meta
- Parent: plans/kvq/master.md (C7 prefetch machine; you may ONLY add src/llama-kvq-lookahead.{h,cpp})
- Scope: make N-2 lookahead prefetch (or an equivalent) correct+useful under T=2/T=3 multi-pass replay,
  OR formally gate the feature T=1-only with a revisit trigger.
- Dependencies: 04 COMPLETE (stage-1 data tells you whether prefetch overlap headroom exists at all)
- Estimated Context: 90K
- **Budget:** wall 40m | tool calls 80 | thinking full
- **Budget exceptions:** replay-vs-T1 paired sweep on borg (~15 min) when the redesign branch is taken
- **Concurrency Group:** D (with 06, file-disjoint)
- **Audit references:** findings s7; link-assessment risk 4 (their N-2 fires INSIDE our loop passes)

## Goal
The vendor assumption "each attention layer is visited once per token" BREAKS on our engine: looped
replay clones the core span (src/models/qwen35-looped.cpp:25-31,29-31 looped_pass_of/looped_layer_phys;
attention clone derives from layer 3 per :177) so the same 16 KV slots are read 2-3x per token.
Consequences to enumerate in the decision doc:
1. Lookahead lead: "layer il-2" inside a pass means pass1's clone was computed moments before pass0's
   original for the SAME token - the residual-similarity premise degrades unevenly across passes; measure
   top-1024 recall of true top-64 per pass on stage-1 data (their harness: 00T fidelity dumps + a recall
   script you write, scripts/kvq-lookahead-recall.sh).
2. LRU eviction ordering: pass0 hot rows must NOT be evicted before pass1 re-reads them; their LRU stamp
   model (pf_stamp) needs pass-aware aging or pin-until-token-done.
3. Prefetch pipelining: 2-3 prefetch rounds per token doubles CPU-worker + PCIe work per token at T=3;
   at our ~200-300 us/step layer cadence this may eat the win entirely.
DECISION (default per master): ship kvq host tier gated to T=1 (03's eligibility already refuses T>=2).
If recall@1024 per pass >= 0.9 for pass1/pass2 AND pipelining cost measured < 30% of step time, take the
redesign branch: implement llama_kvq_lookahead as a pass-aware scheduler in your OWN files that (a) defers
eviction of rows touched this token until token-end, (b) fires ONE combined prefetch per token at the last
pass's il-2 with score union across passes (cheap approximation: reuse pass0 scores, verify drift), and
(c) relaxes 03's T>=2 refusal via your hook (one line in the eligibility function - orchestrator applies,
reported by you). Otherwise: write the NOT-NOW ruling (measured numbers + trigger condition:
"revisit if product needs deep-context T>=2 serving or when lead-1 variant shows recall cliff gone") and
leave the gate.

## Context
This is the ONLY genuinely novel design in the tree (master Architecture 4). Inkling itself is a looped
transformer and they kept 48 KV caches for 24 layers working (assessment risk 4) - mildly reassuring, but
their loop is native layer-recurrent, not our graph-unrolled pass replay; do not assume their config maps.

## Verified Anchors
- [src/models/qwen35-looped.cpp:25-31] looped_layer_phys / looped_pass_of - the multi-visit proof
- [src/models/qwen35-looped.cpp:177-181] replay clones derive from full-attn trunk layer 3
- [src/llama-graph.cpp:34] llama_graph_posmask_eligible - precedent for a static-once eligibility fn
- [/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/llama-kvq-store.h:333-334] pf_stamp/mirror per-stream state your aging edits
- [docs/looped-qwen35-spec.md] pass semantics reference for the decision doc citations

## Interface Contracts (From Parent)
### What This Leaf Exposes
Decision doc (ruling branch), OR llama_kvq_lookahead.{h,cpp} + recall script + the one-line eligibility
relax report; either way: scripts/kvq-lookahead-recall.sh exists as permanent measurement tooling.
### What This Leaf Consumes
C7 store internals (read-only; needs-a-change = report), 04 timeline counters, 00T harness.

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | Per-pass lookahead recall measurement | Create: scripts/kvq-lookahead-recall.sh | run on borg T=2/T=3, 128K | - | recall table per pass | Given stage-1 dumps; When score at il-2 per pass vs true top-64; Then numbers exist for the decision |
| T2 | Decision doc + amendment text | Create: ../kvq-findings.md addendum block (via report; orchestrator pastes OUTSIDE tree dir) | - | - | ruling with numbers + trigger | Given T1 table; When weigh cost/benefit; Then RULE: gate-T1 or redesign |
| T3a | (if redesign) pass-aware scheduler | Create: src/llama-kvq-lookahead.{h,cpp}; report 1-line eligibility relax + store stamp edit | ctest -R kvq + recall re-run | - | T>=2 kvq decode correct vs T=2 dense within C5b | Given T=2; When kvq on; Then outputs in band, no eviction-before-reread |
| T3b | (if gate) regression tests for refusal | Modify: 03's eligibility test file rows (report edit; orchestrator applies) | ctest -R kvq-elig | - | T>=2 + --kvq = clean log + dense, exit 0 | Given T=2 --kvq; When run; Then explicit refusal line, dense outputs |

## Self-Verification Checklist
- [ ] Every claim in the ruling backed by a measured table (no vibes)
- [ ] If redesign: store race review (pass-end barrier vs worker), 04 timeline still stall<2ms
- [ ] If gate: refusal message actionable (names the flag + issue #9)
- [ ] Only own-file edits; cross-file needs reported as exact diffs
- [ ] test-looped-config 58/58 still green with kvq off

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. Files touched 2. Verify + output 3. Deviations 4. RULING line (gate vs redesign) + trigger condition

## Review Checklist (For Review Agent)
- [ ] Recall methodology honest (true top-64 from exact scores, not compressed ones)
- [ ] Ruling consistent with master decision ("gate on T=1 first") unless data overrides with citation
Output: APPROVED or specific gaps.

## Notes
- Budget deliberately small: the redesign branch, if taken, likely needs a follow-up leaf (05b) in a second
  wave - report that as a recommendation rather than scope-loading this leaf.
