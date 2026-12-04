# POSMASK llama graph + kv-cache wiring - Implementation Leaf

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Do NOT commit.

## Meta
- Parent: plans/posmask/master.md
- Scope: src/llama-kv-cache.{h,cpp}, llama-kv-cache-iswa.{h,cpp},
  llama-graph.{h,cpp}, models/qwen35.cpp, models/qwen35-looped.cpp,
  possibly llama-model.{h,cpp} (pass-slot bookkeeping only if needed).
- Dependencies: 01 (02a/02b NOT required for wiring; capability check
  keeps llama honest on CPU/Metal)
- Estimated context: 95K tokens
- **Budget:** 40 min wall | 120 tool calls | thinking: full

## Goal
1. C4: int32 kpos buffer in llama_kv_cache (mirror mask buffer lifecycle:
   init INT32_MAX, set on token add with logical position, clear INT32_MAX
   on rm/rollback/defrag, looped pass replicas get SAME position per
   digest decision 4). set_input writes kpos tensor upload EVERY call
   (graph-reuse epoch hazard, master C4 bullet 2).
2. C3 eligibility predicate llama_graph_posmask_eligible + env disable.
3. In build_attn_inp_kq_mask / the ~10 alloc sites (findings ours s1):
   when eligible -> create FA node WITHOUT mask tensor (keep dense builder
   for ineligible; do not delete code), attach kpos/qpos via C1 set with
   n_window = INT32_MAX (full) or hparams.n_swa (SWA layers), via the
   iswa/cross/dsa variants' correct window per layer class.
4. qpos source: ubatch pos as I32 tensor (like the pos input builder
   ~llama-graph.cpp:131-151); for MTP chain (qwen35.cpp:1083-1141) replace
   per-step mask VIEW slicing with qpos row-offset: qpos rows beyond
   n_ctx-1 carry INT32_MAX?? NO - define per digest: MTP draft steps use
   logical position base+i like mask slices did (each slice was
   mask[j + i*n_ctx]); qpos vector length n_tps must cover all steps:
   qpos = [pos0..pos0+K] for chain length K (chain step i attends the same
   kv cells as token pos0+i). Implement exactly this and add a unit pin.
5. DSA/DSV4/mrope/keep-mask paths: confirm predicate routes them dense;
   log GGML_LOG_CONT "posmask off: <reason>" once at graph build when
   ineligible (debug aid, not spammy).
6. Keep-alive (kv_keep) cells: their mask has zeroed rows for kept tokens -
   with posmask, kept-token positions must STAY visible: verify kpos
   reflects kept cells' logical positions (they are in-cache; sentinel
   only for empty). Add test pin to 00T set if uncovered.

## Context
The looped model shares ONE mask input across passes - with posmask it
shares ONE kpos/qpos pair; kernel reads differ per replay because pass
state lives in KV contents, positions identical (decision 4) - VERIFY
this claim empirically on the dense fallback first (read qwen35-looped
fill call sites; findings anchors :477/:497/:750).

## Verified Anchors
- llama-kv-cache.cpp:1826-1974 fill; :1345 n_kv pad; llama-graph.cpp:31-47,
  54243-54295; qwen35.cpp:1083-1141; qwen35-looped.cpp:477/497/750.

## Interface Contracts (From Parent)
### What This Leaf Exposes
Working llama-side graph for 04 (env toggles, logs, parity script target).
### What This Leaf Consumes
C1/C1b/C3/C4.

## Tasks
1. Implement 1-6; flip local POSMASK flag path so Mac CPU build falls
   back dense (C2 false) with no behavior change - run existing test suite
   subset (test-chat-templates untouched; run test-cache-sim +
   test-chat-parser + build).
2. test-looped-config.sh must stay 46/46.
3. Report: allocation-site audit table (which of the ~10 sites now
   conditionally maskless), kpos lifecycle map, MTP offset unit pin id.

## Boundaries
- No ggml/ or kernel edits.

## Self-Verification Checklist
- [ ] CPU build: identical outputs pre/post tree (env unset) - show diff of
      2 greedy runs vs stash.
- [ ] ineligible reasons logged for a DSA or mrope config if exercisable.
- [ ] kpos upload on every set_input (quote hunk).
- [ ] keep-alive visibility verified (show mechanism + result).

## Review Checklist (for orchestrator)
- n_window per layer class correct (SWA = n_swa not INT32_MAX).
- INT32_MAX init covers ALL alloc/defrag transitions (rm, rollback,
  defrag, context-clear paths enumerated).

## Do NOT commit
