# Ghost/score state - Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> The gate tests exist and are committed - make them pass; do NOT weaken
> them. Do NOT commit. Do NOT use read_file on existing sources. Write
> once, stop.

## Meta

- **Parent:** orchestrator.md
- **Scope:** kvq_arc_state body: chunk-granular ghost/score counters, the
  fused signal update in the cut_request worker pass, hysteresis state,
  D6 adaptive-evidence threshold tie-in.
- **Dependencies:** 02 REVIEWED (same file, serialized)
- **Estimated Context:** 55K
- **Budget:** wall 30m | tool calls 90 | thinking full
- **Budget exceptions:** CPU test build (~10m)
- **Concurrency Group:** D (after 02)

## Goal

Fill kvq_arc_state: per-chunk score class + ghost-hit counters at CHUNK
granularity (D2), updated inside the existing cut_request pass on the
worker thread (D3 - no new device work, no new pass), threshold tied to
the existing adaptive-bits class evidence (D6: sink/window/aged classes +
frob budget from the fit, src/llama-kvq-store.cpp ~:2352-2410 area -
RE-VERIFY the anchor), not a new standalone dial. All updates are integer
work; scores stay a pure function of cache contents (no wall-clock input -
the determinism rule from the adaptive-bits work).

## Context

- docs/kvq-arc-residency-design.md section 4 (4.1 chunk granularity, 4.2
  fused signal update, 4.4 recency tie-break + kill-switch equivalence)
  - normative.
- Leaf 02 landed: arc_enabled(), arc_pick_victim, arc_admit, the place()
  wiring. READ the current state of src/llama-kvq-store.h/.cpp first
  (grep the CB1 names).
- src/llama-kvq-store.cpp cut_request (~:1695 per the design doc; RE-VERIFY)
  - the fused update site; h_val readback + cand are the score evidence.
- The committed gate tests T4 (score-update cell) and T3 (hysteresis) are
  the acceptance surface for this leaf.

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
// kvq_arc_state body (branch contract CB1 struct):
//   chunk-granular: score class + ghost_hits per chunk
//   update(score evidence per chunk)  // fused in cut_request pass
//   tie-in to adaptive-bits class evidence (D6)
// sizing: ~3 arrays x n_chunk x 2-4 bytes (design SC5 ceiling)
```

### What This Leaf Consumes

- Leaf 02's decision functions; the h_val/cut_request evidence; the
  adaptive-bits class evidence (kvq_adaptive_class, the frob budget).

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | kvq_arc_state body: arrays sized to chunk count, allocated at store init only when arc_enabled(); integer score class + ghost_hits per chunk | Modify: llama-kvq-store.h/.cpp | build + run test-kvq-arc | T4 update fn undefined | struct complete; footprint at the SC5 ceiling | Given arc on; When the store initializes; Then state sized, no device allocs |
| T2 | Fused update: in the cut_request pass (worker thread), fold per-row max score into the owning chunk's class; integer work only; env-off -> the pass is untouched (identity) | Modify: src/llama-kvq-store.cpp (cut_request) | build + run gates | T4 cell RED | T4 green; identity holds | Given score evidence; When the plan pass runs; Then chunk classes move, no extra pass |
| T3 | Hysteresis + tie-break: ghost_hits increments on ghost evidence; admission (leaf 02's arc_admit) consults the real counters now (not the stub); score ties break by recency (slot_stamp) | Modify: src/llama-kvq-store.cpp | build + run gates | T3 stub-vs-real | T3 green with real counters | Given ghost evidence; When hits reach 2; Then admission flips |
| T4 | D6 tie-in: the cold-threshold reads the adaptive-bits class evidence (existing arrays), not a new env | Modify: src/llama-kvq-store.cpp | grep: no new env names beyond LLAMA_KVQ_ARC | n/a | threshold consumes existing evidence | Given the design; When reviewed; Then D6 satisfied |
| T5 | Determinism: scores are a pure function of cache contents (no wall clock); run the gate suite twice, identical output | Modify: none (verify) | run test-kvq-arc twice, diff | n/a | identical | Given same inputs; When run twice; Then same decisions |

## Self-Verification Checklist

- [ ] test-kvq-arc fully green; other kvq gates stay green
- [ ] Footprint within SC5 (state size printed or commented)
- [ ] cut_request env-off path untouched; no wall-clock input
- [ ] No cold paths; no debug artifacts; diff minimal

**DO NOT COMMIT.** The orchestrator commits after review.

## Completion Report Format

1. **Files touched:** llama-kvq-store.h/.cpp
2. **Verify command + output:** test-kvq-arc twice + diff result
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] Chunk granularity (D2), fused update (D3), D6 tie-in verified in code
- [ ] Identity env-off holds (cut_request branch pure)
- [ ] Determinism argument present (no time input)
- [ ] No scope creep; no debug artifacts

Output: APPROVED or specific gaps.

## Notes

- The adaptive-bits evidence lives in the fit path (kvq_adaptive_cfg /
  kvq_adaptive_class / refit budget). Read how classes are computed before
  wiring the threshold; reuse, do not recompute.
- Keep every update integer; if a float creeps in, justify it in the report.
