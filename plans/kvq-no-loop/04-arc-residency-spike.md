# ARC-style graded residency - Research Spike (design-only)

> **For the implementing agent:** This is a RESEARCH leaf. Deliverable is a
> design document, NOT code. Do NOT modify any engine file. Do NOT commit.
> Research source: this repo's docs + code, plus public ZFS ARC design
> material if needed. Keep every ssh command SHORT if you touch socrates.

## Meta

- **Parent:** ../master.md
- **Scope:** a design document for graded KV residency (hot rows VRAM,
  warm rows host codes, cold rows evicted) with an eviction policy driven
  by scores the store already computes.
- **Dependencies:** none
- **Estimated Context:** 45K
- **Budget:** wall 25m | tool calls 50 | thinking full
- **Budget exceptions:** none
- **Concurrency Group:** A

## Goal

Owner question: "pipeline prefill staging... perhaps with eviction, similar
to how ZFS works with ARC." The pipelining half is built by branch 03; this
leaf designs the eviction half. Output: `docs/kvq-arc-residency-design.md`
- a buildable design, owner-gated before any implementation.

## Context

Existing machinery to design against (read these, cite line numbers):

- src/llama-kvq-store.cpp - resident LRU (4096-row cap), 4 pinned sinks,
  lead=2 lookahead prefetch, `cut_request` (per-row max-score selection
  over positions, lines ~1700+), coarse scores per chunk.
- src/llama-kvq-store.h:57 - "the smallest coarse region is one chunk; the
  prefetch selects prefetch_n rows".
- docs/looped-deployment.md section 7 - tiers, dials, bits knobs.
- The 2026-12-24 ladder: tier-2 (host codes) decode BEATS dense (+21%) -
  the design must not regress that win; hot-row VRAM residency must be a
  strict upgrade over today's fixed resident cap.

ARC concepts to map explicitly: MRU/Ghost lists (what are our "ghost"
structures? - the coarse score tables), admission control (when does a row
enter VRAM residency?), eviction target selection (which host-coded rows
never get promoted?), and the compressed-vs-recomputable question (kvq
rows are re-computable from q8 mirror? check what the store actually keeps
- cite it).

## Verified Anchors

- src/llama-kvq-store.cpp - resident LRU + sinks + prefetch (grep
  resident, sink, prefetch)
- src/llama-kvq-store.cpp cut_request - the score machinery
- docs/looped-deployment.md 7.7.1 dial table - the knobs a residency
  design must coexist with

## Interface Contracts (From Parent)

### What This Leaf Exposes

```
docs/kvq-arc-residency-design.md
// sections: current state (cited), ARC concept mapping, graded-tier
// design (hot/warm/cold), admission + eviction algorithms (pseudo-code
// against the real structures), interaction with prefill pipeline
// (branch 03) and the window knob, measurable success criteria,
// risks + open questions, implementation sizing estimate
```

### What This Leaf Consumes

- Nothing frozen; this is a design input to a future owner ruling.

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Current-state section: cite every existing residency/eviction/score mechanism with file:line | Create: docs/kvq-arc-residency-design.md | grep -c "src/llama-kvq" doc >= 8 | missing file | citations resolve | Given the store code; When read; Then every claimed mechanism has a verified anchor |
| T2 | Design section: graded tiers (hot VRAM / warm host codes / cold evicted-or-recomputable), admission + eviction pseudo-code against real structures, decode-path invariant (never evict a row the current decode window needs; sinks stay pinned) | Modify: same doc | manual review | n/a | coherent, buildable-looking design | Given the design; When an engineer reads it; Then they can size the implementation without re-deriving |
| T3 | Success criteria + risks: measurable gates (decode tg >= tier-2 baseline 39.6 tok/s; prefill unregressed vs the pipelined build; capacity multiple stated), top 5 risks, owner decision points listed | Modify: same doc | manual review | n/a | complete | Given the doc; When the owner rules; Then each decision point is answerable yes/no |

## Self-Verification Checklist

- [ ] No engine file modified (git diff shows only the new doc)
- [ ] Every code claim cites file:line you actually read
- [ ] Decode-win invariant explicit (>= 39.6 tok/s tier-2 decode preserved)
- [ ] Owner decision points enumerated

**DO NOT COMMIT.** Orchestrator handles git after review.

## Completion Report Format

1. **Files touched:** docs/kvq-arc-residency-design.md
2. **Verify command + output:** citation grep count
3. **Deviations:** none or listed

## Review Checklist (For Review Agent)

- [ ] All citations resolve (grep each)
- [ ] Design uses the store's real score machinery, not invented state
- [ ] Decode-win invariant honored in the design
- [ ] Honest risks section (what could regress the +21%)

Output: APPROVED or specific gaps.

## Notes

- This is owner-gated: do not estimate in code-months or start sizing
  implementation leaves - the doc ends at the decision points.
- The tier-2 prefill pipeline (branch 03) and this design compose: staging
  handles the write path; residency handles the read/promotion path. Cite
  the C3 window knob as an existing dial the design must respect.
