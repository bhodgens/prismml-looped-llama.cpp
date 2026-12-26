# 01-quest-page-scorer: Quest page-score computation

## DISPATCH INSTRUCTION

Read this document. Implement all tasks. Do NOT commit. Do NOT run git add.
Write code, run tests, report results. The orchestrator handles git.

## Meta

- Parent: plans/sparse-prefill/master.md
- Wall budget: 25 min (may run to 40 min if the GGML op decision requires upstream research)
- Tool calls: 60-100
- Thinking tier: full (research-gated: the GGML op decision is the deliverable)
- Base branch: looped-qwen35 (origin tip 1afb71b4ed)
- Worktree: /Volumes/tmp/wt-sp1

## Goal

Implement the Quest page-score computation for the qwen35_looped FA path:
per-page key min/max statistics and the top-page selection per prefill block.

The RESEARCH QUESTION this leaf answers: can this be expressed using existing
GGML ops (view, mul, sum, top_k), or does it need a new GGML op?

## Background

Controra's implementation (topppg/sparse-decode-bench, MIT/CC-BY):
- KV cache split into pages of 64 cells
- Per page per KV head: component-wise min and max of the key vectors
- Per prefill block per KV head: score each earlier page against the block's
  queries using the Quest bound (per-query-row normalized, max over block
  tokens and shared-KV-head query heads)
- Select top-10% of pages (ceil), plus first page + 512-cell neighbor window

Our trunk: qwen35_looped has 16 FA layers out of 64 (the rest are GDN).
M-RoPE position encoding. FA bias slots src[6]/src[7], posmask src[8]/src[9].

## Tasks

### Task 1: Survey the existing FA dispatch for the selection seam

Read ggml/src/ggml-cuda/fattn.cu (the sparse dispatch at lines 170-398) and
src/llama-graph.cpp (build_attn, n_kv_max at lines 3763/3914).

Answer: given the existing n_kv_max + row-list seam, can the page scoring be:
- Option A: a CPU-side pass over the KV cache between graph builds (zero new ops)
- Option B: a GPU-side pass using existing GGML ops (mul_min, mul_max, top_k)
- Option C: a new GGML op (GGML_OP_QUEST_SCORE or similar)

### Task 2: Implement the page-score computation

Implement your chosen option. The output is: per prefill block per KV head,
a list of selected page indices (I32 tensor). The page statistics (min/max)
are computed incrementally as pages complete (not retroactively).

If Option C: the new op goes in ggml/src/ggml.c + ggml/include/ggml.h with
GGML_OP_COUNT static_assert updates in ggml.c (x2) + ggml-rpc.h, and the
ggml-cpu.c four per-op switches. Follow the #159 lesson: guard at launch,
not at kernel.

### Task 3: Unit test

Test: 16 pages x 64 cells x 1 KV head x 128 head_dim synthetic keys. Verify:
- Quest scores match a brute-force reference (compute actual attention scores
  for a query, check the selected pages contain the true top-10% by max score)
- Boundary: first page always selected
- Boundary: the neighbor window (last 512 cells) always selected
- Edge: fewer pages than the selection budget (all pages selected)

### Task 4: Report

Report to the orchestrator: which option you chose, why, the file list, the
test results, and any new findings.

## Interface Contract (what this leaf exposes)

- Page-score output: I32 tensor of selected page indices, shape
  [n_selected_pages, n_kv_heads], one column per KV head
- The page statistics (min/max) are internal to the scorer; the consumer
  (02-hybrid-idx-wiring) only sees the selected indices
- The consumer converts selected page indices to KV row indices via
  page_idx * 64 + cell_idx before feeding them as the row list / n_kv_max

## Self-Verification Checklist

- [ ] Option decision documented with rationale
- [ ] Page-score implementation compiles (CPU at minimum)
- [ ] Unit test passes with synthetic keys
- [ ] Boundary cases tested
- [ ] No debug artifacts, no TODOs
- [ ] No changes to the dense FA path (flag-off identity preserved)

## Review Checklist (for the orchestrator)

- [ ] Option decision is sound (not a new op if existing ops suffice)
- [ ] The Quest bound implementation matches the reference (Controra)
- [ ] Selected pages contain the true top-10% by max attention score
- [ ] No regression in the dense path
- [ ] Interface contract is met (I32 selected page indices)
