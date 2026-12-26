# Sparse Prefill for qwen35_looped - Master Plan

## Goal

Give the qwen35_looped architecture training-free sparse prefill: each prefill
block attends to a contiguous neighbor window plus a scored selection of earlier
KV pages, skipping the rest. Target: prefill speedup at long context (the
Controra fork measured 1.27-1.61x at 128K-256K on consumer NVIDIA cards using
this technique), with a RULER-class quality gate.

Two independent approaches, both built on infrastructure already in the tree:

- **Approach 1 (Quest-page-sparse)**: wire qwen35_looped to the existing
  `llama_memory_hybrid_idx` machinery (1240 lines, already in-tree for
  GLM5_NEXT/QWEN4EXP) with a Quest page-score indexer. The indexer computes
  per-page key min/max at prefill time and selects the top pages per block.
- **Approach 2 (upstream sparse FA dispatch)**: align the looped FA dispatch with
  the upstream sparse-FA path already in fattn.cu (flash_attn_mask_to_sparse_indices,
  mma_f16_shall_use_sparse, n_kv_max graph API at llama-graph.cpp:3763/3914).
  The upstream path gathers selected rows via the kv_rows seam we already carry.

## Architecture Context (what already exists)

| Component | Status | Location |
|---|---|---|
| kv_rows seam (flash_attn_ext_rows, use_kv_rows, fused_kv_rows) | PRESENT | fattn-vec.cuh, fattn.cu, llama-graph.cpp:400-450 |
| sparse FA kernels (mask_to_sparse_indices, mma shall_use_sparse) | PRESENT | fattn.cu:170-398 |
| n_kv_max graph API (ggml_flash_attn_ext_set_n_kv_max) | PRESENT | llama-graph.cpp:3763/3914 |
| llama_memory_hybrid_idx (kpool + indexer top-k) | PRESENT (GLM5_NEXT/QWEN4EXP only) | llama-memory-hybrid-idx.{h,cpp} (1240 lines) |
| FA bias slots (src[6]/src[7] bias, src[8]/src[9] posmask) | PRESENT | ggml.h:2635+ |
| qwen35_looped arch (48 GDN + 16 FA layers, T=1..3) | PRESENT | src/models/qwen35-looped.cpp |
| Quest page scoring | ABSENT - to build | approach 1 |
| qwen35_looped -> hybrid_idx wiring | ABSENT - to build | approach 1 |
| qwen35_looped -> sparse FA dispatch | ABSENT - to build | approach 2 |

## Approach Independence

Approaches 1 and 2 are file-disjoint at the graph-builder level:
- Approach 1 changes the MEMORY layer (which cache object qwen35_looped instantiates)
- Approach 2 changes the GRAPH layer (how build_attn dispatches for the looped model)
They share the quality gate and the FA kernel family but touch different seams.
Build concurrently; land whichever verifies first; the other becomes an
alternative implementation if the first has quality issues.

## Interface Contracts (shared across ALL children)

### IC-1: Page geometry (approach 1)
- Page size: 64 cells (matches Controra, matches FA tile granularity)
- Quest score per page per KV head: min/max of key components within the page
- Selection per prefill block: first page + 512-cell neighbor window + top-10%
  of remaining earlier pages (ceil), per KV head, max over block queries
- Budget: ~10% of cache per block (matches Controra's 27648/256K ratio)

### IC-2: Sparse dispatch contract (approach 2)
- `build_attn` sparse path: `n_kv_max` = selected row count, row list = I32
  tensor of selected row indices per KV head
- Dense/sparse cutover: dense for the first N tokens (N = cutover threshold,
  tune from benchmarks); sparse for the remainder
- No new GGML op: the row-list gather uses the existing flash_attn_ext_rows /
  fused_kv_rows path

### IC-3: Identity contract (both approaches)
- Dense mode (flag off) = byte-identical to current tree. Gate: existing
  golden pins + the full CPU backend-op set (31228/31228 post-#175)
- Sparse mode is lossy by design (Quest top-10% page selection). Quality gate:
  RULER-class needle recall on real prompts at 128K, pre-registered before the
  first cell (the Controra discipline)
- T=1/T=2/T=3 loop depths all exercise the same FA path; gates run at T=1
  minimum, T=2 if time allows

### IC-4: Flag contract (both approaches)
- `--sparse-prefill` CLI flag (approach 2) / LLAMA_Q35_QUEST=1 env (approach 1)
- Default OFF; the dense path is untouched when the flag is absent
- No new GGML op for approach 2 (row-list gather is existing infrastructure)
- Approach 1 may need a new GGML op for the page-score computation if it cannot
  be expressed as existing ops - this is a research question for leaf 01

## Quality Gate (mandatory before any speed claim)

Pre-registered before the first quality measurement:
- 5 needle-in-a-haystack prompts at 128K (the #10 A/B prompt set: agent-shaped
  + free generation)
- Greedy, temp 0, seed 42: byte-identical to the dense run is the ideal;
  semantic-equivalence (the answer appears in the output) is the minimum bar
- The #10 A/B harness (test-dspark-real-eval) is the vehicle; 40 real LCB
  prompts for the full cell
- FAIL bar: any needle lost vs dense = the approach does not ship
- The #59/#10 lessons apply: real prompts only, per-position acceptance tables,
  no synthetic repeater prompts

## Measurement Bar

Prefill speedup at 128K on the 3090 (sm_86, our deployment card):
- Baseline: dense prefill at 128K on this tree (measure first - we have no
  128K prefill baseline)
- Bar: >= 1.15x prefill speedup (the Controra 1.27x minus our slower FA family)
- Budget: page selection cost must be < 20% of the saved compute at 128K

## Child Index

| child | type | scope | est. context | deps |
|---|---|---|---|---|
| 01-quest-page-scorer.md | leaf | Quest page-score computation (GGML op or CPU+graph, decide in-leaf) | ~60K | none |
| 02-hybrid-idx-wiring.md | leaf | Wire qwen35_looped to llama_memory_hybrid_idx | ~80K | 01 |
| 03-prefill-sparse-cell.md | leaf | Quality gate: RULER-class needle recall at 128K | ~50K | 01, 02 |
| 04-prefill-benchmark.md | leaf | 128K prefill speedup measurement | ~40K | 01, 02 |
| 05-upstream-sparse-dispatch.md | leaf | Align looped FA dispatch with upstream sparse-fa path | ~70K | none |
| 06-upstream-quality-gate.md | leaf | Quality gate for approach 2 | ~40K | 05 |
| 07-upstream-benchmark.md | leaf | 128K prefill speedup for approach 2 | ~40K | 05 |

## Dispatch Protocol

### Wave 1 (concurrent, no deps between approaches)
- Dispatch 01 (quest scorer) and 05 (upstream sparse dispatch) in parallel.
  These are the two research questions: does each approach work on this arch?

### Wave 2 (after wave 1 verdicts)
- If approach 1 works: dispatch 02 (hybrid_idx wiring) + 03/04 (quality/benchmark)
- If approach 2 works: dispatch 06/07 (quality/benchmark)
- If both work: dispatch both tracks; land the winner

### Wave 3
- Final gate: refresh #131 with the landed sparse-prefill results

## Completion Tracking Table

| child | status | commit | notes |
|---|---|---|---|
| 01-quest-page-scorer | PENDING | | |
| 02-hybrid-idx-wiring | PENDING | | depends on 01 |
| 03-prefill-sparse-cell | PENDING | | depends on 01+02 |
| 04-prefill-benchmark | PENDING | | depends on 01+02 |
| 05-upstream-sparse-dispatch | PENDING | | independent |
| 06-upstream-quality-gate | PENDING | | depends on 05 |
| 07-upstream-benchmark | PENDING | | depends on 05 |

## Research-Gate Note

Both approaches are research-gated: the leaf that answers "does this work on
qwen35_looped" gates the adapter branches. If approach 1's page-scoring cannot
be expressed without a new GGML op AND the op is rejected (too invasive for the
ggml lockstep contract), approach 1 dies and approach 2 is the only path.
If approach 2's upstream sparse-fa dispatch cannot handle the looped arch's
M-RoPE + GDN hybrid (48/64 layers are GDN, only 16 are FA), approach 2 dies.

## Risk Register

| risk | mitigation |
|---|---|
| Quest scoring needs a new GGML op (ggml lockstep) | leaf 01 decides in-leaf; CPU+graph fallback if op rejected |
| qwen35_looped M-RoPE interacts with sparse FA row lists | leaf 05 tests M-RoPE shapes first (the #180 regression-3 lesson) |
| Page selection cost > 20% of saved compute at 128K | leaf 04 measures selection cost separately |
| GDN layers (48/64) are unaffected by sparse FA - the win applies to only 16/64 layers | scope the speedup expectation: max 25% of total prefill, not 75% |
| Controra's RULER loss at 256K (-2.40) might be worse on the ternary trunk | leaf 03 uses the pre-registered gate; ternary amplification is the #19 lesson |

## Test Gate

| feature | unit test | e2e test | status |
|---|---|---|---|
| Quest page scorer correctness | leaf 01 in-leaf test | N/A (compute-only) | PENDING |
| hybrid_idx wiring identity (flag off) | leaf 02: golden pins byte-identical | full CPU set 31228/31228 | PENDING |
| sparse prefill quality | N/A | leaf 03: needle recall 5/5 | PENDING |
| sparse prefill speed | N/A | leaf 04: >= 1.15x at 128K | PENDING |
| upstream sparse dispatch identity | leaf 05: golden pins byte-identical | full CPU set | PENDING |
| upstream sparse quality | N/A | leaf 06: needle recall 5/5 | PENDING |
| upstream sparse speed | N/A | leaf 07: >= 1.15x at 128K | PENDING |

## Integration Test Plan

1. Full CPU backend-op set: 31228/31228 on the merged tree (the #175 fix's bar)
2. Golden pins: test-looped-golden green (default-OFF byte identity)
3. Loop unit tests: test-looped-config/lora/mtp green
4. Sparse prefill quality gate: 5/5 needle recall at 128K (approach-specific)
5. Sparse prefill speed gate: >= 1.15x at 128K on the 3090 (approach-specific)
6. Slot-contract test: test-spec-slot-contract green (the #179 pin)

## Execution Budgets

| leaf | wall | tool calls | thinking tier | notes |
|---|---|---|---|---|
| 01 | 25 min | 60-100 | full | research-gated: GGML op decision in-leaf |
| 02 | 25 min | 80-120 | full | memory-layer wiring, largest leaf |
| 03 | 25 min | 40-60 | full | quality gate, 128K cells |
| 04 | 25 min | 40-60 | low | benchmark cells, mechanical |
| 05 | 25 min | 60-100 | full | upstream dispatch alignment |
| 06 | 25 min | 40-60 | full | quality gate |
| 07 | 25 min | 40-60 | low | benchmark cells, mechanical |

## Notes

- ASCII only in all docs and commit messages (repo AGENTS.md)
- Never add remotes beyond existing ones
- GPU cells go through jobd on socrates (owner ruling 2026-12-21): broker at
  http://10.9.8.72:7677, device 0 = 3090 (24 GB), device 2 = 3060 (12 GB)
- The 3060 cannot boot 128K+ kvq configs (measured); sparse prefill does not
  use kvq, so plain f16 KV at 128K should fit on the 3090
- The Controra fork (topppg/sparse-decode-bench) is the reference implementation
  for approach 1: MIT/CC-BY licensed, pre-registered protocol discipline
- Pre-registered quality gates: write the gate BEFORE the first measurement
  (the Controra lesson - their 256K quality pass needed a post-data amendment)


## Review Checklist

- [ ] Every leaf estimated at 110K context or less
- [ ] Interface contracts IC-1 through IC-4 present in every leaf that consumes them
- [ ] Dispatch/review instructions in every document
- [ ] Dependency graph: 01 -> 02 -> 03/04 and 05 -> 06/07, no cycles
- [ ] Wave 1 dispatches 01+05 concurrently (independent approaches)
- [ ] Quality gate pre-registered before any measurement
- [ ] Execution budgets declared per leaf
- [ ] Tracking table updated after every child transition

## Coding Conventions

- ASCII only in all docs and commit messages (repo AGENTS.md)
- C++ style: match the existing FA family (fattn-*.cuh patterns)
- Test style: match test-kvq-* patterns (ctest registration in tests/CMakeLists.txt)
- Flag naming: --sparse-prefill (CLI), LLAMA_Q35_QUEST (env, approach 1)
- Error handling: GGML_ASSERT for invariants, decline+log for unsupported configs
  (match the #159/#174 pattern: decline at dispatch, never abort at compute)
- Commit messages: descriptive, reference the leaf doc, Assisted-by trailer
