# 05-upstream-sparse-dispatch: Align looped FA dispatch with upstream sparse-fa

## DISPATCH INSTRUCTION

Read this document. Implement all tasks. Do NOT commit. Do NOT run git add.
Write code, run tests, report results.

## Meta

- Parent: plans/sparse-prefill/master.md
- Wall budget: 25 min
- Tool calls: 60-100
- Thinking tier: full
- Base branch: looped-qwen35 at origin tip
- Worktree: /Volumes/tmp/wt-sp5
- Depends on: none (independent of approach 1)

## Goal

Align the qwen35_looped FA dispatch with the upstream sparse-FA path already
in fattn.cu. The upstream machinery exists: flash_attn_mask_to_sparse_indices
(fattn.cu:170), mma_f16_shall_use_sparse (fattn.cu:352), n_kv_max graph API
(llama-graph.cpp:3763/3914). The looped model's build_attn currently dispatches
dense FA only.

## Approach

Upstream's sparse FA for DSV4/GLM/QSA works by:
1. An indexer (lightning indexer / QSA indexer) produces a score tensor and
   a selection mask / row list per query
2. `build_attn` passes `n_kv_max` (the selected row count) to
   `ggml_flash_attn_ext_set_n_kv_max`
3. The backend dispatches to the sparse kernel, which gathers only the
   selected KV rows via row lists instead of scanning the full cache

For qwen35_looped: replace the indexer with the Quest page scorer (from leaf
01, if approach 1's scorer is available) OR a simpler selection: keep the
first page + the neighbor window + score the rest by key-norm (a cheap proxy
for Quest that does not need a new op). The key-norm proxy is: pages with the
highest L2 norm of their mean key vector are likely relevant - not exact, but
it lets us test the dispatch path without the full Quest machinery.

## Tasks

### Task 1: Trace the existing sparse dispatch

Read fattn.cu lines 170-398 and llama-graph.cpp:3763/3914. Map the exact call
chain: graph builder -> n_kv_max -> ggml_flash_attn_ext_set_n_kv_max ->
CUDA sparse dispatch. Identify what the graph builder must produce for the
sparse kernel to engage.

### Task 2: Implement the key-norm proxy selector

For each prefill block per KV head:
- Compute the L2 norm of the mean key vector per page (existing GGML ops:
  mul, sum, sqrt over reshaped views)
- Select top-10% pages + first page + neighbor window
- Produce a row list (I32) and n_kv_max

### Task 3: Wire into build_attn

When the flag is on: pass the row list and n_kv_max to build_attn so the
sparse dispatch engages. Dense path unchanged when the flag is off.

### Task 4: Identity gate

Flag OFF: golden pins green, loop tests green. Flag ON: a 4K-prompt smoke
completes with coherent output and the sparse dispatch engages (verify via
the shall_use_sparse log or a breakpoint).

### Task 5: Report

Report: the dispatch trace, the proxy implementation, identity gate results,
sparse smoke results.

## Interface Contract

- Row list: I32 tensor [n_selected, n_kv_heads] (same as leaf 01's output)
- n_kv_max: int32, set via ggml_flash_attn_ext_set_n_kv_max
- Flag: --sparse-prefill (CLI) or the same env as approach 1

## Self-Verification Checklist

- [ ] Dispatch chain traced and documented
- [ ] Key-norm proxy implemented with existing GGML ops
- [ ] Flag-off identity: golden pins green, loop tests green
- [ ] Flag-on: sparse dispatch engages (verified, not assumed)
- [ ] 4K smoke: coherent output
