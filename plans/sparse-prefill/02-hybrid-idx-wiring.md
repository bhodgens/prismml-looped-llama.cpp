# 02-hybrid-idx-wiring: Wire qwen35_looped to llama_memory_hybrid_idx

## DISPATCH INSTRUCTION

Read this document. Implement all tasks. Do NOT commit. Do NOT run git add.
Write code, run tests, report results. The orchestrator handles git.

## Meta

- Parent: plans/sparse-prefill/master.md
- Wall budget: 25 min (may run to 40 min for the identity gate)
- Tool calls: 80-120
- Thinking tier: full (memory-layer wiring, largest leaf)
- Base branch: looped-qwen35 at origin tip (includes 01's page scorer)
- Worktree: /Volumes/tmp/wt-sp2
- Depends on: 01-quest-page-scorer (the page-score output feeds this leaf's selection)

## Goal

Wire qwen35_looped to instantiate `llama_memory_hybrid_idx` instead of the
current hybrid memory, so the FA layers get a page-selection cache with an
indexer. Default OFF: the existing memory path is used unless the Quest
env/flag is set.

## Background

`llama_memory_hybrid_idx` (src/llama-memory-hybrid-idx.{h,cpp}, 1240 lines)
provides:
- A kpool (key-pool) with per-page layout
- An indexer that computes top-k pages per query
- A context class (llama_memory_hybrid_idx_context) with kpool_access

It is currently wired for two architectures in src/llama-model.cpp:
- LLM_ARCH_GLM5_NEXT (line ~3256): KDA recurrent + DSA indexer-cache layers
- LLM_ARCH_QWEN4EXP (near line 3524): QSA runs on dense-attention layers only

qwen35_looped has 48 GDN layers + 16 FA layers + 1 nextn block. The wiring:
- FA layers (attn layers, not GDN): use the idx cache with the page scorer
- GDN layers: keep the current recurrent memory
- Nextn block: keep the current draft memory

## Tasks

### Task 1: Add the qwen35_looped case to llama-model.cpp memory init

Add `case LLM_ARCH_QWEN35_LOOPED:` to the memory-init switch, instantiating
`llama_memory_hybrid_idx` with:
- filter_attn: FA layers only (use hparams.is_attn(il) or the layer pattern)
- filter_idx: same FA layers (the indexer runs on the FA layers)
- filter_recr: GDN layers (hparams.is_recr(il))
- The kpool layout parameters: match the QSA pattern (compress ratio, top_k)

Guard: only when the Quest env/flag is set. Default path unchanged.

### Task 2: Wire the page scorer into the graph

In src/llama-graph.cpp (or the qwen35-looped graph builder), when the hybrid_idx
memory is active and the flag is set:
- Feed the page-score output (from 01) as the indexer input
- Feed the selected page indices as the row list / n_kv_max to build_attn
- The dense window (first page + 512 neighbor cells) uses the dense FA path
- The selected pages use the sparse FA path (the existing
  flash_attn_mask_to_sparse_indices / kv_rows machinery)

### Task 3: Identity gate

Verify that with the flag OFF:
- The memory init takes the existing path (no hybrid_idx instantiation)
- Golden pins: test-looped-golden passes byte-identical
- Full CPU backend-op set: 31228/31228
- Loop unit tests: test-looped-config/lora/mtp green

### Task 4: Sparse path smoke

With the flag ON:
- The memory init takes the hybrid_idx path
- The FA layers use the sparse dispatch (verify via a log line or n_kv_max < full)
- A 4K-prompt generation completes with coherent output (not 128K - just prove
  the wiring runs)

### Task 5: Report

Report: files changed, identity gate results, sparse smoke results, any
findings about the hybrid_idx API that surprised you.

## Interface Contract (what this leaf exposes)

- When `LLAMA_Q35_QUEST=1` (env, approach 1's flag):
  - qwen35_looped instantiates llama_memory_hybrid_idx
  - The FA layers use sparse FA via the row-list / n_kv_max path
  - The page scorer (from leaf 01) feeds the selection
- When absent: byte-identical to the current tree (identity contract IC-3)

## Self-Verification Checklist

- [ ] qwen35_looped case added to the memory-init switch
- [ ] Flag-off identity: golden pins green, full CPU set green, loop tests green
- [ ] Flag-on: hybrid_idx instantiated, sparse dispatch active
- [ ] Flag-on: 4K smoke completes with coherent output
- [ ] No debug artifacts
- [ ] No changes to the GDN layer path (recurrent memory untouched)

## Review Checklist (for the orchestrator)

- [ ] The memory-init switch handles QWEN35_LOOPED correctly
- [ ] The GDN layers still use recurrent memory (not idx cache)
- [ ] The nextn/draft block still uses its own memory
- [ ] Identity gate is thorough (golden pins, CPU set, loop tests)
- [ ] The sparse smoke actually engages the sparse path (not just the flag)
