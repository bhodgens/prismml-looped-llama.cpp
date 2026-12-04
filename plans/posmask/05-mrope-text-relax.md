# POSMASK MRoPE text-only relaxation (C6) - Implementation Leaf

> DISPATCH INSTRUCTION: Implement this leaf in /Users/caimlas/git/prismml-looped-llama.cpp
> (branch looped-qwen35, worktree-free; tests + src only). Do NOT commit.

## Meta
- Parent: plans/posmask/master.md (see new "### C6" amendment below)
- Scope: src/llama-graph.cpp, src/llama-graph.h, src/llama-kv-cache.cpp/.h
  (only if the cell-ext audit requires), tests fixture helper if needed.
- Dependencies: merged posmask tree @ 4e1ab2bb8
- Estimated context: 85K tokens
- **Budget:** 45 min wall | 120 tool calls | thinking: full

## Goal
Make posmask activate on the ship configs: all qwen35/looped GGUFs carry
rope_sections [11,11,10,0] -> use_mrope() true -> C3 declines. Ruling (user
2026-12-04): relax with a VISION-TOKEN GUARD.

## C6 semantics (ruling text, normative)
- 1D positions (n_pos < 3, ubatch.is_pos_2d() false): current behavior,
  unchanged.
- n_pos >= 3 (mrope models): allowed ONLY if every token's dims 0/1/2 are
  all-equal (text mode: t=h=w advance together). The dense-mask 2D term
  (llama-kv-cache.cpp:2058-2066) fires only when p0==p1 AND ext is_2d_gt
  changes the answer; all-equal dims make it identical to the 1D rule, so
  posmask stays a pure representation change.
- Sticky degrade: once a vision span (non-equal dims) is SEEN, this cache
  instance uses dense mask for the rest of the process session (cache cells
  keep the stale ext forever; per-build flips would be wrong).
- The cache-level has_cell_ext() gate already declines posmask when any cell
  stored an ext - verify whether text-mode mrope stores ext (it should not,
  if the batch writer skips all-equal dims). If it DOES store ext for text
  tokens, then relax only has_cell_ext to skip all-equal exts, or use the
  sticky flag - pick whichever is smallest and document the choice.

## Tasks
1. Audit first (report, with file:line): (a) how llama-batch stores n_pos
   positions - does set_input/seq_add store cell ext for all-equal mrope
   dims? (b) does ubatch.pos layout [n_tokens, n_pos] always carry equal
   dims for text-only generation on ship GGUFs (llama-adapter/vision paths
   aside)? (c) where is the per-build gate '1D positions' enforced in
   build_attn_inp_posmask_impl / get_supports_flash_attn_posmask - list all
   mrope-related decline sites.
2. Implement C6: replace model-level use_mrope() decline with the dims check
   + sticky degrade (bool on llama_kv_cache or llm_graph_context - choose
   per audit; graph builders already receive ubatch).
3. qpos source check: with n_pos >= 3, qpos tensor must use dim0 only (the
   builders currently may grab ubatch.pos rows assuming stride n_tokens -
   VERIFY stride math with n_pos=3 and fix).
4. Fixture: extend tools/loopedqwen-convert/make_tiny_gguf.py (or a new
   tests helper) to emit a TINY GGUF with rope_sections [11,11,10,0]
   (mrope true, text-only usage) - so tests + parity exercise the relax.
5. Tests: extend tests/test-llama-posmask-eligibility.cpp C3 table rows:
   mrope+all-equal -> eligible; mrope+vision dims -> ineligible; sticky flag
   after vision -> ineligible (if predicate-testable); keep all existing
   rows green. Update master.md Test Gate row text if wording changes.
6. Build + run locally (Mac, C2 false => dense everywhere, so the REAL proof
   is a log-line unit test or the socrates follow-up): (a) full build clean;
   (b) ctest -R posmask green incl new rows; (c) test-looped-config 58/58;
   (d) on the tiny mrope fixture, -v log shows the posmask ELIGIBILITY
   decision as expected (eligible on CPU? C2 CPU false -> off, still
   correct: assert the debug line says 'posmask off: dev' NOT
   'posmask off: mrope' for text rows - that distinguishes the relax
   working from it still declining at model level).

## Boundaries
- No kernel changes. No contract edits beyond C6 + gate rows.
- Do NOT weaken existing rows.

## Self-Verification Checklist
- [ ] Audit answers (1a/1b/1c) with file:line in report.
- [ ] Vision cells can NEVER run posmask: show the two guards (dims check
      + sticky + (has_cell_ext status per audit)).
- [ ] qpos stride verified for n_pos=3 (show the math or the fix hunk).
- [ ] New table rows present and ctest verbatim pasted.
- [ ] Tiny fixture generated + debug-line assertion evidence.

## Review Checklist (for orchestrator)
- Sticky flag lifetime = cache instance (context), not graph build.
- Dense fallback tensor still always built (C3b dependency).

## Do NOT commit
