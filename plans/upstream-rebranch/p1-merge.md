# P1: Merge ggml/master into looped-qwen35 with hook-region resolution

## Meta
- Parent: plans/upstream-rebranch/master.md
- Type: leaf (merge execution). Deps: P0 COMPLETE. Est wall: 4-8 h (dominated by conflict
  resolution + full build). Tool calls: ~120. Thinking tier: full.
- Contracts in force: C-R1 (default-path identity), C-R3 (resolution log).

## Entry Criteria
- P0 exit criteria all green; rehearsal report + resolution stubs in .scratch/.
- Fresh baseline captured BEFORE the merge (C-R1 reference): greedy llama-cli output dumps on
  CPU build + one GPU (socrates 3060 or V100) at pre-merge looped-qwen35 tip, prompts + seed
  fixed, per-backend. Store under .scratch/rebranch-baseline/ (never under plans/).
- ggml/master fetched, working tree clean, looped-qwen35 pushed to origin (pre-merge safety).

## Tasks
### T1.1 Execute the merge
1. `git checkout looped-qwen35 && git merge --no-ff ggml/master` (merge message:
   `merge ggml-org master <upstream-tip-sha> into looped-qwen35 (upstream rebranch)`).
2. Resolve conflicts per the P0 resolution stubs. Region-specific guidance:
   - fattn.cu: keep BOTH - upstream's new kernel-selection structure (tile quant-KV instances
     from fe1563f36b, ncols2 fix 786da85942) AND our posmask visibility gates. Re-plant posmask
     gates into upstream's new dispatch flow; do not keep upstream's version bare (posmask would
     silently stop gating) nor ours bare (loses the new instances).
   - fattn-tile.cuh: take upstream's tile/template reshape, re-add the posmask predicate copy as
     a minimal patch on top. The kvq 2-bit loader port onto this template is P2's job - do NOT
     pre-port here; just keep kvq compiling.
   - cp-async.cuh: keep the kvq SIMT staging shim compatible with upstream's
     CP_ASYNC_AVAILABLE guard shape; hoisting the shim is allowed if trivial (CA-26e precedent).
   - top-k.cu: keep kvq score-topk entry (bitonic/radix only, never CUB DeviceTopK - determinism
     contract CA-26d); adopt any upstream performance changes to shared helpers.
   - ggml-cuda.cu: merge op-dispatch and supports_op wiring so GGML_OP_KVQ_ATTN + posmask paths
     route identically to pre-merge; verify against upstream's reshaped dispatch area.
   - GGML_OP_COUNT static_asserts (ggml.c x2, ggml-rpc.h; CA-13 lockstep facts): if upstream
     added ops, kvq's append-last insertion point moves; update counts + RPC_PROTO_PATCH_VERSION
     if required.
3. Append every resolution to p1-merge.md "Resolution Log" (file, hunk summary, decision, why)
   BEFORE committing the merge (C-R3). ASCII only.

### T1.2 Build + smoke on merged tip
1. Full CUDA build clean (Mac lane): `cmake -B build -DGGML_CUDA=ON` + build llama-cli,
   llama-bench, test targets. Pitfalls: fresh clones need -DLLAMA_UI_GZIP=OFF; do NOT set
   LLAMA_BUILD_SERVER=OFF (CA-35).
2. Smoke: kvq ctest suite (`ctest -R kvq`), posmask tests, looped-config test, arg-parser.
   Fix compile-level fallout in fork files only; if an upstream semantic broke a fork file
   beyond triage, STOP and report (do not improvise kernel rewrites in P1 - that is P2).

### T1.3 First identity gate (cheap subset of C-R1)
1. Re-run the P0 baseline prompts on the merged binary, same backends. CPU legs and GPU legs
   must each match their own pre-merge dumps byte-for-byte (CA-10 per-backend rule).
2. WS47-class regression cell if cheap on the available host: default flags + MTP T=3 with
   --kvq absent must stay within the historical band (plans/kvq CA-31: 13/20 +-1 class).
3. Any default-path drift = resolution defect. Bisect the offending hunk from the Resolution
   Log, fix, re-run. Do not proceed to P2 with drift unresolved.

## Conflict Hotspots
See p0-prep.md section (same table; P1 owns the resolutions).

## Exit Criteria
- [ ] Merge commit exists on looped-qwen35 (no ff), Resolution Log complete (C-R3)
- [ ] Full CUDA build clean; kvq/posmask/looped/arg-parser smoke green on merged tip
- [ ] First identity gate: CPU + GPU legs byte-identical to pre-merge baseline (C-R1)
- [ ] Merged tip pushed to origin on a WORK BRANCH (not looped-qwen35 directly - see Rollback)
- [ ] Semantic-breakage list from P0 rehearsal all resolved or explicitly deferred to P2/P3

## Rollback
Execute the merge on `rebranch/merge` work branch, NOT directly on looped-qwen35, until P3
exits green (master.md exit). Abandon = delete the work branch; looped-qwen35 never moved.
Baseline dumps in .scratch/ are the recovery reference for any identity investigation.
