# P0: Prep - branch audit, sync-partner check, conflict inventory, merge rehearsal

## Meta
- Parent: plans/upstream-rebranch/master.md
- Type: leaf (analysis + rehearsal, no tree changes on looped-qwen35)
- Deps: none. Est wall: 2-4 h. Tool calls: ~80. Thinking tier: full.
- Source of truth: .scratch/3090-fork-review.md (sections 0, 1, 4); drift re-verified 2026-12-16
  (merge-base d854d98bae, upstream +1514 / fork +775).

## Entry Criteria
- looped-qwen35 worktree clean (no uncommitted source changes; scratch/plans churn is fine).
- ggml remote fetched within 24 h: `git fetch ggml master --unshallow` if shallow.
- Plans tree committed on plans/upstream-rebranch.

## Tasks
### T0.1 Branch and drift audit
1. Re-verify drift exactly as of P0 start: `git merge-base HEAD ggml/master`;
   `git rev-list --count HEAD..ggml/master` and `ggml/master..HEAD`. Record in the P0 report.
   The master.md figures (1514/775) are a floor; if they moved, note it.
2. List fork-side commits touching the five hook regions since the merge-base:
   `git log --oneline d854d98bae..HEAD -- ggml/src/ggml-cuda/fattn.cu ggml/src/ggml-cuda/fattn-tile.cuh
   ggml/src/ggml-cuda/cp-async.cuh ggml/src/ggml-cuda/top-k.cu ggml/src/ggml-cuda/ggml-cuda.cu`
   and the upstream-side equivalent `d854d98bae..ggml/master` on the same paths. This is the
   per-region conflict probability table for P1.
3. Inventory fork-only files (kvq-attn*.cu/cuh, kvq-coarse-sm70.cu, fattn-posmask-*, llama-kvq-*,
   models/qwen35-looped.cpp): confirm upstream has zero same-path files (review says yes; verify
   with `git ls-tree ggml/master -- <paths>` spot checks).

### T0.2 PrismML-Eng overlap check (do not re-do their work)
1. Fetch the `upstream` remote (PrismML-Eng/llama.cpp). Inspect `codex/upstream-perf-cuda`
   (merged there 2026-12-14) and any newer `codex/upstream-*` sync branches.
2. For each section-1 review commit of High/Medium 3090 value (fe1563f36b, 499cfcc9db, 9b2d8001a3,
   786da85942, 054a1babf3, 7ec7912a93, 4530d1c836, 1b6935b227 family), check whether PrismML-Eng
   already carries it: `git branch --contains <sha> upstream/<branch>` or `git merge-base --is-ancestor`.
3. Output: table of item -> present-in-PrismML (branch, date) vs master-only. If PrismML has extra
   SM_86 perf commits NOT yet on ggml master, flag them as P4 "propose upstream" candidates; do not
   merge PrismML into looped-qwen35 in this tree (review: it is a sync partner, not a merge source).

### T0.3 Conflict inventory + rehearsal (CA-35 discipline)
1. Dry run WITHOUT touching the working tree:
   `git merge-tree $(git merge-base HEAD ggml/master) HEAD ggml/master` (or
   `git merge-tree --write-tree` on git >= 2.38) - capture the full conflict list.
2. Classify every conflict file into: (a) hook-region (the five files; P1 manual resolution),
   (b) mechanical (versioning/CMake/LICENSE churn), (c) plan-doc/scratch collisions (take ours).
3. In a THROWAWAY clone (`git clone . /tmp/rebranch-rehearsal` + `git checkout -b rehearse
   looped-qwen35`), actually attempt the merge to surface hunks merge-tree misses. Build the
   merged tree once (`cmake -B build-reh -DGGML_CUDA=ON` configure + `cmake --build build-reh
   --target llama-cli -j8`) to catch semantic (non-textual) breakage: known classes from CA-35
   history: GGML_OP_COUNT static_asserts (ggml.c, ggml-rpc.h) if kvq enum insertion shifts,
   GGML_MAX_SRC limits, cp-async shim vs upstream CP_ASYNC_AVAILABLE guard shape.
4. Record resolution stubs per conflict (ours/theirs/manual + one-line why) in the rehearsal
   report; P1 executes them for real. Estimated manual-resolution count goes into the P1 brief.
5. Archive the rehearsal report under .scratch/rebranch-rehearsal-<date>.md (outside plans/).

## Conflict Hotspots (from review section 0; P1 will confirm with T0.3)
- fattn.cu ~:691-710: posmask visibility/dispatch gates sit inside upstream's kernel-selection
  churn (fe1563f36b tile instances, 786da85942 ncols2 selection, 9b2d8001a3 sparse q8) - HIGH.
- fattn-tile.cuh: posmask predicate copy vs upstream tile template/instance reshaping - HIGH.
- cp-async.cuh: kvq SIMT staging shim vs upstream cp.async guard evolution - MEDIUM.
- top-k.cu: kvq score-topk (bitonic/radix only, no CUB DeviceTopK) vs upstream changes - LOW-MED.
- ggml-cuda.cu: op dispatch + supports_op wiring vs upstream dispatch-area reshaping (CA-15
  flagged 3 upstream commits in the neighborhood) - MEDIUM.
- mmq.cuh: fork-diverged churn only (kvq does not touch it) - mechanical.

## Exit Criteria
- [ ] Drift re-count recorded (upstream-N / fork-M at P0 start)
- [ ] PrismML-Eng overlap table complete; no duplicated cherry-pick work planned
- [ ] merge-tree conflict list + throwaway-clone real merge report archived in .scratch/
- [ ] Per-region resolution stubs drafted (feeds P1 Resolution Log C-R3)
- [ ] Rehearsal build configured clean or semantic breakages enumerated with owners

## Rollback
Nothing to roll back: no refs move, no tree changes outside .scratch/. Throwaway clone is
disposable (`rm -rf /tmp/rebranch-rehearsal`, user-gated if needed).
