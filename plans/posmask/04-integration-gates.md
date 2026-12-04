# POSMASK integration gates - Implementation Leaf

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Gate-running + docs leaf: fix ONLY what gates expose, smallest diff,
> report everything else. Do NOT commit.

## Meta
- Parent: plans/posmask/master.md
- Scope: gate runs (remote socrates CUDA + borg HIP + local), docs,
  scripts/. Fixes: any file, but list each fix as its own concern.
- Dependencies: 02a, 02b, 03 (all merged on plan/posmask)
- Estimated context: 60K tokens
- **Budget:** 120 min wall (long-sweep exception) | 160 tool calls | thinking: low

## Goal
Run Integration Test Plan items 1-6 against the merged tree:
1. ctest -R posmask + test-backend-ops -o ~FLASH (local + on socrates
   CUDA build).
2. scripts/posmask-parity.sh extended for GPU: rsync worktree to socrates
   ~/git/posmask-eval (NEW dir; never touch bhodgens-llama.cpp test rigs -
   other agents' binaries live there), build with GGML_CUDA on sm_70
   existing toolchain pattern (WS44), run greedy parity stock+looped
   T=1/T=2/T=3 + MTP, DISABLE env vs posmask-on. token-id streams MUST
   match; report first divergence index if any.
3. WS47 combo: T=3 n=20 -fa on + GGML_CUDA_BATCH_INVARIANT=1 + MTP +
   posmask ON -> target 13/20 +-0, 0 pos-0 poisons (loop_guards.py).
4. Perf paired same-session: llama-bench pp512/pp2048/tg2048 -c 8192,
   posmask off vs on; plus compute-buffer sizes from a -lv 4 one-token
   run (grep compute buffer lines). Then -c 32768 pp2048 buffer-shrink +
   pp speed check.
5. borg HIP: build tree there (looped-ws38 branch pattern, NEW worktree
   dir), test-backend-ops flash subset + one 2048-tok T=3 parity cell;
   if host state blocks, build-green + report.
6. Docs: docs/looped-deployment.md posmask section (default-off? decide
   from gate data: ship-on if parity+BI+perf clean), README perf-table
   row if prefill moved >=5%; env disable documented.
Kill every llama-server/llama-cli you start (pkill by unique --port).

## Context
Use existing ssh aliases (socrates, borg). Gate binaries: build inside
~/git/posmask-eval only. Results -> ~/llm-benchmarks/results/ws52-posmask-
*.log + copy to /Users/caimlas/loopedqwen-ws52-gates.md.

## Verified Anchors
- WS47 ship combo + loop_guards.py at /tmp/loopedqwen-http (socrates copy).
- socrates build flags: prior CUDA builds (sm_70, CUDA 13.2 compat, WS34
  lesson: V100 needs sm_70-only arch flag).

## Interface Contracts (From Parent)
### What This Leaf Exposes
Final gate report -> orchestrator merge decision + issue #8 close note.
### What This Leaf Consumes
Integration Test Plan rows 1-6.

## Tasks
1. Execute 1-6 in order; a RED that traces to kernel/wiring = smallest
   fix + rerun from item 1; gate-infra bug = fix script, note.
2. Produce pass/fail table exactly matching master Test Gate rows.

## Boundaries
- No new features. No touching sibling agents' dirs/ports on socrates.
- Perf claims only from paired same-session runs.

## Self-Verification Checklist
- [ ] every Test Gate row has GREEN/RED/skipped-with-reason.
- [ ] parity diff empty for all configs or divergence index reported.
- [ ] no leftover processes on socrates/borg (ps output proof).
- [ ] fixes listed per concern for commit splitting.

## Review Checklist (for orchestrator)
- Buffer numbers honest (8 MiB/prefill-graph scale per findings, not 16K/
  token at inference time misread).

## Do NOT commit
