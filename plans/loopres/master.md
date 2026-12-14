# Plan: loopres engine phase (#68 phase 4 -> ship)

Branch: plan/loopres (worktree .hermes/worktrees/loopres, base origin/plan/kvq
@ ee3ca4b2a - the C2 packed store stack). Design: docs/loopres-aliasing-design.md
(= plan/sealkv fold-02 doc, amended by phase-4 measurements).

Goal: implement loop-axis residual KV in the real store behind
--kvq-loopres (default OFF), clear the four pre-registered acceptance criteria
(doc sec 6), land the engine-path band + LCB task gate.

Evidence already banked (do not re-litigate):
- sim strict clear 128K: G4b 0.9772/2987 vs bar 0.9762/3124 (bit-stable x6)
- 32K: 0.9813/612 beats F2; anchor-BASIS reuse 1.0361 b/v (+0.005 refit charge)
- strict anchor-widths reuse REJECTED (0.9568, floor breach)
- bms offsets anchor-side only, cancel in delta (no per-pass offset bits)
- LCB clearance reference: ARM2 ship 16/20 -> engine arm >= 15/20
  (pinned 2026-12-13, /Users/caimlas/loopedqwen-lcb-battery.md)

## Leaves (waves)

W1  01-store-page-format    codec + C2 page extension + CPU oracle byte-identity
                            (criteria 1+2). Files: src/llama-kvq-store.{h,cpp},
                            src/llama-kvq-codec.{h,cpp}, src/llama-kvq-params.h,
                            common/arg.cpp (flag), tests/test-kvq-store.cpp.
W2  02-cache-surface        L1 addressing: 1 slot group per looped attn layer,
                            seq_rm/rollback collapse to page row-range (criteria 5
                            unit cells: rs_rollback + ctx-clear + seq_rm).
                            Files: src/llama-kv-cache*.cpp/h, llama-memory-hybrid.
W2  03-kernel-double-read   CUDA fine-kernels fetch anchor+delta_p for p>0
                            (02a unpack in kvq-attn.cu; 02b coarse path), own leaf
                            so the t/s A/B is scoped (criterion 4).
W3  04-gate-cells           engine-path band re-run at 128K (criterion 3, sim
                            parity check) + decode t/s A/B vs non-alias tier +
                            LCB engine arm (>= 15/20, ws82/ws83 depth companions).
                            GPU: jobd leases + board + battery driver ~/lcb-gh on
                            socrates.

## Gates / rules

- Integration gate at W3 end: ctest -L looped + test-kvq-store extended suite
  green in-worktree on Mac; HIP compile-check if borg lease free (else note).
- Default-off flag; off-path byte-identity vs plan/kvq tip is a criterion on
  every leaf (T=1 guarantee + --kvq-off controls).
- Vacuity rule: every parity/oracle cell needs differing-dump + activation
  proof (pitfall-44); a zero-diff result gates nothing until proven live.
- Kill-switch semantics: LLAMA_KVQ_LOOPRES=0 reverts to per-pass-slot today's
  behavior byte-for-byte.
- MTP interaction: verify draft-verify reads alias rows correctly (leaf 03
  acceptance item; ws54 class reuse hole - posmask #92 precedent).
- Implementers: no commits (orchestrator commits per leaf), explicit-file
  reports, discovered issues section mandatory, ASCII, terse comments
  (AGENTS.md rules).

## Tracking table

| leaf | state | commit | review |
|---|---|---|---|
| 01-store-page-format | COMPLETE | e9003ae8c (+audit e9003ae8c docs) | parent re-ran test-kvq-store 287/287 + ctest 5/5; T19 vacuity live (523927/524288 differ) |
| 00-engine-surface-audit | COMPLETE | e9003ae8c | 429 lines, 14 assumption sites, R1-R5 risks; R4 (missing #92 guards) FIXED by parent: cherry-picks 69cae9382 (ws53) + 4ab082a34 (#92), 9/9 kvq|posmask green |
| 02-cache-surface | IN_PROGRESS (wave 2) | - | dispatch deleg_7c20aa67 task-0 |
| 03-kernel-double-read | IN_PROGRESS (wave 2) | - | dispatch deleg_7c20aa67 task-1; sm_70 compile + t/s A/B staged to parent (no CUDA toolkit on Mac) |
| 04-gate-cells | PENDING (after 02+03) | - | needs jobd lease (parent): V100 band re-run + LCB engine arm >= 15/20 |
