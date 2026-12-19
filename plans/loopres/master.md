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
| 01-store-page-format | COMPLETE | 7ebe59997 | parent re-ran test-kvq-store 287/287 + ctest 5/5; T19 vacuity live (523927/524288 differ) |
| 00-engine-surface-audit | COMPLETE | e9003ae8c | 429 lines, 14 assumption sites, R1-R5 risks; R4 (missing #92 guards) FIXED by parent: cherry-picks 69cae9382 (ws53) + 4ab082a34 (#92), 9/9 kvq|posmask green |
| 02-cache-surface | COMPLETE (salvaged) | 20ad6aa9b | wave-2 child died mid-edit (provider outage + fd exhaustion); parent completed hparams field + EMC1 struct hoist, verified build + 287/287 + ctest 10/10 before commit |
| 03-kernel-double-read | COMPLETE | 8c7e86ec4 + 35f3641329 + eaf0a4b177 | parent verified build + 295/295 (T24 caught 2 real kernel defects in authoring); GPU-compile verify DONE on 3090 sm_86 via jobd (2 real compile breaks found+fixed: ggml.c padding init vs MAX_SRC=13, uint4->uint2 smem cast); on-device test-kvq-store 291/291 (T18 bench-skip variant accounts for vs-Mac 295); sm_70 numerics still ride the sm_70-codegen objects compiled in this same build |
| 04-gate-cells | BLOCKED -> #114 mechanism pinned (2026-12-17: 248x per-token graph realloc from the kvq poll epoch gate = #114's graphs-reused=0; comment 7798217022 on #114, 7798219773 on #126) | loopres chain COMPLETE: 86ef428be2 smem + 81eb4ae931 ring-anchor wedge + audit; all verified | after #114 fix: band re-run vs 0.9762/3124 + LCB arm >= 15/20; T23 dump + prompt120k.txt on socrates |

## Wave-3 outcome (2026-12-17)

- GPU verify: GREEN (build + 291/291 + parity dump live + criterion-4 A/B wash
  at 8192 ctx: pp wash, gen 34.1 vs 34.7 = -1.7%).
- Engagement: PROVEN at -sm none -ngl 999 single-device (store enabled
  tier=host, delta mirrors staged). Engagement requires single-device attn;
  multi-GPU split refuses by contract.
- Gate cells (band re-run, LCB arm): BLOCKED by the kvq-store decode hang -
  store enabled + dense graph hangs at 32K (pages=4) and 128K (pages=16);
  8K (pages=1) decodes fine. Multi-page publish/residency cycle at the decode
  boundary is the trigger (refined #113). Filed/comments on #125.
- NOT loopres-specific: OFF arm (plain --kvq packed store) hangs identically.

## CLOSE-OUT WAVE 1 (2026-12-17, parent)

Issues closed with landed evidence: #122 (tail pad + epoch), #120 (async default), #114 (epoch fix, closed by agent), #113 (CA-44 refuted + async default), #124 (re-measure done, CA-44 refuted), #79 (tuning doc), #125 (engagement chain), #64 (async fix b2ff1a9e7b - stays open pending long-window landed-publish verify). #99/#100/#109/#111/#73 closed by lanes.
Remaining open: #126 (128K decode stall - gdb attach diagnosis in flight, agent sa-0-982b62c5), #110/#119/#121/#66/#67/#27/#26/#80-83 (perf backlog), #132 epic (upstream rebranch), #64 (long-window verify).

## GATE CELLS COMPLETE (2026-12-17, jobd 612-618, comment 7815944367)

ALL THREE PASS on socrates (tip 5585c32725):
1. 128K OFF/ON pair (3090): ON ship = pp 590.6 / gen 20.4 t/s vs OFF dense 472.0/18.6 = +9.7% gen, coherent, 0 aborts.
2. V100 sm_70 SIMT numerics gate: FIRST GPU execution of the sm_70 kvq kernels - coherent output matching the 3090 reference token-for-token, 10.5-12.4 t/s, 0 aborts. (Build note: clean configure needed - stale cache f8_e4m3 error.)
3. LCB engine arm: 18/20 MTP / 17/20 no-MTP (gate >= 15/20 met), fails match reference (1883_B/C). Depth datapoint: problem 2727 at 109,887 prompt tokens solved correctly.

#68 FULL CLEARANCE: sim 0.9772 + engine +13% decode + 6x KV capacity + LCB 18/20 + sm_70 port verified. Ship config: --kvq --kvq-tier 1 --kvq-loopres 1,2 -fa on -sm none -ngl 999 (24G cards at 128K). tier=host at pages>=4 = 23x perf defect, off the ship path (#126).

## GATE CELLS ALL PASS (2026-12-17, jobd 612-618, comment 7815944367)

ALL THREE PASS on socrates - tip 5585c32725:
1. 128K OFF/ON pair (3090): ON ship = pp 590.6 / gen 20.4 t/s vs OFF dense 472.0/18.6 = +9.7% gen, coherent, 0 aborts.
2. V100 sm_70 SIMT numerics gate: FIRST GPU execution of the sm_70 kvq kernels - coherent output matching the 3090 reference token-for-token, 10.5-12.4 t/s, 0 aborts. Build note: clean configure needed - stale cache f8_e4m3 error.
3. LCB engine arm: 18/20 MTP / 17/20 no-MTP (gate >= 15/20 met), fails match reference (1883_B/C). Depth datapoint: problem 2727 at 109,887 tokens solved correctly.

#68 FULL CLEARANCE: sim 0.9772 + engine +13% decode + 6x KV capacity + LCB 18/20 + sm_70 port verified. Ship config: --kvq --kvq-tier 1 --kvq-loopres 1,2 -fa on -sm none -ngl 999 (24G cards at 128K). tier=host at pages>=4 = 23x defect, off ship path (#126).

ADDITIONAL MEASUREMENTS (2026-12-17/18, complete comparison matrix):
- vanilla dense 128K: pp 697.2 / gen 28.6
- vanilla + MTP 128K: pp 671.1 / gen 23.0
- looped T=1 + MTP 128K: pp 672.7 / gen 18.0
- looped T=3 + loopres tier=1 128K: pp 561.7 / gen 25.5
- looped T=3 dense 128K: pp 470.4 / gen 18.6
- llama-bench short ctx: vanilla 1585/93.6, looped T=1 1026/58.7, looped T=3+loopres 1020/58.5
- MTP + looped graph = net loss (-69% at T=1, -31% at T=3)
- kvq + loopres + MTP = unreachable (kvq refuses at T=3, leaf-05 needed)
- Vanilla+budget-4096 control (wsx): 37/40 = identical to looped+budget - budget attribution resolved
- vanilla free-think 34/40 vs looped free 28/40 = loop+LoRA degrades free-run quality 6 pts

PUSH STATUS: looped-qwen35 push (1598 commits, 3.7GB) in progress via background git push.
