# LoopMax fold-in tree (issue #30)

Parent: bhodgens/prismml-looped-llama.cpp issue #30 (LoopMax, arXiv 2612.11533).
Goal: (A) deck + attribution mention with the non-comparability caveat; (B) measure the
ONE foldable finding - conditioning the MTP draft on the target's FINAL-PASS KV - as a
spike on qwen35_looped. No drafter training, no kernel port (port ruled NO in #30).

## Constraints (inherited, binding)

- Ship branch: looped-qwen35. Plan docs live in the primary checkout plans/loopmax-fold/;
  implementation work happens in worktree .hermes/worktrees/loopmax (branch plan/loopmax).
- GPU board: /Users/caimlas/git/prismml-looped-llama.cpp/GPU-own.log - read before any
  GPU/heavy-CPU start, append IN/OUT with pid. socrates GPU0 held by ws72 chain (~8h,
  started 06:38); borg queue ws71 -> ws78 -> kvq. Leaf 03 queues, never competes.
- Measurement rules: canonical chat harness (WS51), acceptance from print_timing /
  "draft acceptance =" only (statistics line overcounts), paired A/B in ONE server session
  (WS22), n>=5 prompts x ~96 tokens, T=2/T=3 -fa off + T=1 control. T>=2 ships the
  legacy MTP route (cb8e20715; staged route blocked by #37 - do not conflate: this spike
  is the KV channel, not the hidden channel).
- Deck editing hazard: never string.replace with a possibly-missing needle; use the patch
  tool or assert find+count==1 first (2026-12-05 incident).
- Verdict bar (from #30): tau >= legacy tau (2.28-2.31, ws73) + 0.1 to promote the KV
  conditioning to a follow-up impl issue; below bar -> record NEGATIVE on #30, close fold.
  Owner accepts NOT-NOW / STOPPED-WITH-EVIDENCE as completions; do not lower the bar.

## Leaves

| doc | status | deps |
|---|---|---|
| 01-deck-mention.md | PENDING | - (no GPU, file-disjoint from 02) |
| 02-kv-conditioning-design.md | PENDING | - (read-only, no GPU) |
| 03-kv-conditioning-spike.md | PENDING | 02 REVIEWED + board window |
| 04-report-closeout.md | PENDING | 01 + 03 |

Wave 1: 01 and 02 in parallel. Wave 2: 03 (board-queued). Wave 3: 04 (orchestrator).

## Completion Tracking Table
| doc | status | commit |
|---|---|---|
| 01 | REVIEWED (deck edits landed in deck repos; leaf doc on plan/loopmax) | fdefb59cd + deck 1651e79 + deck-x 38eeb85 |
| 02 | REVIEWED | e9ea211c2 + fd3e4fa52 |
| 03 | CLOSED NEGATIVE-WITH-EVIDENCE - kvspike-1211b 18/18: T2 2.24->1.62, T3 1.96->1.54 ON; activation bound lines proven (slot 79/95), T1 no-op 3/3, G3 purity; NOT-COMPARABLE flag was a band artifact (T3 off deterministic vs T2-derived band). #30 verdict comment 7601563204. R9700 confirm lane running (borg) | 0a47e7318 build; results kvspike-1211b |
| 04 | IN PROGRESS - closeout pending R9700 confirm + merge | |

SealKV fold branch plan/sealkv @ 0482a0c4e (5 commits, pushed; handover report
/Users/caimlas/sealkv-fold-report.md; results on #27 comment 2026-12-10 + band-critical
v-writeback finding on #26). Not merged - plan/kvq owned by kvq-orch session.
Merge rehearsal (2026-12-10, both against current tips): plan/sealkv -> plan/kvq = ZERO
conflicts (merge-tree ab0f50d6a). plan/loopmax -> looped-qwen35 (tip e9db1049b, includes
#37 r2) = ONE conflict file tests/test-looped-mtp.cpp: both sides append a gate lambda named
gate_h at the same site; resolution = rename OURS to gate_kvcond (def + 2 call sites), keep
both gates, re-run ctest looped|spec. RESOLVED + COMMITTED 2026-12-10: merge commit 22512bb5e
(pushes to origin/plan/loopmax). Extra finding: our gate's terminal llama_log_set(nullptr)
UNINSTALLED the shared g_logs capture that upstream #37's I2 proof-line check depends on ->
gate now re-arms log_capture on exit (real bug in leaf 02's gate, would have broken the
merged tree's ctest). Post-merge looped|posmask|spec ctest 9/9 green after full fixture
rebuild (initial golden failures were stale worktree fixtures, not code). Ship merge into
looped-qwen35 still gated on the kvspike-1211b verdict.

Orchestrator review notes (2026-12-09): leaf 01 anchors verified by parent (unique 9.9 = caveat
line; deck1 was NOT a git repo, child git-init'd it, baseline 391364b). Leaf 02/03 code anchors
spot-verified: qwen35.cpp:20-23 (full_attn_interval=4 -> 4 of 16 core layers attention; child
brief correction ACCEPTED - spike conditions on deepest core attn slot, not 16 planes),
speculative.cpp:2457, llama-kv-cache.cpp:514-518 (seq_cp no-op on shared caches - alias option
rejection is real). Verdict bar tau>=2.38 unchanged per #30.
