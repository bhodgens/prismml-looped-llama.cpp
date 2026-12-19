# Upstream Rebranch (looped-qwen35 -> ggml-org master) - Orchestrator

## Meta
- Tree: plans/upstream-rebranch/
- Repo: /Users/caimlas/git/prismml-looped-llama.cpp (llama.cpp fork, branch looped-qwen35, HEAD d653e2438c+)
- Source analysis (normative for ranked lists and conflict hotspots; do not move): .scratch/3090-fork-review.md (2026-12-15)
- Drift at authoring (2026-12-16, verified locally): merge-base with ggml/master = d854d98bae
  ("cuda : use std::string instead of VLA for archName", 2026-10-26); upstream ahead 1514 commits,
  our fork ahead 775 (kvq op + CUDA kernels + posmask FA + looped/MTP passes). The review's figures
  (1473 upstream / 766 fork, 2026-12-15) are stale by ~41/~9 commits - re-count at P0 dispatch.
- Conventions: follows plans/kvq/master.md (CA entries, phase structure, tracking tables).
- Every .md under this dir is treated as a leaf by structural scanners; findings docs stay in .scratch/.

## Goal
Reconcile the looped-qwen35 fork line (775 commits: GGML_OP_KVQ_ATTN op + kvq CUDA/SIMT kernels +
f16 tile path, posmask FA dispatch hooks, looped/MTP multi-pass engine) onto current
ggml-org/llama.cpp master (1514 commits), preserving kvq and looped behavior bit-for-bit on the
default path and gaining upstream's 4 months of SM_86 CUDA perf work (FA tile quant-KV instances,
flash_attn_ext_rows, MMQ stream-k, MoE contiguity - see review sections 1 and 4).

Why a merge (not cherry-picks): the review's verdict (section 5) - cherry-picks cannot converge a
1473+-commit gap; [sync] items (`1b6935b227` flash_attn_ext_rows infra, `fe1563f36b`/`9b2d8001a3`
tile quant-KV) are refactors later commits build on. kvq is a separate op with its own files
(~3.8k LOC, zero file-level upstream overlap); conflicts are HOOK-POINT only, concentrated in
fattn.cu (~:691-710 posmask gates), fattn-tile.cuh (posmask predicate copy), cp-async.cuh (kvq
SIMT staging shim), top-k.cu (kvq score-topk), ggml-cuda.cu (op dispatch + supports_op).

## Strategy Recommendation
MERGE `ggml/master` INTO `looped-qwen35` (one merge commit, conflict resolution at the five hook
regions above), NOT a rebase of 775 fork commits onto master, and NOT cherry-picks. Rationale:
- Rebase replays 775 commits with per-commit conflict cost and rewrites history shared with
  PrismML-Eng sync lanes; a single merge resolves each hot region once.
- Cherry-picks leave the [sync] items (review section 4 items 11-12) unbuildable.
- Merge preserves looped-qwen35 ancestry so sibling branches (plan/kvq work, PrismML-Eng
  codex/upstream-* syncs) re-merge cleanly afterward.
The merge itself is rehearsed FIRST as a throwaway `git merge-tree` / scratch-clone dry run
(P1 entry gate), the CA-35 precedent: predictions of "0 conflicts" were wrong once already.

## Interface Contracts
### C-R1: default-path identity (the load-bearing gate)
After P1+P2, with --kvq ABSENT and posmask at its default, greedy llama-cli output streams are
byte-identical to pre-merge looped-qwen35 (per-backend comparison rule CA-10: CPU vs CPU baseline,
GPU vs GPU baseline, never cross-backend). Any default-path drift = P1 resolution defect.
// Owner: P1 (resolution discipline), P3 (verification battery)
### C-R2: kvq behavior preservation
kvq ctest suite fully green post-merge; packed two-tier path determinism md5s match pre-merge
values where the harness is merge-independent (codec/store invariants), else re-derived and
compared against pre-merge baselines. Tile path (f16 tiles, publish tile_rows proof) stays green
on CUDA sm_86 and R9700 ROCm per CA-72 round 8/9 posture.
// Owner: P2, P3
### C-R3: hook-point resolutions are recorded
Every conflict resolution in fattn.cu / fattn-tile.cuh / cp-async.cuh / top-k.cu / ggml-cuda.cu
gets a dated resolution note (file, hunk, decision, why) appended to p1-merge.md "Resolution Log"
before the merge commit lands. These are the audit trail for P4's upstream-PR decision.
// Owner: P1
### C-R4: upstream perf items claimed explicitly
Post-merge, each section-1 review item is either present (name the upstream commit and where it
now lives) or explicitly N/A (3090-irrelevant classes). No silent drops.
// Owner: P3 (inventory check), P4 (gate report)

## Phase Index
| phase | doc | type | deps | summary |
|---|---|---|---|---|
| P0 | p0-prep.md | leaf | none | branch audit, PrismML-Eng codex/upstream-perf-cuda overlap check, conflict inventory, merge rehearsal |
| P1 | p1-merge.md | leaf | P0 | merge ggml/master into looped-qwen35, resolve hook-region conflicts, build + smoke |
| P2 | p2-kvq-loader.md | leaf | P1 | kvq 2-bit loader port onto upstream tile-FA template abstraction (fe1563f36b seam) |
| P3 | p3-verification.md | leaf | P2 | verification battery: ctest, tile cells (3090 CUDA + R9700 ROCm), sm_86 MTP-batch protocol, tile_rows proof, identity gates |
| P4 | p4-gate-decision.md | leaf | P3 | gate-default decision + upstream PR consideration + owner report |

Sequential by design (each phase gates the next); no parallel waves inside this tree except P3's
host-parallel verification cells.

## Dispatch Protocol
- Phases run strictly in order. Each phase doc is dispatched as ONE delegate_task leaf with the
  doc as context plus the review source (.scratch/3090-fork-review.md) path.
- P0 and P1 are judgment-heavy: thinking tier full. P2 is kernel work: full. P3 is scripted
  sweeps with declared long windows (host cells) - declare gate exceptions per host. P4 is
  decision-heavy: full.
- Orchestrator reviews each phase return in-session (main model, never delegated review),
  verifies exit criteria against real tool output, commits, then dispatches the next phase.
- Do NOT commit from phase agents; orchestrator commits per phase (plans/kvq convention).
- Rollback per phase is defined in each doc; global rollback = abandon the merge branch ref
  (looped-qwen35 ref itself never moves until P3 exits green).

## Completion Tracking Table
| doc | status | commit |
|---|---|---|
| master.md | COMPLETE (authoring) | (this commit) |
| p0-prep.md | COMPLETE (2026-12-17, report .scratch/rebranch-rehearsal-2026-12-17.md; merge feasible, 114 files/~327 hunks; CUDA build cell deferred to P1/P3 lane - no CUDA toolkit on macOS host) | bff46e1438 |
| p1-merge.md | COMPLETE (2026-12-17, merge of ggml/master e2dd959dea committed on rebranch/merge-1; CPU gate build green - ggml+libllama+llama-common-base zero errors; fix log .scratch/rebranch-p1-fix-log.md; resolution log .scratch/rebranch-p1-resolution-log.md; exception: common/speculative.cpp fork-WIP -> issue #134; graph_mistral_large4 GGML_ABORT stub -> P2) | ecda97b88f |
| p2-kvq-loader.md | COMPLETE (2026-12-17, PQ2_0M rows re-planted on upstream fattn-vec-quant seam; fork dup bodies removed from fattn-common; seam map + fix log committed 0b29283b44; CPU gate green throughout; determinism holds by construction - byte-identical dequant re-plant; GPU cells PENDING-GPU: sm_86 equivalence, determinism md5s, CUDA compile, runtime CA-2 precedence, R9700 tile cells) | 0b29283b44 |
| p3-verification.md | COMPLETE (2026-12-18. Correctness: C-R1 identity PASS post-#148; C-R2 packed determinism PASS 3/3 + post-fix x2; posmask PASS; R9700 gfx1201 C-R2 tile-route PASS on the first HIP build of the rebranch tree; multi-seq unified KV PASS (kv_unified E2E, 3.3x pl=4 scaling). Build matrix: sm_86 Release + CPU + HIP + Debug CUDA all green (Debug fixes landed d3790a45b5). Perf A/B: tg128 +0.1%, pp2048 +2.2%, pp512 -2.5% (inside gates); cli prefill -2.4% (inside 5% gate; the earlier -16% was the #149 stride bug); residual pp64-256 bench gap documented as optimization follow-up. Session log: .scratch/rebranch-p3-gpu-session.md) | d3790a45b5 |
| p4-gate-decision.md | COMPLETE (2026-12-19. Gate defaults recorded: kvq default OFF unchanged; posmask default ON preserved post-#148; f16-tiles RECOMMEND default OFF on R9700/gfx1201 (issue #136 verdict 0.735x/0.865x vs packed), sm_86 posture = explicit evidence gap, revisit on WMMA port. Upstream-PR recommendation: candidates = #148 src[6]/src[7] helper hardening + #146 mmq_args ODR single-definition (issue-first, owner-driven); kvq 2-bit op = possible-but-hard, defer; posmask gates / looped-MTP / PrismML codecs = not-upstreamable. Owner report: .scratch/rebranch-p4-owner-report.md. looped-qwen35 fast-forward GATED ON OWNER SIGN-OFF - not done, branch untouched) | a2e9108bc9+ |
Status values: PENDING | IN_PROGRESS | REVIEWED | COMPLETE | BLOCKED | STOPPED-WITH-EVIDENCE

## Exit Criteria (tree-level)
- [ ] looped-qwen35 contains one merge commit bringing ggml/master (P1), hook resolutions logged (C-R3)
- [ ] kvq ctest 10/10 + looped + posmask + arg-parser suites green on merged tip (P3)
- [ ] Default-path identity proven vs pre-merge baseline, per-backend (C-R1)
- [ ] Tile cells green on 3090 sm_86 CUDA and borg R9700 gfx1201 ROCm; publish tile_rows > 0 proof
      captured on both (P3)
- [ ] Upstream perf inventory C-R4 complete: section-1 items present-or-N/A with commit names
- [ ] P4 decision doc: gate-default ruling recorded, upstream-PR go/no-go with evidence bundle
- [ ] Merge branch pushed to origin; looped-qwen35 fast-forward only after P4 owner sign-off

## Notes
- ASCII only in all docs and commit messages (repo AGENTS.md: no em-dash, no unicode arrows).
- Never add remotes to the checkout beyond existing ones (ggml, origin, upstream, snailium); trees
  travel to remote hosts via git push origin + fetch/bundle per plans/kvq convention.
- Shared-host rules apply to any P3 cells on socrates/borg: ~/git/<tree>-eval dirs only, unique
  ports, kill discipline, load-avg<1 before timing.
- The review's fork-lineage survey (sections 2-3) is CONTEXT for P4 only: llamAmpere / buun /
  ik_llama.cpp are mine-don't-merge; the only merge source is ggml-org master via PrismML-Eng
  consolidation check in P0.
