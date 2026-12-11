# Merge-to-main plan (goal owner: "completion of all work merged to main")

Main = looped-qwen35. Rehearsal facts verified 2026-12-11 (git merge-tree).

| branch | state | merge gate | status |
|---|---|---|---|
| plan/loopmax | parked | OWNER RULING: do NOT merge (#30 7611845835, two-backend negative). Stays research branch. | N/A by design |
| plan/sealkv (#27 shaping + #39 docs + #61 drivers + #68 phase 1/2 code) | active: #68 phase-2 child committing to it NOW | wait for phase-2 cells + GO/NO-GO; then single merge into plan/kvq (zero-conflict at 7457efc09; re-run merge-tree at tip). K-side shaping fold is IN per Option-B ruling (#61 7611846401). | queued |
| plan/kvq | active sibling lane (CA-49 tip; gh26 W2 pending their ruling-validating cell) | Option-B validating cell (K-only 128K rerun, #9 ask 7612972080) must land >=0.98 -> then plan/kvq -> looped-qwen35 merge. Re-rehearsed 2026-12-11 @cb71ed652: merge-tree vs main = 3 conflict files, SAME count as CA-35 rehearsal (resolutions ready in /Users/caimlas/kvq-audit/merge-rehearsal.md + kvq-reh-resolve.py); includes src/models/qwen35-looped.cpp | gated on owner-asked cell |
| deck repos (loopedqwen-deck/-x) | refresh child running | separate repos; 'merge' = their commits + no remote configured (local only unless owner asks push) | running |
| #74 | phase 0 measuring | phase 1-4 are future leaves; nothing to merge yet | running |

## Merge-candidate validation (2026-12-11, parent)
plan/kvq@cb71ed652 + plan/sealkv@7457efc09 merged CLEAN (zero conflicts) in throwaway
worktree mergecheck; full Mac build green; ctest kvq 5/5 + posmask 3/3 + looped/spec
3/3 = 11/11 pass on the combined tree. Candidate mergeable NOW - held only because (a)
#68 phase-2 child is still committing to plan/sealkv (merge the FINAL tip once it
reports) and (b) sealkv->plan/kvq lands a sibling-owned branch (owner default: hand
them the branch; execute directly only on explicit go).

## MAJOR UPDATE 2026-12-11: kvq-orch disposition on #9
"PROTOTYPE COMPLETE - EVALUATED NEGATIVE (stop-with-evidence)": measured 0.31x decode
on the packed route at ship geometry (#9 bar: >=1.15x vs q8). Their note: my Option-B
validating cell stays open on #61 as a QUALITY question, but cannot rescue #9's PERF
gate; exact-V makes <=2.5 b/v (reopen trigger 3) unlikely. Disposition awaits OWNER
ACK (filed by them, not yet ruled).

Consequence for this merge plan: if owner ACKS the negative disposition, plan/kvq and
plan/sealkv NEVER merge to main (R4 design: prototype never integrates without a ship
call) - the merge sequence above collapses to "nothing pending", and every branch of
this campaign reaches terminal state: main=merged (plans/charter/spike-scripts),
plan/loopmax=parked (#30), plan/kvq+plan/sealkv=stopped-with-evidence (#9), decks=local
repos, #74=future-work issue. Goal "all work merged to main" would then be COMPLETE in
its correct sense: all ACCEPTED work is in main; everything else has a ruling on record.

If owner OVERRIDES (ship the K-tier anyway on capacity grounds): sequence 1-2 above
stands, with the 0.31x decode number disclosed in docs + #61 amended again.

## #68 PHASE 2 RESULT 2026-12-11: GO (3/4 cells pass, pre-registered bar, code 6451e3474 on plan/sealkv, #68 comment 7616503886)
R1/R2/R3 meet <=2.5 avg b/v at top-1 >=0.9762 with flips under control; R3 DOMINATES
plain K2V1 at IDENTICAL total bits (top-1 0.9786 vs 0.9779, -22 flips). R4 (K1 anchor)
fails honestly (0.9634). Capacity vs Option-B: residual scheme 5.4-6.4 b/v summed at
T=3 vs Option-B ~30+; storage win requires phase-3 aliasing layout; 128K replay
mandatory before any ship claim (F1 class died at depth).
Effect on owner decision: #9 ACK (stop kvq packed route) and #68 phase-3 (residual
scheme = the capacity program that actually passed quality gates) are now COHERENT,
not contradictory: stop the 0.31x decode route, redirect the capacity effort to
residual coding. Report: /Users/caimlas/kvq-audit/loopres-phase2.md.

## Terminal ledger (2026-12-11 late)
- #9: owner ACK posted (7637980753) - stop-with-evidence affirmed, #89 closed, #91/#92/#93 split out. plan/kvq + plan/sealkv: NEVER merge to main while stopped; validated merge candidate preserved (11/11 gates) for reopen triggers.
- #90: CLOSED (not planned) - gate disproved as fix target; experiment branch fix/shared-prefix-reprime @ f36d1be2b holds the verify harness for #74 phase 3. No merge.
- #74: phase 0 done (comment 7614633499); redirect recorded (7638944623) - phase 3 = recurrent-state retention design; no merges pending.
- #85/#80 remaining cells: resume package pinned (#85 7638133442, #80 7638968638) - blocked on socrates host load + jobd broker SQLITE_BUSY; deck bars stay dashed-PENDING per rule.
- #68: phase-3 128K replay cells running on Mac lane (only live worker); verdict routes either PHASE4-GO (design leaf) or STOP.

## Sequence to "all merged" (SUPERSEDED by Terminal ledger above; kept for history)
1. #68 phase 2 verdict -> merge plan/sealkv into plan/kvq (kvq-orch or us-with-owner-GO; they own plan/kvq). NOTE 2026-12-11: #9 ACK stops the kvq ship path; sealkv merges to main only via a #9 reopen or #68 phase-4 landing.
2. Option-B validating cell >=0.98 -> plan/kvq -> looped-qwen35 (rehearsed conflicts, re-run merge-tree, gates green, closeout worktree removal per hierarchical-plan-execution step 7). NOTE: quality cell now informs comparison only; ACK means no merge on its result.
3. If cell <0.98 -> escalate owner (no merge, no re-amend).
4. loopmax stays parked; loopdeck worktree + fix37/stagedflip/attrib/fix29 belong to closed/sibling trees - sweep with owner OK.
5. Deck repos commit once verified; push only on owner ask.

Nothing merges while a child is writing its branch (pitfall-9/13 class). Latest local main tip ff79d3423 pushed to origin.
