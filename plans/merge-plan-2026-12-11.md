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

## Sequence to "all merged"
1. #68 phase 2 verdict -> merge plan/sealkv into plan/kvq (kvq-orch or us-with-owner-GO; they own plan/kvq).
2. Option-B validating cell >=0.98 -> plan/kvq -> looped-qwen35 (rehearsed conflicts, re-run merge-tree, gates green, closeout worktree removal per hierarchical-plan-execution step 7).
3. If cell <0.98 -> escalate owner (no merge, no re-amend).
4. loopmax stays parked; loopdeck worktree + fix37/stagedflip/attrib/fix29 belong to closed/sibling trees - sweep with owner OK.
5. Deck repos commit once verified; push only on owner ask.

Nothing merges while a child is writing its branch (pitfall-9/13 class). Latest local main tip ff79d3423 pushed to origin.
