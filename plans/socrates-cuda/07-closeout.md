# Closeout — Implementation Leaf

> Implementer for this leaf. Works on BOTH socrates and the Mac. Do NOT use read_file.

## Meta

- **Parent:** ../master.md
- **Scope:** Sync any socrates-made fixes to GitHub, run the final gate, remove the Mac worktree, and report.
- **Dependencies:** 04, 05, 06
- **Estimated Context:** 25K
- **Concurrency Group:** D

## Goal

Everything durable: fixes pushed, results recorded, local residue cleaned.

## Verified Anchors

- master.md C1/C3; bhodgens/llama.cpp remote (SSH auth from both hosts verified)

## Interface Contracts (From Parent)

### What This Leaf Exposes

- Remote tip on bhodgens/llama.cpp includes all socrates fixes
- Final gate summary: S1-S7 status
- Mac worktree `.hermes/worktrees/looped-qwen35` removed, plan branch deleted

## Tasks

| Task ID | Objective | Verify |
|---------|-----------|--------|
| T1 | On socrates: ensure the clone is committed + pushed (`git push origin looped-qwen35`); verify remote tip == socrates HEAD | ls-remote match |
| T2 | Final gate: re-run 03's S3/S4 spot check + record S1-S7 final status in the results file | statuses recorded |
| T3 | On the Mac: `cd /Users/caimlas/git/prismml-llama.cpp && git worktree remove .hermes/worktrees/looped-qwen35 --force && git worktree prune && git branch -d plan/looped-qwen35` (the branch was already merged to looped-qwen35; verify first with `git merge-base --is-ancestor`) | worktree gone |
| T4 | Fetch looped-qwen35 from bhodgens and verify the local Mac branch == remote tip | SHAs match |

## Self-Verification Checklist

- [ ] Remote tip includes all fixes (verify via ls-remote + local fetch)
- [ ] S1-S7 final status recorded
- [ ] Worktree + plan branch removed on the Mac

**DO NOT commit on the Mac except the results file if applicable.**

## Completion Report Format

1. Remote tip SHA
2. S1-S7 final table
3. Worktree removal confirmed
4. Anything left running on socrates (none expected)

## Review Checklist (For Review Agent)

- [ ] Orchestrator verifies remote tip via ls-remote
- [ ] git worktree list shows no residue
- [ ] S1-S7 table complete with no silent gaps

Output: APPROVED or specific gaps.

## Notes

- git branch -d (not -D): the branch is merged; -d should succeed. If it refuses, verify ancestry before forcing.
- Leave the GGUFs + adapter artifacts on socrates (they are the working model files for future runs).
