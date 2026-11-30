# Full Validation Sweep — Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks below using TDD. Do NOT commit - the orchestrator
> handles all git operations after review. Do NOT use read_file on existing
> source files - explore with search_files or terminal cat. After writing a
> file, do NOT read it back - write once and stop. Report what you built,
> files touched, and any deviations.

## Meta

- **Parent:** ../master.md
- **Scope:** The tree's integration validation: one scripted sweep that runs every gate (build, unit tests, converter round-trip, parity T=1/2/3, T=1 identity, MTP byte-equality, corruption greps) and emits a single pass/fail report.
- **Dependencies:** 04-mtp-drafting.md REVIEWED
- **Estimated Context:** 70K
- **Concurrency Group:** C (final)

## Goal

`tools/loopedqwen-convert/tests/run_validation.sh` - one command that proves the tree end-to-end on CPU, producing a report consumable by the hardware-phase benchmark legs. This leaf WRITES and RUNS the sweep; it fixes nothing itself (failures go back to the orchestrator for re-dispatch to the owning leaf).

## Context

The sweep is the definition of done for the engine (root DoD minus hardware legs). It must be reproducible from a clean build directory: `rm -rf build-looped && bash run_validation.sh` runs the full pipeline: configure -> build -> unit -> converter fixtures -> parity -> identity -> MTP -> greps -> report.

## Verified Anchors

- All prior leaf verify commands (master Integration Test Plan items 1-6)
- plans/looped-qwen35/master.md ## Integration Test Plan - the authoritative command list

## Interface Contracts (From Parent)

### What This Leaf Exposes

- `tools/loopedqwen-convert/tests/run_validation.sh` - the sweep (set -e, staged output, exit code = overall verdict)
- `tools/loopedqwen-convert/tests/validation_report.md` - generated report: per-stage PASS/FAIL + key numbers (max abs diff per T, identity diff, MTP acceptance, tensor counts)

### What This Leaf Consumes

- Everything upstream (this is pure integration; consumes no new symbols)

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Sweep script skeleton | Create: run_validation.sh | `bash tools/loopedqwen-convert/tests/run_validation.sh` runs all stages | stages fail on current gaps | all stages PASS on completed tree | Given master Integration Test Plan; When run; Then every stage executes and reports |
| T2 | Report emitter | inside script | report file exists with per-stage verdicts | n/a | report carries: parity max-abs-diff per T, identity diff, slot-count check, MTP acceptance, corruption-grep result | Given stage outputs; When parsed; Then report written |
| T3 | Clean-build reproducibility | inside script | `rm -rf build-looped && bash run_validation.sh` green end-to-end | prior state dependence | reproducible from clean | Given clean checkout state; When sweep; Then PASS with no manual steps |
| T4 | Corruption + scope greps | inside script | greps in script match master Integration item 6 + R8 (qwen35.cpp diff empty) | n/a | enforced in-sweep | Given repo; When grepped; Then zero corruption hits, qwen35.cpp diff empty |

Sweep stages (order, from master Integration Test Plan):
1. cmake configure + build (llama-cli, test-looped-config) - CPU lane only
2. test-looped-config unit suite
3. converter pytest suite
4. make_tiny_gguf.py + golden parity T=1/2/3 (< 1e-3; T=1 identity < 1e-6)
5. MTP byte-equality (T=1, T=2) + acceptance smoke
6. corruption grep + `git diff src/models/qwen35.cpp` empty + `git diff` gate-test files empty
7. report emit

## Self-Verification Checklist

- [ ] Sweep green from clean build (actually run it; quote output)
- [ ] Report written with real numbers
- [ ] No fixes to other leaves' code smuggled in (failures escalate, not self-patch)
- [ ] No line-number corruption

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [sweep tail: stage verdicts + report path]
3. **Deviations:** [none / list]

## Review Checklist (For Review Agent)

- [ ] Orchestrator re-runs sweep from clean; verdict reproduced
- [ ] Report numbers match in-session spot checks
- [ ] Script is idempotent (re-run safe)
- [ ] No debug artifacts

Output: APPROVED or specific gaps.

## Notes

- Keep the sweep under ~10 minutes on this Mac (CPU lane, tiny fixtures).
- If a hardware-specific stage cannot run here (e.g. no GPU), skip with an explicit SKIPPED (reason) line - never fake a PASS.
- The report is committed; large logs are not (script tees to /tmp, report excerpts only).
