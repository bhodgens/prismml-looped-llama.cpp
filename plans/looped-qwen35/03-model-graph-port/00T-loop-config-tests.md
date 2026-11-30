# Loop Config + Slot Math Gate Tests — Implementation Leaf (TEST GATE)

> **For the implementing agent:** You are the test-gate implementer for this
> leaf. Write TESTS ONLY. Tests must fail RED for missing-implementation
> reasons (missing symbols / compile errors naming undeclared functions),
> NOT for syntax errors in the tests themselves. Do NOT implement the model
> class. Do NOT commit. Do NOT use read_file on existing source files.
> After writing a file, do NOT read it back.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** RED C++ unit tests for loop config validation, slot math (C03-2), runtime T clamp, rms_match, and LoopCD extrapolation - as a standalone test binary that does NOT need a loaded model.
- **Dependencies:** none
- **Estimated Context:** 55K
- **Concurrency Group:** A

## Goal

`tests/test-looped-config.cpp` + its CMake target, fully specifying the pure-math surface of the port. These are the branch's gate tests: leaf 01 makes them green unmodified.

## Context

The testable surface avoids graph construction entirely (that needs a loaded model + goldens - integration territory). Instead: config struct validation, the three slot functions from C03-2, the runtime clamp, and two pure-math helpers the graph will call:
- `looped_rms_match(float * out, const float * m, const float * ref, int n)` - out = m scaled so rms(out)==rms(ref) ... EXACT per-token semantics come from docs/looped-qwen35-spec.md section 4; IF the spec leaf has not landed, write the tests against the formula in arXiv:2610.02185 Eq.2 as restated in master.md C4 comment: h_cd = rms_match(m_last + omega*(m_last - m_ref), m_last) - i.e. rms_match(x, m) returns x * (rms(m)/rms(x)) per token (scalar rms over n_embd). Assert that exact algebra on hand-computed vectors.
- `looped_extrapolate(out, m_last, m_ref, omega, n)` - out_pre_match = m_last + omega*(m_last - m_ref), then rms_match(out_pre_match, m_last).
Hand-compute expected outputs for 3-4 tiny vectors (n=4) in the test - no floating magic, all values exact in F32 arithmetic with friendly numbers (0.5, 0.25, powers of two) where possible.

## Verified Anchors

<!-- grep before writing: -->

- existing test target pattern: `grep -rn "test-autograd\|llama-test" CMakeLists.txt tests/` (find how test binaries register)
- docs/looped-qwen35-spec.md section 4 - rms_match semantics (if present; else use the algebra above)
- ggml FP type: tests use plain float arrays + ggml_matrix_ops not required - keep tests ggml-free where possible so they compile fast

## Interface Contracts (From Parent)

### What This Leaf Exposes

- `tests/test-looped-config.cpp` - the gate test source
- CMake target `test-looped-config` registration (follow repo pattern)
- Declared-but-not-implemented symbol expectations (the tests include `qwen35-looped.h` or forward-declare; choose forward-declare with a documented list so the test compiles RED)

### What This Leaf Consumes

- C03-2 slot functions (../orchestrator.md) - exact signatures asserted
- Master C1 config fields (loop_cfg struct shape)

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Test binary scaffolding | Create: tests/test-looped-config.cpp + CMake registration | `cmake -B build-looped -DGGML_NATIVE=ON && cmake --build build-looped --target test-looped-config` compiles; binary runs and FAILS | undefined symbols (forward-declared) | compiles + runs + fails on missing impl | Given repo patterns; When target built; Then RED on link/run for missing functions |
| T2 | Slot math tests | extend T1 file | run: slot cases FAIL | missing looped_n_slots etc. | (after 01) PASS incl. 176 case | Given C03-2; When called with (64,24,40,T); Then n_slots=64+16*(T-1); layer_phys cycles 24..39; pass_of divides correctly |
| T3 | Config validation tests | extend T1 file | run: FAIL | missing validate | PASS | Given loop_cfg; When core_start>=core_end / core_end>n_phys / rank==0; Then validation rejects with message |
| T4 | Runtime clamp tests | extend T1 file | run: FAIL | missing clamp | PASS | Given runtime_t=5, gguf count=4, ternary=true; Then effective=3; runtime_t=2 non-ternary -> 2; runtime 0 -> invalid reject |
| T5 | rms_match + extrapolate algebra tests | extend T1 file | run: FAIL | missing helpers | PASS | Given hand-computed vectors; When helpers run; Then outputs match to 1e-6 |

Test framework: follow the repo's existing test binary convention (grep how existing tests assert - likely plain assert + return count, or a tiny harness; mirror it exactly - do NOT introduce a new framework).

## Self-Verification Checklist

- [ ] Target builds; binary RED for missing-implementation reasons only
- [ ] No implementation of the declared functions (that is leaf 01)
- [ ] Hand-computed F32 expectations exact (show arithmetic in comments)
- [ ] No line-number corruption; ASCII only

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [build + run output showing RED]
3. **Deviations:** [none / list]

## Review Checklist (For Review Agent)

- [ ] RED reason is missing-symbol, not test-side syntax
- [ ] Slot math cases cover: full-scale (64,24,40,8)=176, tiny-scale (8,2,6,4), pass_of boundaries, layer_phys wrap
- [ ] Clamp cases cover ternary cap, gguf count cap, identity at 1, invalid 0
- [ ] rms_match algebra correct per the master C4 formula

Output: APPROVED or specific gaps.

## Notes

- If the repo test convention uses ggml test infra that pulls heavy deps, prefer a plain main()-style binary like other small tests; match whatever `tests/` already does.
- The ternary detection function may be more natural as a loader-level query; test the clamp with an explicit `bool ternary` parameter and leave detection plumbing to leaf 01 (note this boundary in a comment).
