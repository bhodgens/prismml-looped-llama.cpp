# POSMASK tests - Implementation Leaf

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Write tests and stubs only. Do NOT commit. Report back changed files,
> test run output, and any RED-BY-API failures verbatim.

## Meta
- Parent: plans/posmask/master.md (C1, C1b, C2, C3, C4 normative)
- Scope: tests/ + scripts/ + one stub header pair. No production logic.
- Dependencies: none (Phase 0 test gate)
- Estimated context: 70K tokens
- **Budget:** 30 min wall | 80 tool calls | thinking: full

## Goal
Land the executable acceptance surface for posmask BEFORE any implementation:
1. tests/test-flash-attn-posmask.cpp - ggml-level op graph tests:
   - small dense Q/K/V graphs; compare FA-with-dense-mask output vs
     FA-with-posmask output (allclose, float32 tolerance 1e-5) for: causal,
     causal+SWA window, INT32_MAX sentinel cells, fully-masked query row
     (verify both paths produce identical NaN/-inf sums - master Review
     Checklist item 6), n_window=0 bias-only edge.
   - capability API present (C2), set/get roundtrip (C1).
   - CPU backend: posmask graph MUST error or be skipped explicitly (C2
     false) - assert the documented behavior, not a crash.
2. tests/test-llama-posmask-eligibility.cpp - C3 predicate table test
   (10 cases: FA off/on, alibi, mrope, n_seq_max, env disable, SWA model).
3. scripts/posmask-parity.sh - E2E: starts llama-cli/llama-server (env
   LLAMA_ATTN_POS_MASK_DISABLE=1 vs unset) on a tiny model fixture
   (tools/loopedqwen-convert make_tiny_gguf pattern if present, else any
   ci_model small Qwen2 in repo test fixtures); greedy n=64; diffs token
   streams stock + looped configs where a looped tiny GGUF exists.
4. Stub headers so the test target COMPILES against red APIs:
   tests/posmask-stubs/posmask-stubs.h declaring C1/C2/C3 exactly. If the
   real headers lack them, tests include stubs behind
   `#if !defined(POSMASK_API_AVAILABLE)`; leaf 01 flips the macro. Record
   which mode each failing test is in: RED-BY-ASSERT or RED-BY-API.

## Context
Findings digest: plans/posmask-findings.md. Build: cmake -S . -B build
(tests target existing pattern tests/CMakeLists.txt). Run: ctest -R
posmask. No GPU needed for this leaf's compile+run on Mac (CPU path only).

## Verified Anchors
- tests/CMakeLists.txt exists (exec_tests pattern) - inspect before adding.
- ggml_flash_attn_ext_set/get existing accessors: ggml/include/ggml.h
  around line 2277-2294 (grep before pinning).
- make_tiny_gguf: tools/loopedqwen-convert/make_tiny_gguf.py.

## Interface Contracts (From Parent)
### What This Leaf Exposes
The three test artifacts + stub header, and a TESTS_VALIDATED note listing
every assertion id -> RED mode, consumed by leaves 01/02a/02b/03 as the
definition of done.
### What This Leaf Consumes
C1/C1b/C2/C3/C4 verbatim from master.md.

## Tasks
1. Read master.md contracts + findings digest + existing test patterns.
2. Write stubs header + both test .cpp files + CMake wiring.
3. Write scripts/posmask-parity.sh (executable, set -euo pipefail, ASCII).
4. Build + run: tests compile, RED for exactly the posmask assertions,
   everything else green. test-backend-ops untouched.
5. Write TESTS_VALIDATED section in your report.

## Boundaries
- Do NOT edit ggml/ or src/ production code.
- Do NOT implement any posmask logic in tests beyond building graphs via
  the stub-backed API (which must be absent -> RED is correct).
- Do NOT weaken an assertion to make it compile.

## Self-Verification Checklist
- [ ] ctest -R posmask exits nonzero with only expected RED failures.
- [ ] Full existing test build unaffected (compile-only check enough).
- [ ] Stub signatures byte-match master.md C1/C2/C3.
- [ ] parity script runs end-to-end against DISABLE=1 both sides (must
      trivially pass while posmask unimplemented - that is correct).
- [ ] No production-file diff (`git status` shows only tests/ scripts/).

## Review Checklist (for orchestrator)
- All assertions map to a master.md Test Gate row.
- No tolerance slop: parity is token-id equality, op compare is tight.

## Do NOT commit
Orchestrator commits after review.
