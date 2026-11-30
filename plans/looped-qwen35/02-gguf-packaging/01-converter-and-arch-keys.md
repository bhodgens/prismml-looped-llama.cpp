# Converter + Arch Key Plumbing — Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> The branch's gate tests ALREADY EXIST and are committed - your job is to
> make them pass; do NOT delete, skip, weaken, or rewrite any gate test
> (report suspected-wrong gate tests to the orchestrator instead). Do NOT
> commit. Do NOT use read_file on existing source files - explore with
> search_files or terminal cat. After writing a file, do NOT read it back -
> write once and stop. Report what you built, files touched, and deviations.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** Implement the GGUF converter (C02-1) and the C++ arch/KV/tensor-name registrations (C02-2).
- **Dependencies:** 00T-converter-tests.md (TESTS_VALIDATED)
- **Estimated Context:** 80K
- **Concurrency Group:** B

## Goal

`tools/loopedqwen-convert/convert_looped_qwen35.py` passes the gate suite, and the prism tree recognizes the `qwen35_looped` arch name + loop metadata keys at the llama-arch layer.

## Context

The converter attaches the 240 MB LoopedQwen adapter overlay onto any qwen35 GGUF without requantizing (zero-shot adapter, verified in the reference low-bit pipeline). C++ side is registration-only: enums + name tables. The model class that READS these keys is branch 03's job.

## Verified Anchors

<!-- grep-confirmed 2026-11-29 on branch looped-qwen35; RE-GREP before editing -->

- src/llama-arch.cpp:43 - `{ LLM_ARCH_QWEN35, "qwen35" }` name-table row
- src/llama-arch.cpp:44 - `{ LLM_ARCH_QWEN35MOE, "qwen35moe" }` row
- src/llama-arch.h - arch enum + LLM_KV_* enum (insert points adjacent to QWEN35 entries)
- src/llama-arch.cpp:276-277 - example KV name-table rows (`%s.num_loops` pattern to mirror)
- gguf-py/ - in-repo gguf python lib
- Inkling2 naming reference (read-only, different branch): `git show origin/ptq1_0-base:src/llama-arch.cpp` lines ~290-294 for LLM_KV_LOOP_* string conventions

## Interface Contracts (From Parent)

### What This Leaf Exposes

- Converter script per C02-1 (../orchestrator.md) - full CLI + behavior
- C++ registrations per C02-2 - enum entries + exact name-table strings
- Master C1 key strings and C2 tensor names - BYTE-EXACT (quote from master.md, never paraphrase)

### What This Leaf Consumes

- Gate tests (committed) - must pass unmodified
- ckpt_200.json field list (in master.md C1 comment)

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Implement converter | Create: tools/loopedqwen-convert/convert_looped_qwen35.py | `python3 -m pytest tools/loopedqwen-convert/tests/ -v` | gate tests RED | gate tests GREEN unmodified | Given C02-1; When CLI runs per tests; Then round-trip assertions hold |
| T2 | ckpt->GGUF tensor-name mapping table | inside converter | covered by T4 assertions | n/a | mapping table constant in converter, mirrors C2 | Given ckpt names; When converted; Then loop_ws/loop_core/loop_coda names per C2 |
| T3 | C++ arch/KV/tensor enums + name tables | Modify: src/llama-arch.h, src/llama-arch.cpp | `g++ -fsyntax-only -Iggml/include -Iinclude -Isrc src/llama-arch.cpp` (or closest working TU check; fallback: `cmake --build build-looped --target llama -j8` limited) | n/a (compile) | compiles clean; strings byte-exact vs C1/C2 | Given C02-2; When entries added; Then tree parses qwen35_looped arch + keys |
| T4 | Dtype handling (--dtype f16 default) | inside converter | gate tests + manual: convert with f16 vs f32, check dtypes in out GGUF | n/a | overlay tensors stored f16 by default; f32 option works | Given --dtype; When set; Then stored dtype matches flag |

T3 detail - registrations (C02-2, all names byte-exact from master C1/C2):
- src/llama-arch.h: `LLM_ARCH_QWEN35_LOOPED` in the arch enum; `LLM_KV_QW35_LOOP_START/END/COUNT/MAX_PASSES/MIXER_RANK/ENTRY_RANK/LORA_RANK/LORA_ALPHA/LORA_TARGETS/CODA_LORA_RANK/CODA_LORA_LAYERS/THINK_OMEGA_T2/THINK_OMEGA_T3/RMS_MATCH` in the KV enum; `LLM_TENSOR_QW35_LOOP_WS_ENTRY_A` etc. for the C2 families in the tensor enum (one enum per C2 name family member, e.g. WS_ENTRY_A, WS_ENTRY_B, WS_NORM_A, WS_NORM_S, WS_G_MIX_BASE, WS_G_MIX_PASS, WS_G_MIX_REM, WS_G_STATE_BASE/PASS/REM, CORE_MIXER_MIX_A/B, CORE_MIXER_NORM, CORE_MIXER_GAMMA/PASS/REM, CORE_MIXER_DELTA_KAPPA/PASS/REM, CORE_LORA_A/B, CORE_PASS_DELTA, CORE_REM_DELTA, CODA_LORA_A/B).
- src/llama-arch.cpp: arch table row after QWEN35MOE: `{ LLM_ARCH_QWEN35_LOOPED, "qwen35_looped" }`; KV rows mapping each enum to its exact C1 string; tensor rows mapping each enum to its exact C2 name pattern.
- ASCII comments only, 1-2 lines max, per repo AGENTS.md.

## Self-Verification Checklist

- [ ] Gate tests pass unmodified (`git diff tools/loopedqwen-convert/tests/` empty except nothing - gate files untouched)
- [ ] Contract C02-1 CLI exactly as specified
- [ ] C1/C2 strings byte-exact (diff your name tables against master.md strings character by character)
- [ ] Only declared files touched: converter (new) + llama-arch.h + llama-arch.cpp
- [ ] No line-number corruption; ASCII-only comments

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [pytest green output + compile check]
3. **Deviations:** [none / list]

## Review Checklist (For Review Agent)

- [ ] `git diff` on gate test files EMPTY
- [ ] pytest suite green
- [ ] C++ TU compiles (or compile deferred + risk noted)
- [ ] Name tables byte-exact vs master C1/C2
- [ ] No scope creep into src/models/ (branch 03 territory)

Output: APPROVED or specific gaps.

## Notes

- The converter reads ckpt_200.json only for the C1 config values; it must NOT hardcode them (tests may use different synthetic values for some keys - read from --ckpt-json).
- loop.count in GGUF = ckpt's T_max field; runtime knob clamps elsewhere.
- Handle ckpt F32 -> F16 conversion with numpy astype; assert no NaN/Inf introduced (fail loudly).
- Keep the converter < ~400 lines; the mapping table is data, not code branches.
