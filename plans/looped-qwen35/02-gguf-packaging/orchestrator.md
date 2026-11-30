# GGUF Packaging (converter + loader keys) — Implementation Orchestrator

> **For the executing agent:** You are the orchestrator for this tree node.
> Your job: (1) dispatch implementation agents, (2) review their work,
> (3) re-dispatch if incomplete, (4) track completion.
> Do NOT implement code yourself. All implementation happens in leaf agents.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Branch
- **Parent:** ../master.md
- **Children:** 2 leaves (1 test gate + 1 implementation)
- **Scope:** Python converter (ckpt adapter -> GGUF overlay) and the C++ loader-side metadata key parsing, per master contracts C1, C2, C7.

## Goal

A converter script that attaches the loop overlay (metadata keys C1 + tensors C2) to any qwen35 GGUF (BF16 or PTQ1_0 Bonsai - the overlay is quant-agnostic), and the llama.cpp loader enums/strings so `qwen35_looped` GGUFs parse. The C++ model class consuming those keys lives in branch 03; this branch only lands the arch/KV enum plumbing + converter.

## Architecture

Leaf 00T writes RED pytest tests for the converter (round-trip on a synthetic tiny GGUF). Leaf 01 implements the converter + the C++ enum/string registrations (arch name, KV key strings, tensor-name mapping entries). C++ side here is MINIMAL: llama-arch.h enum entries, llama-arch.cpp name-table rows, and nothing else - no model behavior. Branch 03 owns the model class.

## Interface Contracts

### C02-1: Converter CLI (frozen)

```
tools/loopedqwen-convert/convert_looped_qwen35.py
  --base PATH|HF:org/repo   # base GGUF file or HF repo id (downloads via hf CLI if PATH missing)
  --ckpt PATH               # ckpt_200.safetensors
  --ckpt-json PATH          # ckpt_200.json
  --mtp PATH                # optional model-mtp.safetensors (calibrated head, v3.1.2)
  --out PATH                # output GGUF
  --dtype {f32,f16}         # overlay tensor storage (default f16)
Behavior: copy base tensors verbatim (never requant); add C1 metadata keys
(from ckpt-json; loop.count = T_max from ckpt); add C2 tensors with names
renamed ckpt->GGUF per the C2 mapping table; optional MTP tensors under
their existing nextn names; print a header self-check summary (loop tensor
count by family, nextn tensor presence, total size).
```

### C02-2: Arch/KV registration points (frozen file:line anchors)

```
src/llama-arch.h:  add LLM_ARCH_QWEN35_LOOPED to the arch enum (after LLM_ARCH_QWEN35MOE
                   entry region); add LLM_KV_QW35_LOOP_* enum entries (start, end, count,
                   max_passes, mixer_rank, entry_rank, lora_rank, lora_alpha, lora_targets,
                   coda_lora_rank, coda_lora_layers, think_omega_t2, think_omega_t3, rms_match)
                   and LLM_TENSOR_QW35_LOOP_* tensor-name enum entries for the C2 families.
src/llama-arch.cpp: arch name table row {"qwen35_looped"}; KV name table rows
                   ("qwen35_looped.loop.start" etc. - EXACT strings from master C1);
                   tensor name table rows (loop_ws.* / loop_core.* / loop_coda.* per master C2).
Do NOT touch: llama-model.cpp factory (branch 03), qwen35.cpp, any ggml/ file.
Verify anchors at authoring time: LLM_ARCH_QWEN35 at src/llama-arch.cpp:43,
LLM_ARCH_QWEN35MOE at :44. Re-grep before editing (files may have shifted).
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 00T | 00T-converter-tests.md | leaf (test gate) | none | 45K | A |
| 01 | 01-converter-and-arch-keys.md | leaf | 00T TESTS_VALIDATED | 80K | B |

## Dispatch Protocol

### Phase 0: Test Gate

Dispatch 00T: RED tests only (pytest, converter round-trip on synthetic tiny GGUF built inline by the test). Validate in-session against the Test Gate matrix: run pytest, confirm failures are missing-module/missing-key RED (not syntax/env errors). Commit gate tests. Mark 01 TESTS_VALIDATED-eligible.

### Phase 1: Dispatch 01

Brief includes: gate tests exist and MUST go green unmodified; contracts C1/C2/C7/C02-1/C02-2 verbatim; no-commit rule.

### Phase 2: Review + Commit

In-session: run pytest (gate suite green unmodified), verify GGUF round-trip output by loading it with gguf-py and checking keys/tensors against C1/C2; verify enum compile via a header-only syntax check (`cmake --build` of the llama target happens at branch-03 integration; here use `g++ -fsyntax-only` on a TU including llama-arch.h, or defer compile to integration and mark the risk in the tracking table).

### Phase 3: Integration

Commit converter + tests + arch key plumbing. Report COMPLETE to root.

## Review Checklist

- [ ] Gate tests green UNMODIFIED (`git diff` on test files empty)
- [ ] Converter round-trip verified by orchestrator loading the produced GGUF
- [ ] C1 key strings byte-exact; C2 tensor names byte-exact
- [ ] No files outside declared paths touched (esp. src/models/ untouched)
- [ ] No line-number corruption; no debug artifacts

Output: APPROVED or specific gaps.

## Coding Conventions

- Python: gguf-py, numpy, safetensors only. pytest style. No torch dependency in the converter.
- C++: llama.cpp naming; enum entries uppercase snake; comment style per repo AGENTS.md (1-2 lines, ASCII only, no em-dash/unicode arrows).

## Requirement Traceability

| Req | Source | Plan element | Verified by |
|-----|--------|--------------|-------------|
| R6 (root) | v2 plan Phase 2: GGUF overlay attach | 01-converter-and-arch-keys.md | round-trip test |
| R3-adjacent | loader key contract C1 | 00T + 01 | key-string assertions |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 00T-converter-tests.md | PENDING | 0 | |
| 01-converter-and-arch-keys.md | PENDING | 0 | |

## Integration Test Plan

1. `python3 -m pytest tools/loopedqwen-convert/tests/ -v` all green (gate + impl tests).
2. Round-trip: converter on synthetic tiny base GGUF + synthetic ckpt -> out GGUF -> gguf-py read -> assert C1 keys + C2 tensors + base tensors intact.
3. `g++ -fsyntax-only -I include -I src src/llama-arch.cpp` (or equivalent TU check) passes.

## Test Gate

| # | Feature | Source | Unit tests | Status |
|---|---------|--------|-----------|--------|
| F3 (root) | Converter round-trip | C02-1 | test_convert_roundtrip.py | PENDING |
| F3a | Key/tensor name exactness | C1/C2 | inside roundtrip test | PENDING |

Delta log: (none)

## Frozen Documents

Leaf documents freeze at dispatch. Corrections ride dispatch context as dated addenda.

## Notes

- The synthetic ckpt for tests mirrors the real ckpt tensor families at tiny shapes (n_embd=64 scale, matching branch 01's golden harness shapes so branch 03 can reuse them).
- gguf-py is in the repo under gguf-py/ - pip install not needed; sys.path or pip install -e gguf-py.
- PTQ1_0 overlay: converter never touches existing tensor data, so ternary GGUFs work unchanged; assert in tests that a quantized base tensor survives byte-identical.
