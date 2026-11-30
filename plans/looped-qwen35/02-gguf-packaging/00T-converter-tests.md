# Converter Gate Tests — Implementation Leaf (TEST GATE)

> **For the implementing agent:** You are the test-gate implementer for this
> leaf. Write TESTS ONLY. Tests must fail RED for missing-implementation
> reasons (ModuleNotFoundError / missing keys / missing files), NOT for
> syntax or environment errors. Do NOT implement the converter. Do NOT
> commit. Do NOT use read_file on existing source files - explore with
> search_files or terminal cat. After writing a file, do NOT read it back.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** RED pytest suite for the looped-GGUF converter round-trip and key/tensor-name exactness.
- **Dependencies:** none
- **Estimated Context:** 45K
- **Concurrency Group:** A

## Goal

A test suite that fully specifies converter behavior (contract C02-1) and GGUF metadata exactness (master C1/C2), green only when a correct converter exists. This is the branch's test gate: implementation leaf 01 must pass these unmodified.

## Context

The tests build their own fixtures inline: a synthetic tiny base GGUF (via gguf-py writer, a few dummy tensors incl. one fake-quantized int-packed tensor to prove byte-survival) and a synthetic ckpt safetensors file mirroring the real ckpt family structure at tiny scale (n_embd=64; core_steps.0..3, coda.0..1, pass arrays [3, S] - matching branch 01 golden-harness scale). Real ckpt NOT needed.

gguf-py lives in-repo at gguf-py/ - import via sys.path insertion or pip install -e if needed; tests must work with either.

## Verified Anchors

- gguf-py/gguf/gguf.py - GGUFWriter/reader API (grep the exact class names before writing tests)
- master.md contracts C1 (key strings) + C2 (tensor names) - quote byte-exact

## Interface Contracts (From Parent)

### What This Leaf Exposes

- `tools/loopedqwen-convert/tests/test_convert_roundtrip.py` - pytest suite
- `tools/loopedqwen-convert/tests/conftest.py` - fixture builders (synthetic base GGUF + synthetic ckpt)

### What This Leaf Consumes

- Contract C02-1 (../orchestrator.md) - CLI shape the tests invoke
- Master C1/C2 - exact strings asserted

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Fixture builders | Create: conftest.py | `python3 -m pytest tools/loopedqwen-convert/tests/test_convert_roundtrip.py --collect-only` collects cleanly | n/a (fixtures alone work) | collection works, fixtures importable | Given gguf-py; When builders run; Then valid GGUF + safetensors files in tmp_path |
| T2 | Round-trip test | Create: test_convert_roundtrip.py | `python3 -m pytest ... -v` -> FAIL (ModuleNotFoundError: convert_looped_qwen35) | converter module missing | (after 01) PASS | Given fixtures; When converter runs via subprocess CLI per C02-1; Then out GGUF has base tensors byte-identical + C1 keys + C2 tensors |
| T3 | Key-exactness assertions | extend T2 file | covered in run | n/a | asserts each C1 key string + value type | Given out GGUF; When read; Then "qwen35_looped.loop.start"==24 etc. |
| T4 | Tensor-name exactness + shapes | extend T2 file | covered in run | n/a | asserts C2 names + shapes for every family incl. pass arrays [3,S] | Given out GGUF; When read; Then loop_ws/loop_core/loop_coda names+shapes match C2 tiny-scale mapping |
| T5 | Quant-survival test | extend T2 file | covered in run | n/a | the fake-quantized base tensor bytes unchanged | Given base with int-packed tensor; When converted; Then raw bytes identical |
| T6 | MTP-optional test | extend T2 file | covered in run | n/a | with --mtp: nextn-named tensors present; without: absent, no error | Given synthetic mtp safetensors; When converted with/without flag; Then expected presence |

Test-detail requirement: each test carries a docstring naming the contract row it pins (e.g. "C1: qwen35_looped.loop.think_omega_t3 = 0.15 f32").

## Self-Verification Checklist

- [ ] Suite collects cleanly; every test RED for missing-implementation reasons
- [ ] No converter implementation written (that is leaf 01's job)
- [ ] Synthetic ckpt covers every C2 tensor family at tiny scale
- [ ] No line-number corruption

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [pytest -v output showing RED with correct reasons]
3. **Deviations:** [none / list]

## Review Checklist (For Review Agent)

- [ ] Tests RED for the right reason (run pytest, read the failure)
- [ ] Assertions byte-exact vs C1/C2 (no paraphrased key names)
- [ ] Fixtures self-contained (no network, no real ckpt download)
- [ ] Gate-test files will be diff-checked at review of 01 (orchestrator)

Output: APPROVED or specific gaps.

## Notes

- Keep total test runtime < 30 s: tiny tensors only.
- If gguf-py writer API differs from expectation (check the in-repo version), adapt the FIXTURES, never the contract assertions.
