# Looped Model Class + Graph — Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> The branch's gate tests ALREADY EXIST and are committed - your job is to
> make them pass; do NOT delete, skip, weaken, or rewrite any gate test
> (report suspected-wrong gate tests to the orchestrator instead). Do NOT
> commit. Do NOT use read_file on existing source files - explore with
> search_files or terminal cat. After writing a file, do NOT read it back -
> write once and stop. Report what you built, files touched, and deviations.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** Implement `llama_model_qwen35_looped` (config load, slot expansion, overlay tensor load) and the unrolled looped graph builder with workspace gate, cross-pass mixer, LoopCD-Hidden, and exit-path LoRA.
- **Dependencies:** 00T TESTS_VALIDATED; branch 01 goldens REVIEWED; branch 02 arch keys REVIEWED
- **Estimated Context:** 110K (hard ceiling - do not read the reference repo; consume the spec doc)
- **Concurrency Group:** B

## Goal

A compiling, loading, parity-passing `qwen35_looped` model: T=1 bit-identical to stock qwen35, T=2/T=3 within 1e-3 of the Python goldens on the tiny synthetic GGUF.

## Context

The port lives in NEW files (C03-1). The graph reuses llama_model_qwen35's per-layer builders. Forward-pass formulas come from docs/looped-qwen35-spec.md (branch 01, frozen) - implement from THAT doc, citing its sections. Cache slots expand per master C5. Overlay tensors were registered at llama-arch level by branch 02.

## Verified Anchors

<!-- grep-confirmed 2026-11-29; re-grep before use -->

- src/models/models.h:2614 - llama_model_qwen35 class (base to subclass); graph struct with private builders build_layer_attn / build_layer_attn_linear / build_layer_ffn / build_norm_gated / build_qkvz
- src/models/qwen35.cpp - stock graph flow to mirror (build_layer_* call order, norm wiring, memory access patterns)
- src/llama-model.cpp:~342 - arch factory switch (`case ... return new llama_model_...`)
- src/llama-model.cpp:3159 region - memory selection (hybrid recurrent+KV path for qwen35)
- src/llama-hparams.h:73 - n_layer_all; :201 - is_recr_impl[LLAMA_MAX_LAYERS=512]
- src/llama-arch.h/.cpp - branch 02's QWEN35_LOOPED enums + name rows (grep QWEN35_LOOPED)
- tools/loopedqwen-convert/tests/goldens/manifest.json - fixture shapes
- docs/looped-qwen35-spec.md - THE formula source (six sections)
- GDN state handling: src/llama-memory-recurrent.* + qwen35.cpp build_layer_attn_linear (state copy-in/out pattern to replicate per virtual slot)
- Inkling2 slot pattern (read-only): `git show origin/ptq1_0-base:src/models/inkling2-loop.cpp` - hparams expansion + layer_phys (already frozen as C03-2; consult only if the expansion site in load_arch_hparams is unclear)

## Interface Contracts (From Parent)

### What This Leaf Exposes

- src/models/qwen35-looped.h/.cpp per master C3 (class shape frozen there)
- The four graph builders per master C4 (names frozen): build_workspace_gate, build_cross_pass_mixer, build_loopcd_hidden, build_core_pass
- Slot math per C03-2 (names frozen; gate tests consume them)
- tools/loopedqwen-convert/make_tiny_gguf.py per C03-3 (tiny GGUF generator matching the python harness weights)

### What This Leaf Consumes

- Master C1 (key strings - already registered by branch 02), C2 (tensor names), C4 (builder signatures), C5 (slot math)
- docs/looped-qwen35-spec.md - all six sections
- Gate tests (committed) - pass unmodified

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Class + config load + slot expansion | Create: src/models/qwen35-looped.h/.cpp; Modify: models.h, factory in llama-model.cpp, models build file | `cmake --build build-looped --target test-looped-config llama-cli -j8` then `test-looped-config` | gate tests RED | gate GREEN; loads tiny-looped GGUF | Given C1/C5; When GGUF loads; Then cfg populated, n_layer_all=176 scaled to tiny, is_recr copied per phys |
| T2 | Overlay tensor load | extend T1 files | llama-cli load log lists overlay tensors | tensors missing | all C2 tensors loaded, shapes verified against manifest | Given C2 names; When load_tensors; Then create_tensor per family, F16->F32 upconvert where graph needs |
| T3 | Unrolled graph, T=1 identity | graph impl in qwen35-looped.cpp | tiny parity run T=1 | n/a until graph exists | T=1 logits == stock tiny qwen35 within 1e-6 | Given looped GGUF T=1; When graph builds; Then pass-0 uses physical slots 24..39-equivalents and skips overlay math (zero-init tanh = identity, verified by spec) |
| T4 | Workspace gate + mixer builders | graph impl | tiny parity T=2 | mismatch | T=2 vs goldens < 1e-3 | Given spec sections 1-2; When pass p>=1 built; Then gate+mixer per formulas, pass arrays indexed per spec section 3 |
| T5 | LoopCD-Hidden builder | graph impl | tiny parity T=3 (omega 0.15 ref prev) + T=2 (omega 0.25 ref first) | mismatch | both parity within 1e-3; omega=0 path exact | Given spec section 4; When final pass ends; Then extrapolation + rms_match per formula, thinking-off forces omega=0 |
| T6 | Exit-path coda LoRA | graph impl | tiny parity (coda layers covered by fixtures) | mismatch | parity holds; lora_alpha=32 scaling placed per spec | Given spec section 5; When layers 40..63 built (tiny equivalent); Then LoRA applied to spec-listed projections with pass-gating ONLY on core layers |
| T7 | make_tiny_gguf.py | Create: tools/loopedqwen-convert/make_tiny_gguf.py | run + parity pipeline end-to-end | n/a | generates GGUF matching harness weights (same seed/shapes) | Given harness tiny_model.py seed; When generator runs; Then GGUF tensors == harness tensors (assert in script) |
| T8 | Runtime T knob | llama-cli/common arg or env | llama-cli with --loop-passes 2 vs 3 differ; 0/9 clamped/rejected | n/a | knob works, clamp per gate tests | Given CLI flag; When set; Then effective passes per C03-2 clamp |

Build order discipline: T1 -> T2 -> T7 -> T3 -> T4 -> T6 -> T5 -> T8 (parity fixtures before graph work; identity before overlay math).

## Self-Verification Checklist

- [ ] Gate tests pass UNMODIFIED
- [ ] T=1 identity + T=2/T=3 parity verified with actual commands, output quoted in report
- [ ] `git diff src/models/qwen35.cpp` EMPTY
- [ ] All new files per C03-1; modified files within C03-1's list
- [ ] Formulas cite spec sections in comments; ASCII only; LLAMA_LOG only
- [ ] No line-number corruption

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [gate tests + parity outputs, last 30 lines]
3. **Deviations:** [none / list - especially any protected-access shim made in models.h]

## Review Checklist (For Review Agent)

- [ ] Gate diff empty; parity runs reproduced by orchestrator
- [ ] Graph code matches spec formulas line-by-line (orchestrator diff-reads against docs/looped-qwen35-spec.md)
- [ ] Slot addressing in graph matches C03-2 (spot-check virtual slot indices)
- [ ] qwen35.cpp untouched; no stock-behavior change (stock tiny model still loads + runs identically)
- [ ] No scope creep; no debug artifacts

Output: APPROVED or specific gaps.

## Notes

- The tiny model has 8 layers, core 2..5, so C5's constants scale: n_phys=8, core_start=2, core_end=6, T_max=4 -> n_slots=20. The 64/24/40 constants appear only in tests + real-model loads. Do NOT hardcode 64/24/40 in class code - read from GGUF keys.
- GDN state per virtual slot: the recurrent memory indexes by slot; expansion must make state size follow n_layer_all (verify how llama_memory_recurrent sizes itself - grep its constructor for n_layer usage).
- Attention mask per pass: positions are RE-attended per pass with the same causal mask (verify from spec section 6) - do not invent cross-pass masking.
- If the private-builder access shim is needed, promote to `protected:` in models.h - the smallest possible diff; record exact lines in the report.
- Parity tolerance is on F32 CPU only; GPU bit-behavior is Phase 4 of the master plan (not this tree).
