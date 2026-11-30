# Model Class + Looped Graph Port — Implementation Orchestrator

> **For the executing agent:** You are the orchestrator for this tree node.
> Your job: (1) dispatch implementation agents, (2) review their work,
> (3) re-dispatch if incomplete, (4) track completion.
> Do NOT implement code yourself. All implementation happens in leaf agents.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Branch
- **Parent:** ../master.md
- **Children:** 2 leaves (1 test gate + 1 implementation)
- **Scope:** The core port: `llama_model_qwen35_looped` class (config load, per-pass cache-slot expansion) and the unrolled looped graph (workspace gate, mixer, LoopCD, exit LoRA), per master contracts C3, C4, C5.

## Goal

The critical path. A working `qwen35_looped` model that loads a looped GGUF, expands cache slots per pass, builds the unrolled graph (T=1 bit-identical to stock qwen35), and passes golden-logit parity at T=2/T=3 on the tiny synthetic fixtures from branch 01.

## Architecture

Leaf 00T writes RED C++ unit tests as a standalone test binary target (test-looped-config) covering slot math, config validation, runtime T clamp, and the pure-math helpers (rms_match, LoopCD extrapolation) - all testable WITHOUT a loaded model. Leaf 01 implements the class + graph. The graph leaf reuses the existing `llama_model_qwen35::graph` layer builders (build_layer_attn, build_layer_attn_linear, build_layer_ffn, build_norm_gated, build_qkvz - verified in src/models/models.h:2614 region) by subclassing its graph struct, so the port adds ONLY loop plumbing around proven per-layer code.

Build lane discipline: CPU-only cmake build (one heavy lane, macOS house rule). `-DGGML_NATIVE=ON`, no CUDA/HIP on this Mac.

## Interface Contracts

### C03-1: File layout (frozen)

```
NEW FILES (the port lives here):
  src/models/qwen35-looped.h      # class + loop_cfg + graph decls (master C3 shape)
  src/models/qwen35-looped.cpp    # load_arch_hparams, load_arch_tensors, build_arch_graph, graph impl
  tests/test-looped-config.cpp    # unit test binary source
MODIFIED (minimal hooks, root R8 caps the diff):
  src/models/models.h             # + class decl or include of qwen35-looped.h
  src/models/CMakeLists.txt       # + qwen35-looped.cpp to sources (verify actual build file name: grep "qwen35.cpp" in src/CMakeLists.txt or src/models/)
  src/llama-model.cpp             # + factory case returning llama_model_qwen35_looped for LLM_ARCH_QWEN35_LOOPED
  CMakeLists.txt (tests)          # + test-looped-config target (follow existing test target pattern)
FORBIDDEN: src/models/qwen35.cpp, ggml/**, common/** (root R8)
```

### C03-2: Slot math (master C5, restated as testable functions)

```
// in qwen35-looped.h or anonymous namespace in .cpp - exact, test-targeted:
static uint32_t looped_n_slots(uint32_t n_phys, uint32_t core_start, uint32_t core_end, uint32_t t_max);
    // = n_phys + (t_max - 1) * (core_end - core_start);  64 + 7*16 = 176 at full scale
static uint32_t looped_layer_phys(uint32_t il, uint32_t n_phys, uint32_t core_start, uint32_t core_end);
    // il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start)
static uint32_t looped_pass_of(uint32_t il, uint32_t n_phys, uint32_t core_span);
    // il < n_phys ? 0 : (il - n_phys) / core_span   (virtual slot -> pass index)
// runtime clamp: effective_passes = min(runtime_t, gguf_loop_count, 3 if ternary else gguf_loop_count)
//   ternary detection: base tensor type PTQ1_0 (grep the type enum in ggml/src or llama-model-loader)
```

### C03-3: Golden parity fixture consumption

```
Fixtures: tools/loopedqwen-convert/tests/goldens/ (branch 01) - tiny synthetic
model, shapes in manifest.json. The C++ parity check needs the tiny model AS
A GGUF: a second converter mode or a tiny-GGUF generator lands in branch 03
(tools/loopedqwen-convert/make_tiny_gguf.py) producing the same weights the
python harness used, so llama-cli on it must reproduce the golden logits.
Tolerance: max abs diff < 1e-3 on F32 path (per plan); T=1 identity < 1e-6.
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 00T | 00T-loop-config-tests.md | leaf (test gate) | none | 55K | A |
| 01 | 01-model-and-graph.md | leaf | 00T TESTS_VALIDATED; branch 01 goldens REVIEWED; branch 02 arch keys REVIEWED | 110K | B |

## Dispatch Protocol

### Phase 0: Test Gate

Dispatch 00T: RED C++ unit tests. Validation: compile the test target, run, confirm RED for missing-symbol reasons (not syntax). Commit gate tests. Branch 01 dispatch blocked until: this gate TESTS_VALIDATED + branch 01 goldens REVIEWED + branch 02 arch keys REVIEWED (01 consumes their outputs).

### Phase 1: Dispatch 01

The brief inlines: contracts C1-C5 (master), C03-1/2/3, the spec doc path, the fixture manifest path, gate-test file list. This leaf is the largest in the tree (110K ceiling) - the graph subclass reuses qwen35's private layer builders; if the private access fails (they are private in the graph struct per models.h), the sanctioned approach is a small protected-access shim in models.h (counts toward the R8 diff cap; document it).

### Phase 2: Review + Commit

In-session: run gate tests + parity checks; verify T=1 identity; inspect the qwen35.cpp diff (must be empty); check graph code against the spec doc formulas line-by-line for the four new builders.

### Phase 3: Integration

Build the CPU lane; run the branch's Integration Test Plan; commit; report COMPLETE to root.

## Review Checklist

- [ ] Gate tests green UNMODIFIED
- [ ] T=1 identity verified by orchestrator-run command, not trusted from report
- [ ] src/models/qwen35.cpp diff EMPTY (`git diff src/models/qwen35.cpp`)
- [ ] Per-pass slot expansion matches C03-2 exactly (test the 176/phys mapping numbers)
- [ ] Graph formulas trace to docs/looped-qwen35-spec.md (citation comments per builder)
- [ ] ASCII comments only; LLAMA_LOG for logging; no exceptions in graph code
- [ ] No line-number corruption

Output: APPROVED or specific gaps.

## Coding Conventions

- C++17 llama.cpp style; snake_case; no m_ prefix on members (match qwen35.cpp).
- Comments: 1-2 lines, ASCII, per repo AGENTS.md; each new graph builder carries ONE comment citing the spec section it implements.
- Error handling: loader throws via `throw std::runtime_error(format(...))` (loader contract); graph/build code returns null or asserts, never throws.
- Build: one lane, `-DGGML_NATIVE=ON`, target only what you need.

## Requirement Traceability

| Req | Source | Plan element | Verified by |
|-----|--------|--------------|-------------|
| R1 (root) | looping for Bonsai 2.5 | 01-model-and-graph.md | parity sweep |
| R2 (root) | T=1 bit-identical | C5 pass-0 = physical slots | gate test + tiny parity |
| R3 (root) | per-pass KV+GDN slots | C5 expansion | gate tests |
| R4 (root) | LoopCD thinking-only | spec section 4 | golden parity T=3 |
| R7 (root) | T<=3 ternary cap | C03-2 clamp | gate test |
| R8 (root) | new-files-only | C03-1 | git diff review |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 00T-loop-config-tests.md | PENDING | 0 | |
| 01-model-and-graph.md | PENDING | 0 | |

## Integration Test Plan

1. `cmake -B build-looped -DGGML_NATIVE=ON && cmake --build build-looped --target llama-cli test-looped-config -j8` green.
2. `build-looped/bin/test-looped-config` all green.
3. Tiny parity: `python3 tools/loopedqwen-convert/make_tiny_gguf.py --out /tmp/tiny-looped.gguf` then llama-cli T=1/2/3 vs goldens < tolerance.
4. `git diff src/models/qwen35.cpp` empty.

## Test Gate

| # | Feature | Source | Unit tests | Status |
|---|---------|--------|-----------|--------|
| F1 (root) | Loop config load + validation | C1/C3 | test-looped-config: config tests | PENDING |
| F2 (root) | Slot math + T-clamp | C03-2 | test-looped-config: slot tests | PENDING |
| F4 (root) | Looped graph T=1 identity | R2 | parity check (integration) | PENDING |
| F5 (root) | LoopCD math | spec 4 | test-looped-config: rms_match/extrap | PENDING |

Delta log: (none)

## Frozen Documents

Leaf documents freeze at dispatch. Corrections ride dispatch context as dated addenda.

## Notes

- Private-access shim: llama_model_qwen35::graph builders are private (models.h ~2630). The shim must NOT change behavior of stock qwen35. Prefer `protected:` promotion of the builder methods (smallest diff) over copy-paste.
- The 110K estimate assumes the leaf does NOT re-derive formulas (they come from the spec doc) and does NOT read the whole reference repo. Enforce in the brief.
- GGUF arch-string caveat: stock qwen35 GGUFs keep arch "qwen35"; only looped outputs carry "qwen35_looped" - base+overlay is ONE file (converter merged them), so the loader path is single-arch.
- PTQ1_0 type enum name: leaf must grep ggml/src/ggml.h (or quants header) for the actual enum value name before using it; do not guess the identifier.
