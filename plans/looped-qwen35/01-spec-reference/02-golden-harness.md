# Golden Output Harness — Implementation Leaf

> **For the implementing agent:** You are the implementer for this leaf.
> Implement ALL tasks below using TDD. The gate tests come from this leaf's
> own self-test (determinism). Do NOT commit - the orchestrator handles all
> git operations after review. Do NOT use read_file on existing source files
> - explore with search_files or terminal cat. After writing a file, do NOT
> read it back - write once and stop. Report what you built, files touched,
> and any deviations.

## Meta

- **Parent:** ../orchestrator.md
- **Scope:** Build + run the golden-fixture generator: tiny synthetic Qwen3.8-shaped model running the reference loop math at T=1/2/3 with fixed seed; outputs .npy + manifest.
- **Dependencies:** 01-reference-spec.md (REVIEWED - spec formulas frozen)
- **Estimated Context:** 90K
- **Concurrency Group:** B

## Goal

`tools/loopedqwen-convert/tests/goldens/` populated with deterministic fixtures: per-layer hidden states, workspace states, and final logits for fixed token sequences at T=1/2/3 from the reference math on a tiny synthetic model. These are the diff targets for the C++ graph port.

## Context

The tiny model is NOT a real Qwen3.8 checkpoint. It is a synthetic stack with the same STRUCTURE (per spec: hybrid linear-attn/gated-attn layers, mlp, rms norms) scaled to n_embd=64, n_layers=8, core layers 2..5 (4 core layers), coda LoRA on 2 layers, T_max=4 (so pass arrays are [3, S] instead of [7, S]). Random weights, fixed seed 0. This keeps fixtures small (KB) and CPU-fast while exercising every code path the C++ port must match. The REAL model parity comes later on hardware; synthetic parity is what catches graph-construction bugs now.

Oracle choice (record in manifest.json): prefer running the reference vLLM plugin math directly (import the modeling file, feed tiny tensors); if the plugin cannot import standalone on CPU torch, implement the math verbatim from docs/looped-qwen35-spec.md and validate against the plugin's own invariant tests (tests/test_vllm_loop_invariants.py pattern).

## Verified Anchors

- docs/looped-qwen35-spec.md - frozen formulas (sibling leaf 01 output; read at dispatch time)
- /tmp/loopedqwen-ref - reference clone (scratch, from leaf 01)

## Interface Contracts (From Parent)

### What This Leaf Exposes

- `tools/loopedqwen-convert/tests/goldens/make_goldens.py` - the generator
- `tools/loopedqwen-convert/tests/goldens/manifest.json` - seed, shapes, sha256 per file, oracle used, torch version
- `tools/loopedqwen-convert/tests/goldens/{t1,t2,t3}_*.npy` - fixtures
- `tools/loopedqwen-convert/tests/goldens/inputs.json` - token sequences + config

### What This Leaf Consumes

- C01-1 spec (docs/looped-qwen35-spec.md) - formulas
- C01-2 fixture layout (../orchestrator.md)

## Tasks

| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---------|-----------|-------|----------------|------------|------------|-----------------|
| T1 | Write tiny-model builder (synthetic weights, seed 0) | Create: tools/loopedqwen-convert/tests/goldens/tiny_model.py | `python3 -c "import sys; sys.path.insert(0,'tools/loopedqwen-convert/tests/goldens'); from tiny_model import build; m=build(); assert m['n_embd']==64"` | import fails | builds, shapes correct | Given spec; When build(); Then dict of weight tensors with documented shapes |
| T2 | Write forward-pass runner (spec math, T param, thinking flag) | Create: tools/loopedqwen-convert/tests/goldens/loop_forward.py | `python3 -c "from loop_forward import run; r=run(T=1); assert r['logits'].shape[0]>0"` | import fails | runs at T=1/2/3 | Given weights+tokens; When run(T); Then per-layer hiddens + logits |
| T3 | Self-test: determinism + T-ordering invariants | Create: tools/loopedqwen-convert/tests/goldens/test_selftest.py | `python3 -m pytest tools/loopedqwen-convert/tests/goldens/test_selftest.py -v` | tests fail | all pass | Given runner; When run twice; Then identical outputs; When T=1 vs stock-no-loop; Then identical (T=1 identity); When T=3 with omega=0 vs omega=0.15 thinking-on; Then outputs differ |
| T4 | Generate fixtures + manifest | Create: make_goldens.py + fixtures | `python3 tools/loopedqwen-convert/tests/goldens/make_goldens.py && python3 -c "import json,hashlib; m=json.load(open('tools/loopedqwen-convert/tests/goldens/manifest.json')); [assert hashlib.sha256(open('tools/loopedqwen-convert/tests/goldens/'+f,'rb').read()).hexdigest()==v for f,v in m['sha256'].items()]"` | no fixtures | fixtures + manifest hash-match | Given harness; When make_goldens.py; Then all .npy files present, hashes match manifest |
| T5 | T=1-identity cross-check vs stock math | assertion inside T3 tests | covered by T3 run | n/a | T=1 looped == stock single pass to fp32 exactness | Given same weights; When T=1; Then looped path output == plain path output bit-exact |

Self-test cases for T3 (minimum set):
1. determinism: run(T=2) twice -> identical .npy bytes
2. T=1 identity: run(T=1) == stock forward (no loop), bit-exact
3. thinking-gate: run(T=3, thinking=True, omega=0.15) != run(T=3, thinking=False) (omega forced 0)
4. shape conformance: every fixture array matches manifest shapes
5. pass-conditioning monotonicity: pass arrays indexed 0..T-2 are consumed in order (assert via monkeypatched index recording, or inspect internals - your choice, document in test docstring)

## Self-Verification Checklist

- [ ] All tasks implemented and tests passing
- [ ] Contract C01-2 satisfied: manifest + fixtures + inputs.json at exact paths
- [ ] Manifest records oracle used (plugin-direct vs spec-verbatim + invariant-test validation)
- [ ] Fixtures are small (total < 5 MB)
- [ ] No deviations (or documented)

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format

1. **Files touched:** [paths]
2. **Verify command + output:** [pytest output, hash check output]
3. **Deviations:** [none / list]

## Review Checklist (For Review Agent)

- [ ] make_goldens.py runs clean in-session; re-run yields identical hashes (determinism verified by orchestrator, not trusted from report)
- [ ] T=1 identity test present and passing
- [ ] Manifest complete: seed, shapes, sha256, oracle, torch version
- [ ] No debug artifacts; no line-number corruption

Output: APPROVED or specific gaps.

## Notes

- If oracle = spec-verbatim, ALSO run the plugin's invariant tests if they import cleanly; record pass/fail in manifest.
- Do not gitignore the goldens dir - they ARE committed (small). The reference clone and any /tmp outputs stay out.
- pytest is available in the environment; torch CPU is available (verify with `python3 -c "import torch"` first; if absent, use numpy throughout and record oracle accordingly).
