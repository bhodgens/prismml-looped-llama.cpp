# LoopedQwen Validation Report

- Generated: 2026-11-30 07:15:06 MST
- Tree: plan/looped-qwen35 @ 1c5088e67 (worktree: prismml-llama.cpp)
- Build dir: build-looped (incremental unless --clean)
- Overall verdict: ALL GREEN

## Stage results

| # | Stage | Verdict | Detail | Sec |
|---|-------|---------|--------|-----|
| 1 | 1-build | PASS | targets llama-cli llama-perplexity test-looped-config built (log: /tmp/loopedqwen-validation/build.log) | 11 |
| 2 | 2-unit-looped-config | PASS | 46 checks, 0 failures | 1 |
| 3 | 3-converter-pytest | PASS | 7 passed (log: /tmp/loopedqwen-validation/pytest.log) | 2 |
| 4 | 4-tiny-fixtures | PASS | tiny-stock.gguf 1164992B, tiny-looped.gguf 1450304B | 0 |
| 5 | 5-parity-sweep | PASS | T=1 rc=0 det=ok; T=2 rc=0 det=ok; T=3 rc=0 det=ok; T=4 rc=0 det=ok; stock rc=0; T1-vs-stock=IDENTICAL; (log: /tmp/loopedqwen-validation/parity.log) | 3 |
| 6 | 6-perplexity-smoke | PASS | llama-perplexity rc=0 on looped fixture (no real perplexity: tiny fixture tokenizes to 0 tokens) | 1 |
| 7 | 7-mtp-byte-equality | SKIPPED | deferred to hardware phase: no real MTP sidecar fixture (model-mtp.safetensors 810MB) exists on CPU box; looped-graph MTP path covered by unit suite only | 0 |
| 8 | 8-corruption-and-scope-greps | PASS | corruption-hits=0; qwen35.cpp-diff-lines=0; gate-test-diffs=0; gate-test-untracked=0 | 0 |
| 9 | 9-report-emit | wrote report (self-row) | not run | 0 |

## Key numbers

- Unit suite: 46 checks, 0 failures
- Converter pytest: 7 passed (log: /tmp/loopedqwen-validation/pytest.log)
- Fixture sizes: tiny-stock.gguf 1164992B, tiny-looped.gguf 1450304B
- Parity sweep: T=1 rc=0 det=ok; T=2 rc=0 det=ok; T=3 rc=0 det=ok; T=4 rc=0 det=ok; stock rc=0; T1-vs-stock=IDENTICAL; (log: /tmp/loopedqwen-validation/parity.log)
- Corruption grep hits: 0 (must be 0)
- git diff src/models/qwen35.cpp: 0 lines (R8: must be 0)
- Gate-test file diffs: 0 modified, 0 untracked (must be 0)

## Known limitations (CPU box)

- Numeric golden-logit parity (max-abs-diff < 1e-3 / T=1 < 1e-6) NOT runnable here:
  torch absent and the golden-harness leaf is deferred. The generator is
  deterministic-seeded, so the sweep checks self-consistency instead:
  decode rc, byte-identical determinism per T, and T=1 vs stock text identity.
- MTP byte-equality with the real v3.1.2 sidecar: hardware phase.
- Tiny fixture tokenizes to 0 tokens: perplexity stage is an rc smoke only.

Full logs: /tmp/loopedqwen-validation/
