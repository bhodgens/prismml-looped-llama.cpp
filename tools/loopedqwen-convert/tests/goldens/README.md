# Issue #20 golden-output harness (scoped)

Golden fixtures + tests for the qwen35_looped **loop overlay** math. This is
the numeric half of what would have caught issue #19 (LoRAs loaded, never
applied) weeks earlier. Structural tests pass when tensors LOAD; only golden
comparisons fail when they don't APPLY.

## Scope - what IS and IS NOT oracled

ORACLED (layer 1, `overlay_goldens.json`, python formula chains from the
reference `looped_qwen38.py` / `docs/looped-qwen35-spec.md`):

  - workspace entry gate: `ns=rmsnorm(s_prev)`, `s_hat=rms_match(ns,anchor)`,
    `delta=B(A([ns,na]))` (state-first concat), `gs_eff=tanh(base+pass+rem)`,
    `out = anchor + gs_eff*(s_hat-anchor) + gm_eff*delta`  (spec s1)
  - cross-pass mixer: `u=rmsnorm(m_prev)`, `delta=B(A(u))`,
    `out = x*(1+dk_eff) + g_eff*delta` via `looped_cross_pass_mixer` (spec s2)
  - LoopCD-hidden: `h = m + omega*(m-ref)`, `rms_match(h, m)`; ref = m_0 at
    T=2, m_penult at T=3; omega in {0, 0.15, 0.25} (spec s4)
  - LoRA apply: `h=A(x)`, `h *= 1+pass_delta[pi]+rem_delta[ri]` (slot clamp),
    `y += scale*B(h)`, `scale = alpha/eff_rank` (spec s5) - incl. T=1
    coda-inactive and ungated (pass-0-style) cases
  - pure helpers: `looped_rms_match`, `looped_inv_rms`,
    `looped_cross_pass_mixer`, `looped_lora_scale`

NOT ORACLED (and why): the attention / GDN (delta-net) / MLP / rope layers
inside each block. Oracling those in numpy is a full engine re-implementation
(weeks of work, high fake-green risk) and is orthogonal to the overlay bug
class #19 belonged to. They are covered by:
  - `test-looped-config.cpp`  - helper algebra (existing)
  - `test-looped-lora.cpp`    - #19 application gates (existing, bit-compare)
  - layer-2 pins below        - whole-engine behaviour regression
  - run_validation.sh stage 5 - T=1 == stock identity greedy text

## Two golden layers

### Layer 1 - python oracle (real parity claim)
`make_goldens.py` (stdlib only - no numpy/torch needed; deterministic LCG +
Box-Muller over f32-rounded vectors) computes each formula chain from the
reference into `overlay_goldens.json`. `test-looped-golden --check` replays
the SAME chains through the engine's pure helpers (`looped_rms_match`,
`looped_cross_pass_mixer`, `looped_inv_rms`, `looped_lora_scale`,
`looped_extrapolate`) plus f32 transcriptions of the graph builder bodies
(gate / mixer / lora-apply op order, concat order, tanh placement, slot
clamps) and compares:
  - pure helpers + LoopCD: rel tol 1e-6
  - matvec compositions (gate / mixer / lora chains): rel tol 1e-5

### Layer 2 - engine regression pins (NO oracle - labelled honestly)
`engine_pins.json` + `rows-<arch>/*.f32` are the FINAL LOGITS (plus greedy
8-token continuation) of THIS engine, on the tiny fixtures at fixed inputs
(prompt tokens {1,2,3,4}, T=1/2/3, thinking on/off, nonzero/mixer/zero
fixtures), generated from a specific HEAD (`arches.<arch>.source_rev`). They
assert bit-exact reproducibility of current behaviour on this machine (CPU-only,
1 thread); they do NOT assert agreement with the reference implementation.
A pin break = behaviour drift -> triage against the change. This layer is
what a #19-style silent graph change trips even if layer 1 somehow passes.

Issue #38: CPU bit-exactness is per-arch (arm64 NEON vs x86 AVX reduction
order), so the manifest is keyed by arch - `arches.aarch64`, `arches.x86_64`,
rows in `rows-aarch64/` / `rows-x86_64/`. The test resolves the host arch from
a CMake define (`CMAKE_SYSTEM_PROCESSOR`, normalised; `WS_GOLDEN_ARCH` env
overrides for testing) and compares against its own set only. A host with no
pin set prints SKIP (ctest skip) instead of failing with 1-4 ULP drift. New
arch sets are added by running the refresh target on that arch.

## Guards in test-looped-golden (agent D plan section 4)
  1. log proof: `looped graph passes = T` seen per build, value == T
  2. divergence proof: nz T=2 != T=1, T=3 != T=2, thinking-off != on at T=3,
     nonzero-LoRA T=2 != mixer-only T=2 (passes move logits to different
     numbers, not merely load)
  3. loaded-vs-applied: `loop lora: core=N coda=M` N,M>0 on the nonzero
     fixture (load census - #19's test-looped-lora already pins the exact
     24/12 line; here we only require >0 so the layers don't duplicate) PLUS
     the per-build applied counters `loop lora build: core_applied=.. 
     core_gated=.. coda_applied=..` > 0 at T=2 and == 0 at T=1 - the applied
     half #19's log-line check does NOT cover.

## Regenerating

Layer 1 only (formula changes / new cases):
```
python3 tools/loopedqwen-convert/tests/goldens/make_goldens.py
```
Both layers (after ANY engine change that may move logits - and REQUIRED
after #23 lands: it changes rms eps, which invalidates every layer-2 pin BY
DESIGN, and shifts layer-1 chain legs through the norm eps):
```
cmake --build build --target looped-goldens-refresh
# rewrites overlay_goldens.json + inputs.json + manifest.json, and merges the
# CURRENT ARCH's set: engine_pins.json arches.<arch> + rows-<arch>/ (other
# arches' sets are left untouched)
```
Then run `ctest -R looped` to confirm the new pins, and commit the goldens
dir in the same commit as the change (pins are part of the repo, not gitignored).
`git diff` on rows-*/\*.f32 is the change-review surface for layer 2.

## Files
  - `make_goldens.py` - the generator (layer 1 + arch-keyed pins fold-in)
  - `overlay_goldens.json` - layer-1 oracle fixtures
  - `engine_pins.json` + `rows-aarch64/` (+ `rows-x86_64/` once generated on
    an x86 host) - layer-2 regression pins, per CPU arch (issue #38)
  - `inputs.json` - fixed engine inputs + fixture geometry
  - `manifest.json` - sha256 of every file + source rev of the pin build
  - test: `tests/test-looped-golden.cpp` (ctest label behavior)
