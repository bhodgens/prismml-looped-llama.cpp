# KVQ-no-loop + prefill pipeline - Implementation Orchestrator

> **For the executing agent:** You are the orchestrator for this tree node.
> Your job: (1) dispatch implementation agents, (2) review their work,
> (3) re-dispatch if incomplete, (4) track completion.
> Do NOT implement code yourself. All implementation happens in leaf agents.
> Full operational detail: skill `hierarchical-plan-execution`.

## Meta

- **Role:** Root
- **Parent:** none (root)
- **Children:** 7 documents (1 test gate + 5 implementation + 1 spike)
- **Scope:** Decouple kvq from the loop machinery (strip the loop lora from
  converted GGUFs, let kvq engage on the stock-arch T=1 graph) and pipeline
  the kvq tier-2 prefill staging so deep-context prefill stops paying the
  4-7x serialization tax; spike an ARC-style graded-residency design.

## Goal

Owner decisions this tree implements (2026-12-22..24 evidence):

1. T=1 is the ship default; the loop lora is dead weight at T=1 (never
   executes, ~149 MB f32 in every GGUF). Give the converter a
   `--no-loop-lora` flag that strips the loop adapter families at
   conversion time, bit-identical output.
2. kvq currently refuses to engage unless `LLAMA_LOOPED_PASSES=1` is set
   (measured 2026-12-24: silent dense fallback at default depth). kvq must
   engage on the stock-arch T=1 graph without any loop knob.
3. kvq tier-2 measured +21% decode tg and -4 GiB device VRAM at 128K, but
   prefill runs 140-165 tok/s vs ~1080 dense (4-7x tax). Pipeline the
   prefill publish/fit staging so prefill stops blocking on it, and pace
   ubatch submission with a chunk window.
4. Spike (research-gated, no implementation): an ARC-style graded
   residency design (hot rows VRAM-resident, warm rows host codes, cold
   rows evicted by score) - design document only, owner gates any build.

## Architecture

Three independent seams, touch order enforced by group:

- **Converter (leaf 01):** pure tooling in `tools/loopedqwen-convert/`.
  Drops `loop_core.*.lora_*` / `loop_coda.*.lora_*` / pass/rem delta
  tensors at GGUF write time. No engine code touched.
- **kvq eligibility (leaf 02):** the T-gate in `src/llama-graph.cpp`
  (LLAMA_KVQ_LOOPRES guard + loop_passes gate) and the cparams plumbing in
  `src/llama-context.cpp`. Makes the predicate "T==1 (or loop absent)"
  instead of "looped arch with passes==1".
- **kvq prefill pipeline (branch 03):** the staging path in
  `src/llama-kvq-store.cpp/.h` (async prefill publish on the existing gh#64
  worker) and the ubatch pacing window in the prefill driver
  (`src/llama-context.cpp` decode-loop / server prefill path). File-disjoint
  from leaf 02 only after 02 lands (both touch llama-context.cpp - serialized
  via group ordering, see dispatch protocol).

## Interface Contracts

### C1: kvq eligibility predicate

```
// src/llama-graph.cpp (near lines 74-125), refined gate:
//   eligible(ctx) :=
//       --kvq flag on
//    && LLAMA_KVQ_DISABLE unset
//    && flash-attn on && causal && n_seq_max == 1
//    && head_dim in {128,256} && non-CPU device && kvq-capable dev
//    && passes == 1        // passes defaults to 1; stock arch passes the
//                          // gate with cparams.loop_passes == 0 or 1
// Change: accept loop_passes == 0 (stock/unset) as T=1-equivalent.
// Owner: 02-kvq-stock-gate.md
// Consumers: 03a/03b (nothing - they read no gate), tests in 00T
```

### C2: async prefill publish queue

```
// src/llama-kvq-store.h additions:
//   void prefill_poll_async(int32_t seq, int32_t p0, int32_t p1);
//   // enqueues the chunk range on the gh#64 worker; never blocks the
//   // caller; caller may extend the ubatch before the publish joins.
//   // Existing prefill_poll() keeps its exact signature and semantics as
//   // the synchronous fallback (env LLAMA_KVQ_PREFILL_SYNC=1).
// Owner: 03a-async-prefill-publish.md
// Consumers: 03b-ubatch-pacing.md (calls prefill_poll_async)
```

### C3: ubatch pacing knobs

```
// env knobs read once at store/context init (documented in leaf):
//   KVQ_PREFILL_WINDOW=<N>    // chunks allowed in flight, default 2, 0 = old sync
//   LLAMA_KVQ_PREFILL_SYNC=1  // force the old synchronous path
// Owner: 03b-ubatch-pacing.md (reads C2 via prefill_poll_async)
// Consumers: docs update in integration step
```

## Child Document Index

| # | Document | Type | Dependencies | Est. Context | Concurrency |
|---|----------|------|-------------|-------------|-------------|
| 00T | 00T-test-gate.md | leaf (tests) | none | 45K | A |
| 01 | 01-converter-no-loop-lora.md | leaf | none | 40K | A |
| 02 | 02-kvq-stock-gate.md | leaf | none | 55K | A |
| 03a | 03/01-async-prefill-publish.md | leaf | 00T | 65K | B |
| 03b | 03/02-ubatch-pacing.md | leaf | 00T, 03a | 50K | C (after 03a: shared file llama-context.cpp) |
| 03i | 03/03-integration-bench.md | leaf (bench) | 03a, 03b | 55K | D |
| 04 | 04-arc-residency-spike.md | leaf (spike, design-only) | none | 45K | A |

Wave plan: **Wave 1 = group A** (00T, 01, 02, 04 in one delegate_task wave -
all file-disjoint). **Wave 2 = group B** (03a) after 00T VALIDATED. **Wave 3
= group C** (03b) after 03a REVIEWED (llama-context.cpp serialized). **Wave
4 = group D** (03i integration bench on socrates 3090).

## Dispatch Protocol

Full recipe: skill `hierarchical-plan-execution`. Summary:

- **Phase 0 (test gate):** dispatch 00T first (tests only, RED for
  missing-implementation reasons). Validate in-session against the Test
  Gate matrix, commit gate tests, mark 03a/03b TESTS_VALIDATED.
- **Phase 1:** dispatch group A leaves (01, 02, 04) in the same wave as
  00T; 01/02 review+commit independently of the gate (their tests ride in
  the leaf). 04 is design-only - review as a document, never merged into
  engine code.
- **Phase 2:** after 00T VALIDATED, dispatch 03a. Review in-session, commit.
- **Phase 3:** after 03a REVIEWED, dispatch 03b. Review, commit.
- **Phase 4:** dispatch 03i on socrates (build86) - the measured prefill
  ladder re-run (the 2026-12-24 kvq-ladder protocol, tier-2 prefill row).
  Gate: tier-2 prefill improves >= 2x over the 140-165 tok/s baseline with
  unchanged decode tg and unchanged task passes.
- **Phase 5:** integration review (contracts C1..C3 cross-checked; full
  build; kvq-ladder Phase-0 sanity re-run), then merge per worktree rule.

Implementation agents: do NOT commit, do NOT git add, do NOT use read_file
on existing sources, write files once and stop.

## Review Checklist

The orchestrator (main model) verifies each child in-session:

- [ ] All tasks from the leaf document are implemented
- [ ] Interface contracts satisfied (C1 gate semantics, C2 signatures, C3 knobs)
- [ ] All specified files created/modified at exact paths
- [ ] Gate tests pass GREEN; `git diff` shows no gate-test modification
- [ ] Tests written and passing (TDD followed)
- [ ] Code follows repo style (ASD-STE100 comments, ASCII, no emdash/arrows)
- [ ] No scope creep; no debug artifacts (print debugging, TODOs, placeholders)
- [ ] No line-number corruption (`     N|` prefixes) in source files
- [ ] Bit-identity respected: leaf 01 output GGUFs byte-identical modulo
      stripped tensors; leaf 02 must not change T>=2 behavior at all

Output: APPROVED or a list of specific gaps.

## Coding Conventions

- C++17, repo style per AGENTS.md: concise comments (1-2 lines, only where
  non-obvious), ASD-STE100 wording, ASCII only (no emdash, no unicode
  arrows), no hard-wrapped lines.
- Env kill-switches are getenv-presence based in this repo unless the leaf
  says value-based; follow the leaf exactly.
- Python (converter): stdlib + gguf lib already used by
  `tools/loopedqwen-convert/`; match existing script style.
- Tests: C++ side in `tests/` (registered in tests/CMakeLists.txt), Python
  side next to the converter (pytest, existing conftest).

## Requirement Traceability

| Req | Source (owner words) | Plan element | Verified by |
|-----|----------------------|--------------|-------------|
| R1 | "remove the loop lora outright" | 01-converter-no-loop-lora.md | converter pytest + check_head.py PASS on stripped GGUF |
| R2 | "retain kvq without the loop mechanisms entirely" | 02-kvq-stock-gate.md | 00T gate test: kvq engages with loop knob absent |
| R3 | "pipeline prefill staging... reduce the prefill penalty" | 03/01 + 03/02 | 03/03 bench: tier-2 prefill >= 2x baseline |
| R4 | "perhaps with eviction, similar to ARC" | 04-arc-residency-spike.md | design doc reviewed by owner (no code) |
| R5 | T=1 is the ship default (2026-12-22 decision) | C1 gate; 02 | gate test asserts default-depth engagement |

## Completion Tracking Table

| Child | Status | Iterations | Review Notes |
|-------|--------|------------|-------------|
| 00T-test-gate | COMPLETE | 1 | commit a5e1f683d2; gate matrix 14/0 (predicate + e2e); async gate RED at link as designed; engagement cell SKIPPED-no-kvq-device on Mac, runs on socrates |
| 01-converter-no-loop-lora | COMPLETE | 0 | commit 3698657124; pytest 20/0; census-matched classifier; KV keys preserved |
| 02-kvq-stock-gate | COMPLETE | 1 | commit ecda9fc722; adjudicated fix = default T=1 in looped ctor (plan's passes==0 term was dead code); probe: default passes=1, env=2 refusal intact; lora 36/0, mtp 33/0, golden 97/0 |
| 03/01-async-prefill-publish | COMPLETE | 0 | commit 5961174d79; gate 9/0 + 14/0; single-flight bail before shared-state staging; LLAMA_KVQ_PREFILL_SYNC fallback; call site wired |
| 03/02-ubatch-pacing | COMPLETE | 0 | commit 957ed290e4; window knob read-once, 0=sync / 1=join-oldest / >=2 single-flight; enable log line; gate 16/0 + 14/0 |
| 03/03-integration-bench | COMPLETE | 1 | 03i: prefill 334.4 PASS / decode-median 15.4 FAIL -> followup arms: window=1 GATE PASS (prefill 377.8, decode median 43.3); sync control pins the backlog mechanism; addendum in BENCH-VERDICT.txt on socrates |
| 04-arc-residency-spike | COMPLETE | 0 | commit 3d73b47b0b; design doc 431 lines, citations resolve, SC1 >= 39.6 hard gate, 8 owner decisions |

## Execution Budgets

| Leaf | Wall | Tool calls | Thinking | Gate exceptions |
|------|------|-----------|----------|-----------------|
| 00T-test-gate | 25m | 90 | full | none |
| 01-converter | 25m | 60 | full | none |
| 02-kvq-stock-gate | 25m | 80 | full | none |
| 03/01-async-prefill-publish | 30m | 110 | full | build86 rebuild (~15m, detached) |
| 03/02-ubatch-pacing | 25m | 80 | full | build86 rebuild (~15m, detached) |
| 03/03-integration-bench | 60m | 100 | full | 128K prefill ladder (~40m GPU, detached) |
| 04-arc-residency-spike | 25m | 50 | full | none |

Dispatch policy: one `delegate_task` call per wave over file-disjoint
leaves; build sweeps are declared gate exceptions, not hangs.

## Integration Test Plan

1. Full CUDA build of llama-server (build86 on socrates): zero FAILED.
2. `ctest -R kvq` (or the registered kvq tests) green.
3. kvq-ladder Phase-0 sanity re-run: default depth (no env) now engages
   kvq (the refusal line must NOT appear); `LLAMA_LOOPED_PASSES=1`
   still engages; outputs sane.
4. Converter: stripped GGUF loads in llama-server, `check_head.py` PASS,
   T=1 output byte-identical to the unstripped GGUF (24-token probe,
   greedy).
5. 03/03 bench: the measured gate in Phase 4.
6. T>=2 regression guard: `LLAMA_LOOPED_PASSES=2` still loops (proof line
   `looped graph passes = 2`) - leaf 02 must not break the loop path.

## Test Gate

Test leaves: 00T-test-gate.md - dispatched Phase 0, validated in-session.

| # | Feature | Source | Unit tests | E2E tests | Status |
|---|---------|--------|-----------|-----------|--------|
| F1 | kvq engages at default depth (no loop env) | C1, R2 | test-kvq-gate (new, 00T) | kvq-ladder Phase-0 sanity | DONE (gate 14/0; socrates row c: passes=1 without env, 0 refusals) |
| F2 | kvq still engages with LLAMA_LOOPED_PASSES=1 | C1 | test-kvq-gate | same | DONE (gate green; socrates rows a-g all env=1 engaged) |
| F3 | kvq still refuses T>=2 | C1 | test-kvq-gate | proof line grep | DONE (gate green; refusal line byte-identical) |
| F4 | converter strips lora families, keeps MTP head + trunk | R1 | converter pytest (in-leaf) | check_head.py + load probe (in-leaf) | DONE (pytest 20/0; engine load + 24-tok greedy identical; tensor-level: only the 200 lora tensors differ) |
| F5 | prefill_poll_async never blocks caller; sync fallback intact | C2 | test-kvq-prefill-async (00T) | 03/03 bench | DONE (gate 9/0 -> 16/0; live on socrates, 0 refusals, publish lines present) |
| F6 | pacing window bounds in-flight chunks; old path via env | C3 | test-kvq-prefill-async (00T) | 03/03 bench | DONE (gate rows green; live: window=1 GATE PASS, window=2/4 + sync control measured) |

Delta log: (none yet)

## Frozen Documents

Leaf documents freeze at dispatch. Corrections ride dispatch context as
dated addenda. Never edit a dispatched leaf document mid-execution.

## Notes

- The socrates repo is the execution target: `/home/caimlas/git/main-src`,
  branch main-local @ 6ffafab86 (fixed FWHT wall). Build dirs: build86
  (native sm_86), build-cuda (sm_70). GPU0 = 3090 (sibling may hold ports
  8182/18182 - never kill), GPU1 = V100, GPU2 = 3060 OFF-LIMITS.
- Execution worktree: sibling sessions are live in the local clone, so
  create `git worktree add .hermes/worktrees/kvq-no-loop -b
  plan/kvq-no-loop` in the LOCAL repo and mirror the branch to socrates
  (push to the socrates bare or land via bundle) before wave 1. The
  socrates working tree must be rebuilt against the worktree branch before
  03i.
- The 2026-12-24 kvq-ladder run (`/home/caimlas/kvq-ladder/` on socrates)
  is the baseline every bench claim compares against. Do not delete it.
- Tier-2 prefill baseline to beat: 140-165 tok/s (vs ~1080 dense).
  Decode must stay >= 39 tok/s (the measured tier-2 win).
- Owner gates: 04 is design-only (no engine code); any change to the C5b
  band bars is an owner ruling, not an engineering act.
