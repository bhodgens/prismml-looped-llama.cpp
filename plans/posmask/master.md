# POSMASK (position-derived attention mask) - Implementation Orchestrator

## Meta
- Tree: plans/posmask/
- Repo: /Users/caimlas/git/prismml-looped-llama.cpp (llama.cpp fork, branch looped-qwen35)
- Execution worktree: /Users/caimlas/git/prismml-looped-llama.cpp/.hermes/worktrees/posmask (branch plan/posmask)
- Issue: bhodgens/prismml-looped-llama.cpp#8
- Findings (outside this dir, do not move): ../posmask-findings.md (our-fork map + JetBrains spec digest)

## Goal
Implement posmask: replace the materialized kq_mask tensor with an in-kernel
position-derived visibility predicate on the FA-on path (CUDA + HIP), per the
JetBrains design. Removes ~16 KiB/token compute buffer + per-token CPU mask
fill + H2D, and enables K-tile skipping (their attributed prefill gains).
Ship must keep: greedy token identity vs current mask path (posmask is a
representation change, NOT a math change), the GGML_CUDA_BATCH_INVARIANT=1 +
-fa on T=3 ship combo (issue WS47), and -fa off / Metal / CPU unchanged.

## Architecture
Three layers, contract-pinned:
1. ggml op layer: FLASH_ATTN_EXT accepts mask==NULL plus kpos (I32, per KV
   cell, INT32_MAX = invisible) and qpos (I32, per query row) sources and an
   n_window param. Visibility rule C1. Backend capability query C2.
2. CUDA/HIP kernel layer: vec (decode), mma-f16 (Volta/RDNA prefill), tile
   (sm_70 small batch) derive visibility from qpos/kpos arithmetically, skip
   fully-invisible K tiles, replace the two mask scanners (sparse compaction,
   KV_max tile-skip) with analytic bounds.
3. llama layer: kv-cache kpos buffer filled in set_input alongside mask
   (per pass-slot rows on qwen35_looped), eligibility predicate + env disable,
   graph input wiring, MTP chain per-step qpos offset replacing mask view
   slicing (qwen35.cpp:1083-1141). Dense-mask fallback stays for all
   ineligible cases (the 4 hard blockers in findings s5).

## Interface Contracts

### C1: ggml posmask API (pinned, exact)
```c
// ggml/include/ggml.h
// a = FLASH_ATTN_EXT node. mask may be NULL only if kpos/qpos set.
GGML_API void ggml_flash_attn_ext_set_posmask(
    struct ggml_tensor * a, struct ggml_tensor * kpos,
    struct ggml_tensor * qpos, int32_t n_window);
GGML_API bool ggml_flash_attn_ext_get_posmask(const struct ggml_tensor * a,
    struct ggml_tensor ** kpos, struct ggml_tensor ** qpos, int32_t * n_window);
// shapes: kpos I32 [n_kv], qpos I32 [n_tps]; n_window INT32_MAX = unbounded.
```
Visibility (normative, integer math, int64 intermediates):
```
d = (int64_t)qpos[q] - (int64_t)kpos[k];
visible(q,k) = kpos[k] != INT32_MAX && d >= 0 && d < (int64_t)n_window;
```
Op slot layout: kpos = src[6], qpos = src[7]; n_window stored in an unused
op_params slot - leaf 01 finds the actual free index in this fork (base
b12295, predates upstream flash_attn_ext_rows) and freezes it as C1b below.

### C1b: frozen op_params index (leaf 01 records, others consume)
Leaf 01 MUST append a line to this file's "## Contract Amendments" section:
`N_WINDOW_PARAM_INDEX = <k>` after inspecting existing GGML_OP_FLASH_ATTN_EXT
param usage. Blocks 02a/02b/03 until recorded.

### C2: backend capability
```c
// ggml/include/ggml-backend.h
GGML_API bool ggml_backend_dev_supports_flash_attn_posmask(ggml_backend_dev_t dev);
// true: CUDA, HIP. false: everything else (CPU stays FALSE; tests use a
// dedicated CPU posmask reference built via direct ggml graph eval only if
// leaf 01 chooses to implement a CPU path - see 00T design note).
```

### C3: llama eligibility predicate
```c
// src/llama-graph.h (exported for tests)
bool llama_graph_posmask_eligible(const llama_cparams & cparams,
                                  const llama_model & model,
                                  ggml_backend_dev_t dev);
// = cparams.flash_attn && dev supports && !alibi_on_tokens &&
//   !model->hparams.use_mrope && cparams.n_seq_max == 1 &&
//   !getenv("LLAMA_ATTN_POS_MASK_DISABLE")
```
Window: full layers n_window = INT32_MAX; SWA layers (iswa cache) n_window =
hparams.n_swa. Sinks stay on the separate sinks input (no mask term).

### C4: kpos fill (llama side)
- llama_kv_cache owns int32_t kpos[n] (init INT32_MAX).
- set_input pass (where set_input_kq_mask runs, llama-kv-cache.cpp:1826
  region) also writes kpos for cells receiving ubatch tokens (logical
  position; looped pass-slot replicas get the SAME position) and clears to
  INT32_MAX for removed/rolled-back cells.
- Graph-reuse epoch hazard (findings ours s5.6): kpos must be re-uploaded on
  every set_input even when the graph is reused - it is a non-param src.
  Leaf 03 owns this; leaf 00T pins a test.

## Child Index
| doc | type | deps | est ctx |
|---|---|---|---|
| 00T-posmask-tests.md | leaf | none | 70K |
| 01-ggml-posmask-core.md | leaf | 00T validated | 70K |
| 02a-cuda-vec-posmask.md | leaf | 01 | 90K |
| 02b-cuda-mma-tile-posmask.md | leaf | 01 | 110K |
| 03-llama-graph-kv-posmask.md | leaf | 01 | 95K |
| 04-integration-gates.md | leaf | 02a,02b,03 | 60K |

## Dispatch Protocol
### Phase 0: Test Gate (before ANY implementation dispatch)
Dispatch 00T. Validate its harness compiles-with-stubs-or-fails-RED for the
missing C1/C2/C3 symbols (RED-BY-API is acceptable here; record which mode).
Commit gate files. Mark TESTS_VALIDATED.
### Phase 1: Wave A
Dispatch 01 alone. On REVIEWED: 01 records C1b amendment in this file
(orchestrator does the edit), commit, mark COMPLETE.
### Phase 2: Wave B (fill the cap; file-disjoint by design)
Dispatch 02a, 02b, 03 in ONE delegate_task call (3 tasks). 02b consumes
02a's new header ggml/src/ggml-cuda/fattn-posmask.cuh READ-ONLY; if it
needs a change, it reports instead of editing (serialization rule).
### Phase 3: Review each return in-session (main model), fix loop <=3,
commit per leaf with explicit paths, update Completion Tracking Table.
### Phase 4: Wave C - dispatch 04 (runs V100/borg gates, may take a long
window; declared sweep, see Execution Budgets).
### Phase 5: Integration - see Integration Test Plan; merge plan/posmask ->
looped-qwen35 in PRIMARY checkout, re-run gate subset, remove worktree.

## Review Checklist
- C1/C1b/C2/C3/C4 signatures + semantics byte-match this file.
- mask!=NULL dense path untouched when posmask off/ineligible (fallback).
- -fa off, Metal, CPU graphs produce IDENTICAL tensors to pre-tree HEAD.
- No per-token H2D of any new float buffer (kpos is I32, 4B/cell only).
- Batch-invariant independence: no tile-skip decision reads n_batch width.
- Fully-masked-row degenerate semantics verified vs dense path (NaN/-inf
  sums) - findings theirs s-caveat; test present in 00T.
- ASCII, 1-2 line comments, no debug leftovers; git diff scope == leaf's
  declared files.

## Coding Conventions
C++17 fork style; no exceptions in ggml; GGML_ASSERT for contract bugs;
kernel code stays within existing launch helpers; comments ASCII-only,
short (repo AGENTS.md); no em-dashes in code/comments/commits.

## Requirement Traceability
| Req | Requirement | Leaf(s) |
|---|---|---|
| R1 | posmask op API + capability | 01 |
| R2 | CUDA/HIP kernel derivation + tile skip + scanners | 02a,02b |
| R3 | llama wiring, kpos fill, eligibility, MTP offset, fallback | 03 |
| R4 | parity + BI + perf gates + docs | 00T,04 |
| R5 | disable env + dense fallback intact | 01,03 |

## Completion Tracking Table
| doc | status | commit |
|---|---|---|
| 00T | COMPLETE | 394d86340 |
| 01 | COMPLETE | 065a5217b |
| 02a | COMPLETE | 1ba576bf1 |
| 02b | COMPLETE | 4187838ea |
| 03 | COMPLETE | 8940a6a38 |
| 04 | GATES-RUN | remote fixes landed: fe25cc4ac..+2 (Volta decline, AMD tile rows) |
| 04 | GATES-RUN | see ws52: CUDA/HIP units+ops GREEN; parity RED (activated path diverges, 2/4 CUDA + 1/1 HIP; ship model never activates - MRoPE); WS47 combo 18/20 dense; buffers -8 MiB confirmed; HIP marker NOT flipped (local stays false; remote clones flipped prematurely) |
Orchestrator reconciliation on top of wave B: 5daa33620 (dispatch gate now
routes vec/tile/mma families instead of vec-only; C3 stub guard macro;
eligibility fake-device rows - ctest -R posmask 2/2 green locally).
Known risk handed to 04: on CUDA, a posmask node the dispatch gate DECLINES
may offload-fail and execute UNMASKED on CPU (silent wrong answer). 04 must
verify and implement C3b (op-level probe at graph build) if confirmed.

## Execution Budgets
| leaf | wall p50 | tool calls | tier | notes |
|---|---|---|---|---|
| 00T | 30m | 80 | full | test design judgment |
| 01 | 30m | 100 | full | defines frozen indices |
| 02a | 40m | 120 | full | kernel edit |
| 02b | 55m | 150 | full | 3 kernel families, largest |
| 03 | 40m | 120 | full | wiring across 5+ files |
| 04 | 120m | 160 | low | scripted gate sweep |
Gate exception: 04 includes a named long sweep (V100 matrix ~45-70 min
wall incl. idle-window waits) - stall-watchdog exempt while its driver
process is alive and logging.
Dispatch policy: children run under the no-progress stall watchdog; wave B
is one call with 3 tasks; never re-dispatch a running leaf (check
delegate_task list first).

## Integration Test Plan
1. tests/test-flash-attn-posmask (00T) green in worktree build.
2. E2E parity: scripts/posmask-parity.sh - env posmask OFF vs ON, llama-cli
   greedy, stock + looped T=1/T=2/T=3, 4 prompts x 256 tok: token-id
   streams identical (this is the core non-regression bar).
3. WS47 combo regression on socrates: T=3 n=20 with -fa on +
   GGML_CUDA_BATCH_INVARIANT=1 + MTP -> 13/20 +- 0 and 0 pos-0 poison sha.
4. Perf (paired, same session): pp512/pp2048, tg, -c 8192 and -c 32768,
   posmask off vs on; record buffer shrink from -lv 4 compute-buffer lines.
5. HIP: borg build (existing looped-ws38 pattern) + test-backend-ops
   flash-attn subset + one 2048-tok acceptance cell if window allows; else
   build-green + note.
6. test-looped-config 46/46; llama-bench stock quick.

## Test Gate
| feature | unit (00T) | e2e | status |
|---|---|---|---|
| C1 op API | test-flash-attn-posmask case1-3 | - | PENDING |
| visibility rule incl. INT32_MAX + window | case4-6 | - | PENDING |
| dense-vs-posmask parity | case7 (CPU-compare dense tensor vs expected) | posmask-parity.sh | PENDING |
| fully-masked row degenerate | case8 | - | PENDING |
| capability | case9 | - | PENDING |
| eligibility predicate | case10 (unit on llama-graph; C6: no model-level mrope row-decline) | - | PENDING |
| mrope text-only guard + sticky degrade (C6) | test-llama-posmask-mrope (22 units) | parity.sh on ship mrope GGUF | PENDING |
| MTP qpos offset | - | parity.sh looped+MTP | PENDING |
| graph-reuse kpos refresh | - | parity.sh repeated requests same server | PENDING |
| BI + posmask | - | gate plan item 3 | PENDING |

## Frozen Documents
- ../posmask-findings.md (surveys; normative for file:line anchors)
- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/loopedqwen-link-assessment.md item 3 (context only)

## Contract Amendments
(record C1b here after leaf 01)
N_WINDOW_PARAM_INDEX = 5
- Justification (leaf 01 audit, fork base b12295): FLASH_ATTN_EXT op_params in
  use are 0=scale, 1=max_bias, 2=logit_softcap (ggml.c:5617 ggml_set_op_params
  float[3]; read by ggml-cuda/fattn.cu:139-140, fattn-common.cuh:1331-1333,
  fattn-mma-f16.cuh:2184, fattn-vec.cuh:552, fattn-tile.cuh:1244/1327,
  ggml-metal/ggml-metal-ops.cpp:4262-4264, ggml-vulkan.cpp:8395,
  ggml-webgpu.cpp:1991-1993, ggml-zdnn/fattn.cpp), 3=prec
  (ggml.c:5641/5650, ggml-prec ggml_prec_set_acc/get_acc ggml.c:3352/3396,
  ggml-cuda/mmq.cu:134), 4=n_kv_max (ggml.c:5657, ggml-cuda/fattn.cu:142,
  fattn-common.cuh:1201, ggml-sycl/fattn-sparse.cpp:127,
  ggml-zdnn/fattn.cpp:24). Index 5 is free in every backend's FA ext reader
  list; GGML_MAX_OP_PARAMS/sizeof(int32_t) = 16 slots. Macro
  GGML_FLASH_ATTN_EXT_N_WINDOW_PARAM_INDEX defined in ggml/include/ggml.h,
  which flips 00T's POSMASK_API_AVAILABLE.

### C3b: op-level probe at build (leaf 04, 5daa33620+1)
Hazard confirmed by code reading on 5daa33620: ggml_cuda_flash_attn_ext_supported
= best_kernel != NONE is shape-specific (fattn.cu dispatch gate ~:690 declines
posmask nodes with mask-required head sizes 192/320/512/576/40/72, quantized K/V,
max_bias != 0), while llama C3 only consulted the DEVICE-level C2 marker (true on
every CUDA device). A declined posmask node passes graph placement (CPU claims
FLASH_ATTN_EXT generically, ggml-cpu.cpp:424 default: return true) -> runs UNMASKED
on CPU with src[3]==NULL = silent wrong answer.
Fix (smallest diff, llama-graph.cpp build_attn_mha only): build the node with
set_posmask, probe ggml_backend_dev_supports_op(dev_of_k, cur); on decline clear
posmask and restore cur->src[3]=kq_mask (dense fallback). kq_mask is always built
alongside the posmask input, so the fallback tensor exists at every call site.
No CPU forward abort needed; test-llama-posmask-eligibility case10 (plain graph
compute) stays valid. ctest -R posmask 2/2 green post-fix; dense-path identity
verified by rerun of leaf-03 checks.

### C6: MRoPE text-only relaxation + vision guard (ruling 2026-12-04, leaf 05)
User ruling on #12: relax the model-level use_mrope() decline. 1D positions:
unchanged. n_pos>=3 (mrope): eligible only while every ubatch token has
dims 0/1/2 all-equal (text mode t=h=w); the 2D mask term
(llama-kv-cache.cpp:2058-2066) then coincides with the 1D rule, keeping
posmask a representation change. Sticky degrade: once any non-equal dims
(vision span) is seen, this cache instance stays dense for the process
session (ext cells persist; per-build flip would be wrong). Leaf 05 also
audits has_cell_ext() behavior for text-mode mrope exts + qpos stride for
n_pos=3, per its leaf doc.


### C5: parity-gate numeric tolerance (issue #11 finding, 2026-12-04)
- posmask declines mask-coupled routing (use_gqa_opt/sparse require
  mask!=nullptr), forcing ncols2==1 vec/mma instances where the dense baseline
  uses ncols2>1. Result: fp summation-order differences, ZERO below
  ctx=FATTN_KQ_STRIDE, up to ~0.12 logit at near-tie positions (measured
  LFM2.5-1.2B-Q4_K_M, CUDA sm_70, GGML_CUDA_BATCH_INVARIANT=1: 1 argmax flip /
  269 generated tokens; flip margin 0.047-0.141 logit; mean KLD 1.3e-04).
  Dense fa-on vs fa-off shows an identical delta band (max 0.129) - same noise
  class. Single-tile (ctx < FATTN_KQ_STRIDE) outputs are bitwise-identical.
- GPU parity gate (scripts/posmask-parity-gpu.sh) therefore accepts, per cell:
  (a) byte-identical streams, OR
  (b) teacher-forced top-1 agreement at >= 99% of positions AND every argmax
  flip having pre-flip top2 margin <= 2x the dense fa-on/fa-off noise floor
  measured on the same model. Record the dense-vs-dense floor per ship config.
- Activation proof MANDATORY per cell: 'posmask on/off' debug line AND the
  ~8 MiB kq_mask compute-buffer drop; no-proof cells are vacuous (two agents
  produced false-parity results this way).
- Stricter alternative if exact parity ever required: compile
  ncols2=gqa_ratio posmask vec instances instead of declining them.


## Open Questions
- OQ1: CPU posmask oracle vs dense-reference comparison in 00T - leaf 00T
  decides based on what compiles today; both acceptable if documented.
- OQ2: does this fork's n_seq_max ever exceed 1 at runtime with our units
  (server uses -np 1)? Leaf 03 verifies and records; predicate uses C3.

## Notes
Leaves MUST NOT commit; orchestrator commits per phase. Report Discovered
issues sections; orchestrator files GitHub issues at discovery.
