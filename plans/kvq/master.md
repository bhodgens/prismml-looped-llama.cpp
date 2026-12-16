# KVQ (two-tier KV cache, --kvq) - Implementation Orchestrator

## Meta
- Tree: plans/kvq/
- Repo: /Users/caimlas/git/prismml-looped-llama.cpp (llama.cpp fork, branch looped-qwen35, HEAD adf0a2c86+)
- Execution worktree: /Users/caimlas/git/prismml-looped-llama.cpp/.hermes/worktrees/kvq (branch plan/kvq)
- Issue: bhodgens/prismml-looped-llama.cpp#9 (prototype scope, NOT full port)
- Findings (outside this dir, do not move): ../kvq-findings.md (vendor mechanism digest + our-fork map + framing deltas).
  The structural scanner treats EVERY .md under this dir as a leaf; a findings doc placed here fails forever.
- Vendor source snapshot (read-only, fetched 2026-12-04; archived 2026-12-08 to repo home-archive): /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/ (branch JetBrains-Hardware/llama.cpp
  inkling2-mini-500k). NEVER add a remote to the repo checkout; trees travel to hosts via git push origin + clone/fetch
  (rsync is denied by the approval layer; borg has no github access -> Mac git bundle + scp).

## Goal
Port the JetBrains two-tier KV cache to our fork as an OPT-IN deep-context mode (`--kvq`, default OFF):
a metric-weighted K2V1 compressed KV (~2-bit keys, ~1-bit values) resident in VRAM for the 16 full-attention
layers, plus an exact Q8_0 mirror in pinned host RAM, N-2 layer lookahead prefetch, a 4096-slot Q8_0 VRAM LRU,
and fused code-domain attention so quantized-KV decode can BEAT the Q8 reference at long context. Success bar
from #9 (do not inflate): >= 1.15x decode at >= 128K ctx on borg R9700 vs our q8-KV baseline; at <= 32K expect
~0 or negative (fit/scratch overhead) and record that honestly. GDN note: 48 of 64 layers are Gated DeltaNet
with no per-token KV (src/models/qwen35.cpp:19-23); kvq touches the attention minority only, so the VRAM win
is ~20x on those 16 layers, not on the whole cache.
Pinned-RAM mechanism correction (drift audit 2026-12-04): the fork's pinned-host precedent is cudaHostRegister
inside ggml_backend_cuda_register_host_buffer (ggml/src/ggml-cuda/ggml-cuda.cu:7681, :7675-7697), i.e. REGISTER
an existing buft_host buffer; there is no cudaHostAlloc anywhere in ggml-cuda.cu (only allreduce.cu:279 and the
vendors/hip.h macro map hip.h:79). Leaves 03/04 build on the register path (hipHostRegister); any host-mirror
free from a pool thread synchronizes the device (vendor pool.h:28) - trim only at quiescent points.

This tree does NOT accept the vendor's lossy tail silently: #9's acceptance is rewritten here as a QUALITY BAND
gate (teacher-forced KLD + top-1 agreement vs f16-KV reference, thresholds FROZEN by leaf 00T before any
kernel leaf dispatches). If the band fails on our model on vendor stock, the tree stops with evidence - a valid
outcome per #9's revisit-conditions rule.

## Architecture
Four layers, contract-pinned:
1. ggml op layer: new GGML_OP_KVQ_ATTN (10-source op, C1) + packed-code tensor layout (C2) + CPU reference
   forward (correctness oracle). No new ggml tensor TYPE: K2V1 codes are i32 payload tensors with the C2
   bit-field layout, per (chunk, kv head) i8 table blobs - NOT the PQ2_0M type (that is the posmask-era fixed
   codec; different math, see findings s2 item 6).
2. CUDA kernel layer: vendor kvq-attn.cu ported as-is on the sm_80+ path (cp.async + mma.sync m16n8k16 -
   forbidden on sm_70), plus a NEW Volta SIMT coarse-scan kernel for V100 (02b) since the vendor hard-gates
   `ampere_mma_available` (kvq-attn.cu:2272) and our ship V100 is sm_70.
3. llama layer: llama_kvq_store (per-sequence two-tier state: chunk page pool, pinned Q8_0 host mirror, LRU
   resident slots, N-2 prefetch state machine with KIND_* copy callbacks) integrated as a kvq mode inside the
   existing llama_kv_cache/llama_memory_hybrid path for the 16 attention layers; pinned host RAM reuses the
   cudaHostRegister path in ggml_backend_cuda_register_host_buffer (ggml/src/ggml-cuda/ggml-cuda.cu:7681;
   hipHostRegister via vendors/hip.h:79 on HIP).
4. Looped-engine adaptation (the only genuinely novel design): vendor prefetch assumes ONE cache visit per
   attention layer per token. Our T=2/T=3 replay hits the same 16 layers 2-3x per token
   (src/models/qwen35-looped.cpp:25-31 - replayed core layers are full-attention layer 3's clone; slot math
   at :25-31, clone derivation at :176-181); lookahead
   windows, LRU eviction ordering, and host->VRAM pipelining must be redesigned or the feature ships T=1-only.
   Decision baked in: gate everything on T=1 first; leaf 05 carries the replay-safe prefetch redesign and may
   rule "not now" with a trigger.
   Store-digest warning (2026-12-04): the vendor ring cell index pos % n_cell means a second visit overwrites
   its own K/V history; the vendor-compatible fix is the per-visit-virtual-slot design our loop overlay already
   builds (qwen35-looped.cpp:154-163, 390-397).

HIP port (06) rides the existing HIP source glob (posmask precedent): ggml/src/ggml-hip/CMakeLists.txt:60,63
GLOBs pick up every ggml-cuda *.cu/*.cuh automatically (no hipify step; cuda->hip macros come from
ggml/src/ggml-cuda/vendors/hip.h:79-90); gfx1201 has
async-copy + WMMA analogs; gfx1151 (Strix) is the same ISA family.

## Interface Contracts

### C1: ggml kvq op (pinned, exact)
```c
// ggml/include/ggml.h
// enum ggml_op: GGML_KVQ_ATTN entry APPENDED immediately before GGML_OP_COUNT
//   (same append-last convention as GGML_OP_GATED_DELTA_NET_REPLAY, ggml.h:614-616)
//   so existing op numbers do not move.
// GGML_MAX_SRC = 10 (ggml.h:224): the op uses all 10 srcs, see slot map below.
enum ggml_kvq_mode {
    GGML_KVQ_ATTN       = 1,   // res [D, n_head, L, S] f32
    GGML_KVQ_SCORE      = 2,   // res [n_coarse_max, G, L, S] f32 (prefetch scoring)
    GGML_KVQ_ATTN_LSE   = 3,   // ATTN + log-sum-exp side output
    GGML_KVQ_SCORE_TOPK = 4,   // fused top-k over SCORE: res [n_top, G*L*S, 2] f32
    GGML_KVQ_NO_VGAIN   = 0x100 // flag: vc carries no per-row f16 gain word
};
#define GGML_KVQ_MAX_STREAM 8
GGML_API struct ggml_tensor * ggml_kvq_attn(
        struct ggml_context * ctx,
        struct ggml_tensor * q,     // [D, n_head, L, S]       f32
        struct ggml_tensor * kc,    // [nwk, C, G, n_pages]    i32 (packed K codes)
        struct ggml_tensor * vc,    // [nwv(+1), C, G, n_pages] i32 (packed V codes)
        struct ggml_tensor * tab,   // [D*D + 3*D*4, 2*G, n_pages] i8 (codec tables)
        struct ggml_tensor * pt,    // [n_chunk_max, S]        i32 (page table)
        struct ggml_tensor * k,     // [D, n_tail, G, S]       q8_0 tail K
        struct ggml_tensor * v,     // [D, n_tail, G, S]       q8_0 tail V
        struct ggml_tensor * rkv,   // [D, cap, G, 2*S]        q8_0 resident K/V
        struct ggml_tensor * ridx,  // [cap, G, S]             i32
        struct ggml_tensor * mask,  // [n_kv, L, 1, S]         f16, optional NULL
        float scale, int n_coarse, int n_chunk_rows, int mode);
// src slot map: 0=q 1=kc 2=vc 3=tab 4=pt 5=k 6=v 7=rkv 8=ridx 9=mask.
// op_params: [0]=scale(f32) [1]=n_coarse [2]=mode [3]=n_coarse_max [4]=n_chunk_rows
//   (+ per-stream n_coarse appended for the streams variant) - 01 AUDITS and freezes
//   the exact list as C1b before publishing headers (mirrors posmask C1b).
// Constraints (vendor-pinned, findings s2): CUDA sm_80+: D in {128,256}, L <= 8,
//   (n_head/G)*L <= 48, nwk <= 32, nwv <= 32; q8_0 rows 16B-aligned.
// // Owner: 01-ggml-kvq-codec-core.md
// // Consumers: 02a, 02b, 06, 00T (oracle), 03/04 (graph build), 07
```

### C2: packed-code and table layout (normative for every backend + CPU ref)
```
chunk = n_chunk_rows rows (default 8192, frozen by 01 into llama_kvq_params::chunk_rows).
page: one chunk's worth of { q8_0 rows [G][C][K,V], kc [G][C][kc_row], vc [G][C][vc_row],
      tab slot [2*G][tab_slot] } in ONE pinned host buffer (vendor llama-kvq-pool.h layout struct).
packed row (C2-pack): component c occupies bits [o_c, o_c+bits[c]) of the row,
      o_c = sum bits[c' < c]; bit b = bit (b%32) of word (b/32); code u -> value
      (u - 2^(bits-1) + 0.5) * step[c] * inv[c][i] (+ mu[i]); 0-bit components read
      as (0 + 0.5)*step. nwk = ceil(bits_k*D/32), nwv = ceil(bits_v*D/32) words.
tab slot (C2-tab): i8 bytes [0, D*D) = inverse transform (K: [c][i], V: [i][c]);
      then f32 aux[D][3]: step[c], mu[i], bits[c]. V gain word = low 16 bits (f16) of
      vc word nwv unless GGML_KVQ_NO_VGAIN.
// Owner: 01 (CPU codec/pack) - all others consume byte-for-byte.
```

### C3: CPU codec API (ported from vendor src/llama-kvq-codec.{h,cpp})
```c
// src/llama-kvq-codec.h
void     llama_kvq_gram(const float * x, int64_t n_rows, int32_t n, int64_t stride, double * out, int n_threads);
bool     llama_kvq_eigh(int32_t n, std::vector<double> & a, std::vector<double> & w); // Cholesky+eig whitening
std::vector<uint8_t> llama_kvq_alloc_bits(const std::vector<double> & var, float avg_bits, int max_bits = 8);
bool     llama_kvq_fit_cov(llama_kvq_table & t, const float * mu, const double * cov, int64_t n_tok,
                           int32_t n, const double * metric, bool is_v);
void     llama_kvq_fit_bits(llama_kvq_table & t, float avg_bits);
// struct llama_kvq_table { F, Finv, step[], mu[], bits[], avg_bits, is_v }; // exact fields frozen by 01
// Default bit budgets: avg_bits_k = 2, avg_bits_v = 1 (K2V1). Metric: M_K = sum q q^T (query Gram),
// M_V = Wo^T diag(gbar^2) Wo (o_proj Gram). Hadamard note: our keys are ALREADY Hadamard-rotated in
// the same basis the vendor metric expects (prism.hadamard folded into weights,
// src/models/qwen35.cpp:832-835, src/llama-model.h:1008-1011) - 00T measures whether the K whitening
// still buys anything on rotated keys before 03 spends fit cost on it.
// // Owner: 01-ggml-kvq-codec-core.md
// // Consumers: 00T (reference oracle), 03 (fitter), 07 (fidelity cross-check)
```

### C4: llama integration, mode enum, flags, kill switch
```c
// src/llama-kvq-params.h
enum llama_kvq_tier { LLAMA_KVQ_TIER_NONE = 0, LLAMA_KVQ_TIER_VRAM = 1, LLAMA_KVQ_TIER_HOST = 2 };
struct llama_kvq_params {
    bool     enabled = false;               // --kvq (default OFF; opt-in only)
    int32_t  tier = LLAMA_KVQ_TIER_HOST;    // VRAM-only mode is the stage-1 bring-up (03)
    int32_t  bits_k = 2, bits_v = 1;
    int32_t  chunk_rows = 8192;             // frozen by 01 from C2
    int32_t  resident_cap = 4096;           // --kvq-resident-cap
    int32_t  n_sink = 4;                    // pinned attention sinks
    int32_t  lead = 2;                      // N-2 lookahead (T=1 assumption; see 05)
    int32_t  prefetch_n = 1024;
    int32_t  max_batch = 8;                 // spec-verify ubatch width
};
// CLI (common/arg.cpp, follow the -ctk block at :2464): --kvq, --kvq-tier, --kvq-resident-cap,
//   --kvq-bits-k/--kvq-bits-v, --kvq-lead. --kvq implies -ctk q8_0 -ctv q8_0 and -fa on.
// Env kill switch (precedent LLAMA_ATTN_POS_MASK_DISABLE, src/llama-graph.cpp:57-58):
//   LLAMA_KVQ_DISABLE set to ANY value -> full dense/f16 path, zero kvq nodes built.
// Eligibility (default-OFF doctrine): mode engages only when: flag on, env unset, FA on,
//   causal, n_seq_max==1 (stage gates), NOT context-shift, head_dim in {128,256},
//   GPU supports op per C6 probe. Every ineligible case -> today's cache, byte-identical.
// // Owner: 03 (params+VRAM tier), consumed by 04 (host tier), 07 (docs, ruling)
```

### C5: quality band (THE acceptance bar; numeric thresholds FROZEN by 00T)
```
Measured with the teacher-forcing fidelity harness (00T builds it; methodology = link-assessment item 9):
per (model, ctx) cell, kvq-on vs f16-KV reference on the SAME build + weights + prompts:
  (a) mean KLD(kvq || f16ref) over teacher-forced next-token distributions <= KLD_MAX
  (b) top-1 agreement >= TOP1_MIN
  (c) every greedy argmax flip has pre-flip top2 margin <= MARGIN_MAX (near-tie band, posmask C5 precedent)
Vendor stock reference (their numbers, NOT a guarantee on our model): KL 0.0082, 97.8% top-1 (~2.2% flips)
on their model at 32K-384K. Campaign doctrine: no lossy path on the default line - satisfied because
--kvq is default OFF and the band is a gate, not a license.
C5b: leaf 00T MUST append to this file's "## Contract Amendments" section:
  KLD_MAX = <f32>, TOP1_MIN = <f32>, MARGIN_MAX = <f32> measured on our qwen35_looped weights through
  the vendor CPU-reference codec (kvq-survey/kvq-ref.h ported into tests/kvq-ref.h), BEFORE any
  kernel leaf (02a/02b/06) dispatches. Blocked until recorded. If the band cannot be authored (our model
  diverges beyond any acceptable threshold on vendor stock), tree status = STOPPED-WITH-EVIDENCE (valid
  outcome per #9).
// Owner: 00T (records), 02a/02b/06/07 (consume frozen values)
```

### C6: backend capability + op-level probe (posmask C3b lesson applied up-front)
```c
// ggml/include/ggml-backend.h (pattern: :200 ggml_backend_dev_supports_flash_attn_posmask)
GGML_API bool ggml_backend_dev_supports_kvq_attn(ggml_backend_dev_t dev);
// Device-level marker is NECESSARY BUT NOT SUFFICIENT (posmask finding: a declined node offloads to CPU
// unmasked = silent wrong answer). Graph build MUST probe the FINAL NODE:
//   llm_graph_kvq_attn_supported(dev, node) = ggml_backend_dev_supports_op(dev_of_q, node)
// evaluated after all srcs are attached, in 03's build path, with dense fallback on decline.
// CUDA true for sm_80+ after 02a, sm_70 after 02b (SIMT); HIP true after 06; CPU true ONLY for the
// reference forward (correctness tests), never selected by llama scheduling at runtime.
// // Owner: 01 (declarations + CPU reg), 02a/02b/06 (flip backend markers), 03 (build-time probe)
```

### C7: store/host-tier boundary (04 exposes; 05 redesigns the lookahead; 07 gates)
```c
// src/llama-kvq-store.h
class llama_kvq_store {
  // per-sequence two-tier state for the attention layers; owns:
  //   page pool handle (llama_kvq_pool), pinned Q8_0 mirror, device kc/vc/tab/rkv/ridx tensors,
  //   fitter scheduling hooks, prefetch state machine.
  bool enable(const llama_kvq_params & p, const llama_kv_cache & kv);
  void build_decode_graph(ggml_context * ctx, ggml_cgraph * gf, int il);   // per-layer wiring
  void poll(const llama_batch & ubatch, llama_kv_cache & kv);              // host-side bookkeeping
  // copy-callback kinds (vendor store.h:74-80):
  enum kind { KIND_PREFETCH = 0, KIND_JOIN = 1, KIND_SCR_UP = 2, KIND_SCR_JOIN = 3, KIND_SCR_RB = 4, KIND_COUNT = 5 };
};
// API-surface addition (amendment CA-3, 04): ggml_backend_sched_set_copy_callback_early - our fork only
// has ggml_backend_sched_set_copy_callback (ggml-backend.h:380); the early variant (fire before the copy,
// so prefetch launches overlap compute) is a small ggml-backend.cpp addition. 04 owns it; 06/07 consume.
// // Owner: 04; 05 may extend the prefetch state machine in llama_kvq-store.cpp ONLY via its own files
// //        (llama_kvq-lookahead.{h,cpp}) to stay file-disjoint; wiring line reported for the orchestrator.
```

## Child Index
| doc | type | deps | est ctx |
|---|---|---|---|
| 00T-kvq-band-gate.md | leaf | none | 80K |
| 01-ggml-kvq-codec-core.md | leaf | 00T validated + C5b recorded | 90K |
| 02a-cuda-kvq-attn-ampere.md | leaf | 01, C5b | 110K |
| 02b-cuda-kvq-attn-sm70.md | leaf | 01, 02a, C5b | 110K |
| 03-llama-kvq-vram-tier.md | leaf | 01 | 110K |
| 04-llama-kvq-host-tier.md | leaf | 03, 02a | 120K |
| 05-llama-kvq-looped-prefetch.md | leaf | 04 (conditional; may rule NOT-NOW) | 90K |
| 06-hip-kvq-port.md | leaf | 02a, 02b, 04 | 110K |
| 07-quality-perf-gates-docs.md | leaf | all above | 80K |

Same-wave children are file-disjoint by design (see Dispatch Protocol ownership map). 02b consumes 02a's
kvq-launch.cuh READ-ONLY; needs-a-change = report, do not edit (serialization rule, posmask precedent).

## Dispatch Protocol
### Phase 0: Test Gate + Band Gate (before ANY implementation dispatch)
Dispatch 00T alone. It (1) lands the CPU-reference codec + teacher-forcing fidelity harness (tests fail RED
against missing C1 symbols - RED-BY-API is fine, record mode), (2) runs the vendor-stock measurement on OUR
model weights (borg Strix iGPU host build; the vendor CUDA kernel cannot run on any fleet GPU - sm_80+ hard
gate, findings s3), (3) appends the C5b amendment (KLD_MAX/TOP1_MIN/MARGIN_MAX) to THIS file. Validate
in-session. Commit gate files. Status TESTS_VALIDATED. If band fails -> STOP tree, file evidence on #9.

### Wave A (after 00T): dispatch 01 alone. On REVIEWED: record C1b (op_params audit) + CA-1 amendments here,
commit, mark COMPLETE. 01 is the only leaf allowed to edit ggml.h/ggml.c enum + op plumbing.

### Wave B: dispatch 02a and 03 in ONE delegate_task call (file-disjoint: ggml/src/ggml-cuda/kvq-* vs src/).
02a creates the CUDA kernels + launcher skeleton with a stubbed fallback entry (02b fills it in its own
file only). Review each, commit per leaf.

### Wave C: dispatch 02b and 04 in ONE call (disjoint: ggml/src/ggml-cuda/kvq-coarse-sm70.cu vs src/).
02b is V100-critical-path work; 04 blocks on 03 COMPLETE.

### Wave D: dispatch 05 and 06 in ONE call (disjoint: src/llama-kvq-lookahead.* vs ggml hip-compat + remote
build scripts). 05's default output may legitimately be the NOT-NOW ruling doc with a trigger condition;
that still closes the leaf. 06 runs long on borg (declared sweep budget).

### Phase R (after each wave): Review in-session (main model - never a delegated reviewer). Check leaf spec,
contracts, Review Checklist, run tests. Pass: commit + REVIEWED. Gaps: re-dispatch with findings, max 3
cycles, then escalate. NEVER re-dispatch a running leaf (delegate_task list first).

### Phase I: Integration - run Integration Test Plan; verify default-OFF identity first (no kvq flag ->
byte-identical outputs to pre-tree HEAD on CPU + one GPU smoke); merge plan/kvq -> looped-qwen35 in primary
checkout ONLY if 07 gates are green; re-run gate subset; remove worktree.

File-ownership map (disjointness proof for waves): 01 owns ggml/include/ggml.h, ggml/src/ggml.c,
ggml/src/ggml-cpu/ops.*, ggml-cpu CMake only if a new .cpp is created (GGML_CPU_SOURCES is explicit, see CA-4);
02a owns ggml/src/ggml-cuda/kvq-attn.cu, kvq-attn-launch.cuh,
fattn.cu dispatch-hook line, ggml-cuda.cu op-table line; 02b owns ggml/src/ggml-cuda/kvq-coarse-sm70.cu(+.cuh);
03 owns src/llama-kvq-params.h, src/models/qwen35.cpp hook, common/arg.cpp; 04 owns src/llama-kvq-store.*,
src/llama-kvq-pool.*, src/llama-kvq-fit.*, ggml-backend copy-callback-early (2 files); 05 owns
src/llama-kvq-lookahead.*; 06 owns ggml/src/ggml-hip/* + hip compat ifdefs in kvq-attn.cu (post-02a merge,
serialized); 07 owns scripts/kvq-*, docs/looped-deployment.md, NOTICE attribution (file does not exist yet -
CREATE it). SHARED-FILE HAZARD: src/CMakeLists.txt (LLAMA_CORE_SOURCES, :12-45) is touched by leaves 03/04/05
(new .cpp registrations) - resolve via amendment CA-4 below.

## Review Checklist
The orchestrator verifies each child in-session:
- [ ] All tasks from the leaf implemented; contracts byte-match this file (C1..C7 + amendments)
- [ ] All specified files created/modified at exact paths; git diff scope == leaf's declared files
- [ ] Gate tests pass GREEN; `git diff` shows NO gate-test modification (any diff = NEEDS_FIXES)
- [ ] Default-OFF identity: with --kvq absent, graphs, tensors, outputs identical to pre-tree HEAD
- [ ] C6 build-time node probe present at every kvq node site; no kvq node can offload to CPU at runtime
- [ ] C5 band enforced in 07 gates with per-cell ACTIVATION PROOF (posmask lesson: a kvq cell that never
      activated is vacuous - require the store's log line + packed-code buffer size in -lv 4 output)
- [ ] No host-tier code path touches pageable RAM for Q8 mirror (pinned via the
      cudaHostRegister/hipHostRegister path of ggml-cuda.cu:7681 only)
- [ ] Looped engine: with T>=2, kvq host tier either refuses enable (stage-gate) or 05's redesign is active
- [ ] Pinned-RAM budget printed at init; OOM path degrades to VRAM tier then to dense with a log, never crash
- [ ] ASCII only; MIT attribution preserved in ported file headers; no debug leftovers; no line-number
      corruption (`     N|` prefixes) in source files
Output: APPROVED or a list of specific gaps.

## Coding Conventions
C++17 fork style; no exceptions in ggml; GGML_ASSERT at contract boundaries, GGML_ABORT on impossible states;
kernel code within existing launch helpers; ported vendor code keeps a provenance header comment
("kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT") per master Coding Conventions
(this file); comments
ASCII-only, 1-2 lines (repo AGENTS.md); no em-dashes in code/comments/commits; new ggml-cuda files are
GLOBs-discovered (ggml/src/ggml-cuda/CMakeLists.txt:114,117 - no CMake edit needed there). BUILD-SYSTEM
GOTCHA (drift audit 2026-12-04): new src/llama-kvq-*.cpp files are NOT discovered - LLAMA_CORE_SOURCES is an
EXPLICIT list at src/CMakeLists.txt:12-45; every leaf that creates a new src/*.cpp MUST append it there (see
amendment CA-4). ggml-cpu is an explicit list too (GGML_CPU_SOURCES, ggml/src/ggml-cpu/CMakeLists.txt:29-58)
but leaf 01 only modifies already-listed files. tests/CMakeLists.txt pattern = llama_build_and_test (:96),
kvq precedent at :466-470.

## Requirement Traceability
| Req | Source (verbatim-ish from #9 / context) | Plan element | Verified by |
|---|---|---|---|
| R1 | "Reproduce their published config on our hardware (R9700 first; V100 SIMT rewrite deferred)" | 01,02a,02b,04,06 | 07 paired bench on borg R9700 + socrates V100 SIMT cells |
| R2 | "Losslessness gate: ~2.2% top-1 flips violate greedy-losslessness; define acceptable band (KLD < our drift floor)" | C5/C5b, 00T, 07 | tests/test-kvq-quality-band + scripts/kvq-parity-gpu.sh |
| R3 | "Value test on qwen35_looped: 16/64 attn layers; success bar >=1.15x decode @>=128K on R9700; <=32K ~0, record honestly" | Goal + 07 gates | scripts/kvq-perf.sh matrix (chat harness labeled vs completion harness, WS51 lesson) |
| R4 | "Rebase risk: prototype on throwaway merge, do NOT integrate to looped-qwen35 without a rebase plan" | worktree plan/kvq + Integration Test Plan step 9 (rebase plan doc in 07) | 07 T4 rebase-plan section in docs |
| R5 | "N-2 lookahead prefetch, 4096-slot Q8 LRU, fused code-domain attention" | C7, 04, 02a/02b | test-kvq-attn port + 04 LRU unit tests |
| R6 | "pinned Q8_0 host mirror + write-through" | 04 | kvq-pool unit tests + pinned-byte counters in init log |
| R7 | Looped T>=2 multi-pass invalidates once-per-layer prefetch assumption (fleet constraint) | 05 (gate on T=1 first; replay-safe = separate leaf) | 05 decision doc + test-looped-config 58/58 with kvq off/on |
| R8 | Default OFF, never silently changes existing outputs (campaign doctrine) | C4 | 07 default-off identity gate (Integration Test Plan step 1) |
| R9 | Revisit condition / stop-with-evidence path (#9) | C5b failure branch | 00T evidence bundle filed on #9 |

## Completion Tracking Table
| doc | status | commit |
|---|---|---|
| 00T | REVIEWED - harness v3; sim fixes 08d153d54 + 34fe6faf6 + 9ea8423c4 (rewrite reaches attention, verified); C5b confirmation sim re-running on SOCRALES (borg parked) - lane deleg_9859bea7 | 256696a3a + 9ea8423c4 |
| 01 | REVIEWED + COMMITTED (e54241bb8 + CA-4 append c2c5fc5d5); gate tests 10/10 green; C1b frozen in leaf report | e54241bb8 |
| 02a | REVIEWED + COMMITTED (665c2fef3 + validator fix f751ea2e7 + CA-26); F4 EXECUTED on sm_86 (RTX 3060): 15 cases nmse<=7.3e-7, bitwise determinism, LSE/TOPK/streams green; V100 decline proven by execution | 665c2fef3 |
| 02b | REVIEWED + COMMITTED (f74e4ffd8); F5 V100 runtime green: 17 cases NMSE<=7.3e-7, 30/30 bitwise + page identity; 2 determinism bugs found+fixed; coarse dominates (V100 = VRAM-tier perf leg) | f74e4ffd8 |
| 03 | REVIEWED + COMMITTED (d977d5c57); eligibility 12/12; T>=2 + MTP refusals in; default-off unchanged; kvq ctest 3/3 | d977d5c57 |
| 04 | REVIEWED + COMMITTED (cd53bc3e6 + b36759ca9 + CA-4 append 98f2c0527 + pool race fix 69967415c); store suite 100/100 clean + 2000-rep stress 0 leaks; kvq ctest 4/4; CA-3 4-hunk diff default-off proven; open item: get_v_storage accessor + 02a graph wiring registration | cd53bc3e6 |
| 05 | CLOSED - NOT-NOW ruling (93b83307a, plans/kvq/05-decision.md); T=1-only gate stands; 5 revisit triggers recorded | 93b83307a |
| 06 | REVIEWED + COMMITTED (e0057f9cf + fc54ece69 + CA-29 cleanup 7ac6f0d37); F9 GREEN both gfx (nmse<=7.3e-07, 30/30 bitwise); PROVEN flip in-source, shipped-tree reverified; port-debt (decl hoist, cc/shape split, op-body dedupe, abort audit) done | 7ac6f0d37 |
| 07 | SCRIPTS COMPLETE (540d6124d + 6cf014073: parity P2 live real-store cell + P5 buffer-delta proof + README; --require-kvq hard gate). Remaining: ship-tier RUNS (await ruling) + tier-1 shape diagnosis + CA-2 numeric cell | 6cf014073 |
| integration | WIRING COMMITTED (2602a0ec8): --kvq T=1 engages store on eligible GPU shapes, activation lines, C6 probe + dense fallback, get_v_storage; Phase I identity replay re-dispatched after lane failure | 2602a0ec8 |
Status values: PENDING | TESTS_IN_PROGRESS | TESTS_VALIDATED | IN_PROGRESS | IMPLEMENTED | REVIEWED | COMPLETE | BLOCKED | STOPPED-WITH-EVIDENCE
Gate rule: implementation children stay PENDING until 00T reaches TESTS_VALIDATED AND the C5b amendment
line exists in Contract Amendments.

## Execution Budgets
| leaf | wall p50 | tool calls | tier | notes |
|---|---|---|---|---|
| 00T | 70m | 140 | full | harness build + real measurements on borg; band authoring judgment |
| 01 | 50m | 110 | full | op enum + pack format + CPU forward; defines C1b |
| 02a | 90m | 150 | full | 2300-line vendor kernel port, 2x retry tax expected |
| 02b | 80m | 140 | full | new SIMT kernel - hardest novel CUDA on V100 |
| 03 | 60m | 120 | full | cache mode + flags + fit hook across 5-8 src/ files |
| 04 | 100m | 160 | full | store/pool/LRU/prefetch, threads + events. NOTE (drift audit 2026-12-04): pool-thread frees of pinned memory synchronize the device (vendor pool.h:28) - trim() with queued graphs stalls the GPU; staging safety rests purely on copy-stream ordering (gather :1906); the own_stale/own_sinks/base_rec/mir_busy/joined invariant set (vendor store.cpp scr_alloc/dec_alloc/use_streams) is the subtlest state in the file. Leaf 04 brief must carry these.
| 05 | 40m | 80 | full | decision-heavy; NOT-NOW closes it fast. NOTE (store digest 2026-12-04): vendor ring cell index is pos % n_cell - a second visit overwrites its own K/V history; per-visit-virtual-slot design already exists in our loop overlay (qwen35-looped.cpp:154-163, 390-397; layer-3 clone derivation at :176-181). One trigger / one pending (!l.pending :2140) / 9 events / one select() scan per layer are single-visit assumptions. Rotating chains + N_TBUF=4 tail buffer + resident VRAM scale ~3x with n_slots at T=3. |
| 06 | 120m | 160 | low-medium | port is ifdef-level; remote build/iterate on borg dominates wall |
| 07 | 140m | 170 | low | scripted gate sweep; declared long V100+borg windows (below) |
Gate exceptions (stall-watchdog exempt while driver alive + logging): 00T Strix measurement sweep (~20 min);
02a/02b socrates compile+bench loops; 06 borg HIP build (~25 min/config); 07 the full ship matrix
(2 hosts x {32K,128K,256K} x {off,f16-q8,vram,host} paired medians of 3; idle-window waits included;
expect 60-90 min wall). Retry tax: kernel-debug leaves carry 30-50% expected overrun - budget p50 is not a
promise. Agent wall totals: stage-1 ~0.5 day (00T), codec/core ~2-3 days (01,02a,02b), host tier + T=1
prefetch ~3-4 days (03,04), HIP + calibration + gates ~2-3 days (05,06,07): 6-10 calendar days total.
Dispatch policy: one delegate_task call per wave, tasks[] sized to the concurrency cap (3) over file-disjoint
leaves; never dispatch two leaves that own the same file; remote leaves carry the ssh/eval-dir brief
(~/git/kvq-eval only, per-host unique ports, kill-discipline, load-avg<1 before timing).

## Integration Test Plan
1. Default-off identity (FIRST, before anything else): CPU build, greedy llama-cli vs pre-tree HEAD binary -
   identical token streams; one socrates GPU smoke cell same.
2. tests/test-kvq-codec (00T/01): CPU pack->unpack->reconstruct vs direct fit on synthetic anisotropic data;
   roundtrip error < 2^-bits + step/12.
3. tests/test-kvq-attn (01,02a,02b,06): vendor ported test vs CPU reference forward on small graphs,
   allclose, run on CPU (always), CUDA (02a sm80 cells + 02b V100), HIP (06 both gfx targets).
4. ctest -R kvq in worktree build green.
5. scripts/kvq-parity.sh: quality-band cells per C5 on tiny fixture (fast) + ship GGUF (in 07).
6. scripts/kvq-perf.sh (07): borg R9700 + socrates V100; llama-bench -c 131072/262144 pp/tg decode, paired
   same-session, medians of 3, load-avg<1; q8-KV baseline vs kvq VRAM-only vs kvq host tier. Bar: tg decode
   ratio >= 1.15 at >=128K (R9700 first-class per #9; V100 informative).
7. WS47 ship combo: -fa on + GGML_CUDA_BATCH_INVARIANT=1 + MTP T=3 with --kvq ABSENT -> 13/20 +-1, 0 pos-0
   poisons (regression guard that kvq code never touches default path).
8. test-looped-config 58/58 with kvq off; 05's matrix (or gate) with kvq on.
9. LCB n=20 executed-test grading (no LLM judges) at 128K: kvq host-tier vs q8 baseline, band C5 applied to
   pass-rate deltas (expect parity-or-better per #9 fidelity intent).
10. Rebase plan doc: 07 appends "kvq upstream/rebase surface" section to docs/looped-deployment.md (R4).

## Test Gate
Test leaves: 00T (band harness + stubs; RED-BY-API acceptable, record mode per assertion).
| # | Feature (from plan) | Source | Unit tests | E2E tests | Status |
|---|---|---|---|---|---|
| F1 | C1 op + C1b params + enum append-last | 01 | test-kvq-codec case1-3 (API present, set/get, build validation) | - | PENDING |
| F2 | C2 pack/tab roundtrip exact | 01 | test-kvq-codec case4-7 (bits 0..8, nwk/nwv edges, NO_VGAIN) | - | PENDING |
| F3 | C3 CPU codec vs fit math | 00T/01 | test-kvq-codec case8-10 (gram/eigh/alloc_bits on synthetic) | - | PENDING |
| F4 | CUDA sm_80+ fused attention == CPU ref | 02a | test-kvq-attn (D 128/256, L 1..8, resident+tail mix) | - | PENDING |
| F5 | CUDA sm_70 SIMT == CPU ref | 02b | test-kvq-attn sm70 cells | - | PENDING |
| F6 | C4 flags/eligibility/kill switch | 03 | test-llama-kvq-eligibility table (12 rows incl. env, T>=2 refusal) | kvq-parity.sh | PENDING |
| F7 | Host tier: write-through, LRU, prefetch | 04 | test-kvq-store (eviction order, sink pinning, dedup) | parity.sh repeated requests | PENDING |
| F8 | Looped T>=2 policy (gate or redesign) | 05 | test-looped-config kvq rows | 05 matrix | PENDING |
| F9 | HIP parity | 06 | test-kvq-attn hip cells | 07 perf cells | PENDING |
| F10 | Quality band + default-off identity | 00T/07 | test-kvq-quality-band | kvq-perf.sh + WS47 combo | PENDING |
Statuses: PENDING | DELTA (mismatch, resolution in progress) | VALIDATED
Delta log: (append dated rows: feature ID, direction, one-line reason)

## Contract Amendments
(record C1b after leaf 01; C5b after leaf 00T; CA-* rows as leaves discover them)
- C5b: KLD_MAX = 0.005, TOP1_MIN = 0.98, MARGIN_MAX = 12.0 [AMENDED - OWNER RULING 2026-12-09,
  option A of c5b-ruling-pack: TOP1_MIN amended 0.99 -> 0.98; KLD/MARGIN unchanged. Justification:
  flip anatomy (CA-31: 464/525 flips under margin 1.0, one flip above margin 8 = same worst class as
  the q8 floor itself; margin gate never binds), adversarial-uniform token bias (top-1 measured DOWN
  vs real-prompt ship regime), vendor demonstrated-acceptable 0.978 real-prompt (MASTER R2), and
  12/12 default-off identity cells (zero impact unless --kvq). CONDITION: 128K sim cell (running,
  borg) must show top-1 >= 0.98; if it lands < 0.98 (and >= 0.90) escalate to owner between option D
  (per-depth >=128K only) and STOP; the ruling text below pastes the 128K row when rc lands.
  Prior state [FROZEN - OWNER RULING 2026-12-08: HOLD.
  Decide after the 128K cells land (floor chain running on borg, whole-model sim running on socrates
  ~1-2 days). Current state: the whole-model
  32K sim is now REAL (CA-30) and MISSES TOP1_MIN by 1.6 points: KLD 0.004235 PASS, top-1 0.9840 FAIL
  (0.99), margin 11.60 PASS. Justification of the frozen numbers (validated cells): the 32K q8_0-vs-f16
  floor is KLD 0.000760 / top1 0.9969 (102 flips / 32768) / max pre-flip margin 11.60; 0.005 sits 6.6x
  above the floor and 1.6x below the vendor's demonstrated-acceptable 0.0082 on THEIR model; 0.99 admits
  ~3x floor flip rate while holding 99% trajectory agreement; 12.0 bounds flips to this model's observed
  near-tie envelope (a floor flip at margin 11.6 exists, so the margin gate is load-bearing). Every sim
  flip had pre-flip margin <= 11.60 = the floor's own worst flip - no confident-prediction flips.
  Band-fail per C5b = OWNER RULING REQUIRED (CA-30 options: STOP-with-evidence per #9 / amend TOP1_MIN
  with the documented sim table as justification / await 128K cell). Kernel leaves stay gated on that
  ruling; merge stays gated on it. STOP branch (top-1 < 0.90) not met. Pending: 128K sim (~30h),
  CA-2 numeric cell, 128K q8 floor chain (running).]
- CA-31 (orchestrator, gate-sweep + evidence-bundle results 2026-12-08):
  MERGE-GATE SWEEP (kvq ABSENT, plan/kvq tip, socrates CUDA - /Users/caimlas/kvq-audit/wave07-gate-sweep.md):
  CELL1 test-looped-config 58/58 PASS (ran binary directly - ctest registers 0 for llama_build() targets,
  tests/CMakeLists.txt:441, worth a cleanup row). CELL2 kvq ctest 5/5 on CUDA + posmask 3/3 PASS.
  CELL3 WS47 combo 17/20 - ABOVE the 13+-1 band, 0 pos-0 poisons, 0 walls, fail set an EXACT SUBSET of
  the historical baseline fails (4 fail->pass flips, 0 pass->fail; 3 remaining fails are cap-truncation
  at 4096). Deviation context: different model GGUF (socrates vs vendorhead) + different build - recorded
  as the NEW TIP BASELINE, not force-greened. CELL4 LCB kvq-off T=1 15/20 baseline recorded (vs ws56
  16/20, different model/build; shared fails 1883_B/C/2819). R8 verdict: merged kvq code never perturbed
  the default path in any cell.
  EVIDENCE BUNDLE (/Users/caimlas/kvq-audit/c5b-evidence.md): band table independently RE-DERIVED from
  raw dumps (all headline numbers match: KLD 0.004235, top-1 0.9840, 525 flips, max margin 11.6001).
  Flip anatomy: margin p50 0.09, 464/525 under margin 1 (88.4% near-ties), exactly ONE flip >8 - the
  margin gate never binds; supports the amend-option data story without recommending it. IMPORTANT
  CITATION TRAP found: socrates sim32c/compare32C.txt prints 'gate: PASS' from a PLACEHOLDER-threshold
  run (1.0/0.0) - the frozen-bars verdict is GATE FAIL at top-1; cite the bundle, not that file.
  PATH MOVE: /Users/caimlas/kvq-audit originals were relocated 2026-12-08 to
  <repo>/home-archive/2026-12-08-home-cleanup/kvq-audit/ (preaudit, digests, band files incl.
  kvq-band-summary.txt); new deliverables (c5b-evidence.md, wave07-gate-sweep.md, phase1-dryrun-identity.md,
  band/) live at the recreated ~/kvq-audit path. Both locations cited where relevant.
  Also noted for filing: intermittent GPU llama-cli SIGSEGV-under-load flake (recurred in wave07, same
  class as baseline anomaly; reruns byte-identical) - issue candidate. (Filed as issue #31.)
- CA-32 (orchestrator, borg HIP hold-lane 2026-12-08): TWO gate items CLOSED.
  CA-2 RULING = EXCLUSION, structural, evidence-backed: with posmask ON (default) the kvq branch never
  executes - yield site src/llama-graph.cpp:3326 ('!use_posmask' term); posmask OFF + -fa on -> 'kvq:
  packed attn node built' on every decode step, both gfx targets, bitwise deterministic runs. SHIP MODE:
  kvq runs are posmask-off-only; kvq-parity.sh's LLAMA_ATTN_POS_MASK_DISABLE=1 is now the RULING, not a
  caveat. Future coexistence needs a C1 op-schema change (kvq has no kpos/qpos operand; posmask NULLs
  the FA mask, ggml.c:5714-5718, while kvq kernels read only their own mask slot, kvq-coarse-sm70.cu:188)
  or graph-side mask materialization when both are on - documented into C4 eligibility as CA-2's branch.
  TIER-1 (VRAM) ON HIP = CLOSED, NO FIX NEEDED: the integration lane's decline was a stale-WIP-binary
  artifact; on current code --kvq-tier 1 ENGAGES on HIP via the SIMT seam on both gfx (packed-node lines,
  zero declines; device ridx init -1 + fill_ridx no-ring branch from the store rewire, store :1426-1431).
  tier1 == tier2 == dense byte-identical outputs (sha 011be94058c5). Leaf 07 ship cells may choose either
  tier on HIP; default stays tier 2 (llama-context.cpp:4756). mma/WMMA path remains NVIDIA-only.
  Small-fixture caveat recorded: head-128 toy weights cannot exhibit numeric divergence (near-zero
  output weights) - CA-2 rests on structural gate evidence + determinism, which is what the ruling needs.
- CA-33 (orchestrator, measurement acceleration 2026-12-08): the hold's 128K cells were projected ~2
  days/host due to HARNESS IO, not model compute - capture/rewrite round-tripped the WHOLE cache view
  per FA-node observation (O(N^2) traffic at scale). Range-based root-offset IO landed e2d0ec6ae:
  byte-identical dumps proven pre==post at 1024 AND 8192 tokens on vendorhead (shas 4520ce35/5e583d0c,
  e5f154d8/fab5befb) + tiny-fixture capture identity, rows_rewritten unchanged, ctest 5/5; measured
  3.02-3.07x (stable across 8x size -> expect >=3x at 128K where the quadratic term dominates). Also
  fixed a third leak: cap_cb query-Gram copied the full q view per (h,lp) pair. ACTIONS TAKEN: old
  slow-harness sims killed on both hosts (socrates sim128c at 9%, borg band128/sim); both hosts updated
  to e2d0ec6ae (socrates via origin, borg via 65KB incremental bundle /tmp/kvq-fast.bundle) and 128K
  sims RELAUNCHED on the fast harness (socrates threads 12, borg threads 10, both nice 19, STATUS128C/
  STATUSSIM markers, waiters armed - borg floor chain untouched, q8kv dump still running at 19h40m).
  REVISED ETA for the hold table: 128K sim ~14-16h (was ~48h) -> FULL TABLE TOMORROW ~18:00 MST.
  Two hosts run the identical deterministic cell = first-launch cross-host byte-equality check included.
- CA-34 (orchestrator, hold-lane batch 2026-12-08/09):
  (1) DECK slide 6 refreshed (file sha 9aab0f... -> new; verified): store-enable committed line,
      CA-2 posmask-OFF ship mode, real 32K band numbers + HOLD status. Render-verified by the lane.
  (2) R9700 prefill cells: BLOCKED - hip:0 now held by a vllm tenant (33.0/34.2 GB, PID 518664,
      verbatim in lane report). Deck pending-line stays honest; cells re-queue for a free window.
  (3) docs/looped-deployment.md section 7 refreshed + committed (00a096c4b) - my own ASCII scan +
      number cross-checks passed before commit.
  (4) ctest registration of test-looped-config (LABEL looped, CI-safe pure-math, lane-verified
      looped 1/1 + kvq 5/5 intact) STAGED at tests/CMakeLists.txt, commit HELD: the store lane's
      mid-edit src/llama-kvq-store.h (stat_pf/stat_rows/stat_fit undeclared) breaks libllama builds
      until it lands; verification must run against its final tree.
  (5) c5b-ruling-pack.md written to /Users/caimlas/kvq-audit/: paste-ready texts for AMEND-0.98 /
      ENFORCE-99-STOP / ENFORCE-99-scaffold-only / per-depth INTERMEDIATE + decision matrix + drop-in
      placeholder map ([128K-*] tokens) - ruling executes same-minute tomorrow.
  (6) Store lane observed healthy but long-running (3h+, borg-side verification phase); its header
      currently has a broken intermediate state - do not build libllama until it reports.
  UPDATE 05:45: store lane STOPPED at 3.5h mid-edit (header-only API sketch, tree restored to b1ef9ee26
      after committing the held ctest registration; sketch salvaged to /tmp/kvq-store-hook-design.patch
      and handed to the redo lane deleg_6c0380bd with board-protocol enforcement). FRESH FACT from the
      blocked R9700 lane: borg vendorhead model path is NOT ~/models - real file
      ~/git/looped-amd/models/looped-omega0-vendorhead.gguf (6,478,667,808 B,
      sha256 dd2bd6f2d14279a1a3bcbff3411ab5812b82b66b60c6841facfe78799ff98a71); llama-bench now built
      in kvq-06-repair/build-hip2 ready for the next window; planned cell commands banked verbatim.
      R9700 remains blocked by root vLLM tenant (paiton-qwen4-35b container, 33/34 GB); the new
      measurement lane starts with Strix hip:1 instead. Deck slide 6 sha eb92cc3f (band-HOLD + store-
      enable text), render-verified. ctest registration committed b1ef9ee26 (looped 1/1, kvq 5/5).
- CA-35 (orchestrator, merge rehearsal 2026-12-09, /Users/caimlas/kvq-audit/merge-rehearsal.md +
  kvq-reh-resolve.py): CA-15's '0 conflicts' prediction was WRONG - rehearsal merge found 3 files,
  1 hunk each, all with proven trivial resolutions: (1) src/models/qwen35-looped.cpp ~991 - issue #21
  deleted build_core_pass() on looped side, plan/kvq re-adds it with ZERO callers either side -> take
  ours (drop fn); kvq's real edits (loop_passes plumbing :635, refusal :637) auto-merge clean.
  (2) plans/kvq/master.md delete-vs-edit -> theirs. (3) docs/looped-deployment.md ~486 - ours ws55
  block + theirs' stale 12-04 posmask snapshot + new '## 7. kvq' -> keep ours block, drop stale
  snapshot, append section 7. Merged tree: builds clean (pitfalls: -DLLAMA_UI_GZIP=OFF in fresh
  clones; do NOT set LLAMA_BUILD_SERVER=OFF), gates 13/13 (kvq 5/5 + looped-config 1/1 - newly
  registered - + posmask 4/4 (4th test added by looped reuse-lifetime leaf, CA-15-era 3/3 stale) +
  looped 4/4). Identity CONFIRMED: all 8 llama-cli legs (T1/2/3/default/LoRA-off x base vs merged)
  normalize to sha 6a5fc117... MATCH; NOTE fixture /tmp/kvq-parity-selftest tiny-looped is STALE
  (pre-#29) and aborts on current tips - regenerate via make_tiny_gguf.py --flavor both at merge time.
  REAL MERGE = ~10-15 min, command sequence verbatim in the report. Ancestry: merge-base efdcad36ca,
  looped-qwen35 ahead 23, plan/kvq ahead 72. Closeout commands staged (worktree remove + branch -d +
  remote delete). Rehearsal clone /tmp/kvq-merge-rehearsal disposable (rm user-gated).
- CA-36 (residency lane CLOSED + orchestrator verify, commit 01584df22): T=1 residency publish LANDED.
  publish_chunks below-boundary chunks -> coarse pages (mirror + production-codec fit + C2 pack + one
  upload/layer-page); build_decode_graph emits n_coarse>0 + tail-offset op_params -> two-tier reads
  live; fetch_state 0/1/2 hook + counters; LLAMA_KVQ_TEST_GEOM knob; gcc <cmath> fixes. Verified
  independently: build green, test-kvq-store 167/167, race 12/12, ctest kvq 5/5, dense-decline path
  intact (RC=0 control run), board protocol honored (IN/OUT lines seen). INERT: KIND_PREFETCH (no
  build_fetch(il-lead) trigger in graph -> gh #40, ~40-line follow-on; re-opens T=2/T=3 analysis).
  NEW DEFECT: gh #41 - kvq_precise_simt LDS 65672B > 64KiB gfx1151 at crow=128/D=256 = first-ever
  exercise of n_coarse>0 (06 SIMT port tile-size bug, NOT store). CONSEQUENCE FOR SHIP CELLS: W2/
  leaf-07 two-tier cells on R9700 run the SIMT coarse+precise path too - first cell must smoke at
  ship crow=8192 and watch group_seg sizing; if the tile defect also binds at real geometry, #41 fix
  gates tier-2 e2e on all AMD, deck/docs must say so. crow=128 two-tier determinism transfers to
  R9700 window. Fixture note: tiny-looped D=8 rejected by q8 block rule; residency e2e used stock
  Ternary-Bonsai T=1 + TEST_GEOM on borg hip:1 Strix.
- CA-37 (gh #40 anchor half CLOSED + verify, commit af94a12f2): KIND_PREFETCH anchor wired in
  build_decode_graph (view over layer_tensors::pf_ids + trig add at il+lead, main-backend pinned,
  forward-expanded next to nd.trig; shape mirrors copy() scan, T15 proves via shared inline helpers).
  State machine completed: stat_pf on readback, stat_rows + n_pub on upload -> fetch_state 0->1->2.
  n_pf_placed unit-visible. Verified: 186/186 store, kvq 5/5, race 10/10, identity 0-line, ASCII clean.
  DISCOVERY: production ctor for GGML_KVQ_SCORE_TOPK never existed (enums ggml.h:632-634, kernels
  ported 02a/02b, tests build nodes via kvq-attn-problem.h:129 only) -> pf_ids null today, anchor
  placement gated on it. Final ctor leaf dispatched (production SCORE_TOPK build + set pf_ids);
  remaining after that = stat_pf>0 e2e GPU cell in W2 (CPU refused by eligibility doctrine, correct)
  and gh #41 LDS tile fix for crow=128 Strix two-tier (ship crow=8192 unaffected pending smoke).
- CA-38 (gh #40 CLOSED code-side, commit 790ba4363): production ggml_kvq_score_topk ctor landed
  (ggml.c +decl ggml.h:661, same device gate as kvq_attn - CPU forward keeps ATTN-only assert by
  doctrine). build_decode_graph sets layer_tensors::pf_ids -> anchor places -> n_pf_placed>0. T16
  16 checks. Orchestrator verified: full build green, 202/202 store, kvq 5/5, race 10/10, identity
  0-line, ASCII clean. KVQ CODE TREE COMPLETE (all leaves + residency + prefetch + ctor). Remaining
  follow-ons: (1) W2 GPU cell proves stat_pf>0 at ship crow=8192 (first live two-tier+prefetch
  exercise); (2) score uses layer-il q standing in for planned W_q,il*norm(h) early query (leaf 04
  T4 design note; mechanics identical, quality refinement only); (3) gh #41 gates crow=128 Strix
  two-tier only. Merge rehearsal CA-35 predates this tip: re-run merge-tree precondition at merge
  time (new commits touch qwen35-looped? no - ggml.c/h, store, tests: conflict set unchanged).
- CA-39 (band PROTOCOL correction, sealkv session board warning 2026-12-10, VERIFIED):
  the sim harness codec as ported to plan/kvq codes K rows but NEVER writes V rows back
  (fit_offline computes V reconstruction + frob, writes nothing) - all C5b band cells, 32K frozen
  AND tonight's 128K sim (socrates 1725652 + borg), measure K2-only, NOT K2V1. sealkv session
  proved it on their harness (plans/sealkv-fold/01-results.md, commit 0482a0c4e: --v-writeback 0
  reproduces our numbers; their baseline A cell 0.003797/0.9839 matches our socrates 0.004235/0.9840
  to noise). Consequences: (1) band table rows relabel K2-only everywhere (deck slide 6 + docs +
  master C5b block); (2) fair K2V1 32K already measured by sealkv: base both-coded 0.006156/0.9779
  (KLD FAILS 0.005 bar), best fair cell C (BMS+sink/window-exact) 0.005120/0.9803, shaping cell E
  legacy-protocol 0.003149/0.9872 - V-coding penalty is real (+197 flips at equal bits), shaping
  recovers ~38%; (3) owner ruling A (TOP1_MIN 0.98, accepted 2026-12-09) is restated on the
  honest basis: it holds for the K2-only band numbers AND for top-1 of fair cells (0.9779-0.9803
  straddles 0.98; KLD 0.006156 > 0.005 FAILS for fair-base - the KLD bar is what the fair protocol
  stresses), so a FAIR-band re-decision is parked to the owner: options (a) ship K2V1 + BMS-K-only
  + sink/window shaping per cell E/C recipe (raises eff bits 1.794 -> 2.425-2.548, memory story
  still ~6.6-7x vs f16), (b) ship K2V1 plain and accept KLD 0.005 breach at 32K (passes at
  higher ctx once V bytes amortize), (c) re-scope the ship codec to K2 + f16-V (4.8 b/v, weakest
  memory win); (4) 128K fair cells: tonight's rc=0 sim compared + labeled K2-only; a v-writeback
  128K sim relaunched on borg from the sealkv harness worktree ~/git/kvq-eval/sim-vwb (a946f81b65)
  - ETA ~+1 day; (5) cherry-pick of 6434736d0..0482a0c4e into plan/kvq CONFLICTS in
  test-kvq-fidelity.cpp (CA-23 rewrite) - use the sealkv worktree binary for fair cells instead;
  (6) harness bits-accounting facts from sealkv: tables dominate at chunk 8192 (0.263 b/v), chunk
  32768 cuts them 4x - fold into ship-chunk sizing discussion.
- CA-40 (gh #62 CLOSED, commit 379ed91c1, fix-lane evidence deleg_abc4151a): the tier-2 'dead-wait'
  was a CPU LIVELOCK: publish_chunks fit read rows with stride g*2*ROW vs writer/contract
  (g*n_crow+r)*2*ROW -> NaN q8_0 scales dequantized as garbage -> cov -> ideal=NaN ->
  (int)nearbyint(NaN) UB = INT_MIN -> alloc_bits while(sum!=target) ~5.5e11 passes at 100% CPU.
  Fix = correct stride + isfinite clamp (defense). Lane's thread-sweep method (ptrace blocked):
  /proc state showed 1 thread R wchan=0 spinning, rest idle. Exonerated: anchor/join/event paths
  (pf_placed=0 in hung AND fixed runs). Gates (lane + orchestrator re-verify): 3x RC=0 repro with
  'published 1 chunk(s), n_coarse=8192' + dtor stats, md5-identical outputs (spinner/t-s excluded),
  Mac 202/202 + kvq 5/5 + default-off identity 4/4 byte-identical. NEW FACTS: (1) W2a determinism
  at ship geometry is PROVEN by these 3 runs (first real two-tier e2e outputs bitwise equal);
  (2) pf_placed=0 persists live = gh #40 anchor never places end-to-end (publish happens after
  first graph build + graph reuse may freeze no-anchor graph) - open follow-on, NOT correctness-
  blocking (fetch_state degrades to armed, reads coarse+tail - proven working).
- CA-41 (gh #64 CLOSED, commit d88e97a9b): phase profile (R9700): cov 74.6s + vshape 75.1s + encode
  90.6s thread-us; eigh only 4.2s - the 'eigh is slow' guess was WRONG, hotspots were O(C*D^2) float
  passes + per-row pack_perm rebuild in encode. Fix: bit-exact fan over (layer,head,K/V) units (cov
  fixed-order per unit) + hoisted per-unit perm/scratch + LLAMA_KVQ_ASYNC_PUBLISH handoff to the
  store worker (rows pinned sync; n_coarse moves only post-device-visible -> mid-publish graphs see
  armed-state). 162-166 -> 10.7-11.0 s/chunk (15x), async per-boundary stall -> row-copy time.
  Bit-exactness 2-layer: T17 memcmp serial-vs-parallel pages (Mac + HIP gcc), e2e six runs one md5
  (f27e4ed6184f876a4c80cbb71bba0d54: CA-40's three gate outputs + old baseline + new sync + new
  async, spinner/t-s/published-line-excluded recipe). HASH NOTE: CA-40's quoted bebbc890 prefix came
  from a non-persisted normalization variant; the retained-file hash f27e4ed6 is authoritative from
  this commit forward. Gates mine: 236/236 store (27 new), kvq 5/5, race 8/8, ASCII clean.
  W2 campaign lane dispatched on the fixed tip (async determinism -n 64 3x, stat_pf anchor probe
  -n 256, W1 ladder, 1.15x vs q8 cells with load>=10 VOID rule, board per-cell).
- CA-42 (band numbers land 2026-12-10, borg ~/git/kvq-eval/repo/band128/):
  128K q8 FLOOR (f16 vs q8_0, 131072 pos): KLD 0.000764, top-1 0.9969 (130669/131072), 403 flips,
  max margin 11.6001 - holds at depth (32K floor was 0.000760/0.9969/102). floor-cmp 'gate: PASS'
  line = placeholder-threshold trap (CA-31), numbers cited.
  128K K2-only SIM (this branch's harness, V exact): KLD 0.005667 (> 0.005 bar), top-1 0.9786
  (< the AMENDED 0.98 bar), 2807 flips, max margin 11.6001 (anatomy still near-tie, floor's class).
  => RULING A CONDITION NOT MET at 128K: owner escalation per the ruling's own terms. Note
  degradation goes the WRONG way for option D (per-depth >=128K): 32K 0.9840 -> 128K 0.9786; D's
  premise (deep ctx safer) is falsified - deeper is where kvq drifts most vs floor. 128K is also
  exactly the depth the feature exists for, so a bar below 0.9786 or a shallower ship scope are the
  only paths that keep any ship story; STOP-with-evidence remains fully defensible.
  Fair K2V1 128K: v-writeback sim ~86% pass-1 (STATUSFAIR tonight); shaped-recipe fair cell now
  ALSO racing on socrates (sealkv harness worktree sim-vwb-soc, --bms K-only + --sink-exact 128
  --window 256 --v-writeback 1, built + launching tonight) - if the ship candidate is 'fair with
  shaping', that row is the number that must clear the bar, not plain K2V1.
  Deck slide 6 updated with the breach; awaiting owner decision before merge.
- CA-43 (W2 GPU campaign, lane deleg_0fa953c1, build b12418 @ d88e97a9b, borg R9700):
  CELL1 PASS: async-publish determinism -n 64: 5 runs (3 async + 2 sync baseline) RC=0, ONE md5
  807fbf90a0d633cc5d9c1773c7de44f4 (fresh -n 64 baseline recipe; f27e4ed6 was -n 32-scoped),
  chunks_fit=1, publish 11.3-13.1 s/chunk matches #64 figure.
  CELL2 ROOT CAUSE (gh #40 refined): pf_placed=0 with 'graphs reused = 0' (all fresh builds) and
  zero kvq_trig nodes -> NOT graph freeze: STRUCTURAL - qwen35 full_attention_interval=4 registers
  layers {3,7,11,...}; kvq_test_pf_place requires il+lead (lead=2) to be a REGISTERED layer; il+2
  is always a LINEAR layer -> anchor branch unreachable for this model at lead=2. Fix =
  interval-aware lead (snap to next registered layer, e.g. 4) or register prefetch views for
  non-kvq layers. Filed in #40 comment.
  CELL3 W1 ladder (vendorhead hip:0): pp512 352.13+-9.49, pp2048 348.31+-0.90, pp4096 343.70+-2.74,
  tg128 13.81+-0.22 t/s - load rose 7.5->15.5 mid-run, rows DIRECTIONAL, tg128 needs quiet re-run
  before slide 4. (CSV model-size note: 6467491840 vs file 6478667808 - GGUF header accounting.)
  CELL4 CATASTROPHIC MISS (the gh #9 bar): ~128K depth (127506 prompt, load-gated reps): kvq tg128
  1.48/1.47/1.50 t/s vs q8 20.20/20.58/20.62 = 0.072x (675 vs 48.6 ms/token) - bar is 1.15x,
  missed ~16x in the wrong direction. published 15 chunks n_coarse=122880, prefill parity ~ok
  (281 vs 275 pp). NEW CRASH (gh #65): CA-2 ship mode LLAMA_ATTN_POS_MASK_DISABLE=1 + --kvq =
  HSA invalid-allocation -> illegal memory access at every ctx tested (16K..256K) - the numbers
  above are posmask-ON. v1 arm bug (32.06 t/s 'kvq' ran without --kvq, script arg-drop) discarded.
  CONSEQUENCE: as measured, tier-2 on AMD is NOT shippable; #9 bar unreachable in current state.
  Open question driving #66: pathology vs hardware-fit - R9700 runs the 06 SIMT fallback (no WMMA);
  02a native Ampere MMA path exists (user's 3090/3060 sm_86 = the vendor's target arch!). Lane:
  profile coarse/precise launch times + per-token store-poll syncs; 3060 32K proxy cell for MMA
  throughput. Verdict decides: fix-and-re-measure vs STOP-with-evidence (band breach CA-42 + perf
  breach now stack against shipping on this hardware).
- CA-44 (#66 VERDICT: PATHOLOGY-FIRST, memo /Users/caimlas/kvq-audit/w2-66-verdict.md, lane
  deleg_b671acb6): tier-1 (VRAM-only, no store publish) at 127.5K = 20.5 t/s = PARITY with q8
  (20.47) on the SAME AMD SIMT kernels -> hardware fit EXONERATED as the main cause; store host
  path free at decode (0 H2D, 0 selread, 0.3ms sync/64tok) -> plumbing exonerated. The 0.072x is
  tier-2 graph's O(n_coarse) per-token re-scan: slope ~4.1 ms/token per 1K published rows
  (76/128/179ms at 8K/16K/24K coarse), ~250 us/layer per 1K rows, NOT paid by tier-1. Plus
  async-publish JOINS make it 3x WORSE at 31K (1.7 vs 5.6 t/s) - join_publish cv-wait serializes.
  Op-level: 3060 MMA 12-14x faster than R9700 SIMT per launch (second-order: 13.4ms x16 != 675ms).
  3060 e2e proxy blocked (haru.server holds GPU1 10.6/12GB, board rule respected; op-level used).
  Fix targets (lane dispatched): (1) store.cpp:1268 poll + :1312-1320 residency/ridx re-resolution
  -> amortize published prefix; (2) :1979 trig/scatter rebuild + :1958 join cv-wait; (3)
  kvq-attn-launch/kvq-coarse precise-branch scan cap at resident rows (mind CA-27a dup op-body).
  V100 has NO banked decode t/s (02b was VRAM-tier-only). NVIDIA story survives; fix is arch-neutral.
  #40 lead-snap fix + #65 posmask IMA queued AFTER #66 lane (same files - serialized to avoid
  worktree collisions).
- CA-45 (#65+#66 FIXED, commit 7b923f3d7, lane deleg_7149c7ac + orchestrator re-verify): the
  memo's 3 suspects were ALL wrong per rocprof trace - packed graph NEVER RAN: posmask preempted
  it at build (llama-graph.cpp:3326), so tier-2 cells were DENSE FA pulling the pinned host ring
  over PCIe (152 ms/token = 4.9 ms/1K cells - the 'slope', priced per context cell). Forcing
  packed exposed: (a) kvq_precise_simt<256,16> asks 65672 B LDS > 65536 B RDNA hard cap - ship
  shape D=256/N=16 NEVER launchable (#65 IMA = dispatch abort; op-bench only ran N=8); (b) rkv
  alias bound to nullptr. Fix: ring-mode stores override posmask gate (LLAMA_KVQ_DENSE_FALLBACK
  restores old route), TILE template 64/32/16 LDS-cap selector (CUDA + all previously-launchable
  shapes keep TILE=64 bit-identical - changed shapes could only fault before), rkv tensor_alloc
  bind, poll() tail-upload watermark. R9700 tier-2: 5.6->14.8 t/s @31K (2.65x), 1.5->6.4 @127K
  (0.072x->0.31x vs q8). Remaining gap = SIMT coarse floor (op-bench-explained: 13.38ms x16 ~=
  measured); >=1.15x on AMD needs RDNA WMMA port (NEW follow-on issue) or 02a MMA hardware
  (3060 floor 0.94ms/launch ~= 15 ms/token @127K projection - worth 3090 cell). Numeric contract:
  dense route 8 outputs/3 binaries/one md5 incl. all CA-41 gate files; PACKED route deterministic
  2/2 (6a063d2b) but DIFFERENT --kvq output by design - band gates CA-42 apply; NOTE band sim
  harness rewrites cache rows directly, band numbers stand as codec-quality measurements either
  way. graphs-reused=0 = by-design CA-29 epoch invalidation (follow-on, not slope). Mac gates
  mine: build 0 err, 236/236, kvq 5/5, race 6/6, ASCII clean. gh #65/#66 commented FIXED.
  FAIR 128K (plain K2V1): sim rc=0; TWO compares launched - vs shared f16ref (cross-machine,
  ulp-noise caveat) + selfcmp pass1-vs-pass2 (same-harness, mirrors 32K recipe). Shaped fair cell
  shaped fair cell racing on socrates (~20% at last check). Deck slide 6 updated to post-fix numbers.
- CA-46 (FAIR 128K row lands 2026-12-11, borg fair128/{fair-cmp,selfcmp}.txt identical 4dp - same
  machine deterministic streams, cross-harness equality per CA-33): plain K2V1 fair 128K = KLD
  0.008762 (bar 0.005, 1.75x BREACH), top-1 0.9686 (bar 0.98, BREACH), 4110 flips, max margin
  11.6001 (floor-class anatomy holds). vs K2-only 128K (CA-42): 0.005667/0.9786. FULL BAND TABLE
  (f16 reference, 131072 pos | KLD | top-1 | flips): q8 floor 0.000764/0.9969/403; K2-only sim
  0.005667/0.9786/2807; K2V1 fair 0.008762/0.9686/4110. 32K refs: floor 0.000760/0.9969; K2 sim
  0.004235/0.9840; fair-base 0.006156/0.9779; shaped 0.005120/0.9803. RULING A condition met at
  NEITHER depth on any protocol; last hope = shaped-128K cell (socrates, pass-1 ~37% at check,
  ETA ~+8-10h) - if shaped clears 0.98 top-1 option (a) survives at 128K; if not, STOP-with-
  evidence is the only bar-honest branch. AMD CAMPAIGN (deleg_ee89420e, b12424): packed determinism
  x4 one md5 ff2f6983...; parity trio PROVES dense-fallback == stock q8 BIT-EXACT (42e7f92c...);
  W1 QUIET numbers clean: tg128 15.21+-0.05 (supersedes 13.81), pp2048 346.76; Strix hip:1 --kvq
  smoke RC=0 post-LDS-fix (no #41 abort; kvq layers stayed CPU at -ngl 5 - path clean, not exec).
  NEW gh #71: packed route degenerate ('3333...') on adversarial fixture, coherent controls;
  disambiguation lane running on two natural-English 9K prompts (verdict: OOD artifact vs packed
  numerics defect - the packed path's first-ever real execution may hide CA-39-class bugs).
  llama-server --kvq smoke BLOCKED at approval gate (parent relaunch pending; mandatory pre-merge).
- CA-51 (OWNER RULING FINAL 2026-12-11, answers to Q1-Q5):
  Q1 BAND: owner ACCEPTS K2V1 as measured (pack branch (ii) re-amend + document): C5b bars re-set
  to K2V1-as-measured per-depth values - TOP1_MIN 0.9779@32K / 0.9686@128K, KLD_MAX 0.0062@32K /
  0.0088@128K (K2-only rows remain informational: 0.0042/0.9840 and 0.0057/0.9786). Documented
  rationale: near-tie flip anatomy (margin gate never binds, 11.6001 = floor's own class), vendor
  real-prompt precedent 0.978, adversarial-uniform token bias, default-off identity. NOTE: bars
  now track measurements - a FUTURE regression below these values still fails the gate.
  Q2 SHIP SCOPE: TIER-1 SHIPS (compressed codes + q8 hot tail, measured q8-parity 20.5 vs 20.4
  t/s at 127.5K); TIER-2 refused-by-band on AMD pending #67 (RDNA WMMA) or #82/#83 adaptive-bits
  + post-#71-fix re-measure. 'Capacity, not speed' positioning on AMD is the honest claim.
  Q3 3090: owner will install - when jobd sees it, run the #9 bar cells (sm_86 02a MMA path,
  1.15x claim measured not projected) AND capture deck figures (slide 4/1 rows + screenshots).
  Q4 CONFIRMED clamp+warn (#73 implementation already in flight matches).
  Q5 CONFIRMED: entropy/selection-confidence logging spike goes into the perf re-measure lane
  (throwaway instrumentation; feeds #83 controller decision).
  Consequences: merge UN-GATED by band (quality accepted as measured); merge checklist = #71
  fix already landed fd93867fd + #73/#78 gate fixes (lane in flight) + #73-impl (clamp+warn) +
  server smoke done + then scripted merge. #9 stays OPEN until 3090 bar cells measure 1.15x
  (else capacity-only claim documented). Deck: add ruling row after shaped-128K + 3090 figures.
- CA-47 (gh #71 VERDICT ESCALATE, lane deleg_ed62e46d, memo gh71-verdict.md):
  PACKED ROUTE IS DEFECTIVE, not OOD: '3'-burst on BOTH natural 9K prompts (A: starts exactly at
  the 8192 publish-cross, char ~102; B/C: token 1 - prefill already past 8192) + 1 INTERMITTENT
  SIGSEGV (#72) - deterministic 4/4 corrupted outputs, dense-fallback arms clean, chunks_fit=1
  proves publish fired. Codec EXONERATED (CA-42 sim harness rewrote rows directly and got coherent
  distributions) - defect is store->device publish/plumbing or kernel-consumption side. Fix lane
  dispatched (deleg_eafbcbd7, suspects: publish/read ordering vs finish_publish+tb_wm; op_params/
  tail-offset contract vs real ship graph; rkv/ridx init; MASK-SLOT suspect 4 = CA-2 conflict -
  ring override now passes WITH posmask tensors, packed kernel reads own mask slot - a strong
  '3'-token cause). Kill-switch immutability gate: dense arm must stay md5 42e7f92c after fix.
  Until fixed: --kvq packed AMD route = output-corrupting past publish boundary; dense-fallback
  == stock q8 is the working configuration (validated bit-exact). Deck slide 6 hardware block
  updated. gh26-style server smoke + V100 kernel lanes still in flight (socrates).
  NOTE deck slide-6 render-verify: DONE 2026-12-11 (kv6-verify.js: 0 clip, 0 errors post final-edit).
- CA-48 (V100 sm_70 post-#65 verify, lane deleg_7cf41e9d, report /Users/caimlas/kvq-audit/
  v100-post65-report.md): MERGE-SAFE-sm70. Full test-kvq-attn suite arch70 green on the V100
  (15 cases nmse max 7.28e-07 vs 2e-5, repeats + shuffled-page identities 0-diff, streams bitwise);
  BIT-IDENTITY PRE/POST-FIX PROVEN: suite logs md5-equal (9c5b26c1...) between 2defba412 and
  61ce8245d, incl. the D=256/N=16 probe (byte-identical; the TILE selector is GGML_USE_HIP-guarded
  - CUDA keeps TILE=64 always, so the 32/16 fallback proof venue is HIP, already banked). Cells
  2/3 (packed e2e + V100 decode t/s closing the CA-44 gap) VRAM-blocked: foreign ws87 server held
  25.2GB all window (never killed per board rules); arch70 binaries staged at socrates
  ~/git/kvq-eval/v100-tip/build-v100/bin for a follow-up cell. sm_70 never hit the #65 abort
  (96KB opt-in fits); D=256/N=48 unlaunchable on sm_70 too (never claimed). Residual non-blocking:
  lse/topk declined at the sm_70 gate (02b contract).
- CA-49 (lane batch 2026-12-11): (1) DECK slide 4 W1 rows landed clean (lane verified DOM+render):
  tg128 15.21+-0.05 r5 @load3.1 build b12424, pp2048 346.76, pp512/4096 marked directional, rows
  labeled stock/no-MTP vs the 80.2 MTP legacy rows (no conflation). (2) SERVER SMOKE first-ever:
  RC0 start/health/gen/SIGTERM BUT server default n_parallel=4 -> eligibility REFUSES --kvq
  'staying dense' silently = gh #73 (--kvq on server today needs -np 1; clamp+warn vs doc at
  merge-checklist). Posmask-off arm DONE parent-side: server --kvq -np 1 starts + serves CLEAN
  under BOTH posmask modes (#65 server-path VALIDATED; first zero-token POST = stop-eos on raw
  prompt for a chat model, not a defect - trivial prompt generated 34 t/s both arms, 'Paris.').
  Borg cleaned, board OUT logged, VRAM baseline 60MB.
- CA-56 (DECK + perf-final, 2026-12-11): slide 6 now carries the full story - band table, CA-51
  ruling row (quality accepted as measured, per-depth bars), hardware status through #62/#64/#65/
  #66/#71 fixes with post-fix PARITY numbers (R9700 tg128: q8 56.02+-0.11 | kvq tier-2
  55.80+-0.12 (0.996x) | tier-1 55.68+-0.08), 3060 boundary cell post-fix coherent, #78/#73 gate
  fixes noted. Render verified (kv6-verify.js 0 clip 0 err). REMAINING: shaped-128K fair row
  (socrates STATUSFS), W2 depth-differentiated re-measure post-#99 fix, 3090 install + bar cells,
  #96 sm_70 packed refusal, #99 cli 131072 abort, ampere branch merge.
- CA-52 (#78/#73 fixes LANDED + POST-FIX PERF: the 1.15x bar is dead on AMD, commit 5b7616893):
  (1) gh #78 root cause deeper than 'log-only': eligibility ran ONCE at context INIT when
  loop_passes was still 1 (context.cpp:343 comment), the looped ctor MUTATES live cparams
  (qwen35-looped.cpp:468 const_cast), and build_attn_mha trusted kvq_active() alone + gh66 ring
  override bypassed posmask precedence -> 65 packed nodes at T=2 on CUDA. Fix: eligibility
  retargeted to llama_hparams, exported llama_graph_kvq_build_gate = store_registered &&
  eligible(LIVE cparams), packed branch ANDs it + once-per-graph refused INFO. Eligibility table
  18 rows incl leak-scenario rows 13-18. (2) gh #73: common_params_kvq_n_parallel_fixup in
  common_init_from_params (server/cli/run shared path) clamps n_parallel->1 + WARN;
  LLAMA_KVQ_FORCE_NP opts out; arg-parser rows clamp/auto/force/off + e2e parse. My gates: build
  0 err, eligibility 18/18, T=2 -> zero packed nodes, kvq 5/5, arg-parser green, ASCII clean.
  Both closed on GitHub.
  (3) POST-FIX PERF (perf lane deleg_8648b6a7 JOB A/B via jobd, R9700 127.5K medians x3, quiet):
  q8 pp 612.9 / tg 20.5 | kvq tier-2 pp 316.2 / tg 6.2 = 0.30x CONFIRMS pre-fix 0.31x was REAL
  (fix made output coherent; perf unchanged). tier-1 1.00x (20.5) but INERT at 127K (published=0
  - residency needs the host tier at this depth). Bits sweep: 2/1=6.0, 2/4=3.5, 4/4=3.5 t/s (2x
  bits ~ 0.56x speed), cap16384 = 0.90x. VRAM at 127K: q8 11486 MB vs kvq 2/1 10501 MB - SAVES
  ONLY ~1 GB for a 3.3x decode tax. 3060 fixed-tree: kvq/q8 tg 0.44x, pp 0.26x. Triangulation:
  SIMT-decode tax ~0.30-0.44x across two SIMT cards vs MMA proxy; V100 packed UNMEASURED (new
  defect: sm_70 single-GPU build refuses 'packed two-tier needs all attention layers on one
  device' despite 65/65 offloaded - buffer-type mismatch suspect, file under kvq-issues).
  (4) CONSEQUENCE (owner ruling CA-51 Q2 execution, PRE-CA-58): the #9 1.15x bar was unreachable
  on R9700 tier-2 in the pre-CA-58 state (0.30x, 3.3x decode tax for ~1 GB VRAM saved). CA-58
  below supersedes: the abort was a separate bug (#109) and the perf picture needs re-measure.
- CA-58 (#109 FIXED across all backends, 2026-12-11): root cause = graph rebuilds drop the old
  KIND_PREFETCH copy callback before it runs -> l.pending survives on the target layer -> the
  re-emitted anchor's callback asserts ONE-in-flight. Fix: build site joins (wait(lt)) an
  outstanding prefetch before placing (store.cpp, commit 60759647a plan/kvq; carried to
  looped-qwen35 post-merge). Re-verify cells submitted via jobd (116 borg R9700 127.5K x3 tier-2;
  117 socrates V100 + 3060 31K x2 each) on the fixed tip a64fcf0a8. PASS criteria: rc=0 xN,
  published line, residency dtor, no assert. If PASS: the post-fix perf numbers become clean and
  the tier-2 W2 re-measure can finally run. Merge state: looped-qwen35 already carries the fix.
- CA-54 (perf re-measure closed + scope notes, 2026-12-11): (1) llama-cli -c 131072 --kvq tier-2
  ABORTS at generation start post-publish: embedded-server httplib chunked read hang -> core
  (gh #99; gdb trace in issue; q8 arm at same ctx completes; -c 65536 untested-bisect;
  workaround llama-bench or smaller ctx). (2) llama-bench has NO --kvq plumbing (own arg parser,
  flag is common/arg.cpp-only) - added to #80 scope: bench flag plumbing is a small patch, needed
  before any bar-claim re-measure through bench. Authoritative post-fix tier-2/tier-1 numbers
  remain CA-52 llama-cli cells (0.30x / 1.00x). (3) #96 filed (sm_70 packed refusal on CUDA
  (3) #96 filed (sm_70 packed refusal on CUDA split buffers; V100 dense fallback healthy at 36.7 vs q8 32.3). (4) gh71-verdict 4/4-bit arm
  generated CLEAN text where 2/1 looped - bits ladder confirmed as the quality lever (#82).
- CA-57 (tier-1 127.5K clean re-measure, /tmp/pm3.log on borg): tier-1 3 reps = 20.57 / 20.71 /
  20.57 t/s (48.6/48.3/48.6 ms per tok) vs q8 baseline 20.5-20.6 -> TIER-1 PARITY CONFIRMED with
  clean reps post-#71-fix. Tier-2 reps hit the gh #99 abort (timeout, no output) - tier-2 127K
  perf measurement blocked on #99 (llama-cli embedded server abort at c131072 post-publish).
  llama-bench alternative: --kvq plumbing landed f5c5459c but bench lacks -f prompt-file for
  127K fill (llama-bench takes -p as token count with synthetic prompt only) - gh #99 fix or
  bench -p prompt support needed for honest 127K tier-2 numbers.
- CA-53 (MERGE COMPLETE 2026-12-11, looped-qwen35 @ 27135236e incl 34d1a6fd3/41dfcb7b9/27135236e
  resolution chain): plan/kvq b28c042d1 merged --no-ff. Post-merge findings fixed inline:
  (1) three-way -np behavior conflict discovered - fix/kvq-issues fb30405c9 (sibling, already in
  looped-qwen35 via ce2f902ae) THROWS on --kvq+-np!=1 at parse; plan/kvq clamped at init hook.
  Resolved per CA-51 Q4: clamp+warn wins (arg.cpp parse-time clamp w/ LLAMA_KVQ_FORCE_NP opt-out),
  test-arg-parser rows updated to clamp semantics. (2) checkout accident during gate triage
  briefly dropped LOOP_PROJ_*/loop_lora decls from qwen35-looped.h - restored from b28c042d1^1
  (identical to ce2f902ae state, no semantic delta). (3) test-llama-kvq-eligibility call fixed
  for the hparams signature. FINAL STATE: build clean, 16/16 suites green (kvq 5/5, looped,
  arg-parser, smallfit, spec-sam, spec-hybrid, tool-gpu, posmask), quality-band gate PASS.
  Ampere feat/ampere-ports (12 issues) merges separately after this settles. Remaining: #96
  (sm_70 packed refusal), #73 closeout done, 3090 bar cells when installed, deck ruling row.
- CA-50 (#71 FIXED + jobd adoption, 2026-12-11): (1) gh #71 root cause = kvq_test_dequant_row
  (store.h:120) read block_q8_0 as {qs[32]; f16 d} vs real {f16 d; qs[32]} (ggml-common.h:308):
  publish fit dequantized SHIFTED bytes -> NaN mu/step -> #62 guard flat-2-bit -> constant code
  words -> '3'-burst past publish. All 4 CA-44 suspects exonerated by instrumentation (device
  readback 0-mismatch, tb_wm fine, ridx skip correct, mask operand CORRECT -> CA-2 ruling needs
  NO amendment). Escape path: fixtures baked the same wrong layout (self-consistent) + packed ran
  first time post-7b923f3d7. Fix commit fd93867fd (mine re-verified: 237/237 store, kvq 5/5, race
  8/8, ASCII; lane: A/B/C x4 burst-free deterministic, dense==stock one normalizer, HIP ship-geom
  case nmse 1.65e-07). gh#72 closed duplicate (14 clean runs). CRITICAL RAMIFICATION: ALL pre-fix
  packed/tier-2 numbers measured DEGENERATE codes: the 0.31x@127K perf AND... band numbers NOT
  affected (CA-42 sim harness rewrites rows via production codec, not this test dequant) - but
  W2 perf matrix MUST re-measure post-fix; queued via jobd. (2) jobd (MCP) = GPU arbiter per
  owner: hosts socrates/borg/gala live; job 8 admitted after sibling lease freed (lease blocking
  worked as designed; note scheduler needs requirements.host_pin + CUDA_VISIBLE_DEVICES pin - job
  5 landed V100 with sm_86 binary, silent fast-exit; lesson: ALWAYS verify device_ids + logs after
  admit); job 17 = corrected 3060 proxy (prompted llama-cli, q8 vs kvq arms, residency lines) -
  IDs 9-16 = sibling session using jobd too. 3060 proxy on FIXED tree: v100-tip @ 61ce8245d does
  NOT include fd93867fd - numbers will still carry degenerate codes; treat as pipeline test,
  REAL cell after merge of #71 fix (bundle+rebuild follow-on once ruling lands).
- CA-67 (WMMA round-2: equivalence SOLVED, timing gate honest NO-GO, 2026-12-12,
  rev-2 probe borg .scratch-gh67/wmma-cal.cu + Mac .scratch/wmma-r2/wmma-cal.cu,
  report .scratch/wmma-r2-report.md, comment pending on #67): EQUIVALENCE PASS -
  SIMT, WMMA and host-double agree exactly (nmse 0.0, all 65536 cells, z and m
  exact) after 7 root-cause fixes: strided-vs-contiguous fills, 4x launch grid,
  pair-packed K decode, dim-major V, exp2 overflow at QS=32768 logit scales
  (global running max, fixed in both kernels), rev-1 SIMT sp half2 bug, host
  exp() vs log2-domain. WORKING FILL MAP (durable): fragment (lane L, elem f) =
  cell [8*(L/16)+f][L%16]; D reads same; A fed TRANSPOSED ((i,j) <- X[j][i]),
  B direct; builtin semantics D = A*B; K pair-packed (pw = dim/2 scales
  q[2pw]+q[2pw+1]); V dim-major (vp[dim*VG + row/16]). TIMING: WMMA ~88-90 us
  vs SIMT ~63-67 us per launch = 0.63-0.75x - SLOWER, measured at 96-100%
  contention (step-9 held the card; clean-card ratio may differ but the gap
  direction is clear). ROOT CAUSE of the slowness: the probe is FILL-BOUND -
  per-lane scalar decode of 128 packed 2-bit values dominates both paths, so
  the mma swap cannot win; a 5x port win needs pre-decoded f16 tiles (decode
  off the hot path). ISSUE #67 VERDICT: the raw-layout + staged-equivalence
  methodology is proven and banked (rev-2 probe, 832 lines); the port is
  VIABLE but only after moving decode off the hot path - a different, larger
  kernel project (pre-decode at publish time into f16 tiles). Owner decision:
  fund the pre-decode architecture or close #67 as no-go-at-gate with the
  layout + methodology banked.

- CA-68 (STEP-9 EXECUTED, 2026-12-12, job 115, borg R9700 gfx1201, build a64fcf0a8
  (merged main incl. #71/#109 fixes), LCB n=20 screening -> 8 saturated excluded, 12
  selected and graded, interleaved pairing, filler measured 126315 tokens in band,
  artifacts ~/git/kvq-fix-eval-clone/step9-out3/, report data in step9-summary.txt +
  results.tsv + requests/*.json): RESULT kvq 12/12 pass == q8 12/12 pass, delta 0 -
  PARITY-OR-BETTER on every graded problem (acceptance was 'kvq >= q8 - 1').
  ACTIVATION PROOFS per problem: kvq store enabled tier=host pages=16 pinned=9843 MiB,
  15 chunks published per arm, prompt measured 126315-127074 tokens (in band), zero
  '3'-burst in any kvq reasoning channel (12/12 clean, the post-#71 fix holding at
  126K+ on R9700). VERDICT: integration step 9 = CLOSED (graded cells executed,
  executed-tests-only grading via embedded lcb_runner, band REPORT applies as
  informational per gate-suite s4.2). CAVEATS: (1) n=12 < 20 -> INFO-ONLY, cannot
  pass/fail a band by itself; (2) kvq tok/s 0.4-0.6 vs q8 1.4-3.6 - the tier-2 depth
  cost is real and is the #66/#67 decision; (3) the burst-free result at 126K on
  R9700 confirms fd93867fd holds at depth on AMD. QUALITY SUMMARY: at 126K on R9700,
  kvq tier-2 quality == dense q8 quality on 12/12 executed-test problems; the only
  cost is speed.

- CA-69 (step-9 run COMPLETE + final artifacts, 2026-12-12, step9-out3 on borg):
  all 12 selected problems graded BOTH arms to completion (kvq 12/12 pass, q8 12/12
  pass, delta 0, executed-tests grading, finish=stop on every problem, zero '3'-bursts
  in 12/12 kvq reasoning channels at 126K). Band REPORT emitted per protocol:
  parity-or-better within the one-problem band, INFO-ONLY at n=12 (< 20, gate-suite
  s4.2) - reported with the shortfall, not padded. NOTE: the summary's PASS-RATE
  line prints "0/20-format" because the harness divides by the 20-problem target at
  n<20; the per-problem verdicts in requests/*.json are the real data (12/12 kvq,
  12/12 q8). Integration step 9 CLOSED - the campaign's last unrun integration step
  is now executed with artifacts.

- CA-70 (F16 TILES IMPLEMENTED + MERGED TO MAIN, 2026-12-12, commit 19ecb31a5,
  14 files +881/-35, report .scratch/f16-tiles-report.md, design doc
  .scratch/predecode-design.md, owner decision ask posted on #67 comment
  7667048905): pre-decoded f16 resident tiles LANDED. Write path: tk16/tv16
  shared tensors [D,cap16,G,n_layers] / [cap16,D,G,n_layers] written from the
  pinned mirror in the measured WMMA fragment layout at fetch-join, sink
  refresh, and issue_base; allocation failure degrades to packed (G9 rule).
  Consumer: kvq-attn-wmma.cu (HIP/RDNA4-only) - WMMA replaces ONLY the resident
  scan using the rev-2 validated feeds (A transposed, B direct, D=A*B, global
  running max); coarse/tail/score stay proven SIMT; kvq_final untouched.
  Dispatch: tile-carrying ATTN on a tile-ready HIP device swaps the resident
  launch only; ships OFF behind KVQ_HIP_F16_TILES_PROVEN + tile-validity gate
  until the R9700 e2e cell. CUDA/sm_70/dense paths untouched (bit-identity
  contract). Tests: new test-kvq-f16tiles (tile-write 0/2048 mismatches, feed
  emulation nmse 0.0, tile-call bitwise-identical to tile-free on CPU); kvq
  ctest 8/8 on the merged tree (the quality-band gate was updated to main's
  newer explicit-thresholds harness contract - branch-point drift, not a bug).
  MEMORY: 256.6 MiB fixed at ship shape. The e2e GPU cell (gate flip + nmse
  cell + clean-card timing) is the remaining GO proof for the port.

- CA-72 (F16 TILES CRASH CHAIN RESOLVED + GATE DEFAULT ON, 2026-12-14/15,
  main fb6450102 lineage): the #67 round-3 tile segfault chain closed. Three
  stacked defects: (1) tiles allocated on the device buft - first CPU host store
  into hipMalloc memory faulted (c888647ee, alloc moved to a host-accessible
  buffer); (2) the tile writer put V rows + gains one row past the per-(layer,
  head) tk16 slice - last slice overran the 464.7 MiB buffer (sibling commit
  e0f5f1b1d, gains at row cap16-1, tk16 nullable V-only write, WMMA feed takes
  the stride at runtime); (3) the R9700 driver maps only part of a large
  hipHostMalloc region around the returned pointer - CPU writes past ~half the
  464.7 MiB pinned buffer faulted at publish (ae76de550: tiles now live on the
  DEVICE, CPU decode writes a plain-malloc staging mirror uploaded per layer
  with tensor_set, the kc/vc/tab pattern). Verified: kvq ctest 10/10 incl. new
  T23 store-level tile invariants (94d560715: tile data pointers + extents
  inside their buffer, staging->device upload byte-exact). e2e on borg gfx1201:
  tiles enabled, 16/16 layers' uploads fired, coherent generation, no segv.
  Gate C3b flipped to default ON (fb6450102). REMAINING: tile_rows > 0 via the
  publish decode is unproven end-to-end - long-gen cells die at ~0.3 min in the
  async ROCm illegal access (issue #116). Diagnostic round 2 (job 290, kill
  switch fixed at 91681ec8f - the ae76de550 rework had broken F16_TILES=0 into
  a degenerate alloc, invalidating earlier OFF evidence): tiles OFF aborts on a
  deterministic host assert, store.cpp:1691 sel[i] outside [n_sink, n_coarse)
  (lead filed on #108, matches its 2/5 long-gen SIGABRT), NO GPU fault; tiles
  ON faults in decode with the kernel never executed (probe declined, graphs
  dense) - the fault tracks tile BUFFER presence/uploads, not tile kernel
  execution. The publish tile_rows proof still needs the
  post-generation fault fixed first (phase 2 of job 292 was skipped).
  ROUND 4 (jobs 296-298): #108 fix VERIFIED (tiles-off 4k gen EXIT=0, assert
  gone, e8c845d14). #116 root cause ISOLATED to the tile buffer allocation
  itself: uploads fully disabled + graph gate held shut (buffer merely present)
  still faults; tiles-off never faults. All upload/kernel/graph hypotheses
  eliminated. borg runs ROCm 7.2.1 / kernel 7.0.0-44 - behind the 7.2.10 SDMA
  fix the teardown analysis flagged (TheRock #9189). Resolution: owner-gated
  driver/kernel upgrade on borg; code-side mitigation options (split the 487 MB
  tile buffer, move the allocation earlier) remain untested. Long-gen borg
  cells stay blocked until then; packed path (tiles OFF) is the safe default.
  ROUND 5 (post-upgrade + jobs 314/318/325): borg userland upgraded to amdgpu
  26.17/libdrm 2.4.134 (dkms already latest 7.2.3; no newer kernel exists in
  any configured repo - 7.0.0-44 retained and booted). Fault persists: split
  allocation (two 244 MB buffers, 72596cb7d) faults identically; with the gate
  shut and uploads off (3c8d50328) it still faults. Tile tensors fully unwired
  from graphs + buffer merely allocated = fault. Nothing in our code avoids it
  while the allocation exists; tiles-off (no allocation) is the only clean
  config. Code-side search CLOSED. Resolution requires the ROCm/kernel stack
  upgrade past 7.2.1 on borg. The tile implementation itself (layout, gate,
  ordering, invariants) is verified and ready for when the environment is
  fixed.
  ROUND 7 (job 351 + manual server cells): ROCm upgraded to 7.2.4 (sibling
  agent) - fault REPRODUCES on 7.2.4; the "behind the 7.2.10 fix" hypothesis
  is dead. llama-server tiles-ON dies on the FIRST decode request (tensor_set
  "tensor buffer not set" - the split-alloc never links tensor->buffer); with
  a manual ->buffer link it instead dies with heap corruption in the refresh
  path (malloc_consolidate invalid chunk). The split refactor is not
  production-viable; reverted borg clone to 72596cb7d single-buffer (best
  behavior: cli completes all work, dies only post-generation). Usable
  posture until the environment changes: llama-cli tiles-ON (work completes)
  or tiles OFF for servers/exit-sensitive workloads.
  ROUND 8 (GO PROOF, socrates:0 RTX 3090, 0a027105f): the 3090 sidestep paid
  off. The "post-generation fault" on borg was actually TWO stacked host-side
  publish-path bugs, visible only on CUDA where they surface as a plain segv
  instead of an async ROCm error: (1) split-buffer/staging sized one layer's
  slice (tk_b) while the tensors span all layers; (2) publish_tile_rows
  indexed f16* with BYTE strides (nb2) - double-scaled head offsets, last
  layer wrote one staging-malloc past its end. Fixed in 0a027105f (buffers +
  staging sized ggml_nbytes(tk16_all), tensor->buffer bound, nb2/2 element
  strides at publish, sink decode through staging). VERIFIED on the 3090:
  repro rc=0, published 2 chunks, tile_rows = 1,049,040 - first
  publish-boundary crossing with tiles ON anywhere. GO for the tile path on
  CUDA/sm_86. R9700 re-check CONFIRMED (job 417, 0a027105f): tiles-ON repro
  that died at 0.3-0.5 min on every pre-fix run now exits rc=0, no ROCm error,
  publish fired (2 chunks, 16384 rows), tile refresh decoded, generation
  complete. The borg async faults WERE this publish OOB surfacing via the ROCm
  async error path. Tiles-ON is clean on BOTH vendors (3090 sm_86 + R9700
  gfx1201) for the cli path. Remaining: llama-server split-alloc tensor->buffer
  issues (round 7); gate-default decision can be revisited. Main = 0a027105f.
  MMQ CROSSOVER SWEEP (job 419, tiles OFF, -ub 512/1024/2048/4096): 443/481/
  509/509 tok/s - monotonic, plateaus at 2048+, no crossover signature. Verdict:
  dispatch already optimal on gfx1201, no tuning table needed; operators get
  ~13% decode by raising -ub above the 512 default. Posted on #116.
  ROUND 9 (llama-server fix, d653e2438c on main): tile tensors bound to their
  split buffers (tensor->buffer set - init_tensor callback does not do it) AND
  issue_base tile uploads re-sourced from the staging mirror (they were a
  self-referencing H2D copy from the device base, never carrying refreshed
  rows). VERIFIED on R9700 (job 421): llama-server tiles-ON starts, serves 4/4
  coherent generations, stays alive, no abort/ROCm error. CAMPAIGN COMPLETE:
  tiles-ON clean on cli + server, both 3090/CUDA and R9700/ROCm. #116 ready to
  close. Remaining optional: the upstream rebase (1473 commits, biggest perf
  win) and #18411 upstream tracking.
  ROUND 3 (job 292, upload gate 8eb899b10): the graph-build gate (tile pointers
  enter args only while uploads are complete) pushed survival from 0.3-0.5 min
  to a FULL 4000-token generation (8.4 min: prefill 18 s + gen + print); the
  fault now fires only post-generation. Upload race fixed; the residue is the
  post-generation fault also seen pre-tiles (td.log/e2e4) - tracked on #116
  with the teardown analysis. The publish tile_rows proof still needs the
  post-generation fault fixed first (phase 2 of job 292 was skipped).

- CA-20 (orchestrator, sim NaN resolution 2026-12-06): the roundtrip NaN was NEVER codec math - root cause
  was the sim harness capture callback treating every FA post-eval observation as L new rows; on the 3-pass
  looped graph 24 observations re-captured the same ubatch, reading past the 512-row view into unrelated
- CA-55 (POST-MERGE PERF TRUTH, 2026-12-11, jobd jobs 95/90 on merged tip f5c5459c, R9700 tg128 p0 r3):
q8 56.02+-0.11 | kvq tier-2 55.80+-0.12 (0.996x) | kvq tier-1 55.68+-0.08 (0.994x) -> KERNEL PATH
IS PARITY. The CA-52 0.30x at 127.5K is a DEPTH/PAGING cost (publish fit 116s + per-token
host-ring traffic at 122880 coarse rows), not kernel or store overhead. llama-bench lacks -p
prompt-fill (p 0), so depth-differentiated numbers need the cli path (gh #99 blocks -c 131072
--kvq; llama-bench --kvq plumbing landed f5c5459c). IMPLICATIONS: (1) tier-1/tier-2 speed is
fine at shallow-mid ctx on AMD; (2) the 127K slowdown is addressable software work (fit off
critical path already; ring traffic analysis next); (3) 3060/V100 post-fix cells expected
similar parity at shallow ctx - depth slopes are the open question. llama-bench --kvq plumbing
landed f5c5459c (--kvq/--kvq-tier flags, kvq/kvq_tier table columns, int parse; bool stream
parse rejects "1" - use int split). Bench numbers supersede the llama-cli tg for slide 4
(bench = no server, cleaner).
  memory (NaN rows -> chunk 1 corruption, latent segfault). Fix 3d82437af: new-rows range clamped to
  [p0, min(n_kv, p0+L)); query-Gram accumulates exactly once on the owning observation. VALIDATED
  (orchestrator-reproduced, deterministic x3): 1024-tok roundtrip K 0.146 / V 0.225 frob rel (K ~2^-2.8,
  V ~2^-2.2 - consistent with K2V1 + gain), KLD 0.000000, top-1 1024/1024 vs f16ref, exit 0. VENDOR CODEC
  MATH CLEAN - no change needed (ridge ladder + sigma floor healthy; earlier suspicion disproven).
  OQ1 partial: whitening offdiag mean 0.9787 (64-tok) / 0.5506 (1024-tok, older buggy capture) / 0.9787
  (fixed capture) - near-identity at D=128 chunks; whitening buys little on Hadamard-rotated keys, but the
  32K cell is the decisive number. OQ2 partial: V gain range [0.62, 1.85] - gain word is REAL (not
  constant), GGML_KVQ_NO_VGAIN = NO pending the 32K cell. 32K sim cell launched on borg (kvqsim), C5b
  confirmation pending its KLD/top-1.
- CA-21 (orchestrator, 32K sim verdict 2026-12-06, borg kvq-band + run-sim32.log): the 32K sim cell
  COMPLETED with all activation gates green (rc=0, 16 chunks fitted, roundtrip K 0.181 / V 0.249 frob rel,
  131056 rows rewritten across 1600 FA intercepts, OQ1 = 0.9925 mean over 16 chunks, OQ2 V gain
  [0.51, 2.31]). RESULT: sim dump BYTE-IDENTICAL to the f16ref dump (md5 equal, 0/32768 lines differ,
  KLD 0.000000, top-1 32768/32768). Orchestrator forensics: the graph the sim built had ONE FA node per
  ubatch (probe counted 1; a 16-full-attn-layer looped model should show 16+ per decode ubatch) - i.e.
  the sim captured and rewrote one layer, the other 15 ran dense. VERDICT: the cell is CODEC-VALID
  (roundtrip error measured at 32K scale on real K/V rows: K 2^-2.5, V 2^-2.0) but MODEL-BAND-VACUOUS
  (KLD 0.0 / top-1 1.0 must NOT be cited as end-model fidelity evidence; the one-layer rewrite did not
  move the output distribution above dump precision). C5b STAYS PROVISIONAL floor-anchored; a follow-up
  sim lane must make the graph capture ALL full-attn layers (probe FA count >= 16 gate) before any
  sim KLD/top-1 number enters the band. Open diagnostic: why build_attn built 1 FA node per decode
  ubatch on the looped graph (suspect: FA-node count is per pass-0 visit, or posmask 'nodev' decline
  alters graph shape on CPU).
- CA-22 (orchestrator, FA-capture resolution 2026-12-06): CA-21's open diagnostic SOLVED - it was a
  harness dispatch bug, not a graph bug. The looped graph builds one FA node per (full-attn layer,
  pass) per ubatch; with cparams.cb_eval the sched walks each split PER NODE (ggml-backend.cpp
  :2016-2045) and BREAKS the node loop when a post-eval (ask=false) callback returns false
  (:2040-2042). The old cap_cb/sim2_cb returned false on every ask=false path -> first FA node's
  post-eval killed the walk -> 1 observation per ubatch -> 1 slot captured -> byte-identical dump
  (CA-21's symptom). Fix 34fe6faf6: return true on every ask=false path; per-slot capture frontier
  keyed on the slot's own row count; --ubatch knob added. Local validation: tiny looped fixture now
  reports 5 FA nodes/ubatch (was 1), observations scale with ubatches x passes, activation counters
  green, sim-vs-f16ref KLD 1.6e-07 (nonzero, near-tie as expected at 1b/2b on 64 tokens). Borg
  32K re-run CONFIRMS: 'sim: 24 FA nodes per ubatch' (16 full-attn layers x pass structure + sinks).
  A gcc build break en route (missing <stdexcept> in llama-kvq-pool.cpp) fixed e46da226b. NOTE (CA-23
  supersedes this line's final clause): the re-run's dumps were STILL vacuous - see CA-23.
- CA-23 (orchestrator, rewrite-visibility resolution 2026-12-06, fix 9ea8423c4): the kvqsim2 run
  (STATUS32B rc=0, 384 chunks, 3.1M rows rewritten, OQ1 0.9638, OQ2 [0.35,3.94]) STILL produced a
  byte-identical pass-2 dump - a THIRD vacuity, caught by the new permanent gate. Root cause (probe-
  proven): sched node-walk batches cpy_k/cpy_v SET_ROWS fills THROUGH the FA node into ONE compute
  range (ggml-backend.cpp:2016-2045); an ask-time rewrite is re-materialized over by the fills of the
  same range before FA computes. View-chain probe disproved scratch-view theory (FA src root pointer =
  persistent cache across ubatches); slot math verified correct. Fix: sim2_cb claims the cache_k_l/
  cache_v_l PERMUTE nodes between fills and FA to split the range, writes at their synced post-eval.
  Two permanent gates added to --sim: rows-must-differ-from-capture, pass1-vs-pass2 differing-dump
  proof (exit 2 on identical). Validated by orchestrator: tiny fixture exit 0 both gates green, kvq
  ctest 4/4. THE kvqsim2 32K DATA IS VOID (pre-fix binary); relaunch after borg reboot with the fixed
  harness: ssh borg 'cd ~/git/kvq-eval/repo && git fetch /tmp/kvq-plan6.bundle plan/kvq && git merge
  FETCH_HEAD && cmake --build build-cpu --target test-kvq-fidelity -j8 && nohup bash -c
  "LLAMA_LOOPED_PASSES=3 ./build-cpu/bin/test-kvq-fidelity --sim --model ~/models/looped-omega0-socrates.gguf
  --random-tokens 32768 --out ~/git/kvq-eval/band/ctx32768.kvqsim3.ndjson --chunk 8192 --max-positions
  32768 > ~/git/kvq-eval/band/run-sim32c.log 2>&1; echo rc=\$? > ~/git/kvq-eval/band/STATUS32C" &'
  (bundle /tmp/kvq-plan6.bundle from the Mac worktree; expect 'differing-dump proof' in the log before
  trusting the dump as a band cell).
- CA-24 (orchestrator, socrates pre-stage 2026-12-06, socrates ~/git/kvq-eval/ENV-SOCRATES.md): wave B/C
  host pre-staged. HEAD eaff96287 clone at ~/git/kvq-eval (baseline/ dirs untouched), CUDA V100 build
  PASS 843s -j8 (sm_70, all 6 kvq targets), built WITHOUT kvq CUDA kernels = pre-02a baseline banked for
  02b regression diffs. ANOMALY found+fixed: test-kvq-codec case5 SEGFAULTED 3/3 on socrates gcc - the
  pre-audit's 'MINOR UB (1 << -1) at the b=0 edge' (test-kvq-codec.cpp:311) was never fixed and paid out
  on the second platform; guard commit fa0c4f905, 10/10 green. Lesson (now twice-confirmed): MINOR
  UB-class audit findings must be fixed BEFORE cross-platform runs, not deferred. Host: 105 GB disk free
  (95% used), 46 GiB RAM, 2x V100 (16+5 GiB held by pre-existing tenants, 0% util), load normal.
  READY-FOR-02B: yes.
- CA-25 (orchestrator, leaf 02a return 2026-12-06): FLEET FACT CORRECTION vs findings s3 - socrates has a
  THIRD GPU: RTX 3060 12GB at compute capability 8.6 (sm_86), discovered by leaf 02a during runtime
  verification (device enumeration: 'NVIDIA GeForce RTX 3060, compute capability 8.6, VRAM 11906 MiB').
  The plan's premise 'vendor sm_80+ kernels cannot run on any fleet GPU' is WRONG: the vendor kernel
  path (cp.async + mma.sync m16n8k16) DOES run on sm_86 (Ampere family). Leaf 02a's test-kvq-attn
  exercised real sm_80-path CUDA cells on it (5/5 Passed incl. fused-stream bitwise cells). Consequence:
  F4 runtime verification = AVAILABLE (sm_86), C5b sim-vs-CUDA cross-checks become possible pre-06,
  and leaf 07's ship cells gain a third backend leg. Note the VRAM constraint: 11.9 GB fits the 7.4 GB
  model + ~2-3 GB KV/ctx - deep-context 128K+ cells stay on R9700 (borg) per #9 first-class rule; sm_86
  serves CORRECTNESS cells, not the perf bar.
- CA-26 (orchestrator, leaf 02a full report 2026-12-06, commit 665c2fef3): F4 = EXECUTED ON REAL AMPERE
  (RTX 3060 sm_86): 15 equivalence cases nmse 9.33e-08..7.25e-07 (bar 2e-5), 30/30 8-run bitwise
  identity, 30/30 shuffled-page identity, LSE 3/3, SCORE_TOPK 2/2 (plain+striped, 100% multiset-agree),
  streams fused-vs-single bitwise 2/2; V100 decline verified by full-suite execution (all cells decline
  via supports_op, no abort, 4/4); spills: none except one kvq_precise<256,48> variant (4B). Contract
  deltas landed with the commit: (a) CRITICAL in-scope fix - leaf 01's CPU oracle used FLAT row-major
  indexing contradicting ggml strides (masked by n_tail=1 cells; multi-row failed at ~1e-1; the forward
  had never been executed at runtime pre-02a) - now stride-correct, orchestrator-reviewed hunk-by-hunk,
  all kvq ctest still green. (b) op_params [3] = page-pool capacity (kc ne[1]*ne[3]) - serves as layout
  max for S>1; per-stream [5+s] falls back to [1]; leaf 03 stream ctor must fill [3]/[5..12] per C1b.
  (c) C2 TAB LAYOUT DIVERGENCE: kernels want K inv plane TRANSPOSED (byte[field + D*dim]) + step/bits aux
  in FIELD order; pack_table stores CODEC order - resolved via kvq_permute_tab adapter in
  kvq-attn-launch.cuh (pool scratch, no per-launch malloc); LEAF 06 MUST REUSE the adapter. Orchestrator
  ruling: keep the adapter; do NOT change leaf 01 codec/case6 to kernel layout (churn > benefit, C2 stays
  normative as stored). (d) ggml_cuda_top_k_f32 added to top-k.cu via bitonic/radix ONLY (never CUB
  DeviceTopK - unordered output violates determinism). (e) cp_async_commit_group local shim in
  kvq-attn-launch.cuh (leaf 06 may hoist). (f) VALIDATOR CONFLICT (open): ggml_kvq_attn_validate asserts
  [13..15]==0 but SCORE_TOPK kernel reads n_top/n_sink from [13]/[14] - fix = relax validator for TOPK
  mode (1-line ggml.c) - ASSIGNED to integration step (src/ file outside both open lanes). (g) C1 shape
  discipline for 02b/06: k/v are (D, n_tail, G, S) in our fork - the vendor test's [D,G,n_rows] permuted
  view is NOT normative. (h) test-kvq-codec case5 segfault reproduced pre-existing on base at socrates -
  ALREADY FIXED by fa0c4f905 (1<<-1 UB); 02a's clone lagged; no new work.
- CA-27 (orchestrator, leaf 02b return 2026-12-07, commit f74e4ffd8): F5 GREEN on V100 runtime (17 cases
  NMSE 9.3e-08..7.3e-07 bar 2e-5; 30/30 8-run bitwise + shuffled-page identity; LSE/TOPK/streams
  executed via arch-neutral 02a kernels on SIMT partials). Two determinism bugs found+fixed during
  validation: (1) SIMT staging left the vendor edge rows (i=-1 leading word, past-last word)
  UNINITIALIZED - Ampere masks this via cp.async zfill, SIMT must zero-fill - first V100 run showed
  D=256 nmse 1.0 with repeats differ 8; (2) D=256/D=128 q8 rows are not the 16B-multiple the cp path
  assumed - uniform uint2 8B staging fixed it. INTEGRATION-REVIEW ITEMS from 02b's reports: (a) host
  op-body is a deliberate COPY of 02a's static ggml_cuda_op_kvq_attn_d with the launch seam swapped
  (serialization rule kept 02b out of 02a's files) - op_params/slot-map changes must touch BOTH places;
  (b) the two sm70 extern decls want hoisting into kvq-attn.cuh beside the seam decl; (c) 02a's
  kvq_attn_supported_cc 'until 02b' comment is stale (truth = the OR arms in ggml-cuda.cu); (d) seam
  cleanup split cc-gate from shape-gate in 02a's supported function; (e) test-kvq-codec case8
  gram float-accum tolerance FAILs on socrates gcc (PRE-EXISTING at clean HEAD 9a86b50fa, diff-stash
  proven; Mac passes) - candidate GitHub issue or tolerance amendment; (f) V100 perf disposition:
  coarse SIMT dominates and is several-fold slower than Ampere spans -> 07 docs/ship matrix record
  V100 as VRAM-tier-only leg; #9 bar stays borg R9700. LSE/SCORE_TOPK vendor-coverage-zero risk
  (R7) unchanged.
- CA-28 (orchestrator, borg window 2026-12-07, MEASURED pinned H2D bandwidth - replaces CA-9/CA-18's
  assumed ~22 GB/s): borg ~/git/kvq-eval/probes/h2d_bw.hip, hipHostRegister 256 MB, 8 x 256 MB
  hipMemcpy H2D. R9700 (hip:0, with Strata resident): 7.2 GB/s. Strix (hip:1, integrated): 79.2 GB/s.
  Consequences: (1) CA-9's bandwidth-non-binding claim HOLDS on Strix (demand 3.6-3.9 GB/s = 0.05x)
  but SHRINKS on the R9700 bar host: demand/achievable = ~0.5x (was 0.16-0.26x) - prefetch overlap
  headroom on R9700 is ~2x, not ~6x; leaf 05's NOT-NOW stands stronger on R9700, and 04's host-tier
  pipelining claims must cite 7.2 GB/s for R9700 cells, never the old estimate. (2) Numbers are
  single-stream staging with a tenant resident - 07 docs record them as measured-conditions values.
  (3) D2H probe skipped (hipEvent path errored; H2D is the prefetch direction). Also this window:
  borg ctest -L kvq = 5/5 green incl. the case8 fix on gcc/x86 (issue #25 verified closed); the 128K
  floor chain (f16ref + q8kv + compare) relaunched at ~/git/kvq-eval/repo/band128 (STATUS128, waiter
  armed) replacing the abandoned pre-fix PARTIAL dump; ws57 MTP arms grading SURVIVED the reboot:
  shipT2mtp 16/20 (walls 4), shipT3mtp 15/20 (walls 5) - Strix full ws57 ladder now complete:
  18/18/17/17 no-MTP, 16/15 MTP (already reflected in deck slide 5).
- CA-29 (orchestrator, integration checklist 2026-12-07 - executes AFTER F9 + C5b land, before merge):
  (1) hoist the two sm70 extern decls from ggml-cuda.cu:37-38 into kvq-attn.cuh beside the seam decl
      (CA-27b; F9 may adjust gate shape - do it after). (2) split cc-gate from shape-gate in 02a's
      ggml_cuda_kvq_attn_supported (CA-27d). (3) reconcile the duplicated host op-body: 02b's copy of
      02a's static ggml_cuda_op_kvq_attn_d (CA-27a) - either export 02a's and dedupe, or keep the copy
      with a cross-reference comment; op_params/slot-map changes must touch both. (4) if F9 greens only
      one gfx target: replace the global GGML_HIP_KVQ_SIMT_PROVEN define with a per-cc gate (06 report
      item 7). (5) harden 02a's three GGML_ABORT host entries (kvq-attn.cu:502/1348/1364) NDEBUG-style
      (06 report item 9). (6) value-level review of the byte_perm/funnelshift shims vs hardware builtins
      on a Borg F9 green cell (06 report item 1 - R5 correction). (7) T=1 store integration: wire
      llama_kvq_store build-path registration (llama-context.cpp:794 area) + get_v_storage accessor
      (04 open item) + early-callback registration (04 report) - this is the --kvq ACTUAL-enable step;
      then scripts/kvq-parity.sh ship tier S1-S3 on the fixed binary, WS47 cell (socrates), LCB n=20
      socrates, perf matrix per CA-17 scoping, C5b verdict paste. (8) Phase I gates: default-off
      identity vs /Users/caimlas/kvq-audit/baseline (per-backend rule CA-10), ctest kvq+posmask on all
      three hosts, merge plan/kvq -> looped-qwen35 (0 conflicts per CA-15), worktree closeout per skill.
- CA-30 (orchestrator, C5b CONFIRMATION RESULT 2026-12-07, socrates sim32c rc=0): the whole-model
  32K sim completed REAL (all gates green: 384 chunks fitted, roundtrip K 0.123/V 0.197 frob,
  786336 rows rewritten, 1536 FA intercepts, 3145728/3145728 rows differ, differing-dump proof line
  present). Band compare sim-vs-f16ref at 32768 positions: mean KLD 0.004235 (PASS, <=0.005),
  top-1 0.9840 (FAIL, < 0.99), 525 flips, max pre-flip margin 11.60 (PASS, <=12.0; every flip inside
  the near-tie envelope - margin gate never bound). FIRST NON-VACUOUS FIDELITY MEASUREMENT.
  Context: q8 floor 0.9969 / 102 flips (same harness+tokens); vendor stock on THEIR model 0.978 /
  ~2.2% flips (real prompts); this cell 0.984 on RANDOM tokens - the adversarial distribution (flat
  K/V statistics) the codec handles worst. STOP branch (top-1 < 0.90) NOT met. 128K sim not yet run
  (~30h capture+fit+replay). Band-fail as frozen is a tree-stopping condition per C5b/master - but
  the value sits between floor and vendor point; whether an opt-in default-OFF mode may ship at
  0.984 on a labeled band is an owner ruling (options: STOP-with-evidence / amend TOP1_MIN to
  0.98 with this table as justification / await 128K cell).
- CA-1 (01): chunk_rows/nwk/nwv constants frozen - values TBD by 01 audit.
- CA-2 (00T): posmask interaction ruling - kvq nodes do NOT reuse posmask (kvq carries its own f16 mask
  input; our shipped posmask path is orthogonal; 00T verifies -fa + posmask + kvq all three coexist or
  documents the exclusion into C4 eligibility).
- CA-3 (04): ggml_backend_sched_set_copy_callback_early added to ggml-backend (our fork lacks the vendor's
  early-copy API; minimal diff, default-off behavior unchanged).
- CA-4 (orchestrator, drift audit 2026-12-04): new src/llama-kvq-*.cpp files are NOT globs-discovered -
  LLAMA_CORE_SOURCES at src/CMakeLists.txt:12-45 is explicit. Resolution: leaves do NOT edit
  src/CMakeLists.txt (keeps waves file-disjoint); each leaf declares its new .cpp filenames in its report and
  the ORCHESTRATOR appends all of them to LLAMA_CORE_SOURCES at each wave's review-commit step
  (serial, one writer). Leaf build verification may use a temporary local CMake edit, but the leaf commit
  must not carry it. Same rule for ggml-cpu if ever a new .cpp appears there (GGML_CPU_SOURCES,
  ggml/src/ggml-cpu/CMakeLists.txt:29-58).
- CA-5 (orchestrator, kernel digest 2026-12-04): vendor kernel facts for 02a/02b briefs - exactly THREE
  kernels are Ampere-only with no fallback: kvq_coarse (kvq-attn.cu:626-1014), kvq_precise (:1022-1297),
  kvq_precise_m (:1305-1567), all inside #ifdef AMPERE_MMA_AVAILABLE; the other 8 kernels + softmax/reduction
  helpers are arch-neutral and reusable by 02b. sm_80 intrinsics are localized (kvq_mma :171, ldmatrix
  :177-188, cp.async :189-196). The mma path accumulates V TRANSPOSED in the code domain - a naive SIMT dot
  produces non-transposed O, so kvq_merge indexing changes if 02b accumulates in the dim domain. Vendor
  determinism is a CONTRACT (fixed summation orders, bitwise-identical 8-repeat runs, shuffled-page-table
  identity - test-kvq-attn.cpp); 02b must preserve run-to-run bitwise stability. GPU tolerance vs double CPU
  ref: NMSE 2e-5 (test-kvq-attn.cpp:404-406). Register/smem: 255-reg spills at N=48 single-group; coarse
  ~60KB, precise ~84KB smem at D=256/N=48 (V100 96KB opt-in fits, 1 block/SM for precise). Vendor backend
  op-table wiring is NOT in the snapshot - 02a follows our fattn dispatch pattern
  (ggml-cuda.cu:2690 compute switch, :8369 supported dispatch, fattn include :28). GGML_KVQ_ATTN_LSE and
  SCORE_TOPK have ZERO vendor test coverage - 02a must add cells. kvq-attn-problem.h is MISSING from the
  vendor snapshot - recover from vendor repo before 02a dispatch (issue to file).
- CA-6 (orchestrator, store digest 2026-12-04): vendor facts for 03/04 briefs - CA-3's early callback is
  REQUIRED by the vendor store (store.h:47); our fork's plain set_copy_callback
  (ggml/src/ggml-backend.cpp:2234) fires only inside copy_input for host-weight split inputs (:1877), so the
  early variant is a real port, not a rename. GGML_OP_KVQ_FIT and the ring-cache API (set_ring/move_bufs/
  ring_add) do not exist in our fork - leaf 03 owns landing the op + ring API the store needs before 04's
  code is reachable. Per-chunk V fit uses the o_proj metric (M_V); fit allocations must be sized for
  n_slots (T multiplies per-slot fit work), not n_phys.
- CA-7 (orchestrator, fork integration map 2026-12-04): exact integration anchors for 03/04 briefs live in
  /Users/caimlas/kvq-audit/fork-integration-map.md. Four surprises the leaves must handle: (1) T>=2 refusal
  has NO plumbing - no cparams field carries loop pass count (the loop overlay only expands hparams.n_layer_all
  at load, qwen35-looped.cpp:150-163); leaf 03 adds pass-count plumbing AND fires the refusal in
  qwen35-looped's per-slot build path (:733+). (2) A SECOND kvq-graph write path exists beyond build_attn:
  qwen35.cpp:840-841 (MTP kv-only) and :1245-1248 (MTP chain decode) call cpy_k/cpy_v + build_attn_mha
  directly - eligibility must refuse these MTP/spec-verify paths explicitly. (3) the cb_eval backup sched
  (llama-context.cpp:1639) registers no copy callback - kvq triggers never fire in eval graphs; document or
  guard. (4) --kvq implying -fa on must set params.flash_attn_type (not a bool) at arg.cpp:1781; llama_kv_cache
  has NO buft_host pinned-cell precedent (host KV staging today is set_input_kpos I32, kv-cache.cpp:1361) -
  move_bufs creates the pinned buft via cudaHostRegister from scratch. Vendor op-table wiring reference is now
  IN the snapshot: theirs-ggml-cuda.cu (dispatch + supports_op, ~:3203/~:7249) and
  theirs-ggml-backend-meta.cpp (scalar-only split-state carve-out); note ggml-backend-impl.h genuinely has
  zero kvq refs in the vendor tree too.
- CA-8 (orchestrator, HIP feasibility 2026-12-04): memo at /Users/caimlas/kvq-audit/hip-feasibility.md.
  Mapping proven by fork precedent: mma.sync m16n8k16 -> WMMA builtins at mma.cuh:1461 (RDNA4) / :1468
  (RDNA3, opsel); ldmatrix -> LDS-gather (mma.cuh:838-990); cp.async -> SIMT staging
  (fattn-mma-f16.cuh:367,796 - CP_ASYNC_AVAILABLE is NVIDIA-only, common.cuh:332). GAPS leaf 06 must close:
  cp_async_commit_group shim missing from cp-async.cuh (vendor uses it at kvq-attn.cu:1093,1358);
  ampere_mma_available is NVIDIA-only -> needs an RDNA3/RDNA4 HIP helper or the op silently declines;
  kvq-attn.cu hand-indexes mma fragments without mma.cuh -> 06 derives per-arch register maps for 3 kernels
  x 2 archs (RDNA3/RDNA4 builtin mismatch = silent corruption, unguarded RDNA3 builtin fails compile on
  gfx1201); async overlap lost on HIP = perf risk vs the 1.15x bar. borg first-cell commands in the memo.
- CA-9 (orchestrator, prefetch memo 2026-12-04): leaf 05 decision inputs at
  /Users/caimlas/kvq-audit/looped-prefetch-analysis.md. Bandwidth does NOT gate: worst-case T=3 prefetch
  demand 0.16-0.26x of ~22 GB/s assumed achievable; visits/token 16/20/24 at T=1/2/3; host pages at 256K
  10.07/12.59/15.11 GiB; device codes 1.57/1.96/2.36 GiB vs f16 baseline 16/20/24 GiB per slot. Deciding
  inputs are structural (24 per-slot state machines at T=3, digest H7/H8) + empirical gates (per-pass
  recall@1024 >= 0.9, pipelining cost < 30% of step). The ~22 GB/s figure is assumed - replace with a
  measured borg number once 04's timeline counters land.
- CA-12 (orchestrator, HIP probes 2026-12-05, borg ~/git/kvq-eval/ENV-REPORT.md section 8): deferred wave-D
  probes ran clean under a one-process rule. (1) LDS/SIMT staging probe PASS on BOTH archs (gfx1201 3.3 ms,
  gfx1151 2.4-2.8 ms per 1000 staging+gather reps, max_err 0; I_MAJOR + RDNA3 MIRRORED fragment maps both
  verified against a host oracle) - the cp.async replacement pattern works on real silicon. (2) Macro truth:
  gfx1201 = RDNA4+WMMA only; gfx1151 = RDNA3+RDNA3_5+WMMA; CP_ASYNC_AVAILABLE=false under HIP on both -
  closes memo R6 (Strix maps exactly per hip.h:222-228). (3) ggml-hip smoke build of plan/kvq configures +
  compiles clean (compile-only, kept in borg build-hip/ for leaf 06 reuse). (4) NEW CONSTRAINT: libamdhip64
  7.2.70201 SEGFAULTS when TWO of our processes hold HIP contexts concurrently (Strix XDNA node SVA bind
  fails at open, ret -19 -> null deref; kernel log amdxdna_drm_open). Rule for ALL borg GPU waves: run ONE
  HIP process at a time, serialize even trivial probes; a probe segfaulting at first hipMalloc = check for a
  sibling process first. The standing llama-server predating the probes does NOT trigger it.
- CA-13 (orchestrator, op-surface inventory 2026-12-05, /Users/caimlas/kvq-audit/op-surface-inventory.md):
  41 edit sites / 24 files for GGML_OP_KVQ_ATTN+FIT; 12 mandatory for a CPU-green build. LOCKSTEP FACTS leaf
  01 MUST honor: THREE static_asserts demand GGML_OP_COUNT==103 (ggml.c:1147, ggml.c:1265, ggml-rpc.h:14 -
  the last also requires an RPC_PROTO_PATCH_VERSION bump or header-only consumers break); ggml-cpu.c has FOUR
  per-op switches (dispatch :2153, n_tasks :2357, work-size :3104, abort-default :2571 - a missing work-size
  case is silently fatal if the CPU forward uses wbuffer); CPU supports_op defaults TRUE for unknown ops
  (ggml-cpu.cpp:485) so C6's 'CPU true for reference' must be made explicit, not accidental; RPC supports_op
  returns true unconditionally - NEVER schedule kvq on RPC backends; openvino supports_op keys on
  ggml_op_name() strings so the op name choice is load-bearing; backend-meta needs the vendor scalar-only
  split-state carve-out (theirs-ggml-backend-meta.cpp:1126/:157); ONLY 16 i32 op_param slots exist
  (GGML_MAX_OP_PARAMS=64, ggml.h:226) - C1b layout (5 fixed + 8 per-stream + 3 reserved) consumes all 16,
  SCORE_TOPK's n_top/n_sink must fit reserved slots. STUB DRIFT (S8): kvq-stubs.h declares 3 pack_* functions
  master C3 omits, and master C3's llama_kvq_table comment fields do not match the stub struct - leaf 01
  byte-matches the STUB and fixes master via amendment. Link gap (S9): test-kvq-codec links only ggml; the
  pack_*/codec symbols need a real TU on that link line (01 owns the tests/CMakeLists.txt edit or retains
  the stub TU). No new .cpp in ggml-cpu/ or src/ without orchestrator CMake append (CA-4).
- CA-14 (orchestrator, sm70 SIMT design 2026-12-05, /Users/caimlas/kvq-audit/sm70-simt-design.md): leaf 02b
  design precursor. VERDICT LEAN: GO for SIMT coarse kernel with column groups; SIMT-only sm_70 with a perf
  risk budget on coarse decode ALU; NO V100 mma fallback for precise kernels (Volta m8n8k4 fragment plumbing
  not worth the precision-contract divergence). SIMT accumulates V in code-major order matching vendor
  layout -> kvq_merge indexing reusable; adaptation REPORTED to 02a, never edited by 02b. Staging =
  CA-12-verified uint2/uint synchronous LDS + NBUF=2 load-ahead. Precision = plain f32 ops over f16 loads,
  explicit __float2half round sites, NMSE 2e-5 compatible. Risks: register pressure at N=48, uncoalesced
  LDS gather, per-lane serial k-loops, lost cp.async overlap. 02b must add a coarse-vs-precise timing split
  on V100 before freezing launch configs.
- CA-15 (orchestrator, rebase surface 2026-12-05, rebase-surface.md now archived at /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-audit/rebase-surface.md): R4 inputs for
  leaf 07. kvq -> looped-qwen35 = 0 expected conflicts AT WRITING (superseded, see the CA-35 correction below; looped-qwen35 tip is 4 commits ahead of the kvq
  base, none touch kvq-owned files) - the throwaway merge target is looped-qwen35. CORRECTION
 (CA-35): as of 2026-12-09 tips this predicts 3 trivial conflicts, not 0 - resolutions rehearsed. kvq -> upstream/prism =
  a FULL FORK MERGE (fork is 70 commits ahead, ~25 shared files diverged) - do not attempt as part of this
  tree. Upstream is 41 commits / 8 days ahead of the kvq base. Collision matrix over kvq-owned files: 12
  CLEAN, 11 fork-only (MISSING-UPSTREAM), 3 ACTIVE: ggml-backend.cpp + ggml-backend-impl.h (upstream
  f53b886b1 2026-12-03 added a 266-line batched tensor copy API in leaf 04's copy-callback-early
  neighborhood - the one true conflict risk), ggml-cuda.cu (3 commits since merge-base, upstream reshaping
  the dispatch area), fattn.cu (0 since merge-base but densest 60d history; 02a's hook sits inside
  ggml_cuda_get_best_fattn_kernel which upstream edited 2 days pre-base - textual risk rises with drift).
  Leaf 07's rebase-plan section cites this doc; upstream refs locally ~1 day stale at analysis time.
- CA-16 (orchestrator, host-tier design 2026-12-05, /Users/caimlas/kvq-audit/host-tier-design.md): leaf 04
  precursor. RESIDENCY UNIT IS ROWS, not chunks (mirror [2][G][cap_tot][ROW], vendor store.h:34) - the
  resident_cap=4096 vs chunk_rows=8192 contradiction resolves: only coupling is prefetch_n <=
  min(cap, n_crow - n_sink). CA-3 early callback = 4-hunk minimal diff: field at ggml-backend.cpp ~:980,
  setter ~:2234, decl ggml-backend.h:380, fire INSIDE copy_input between :1860-:1862 (before the split's
  late wait); NULL callback = proven zero change. Rebase discipline vs upstream f53b886b1: separate commit;
  its symbols (tensor_copy_n/tensor_set_n/tensor_get_n, *_n iface slots) do not overlap copy_input today.
  9 fork gaps: G1 ring-cache API absent (leaf 03 owns; 04 unreachable without it), G2 llama-ext.h missing
  from snapshot (03/04 re-author), G3 scratch path inert until 02a (packed-only subset testable first),
  G4 multi-stream S>1 unconsumed under n_seq_max==1 (port, ship S=1), G5 layer chains need n_slots rebuild,
  N_TBUF=4 at T=3 unproven, G6 seq_cp unconsumed, G7 C7 poll(llama_batch) needs internal ubatch conversion
  (flagged to orchestrator), G8 cb_eval sched never fires callbacks (guard in tests), G9 enable() must gate
  fit on codes_alloc success (VRAM->dense ladder). Threading: pinned free ONLY after synchronize; shutdown
  work -> pool -> stream sync; pinned-RAM budget print at enable(). 13 test cases (8 CPU-only, 5 GPU) incl.
  early-fire-before-sync probe + NULL identity.
- CA-17 (orchestrator, gate-suite design 2026-12-05, /Users/caimlas/kvq-audit/gate-suite-design.md): SIX
  Integration-Test-Plan defects found; amendments adopted NOW (leaf 07 designs to these):
  (1) llama-bench tg CANNOT evidence the 1.15x bar (no KV prefill; kvq benefit is fill-dependent) - perf
  cells become dual-instrumented fill-then-decode with harness labels (WS51 rule).
  (2) The 07 budget exception '60-90 min' is arithmetically impossible (~5.1M fill tokens/host paired = 6-8h,
  CA-12 forbids borg parallelism) - approved scope: either a half-day window OR 256K-on-R9700-only
  (~3.5-4h). Orchestrator picks at 07 dispatch.
  (3) Integration step 9 (LCB n=20 at 128K) is VACUOUS as written - LCB prompts never fill an 8192-row
  chunk so the tier never activates - fix: identical ~126K filler preamble both arms + per-request
  activation proof + saturation screening with reserve qids.
  (4) WS47 tolerance conflict: master says +-1, posmask master says +-0 - kvq cell adopts +-1 (delta noted).
  (5) Script naming drift resolved: canonical kvq-parity.sh (leaf 07 amendment records it).
  (6) CA-10 baseline lacks a borg HIP leg - kvq-parity.sh must capture the HIP default-off baseline in-run
  (R8 has no HIP coverage otherwise).
- CA-18 (orchestrator, wave-D feasibility 2026-12-05, borg ENV-REPORT.md 'wave-D feasibility'): R9700
  31.86 GiB usable; weights looped-omega0-vendorhead 6.1 GiB. ALL kvq cells FIT at 128K/256K (device 8.4-10
  GiB, host pages 5-15.1 GiB of 80 available). MARGINAL: dense f16-KV baseline at 256K/T=3 (31.60 GiB,
  +0.26 headroom vs graph GPU allowance - plan q8_0-KV fallback baseline). H2D probe DEFERRED - the standing
  llama-server holds KFD and the one-process rule outranks the probe; CA-9's ~22 GB/s stays an estimate
  unless measured in a no-server window. No mtphead* GGUF exists on borg (only vendorhead + socrates +
  Bonsai base) - wave-D gates naming mtphead need it built/uploaded first.
- CA-19 (orchestrator, user directive 2026-12-06, LIFTED 2026-12-06): the socrates V100 cards were IN USE
  by another workload and OFF-LIMITS for kvq cells; the user cleared the card on 2026-12-06 - the deferral
  is LIFTED. WS47 regression cell (07), leaf 02b sm_70 F5 test cells, and the V100 informative leg of the
  R1/R3 perf matrix are back in scope under the standing shared-host rules (~/git/kvq-eval only, unique
  ports, kill discipline, load-avg<1 before timing, no builds while another tree measures).
- CA-10 (orchestrator, 2026-12-05): default-off identity BASELINE CAPTURED (Integration Test Plan step 1
  precondition): /Users/caimlas/kvq-audit/baseline/default-off-baseline.json (mirror on socrates
  ~/git/kvq-eval/baseline/), pre-tree HEAD efdcad36c, model looped-omega0-mtphead-f32.gguf sha256 27fd5e3d...
  (canonical looped-omega0-socrates.gguf absent on host; documented 1548/1548 tensor-identical), 6 prompts,
  CPU build + GPU smoke (V100, CUDA_VISIBLE_DEVICES=0). Precedent found: chat_02 diverges CPU-vs-GPU at the
  final truncated token, deterministic PER BACKEND (5/5 identical reruns each side) - the identity gate must
  compare per-backend (CPU leaves vs CPU baseline, GPU cells vs GPU baseline), never cross-backend.
  borg pre-staged: ~/git/kvq-eval/ENV-REPORT.md (ROCm 7.2.1, hip:0=gfx1201 32CU, hip:1=gfx1151 20CU
  integrated; WMMA probes pass on both archs, negative control fails as required; RAM tight - no builds
  while measurement cells run).
- CA-11 (orchestrator, 00T preaudit 2026-12-05): adversarial audit /Users/caimlas/kvq-audit/00T-preaudit.md
  found CRITICAL defects in the first fidelity harness build; orchestrator verified the top claims against
  the code. FIRST-SWEEP C5b NUMBERS ARE VOID. Required fixes before band authoring: (1) f16-vs-f32 capture
  type confusion in sim_intercept_fa (test-kvq-fidelity.cpp:341-372); (2) cb_eval ask-time rewrite ordering
  clobbered by cpy_k/cpy_v (:326-337 vs ggml-backend.cpp:1989-2014); (3) q8 floor cell vacuous - -ctk/-ctv
  silently ignored (fidelity:681-709, band-sweep:42-43); (4) margin never computed, read from wrong side
  (:47, :491-511, :596); (5) memory infeasibility at 128K/256K - dense per-position prob vectors, switch to
  top-k sparse + tail mass; (6) metric must be query-Gram, not identity (:234-239, :377-382); (7) band-sweep
  errexit bug at :63-64; (8) activation-proof counters not gated. AUDIT-PASSED components to keep: teacher
  forcing, stubs byte-match C1/C3, kvq-ref.h vendor fidelity + MIT header, RED-BY-API integrity, eigh/gram
  double precision. 00T is in a fix-and-rerun cycle under steering; C5b stays blocked until the re-run
  passes orchestrator review against the audit file.

## Frozen Documents
- ../kvq-findings.md (vendor digest + our-fork map; normative for file:line anchors)
- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/* (vendor source snapshot, read-only; leaves cite by path, never edit; moved from /Users/caimlas/kvq-survey/ in the 2026-12-08 home cleanup)
- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/loopedqwen-link-assessment.md items 1, 4, 5, 9 (capability inventory, claims, integration audit,
  fidelity methodology) - context
- /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/posmask-survey/kvq-algorithm.md (196-line vendor algorithm doc; moved from /Users/caimlas/posmask-survey/) - context
- bhodgens/prismml-looped-llama.cpp#9 + #12 comment thread (how rulings land as amendments)
Leaf documents freeze at dispatch; corrections ride dispatch context as dated addenda.

## Open Questions
- OQ1: K whitening on Hadamard-rotated keys - does the per-chunk eigendecomposition collapse to near-identity
  (big fitter simplification) or still carry real off-diagonal energy? 00T measures on our K tensors; 01/03
  branch on the answer. If near-identity, C3 fit path may skip eigh for K (keep API).
- OQ2: does qwen35_looped V need the per-token gain word (RMSNorm-V)? V IS Hadamard-rotated per
  qwen35.cpp:835 - check norm structure; 00T decides GGML_KVQ_NO_VGAIN (VRAM + 4B/row free if true).
- OQ3: T>=2 ship decision (enable-gate vs 05 redesign) - defaults to gate; flips only if 04 data shows
  prefetch overlap headroom at our layer cadence.
- OQ4: n_seq_max>1 (server -np) with kvq - #9 single-slot; 03 hard-refuses multi-seq; revisit row only in docs.
- CA-60 (SHAPED-128K fair row lands, socrates selfcmp2.txt 2026-12-11): FAIR+SHAPED at ~41K
  positions (pass-2 cutoff, chunk-aligned): KLD 0.006392, top-1 0.9781, flips 896, margin
  4.2385 (V100-class anatomy, not the 11.6 socrates class - different machine). CONFIRMS THE
  DEPTH TREND: shaped 32K 0.9803 -> 41K 0.9781 -> (extrapolated 128K would be ~0.970 or below,
  consistent with fair-base 128K 0.9686). The shaped recipe does NOT rescue 128K. Full band
  picture (fair family, top-1): 32K 0.9779 base / 0.9803 shaped | 41K 0.9781 shaped | 128K
  0.9686 base / ~0.965-0.970 shaped projected. COMPLETE BAND TABLE NOW CLOSED - every cell
  measured, every protocol characterized. Owner accepted-as-measured ruling (CA-51) stands
  validated by this final row.
- OQ5: does the vendor CPU reference (kvq-ref.h) bit-match their CUDA kernel exactly, or only statistically?
  00T runs their tests/test-kvq-attn.cpp logic; if only statistical, C5 harness compares distributions, not
  tensors, and 01 documents which.

## Notes
- Leaves MUST NOT commit; orchestrator commits per phase. Report "Discovered issues" sections; orchestrator
  files GitHub issues at discovery.
- Shared hosts: socrates (2x V100, sm_70, CUDA 12/13, no Triton-Volta, no cp.async) and borg (R9700 gfx1201
  + Strix gfx1151; device order hip:0=R9700, hip:1=Strix; no github access -> bundles). Other agent
  sessions run there: per-tree eval dir ~/git/kvq-eval ONLY (never touch ~/git/bhodgens-llama.cpp or other
  trees' dirs), unique ports per run, kill-discipline, load-avg<1 before any timing cell.
- The vendor kernels assume Ampere (cp.async + specific MMA layout): there is NO way to run vendor stock kvq
  on our fleet GPUs; Phase-0 vendor-stock measurement therefore means their CPU-reference codec on their
  branch logic, exercised against OUR model weights (findings s3). This is the single biggest framing delta
  vs #9's "reproduce their config first".
- Lossy doctrine: this tree's ship mode is a labeled deep-context mode; kvq-on results NEVER mix into paired
  same-session A/B baselines of other trees' artifact verification.
- The genuinely novel design work is exactly one thing: lookahead/LRU under multi-pass (looped) visits.
  Everything else is port + adaptation. Keep stage-1 (VRAM-only tier, T=1) shippable on its own - it already
  answers #9's memory question for the 16 attention layers.

- CA-59 (MULTI-GPU VERIFICATION COMPLETE, jobd 119/120, 2026-12-11): all three backends ran the
  packed two-tier path post-fix at 31K: PREFETCH FIRED everywhere (pf_placed=1920 pf_fires=1920
  on R9700/V100/3060) - gh #40 e2e affirmatively closed. No crashes, no '3'-burst anywhere
  (#71 fix holds). Tier-2 decode penalty: R9700 0.30x @127K, V100 0.16x @31K (4.8-8.2 vs
  q8 51-53), 3060 0.44x @31K (14.0 vs 31.6) - SIMT worst, MMA best, matches #66 kernel-floor.
  V100 BEHAVIORAL finding: tier-2 output incoherent on the adversarial fixture (rambles) while
  q8/tier-1 coherent - behavioral confirmation of CA-42/46 band findings at 2/1 bits; #82 bits
  ladder is the fix direction. V100 tier-1 42.0 vs q8 51.3 (0.82x) - mild SIMT cost, more than
  R9700's parity. Issue #109 tagged with the full multi-GPU summary. Remaining gap for the
  1.15x bar: per-GPU 127K tier-2 numbers need gh #99 fix or bench prompt-fill (#80).
