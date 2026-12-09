# loopmax-fold leaf 02: KV-conditioning design (MTP draft on final-pass target KV)

Parent: plans/loopmax-fold/master.md, issue #30 (LoopMax, arXiv 2612.11533, Table 3).
Question: does the legacy-route MTP draft get higher tau when its attention reads the
target's FINAL-PASS prefix K/V instead of only its own freshly-computed draft KV?
Scope: design only. The spike (leaf 03) uses scripts/loopmax-kvspike.sh. No code lands
from this leaf; the mechanism below is the implementation contract for the follow-up
issue if the spike clears the bar.

Route note: this is the KV channel on the LEGACY route (ship default since cb8e20715,
src/models/qwen35-looped.cpp:568-578). The STAGED route feeds the final-pass HIDDEN to
the head and is blocked by the #37 norm-basis defect. Do not conflate the two.

## 1. What the code does today (verified anchors)

Cache geometry (all line refs are this worktree, branch plan/loopmax @ 6dbaa00ab):

- The looped model keeps per-pass KV slots. Physical layers 0..63, core = layers
  24..39 (docs/looped-qwen35-spec.md:11: core_start=24, core_end=40). Slot count:
  `looped_n_slots = n_phys + (T_max-1) * span` (src/models/qwen35-looped.cpp:18-23);
  slot -> physical weight: `looped_layer_phys` (:25-27); slot -> pass index:
  `looped_pass_of` (:29-31). With the MTP head (GGUF T_max=4 -> 113 slots, the
  count looped-run.sh:70 warns -ngl must cover) the last slot, 112 (the GGUF
  blk.112.* / nextn tensors), is the nextn block, NOT aliased
  (src/models/qwen35-looped.cpp:360-385, 470-477).
- Hybrid split: qwen35 flags layers recurrent unless `(il+1) % full_attn_interval == 0`,
  interval default 4 (src/models/qwen35.cpp:19-24, key LLM_KV_FULL_ATTENTION_INTERVAL
  src/llama-arch.cpp:276). So of the 64 physical layers, 16 are attention layers
  (3, 7, ... 63). INSIDE the 16-layer core only 4 are attention (27, 31, 35, 39).
- Per-pass rows exist only for the 16 core slots. Final pass (index T-1, 0-based)
  attention slots, virtual numbering with n_phys=64, span=16: pass 1 occupies slots
  64..79, and its attention slots are 64+3=67, 71, 75, 79 (physical 27, 31, 35, 39
  mapped by :25-27). T=3: final pass = pass 2 = slots 80..95, attention slots
  83, 87, 91, 95. Prelude/coda attention layers (0..23, 40..63) have a SINGLE row
  set, no pass duplication.
- Positions are shared across passes: the graph builds ONE inp_pos_m
  (src/models/qwen35-looped.cpp:617) and every run_layer's attention uses it (:688).
  K rows are RoPE-rotated at the true token position when stored, all passes alike
  (imrope for QWEN35_LOOPED, src/llama-arch.cpp:3715-3720). So a copied final-pass K
  row needs no re-rotation. Verified safe for the copy design.
- Draft ctx today: QWEN35_LOOPED is in `mtp_on_hybrid_qwen`
  (src/llama-model.cpp:3156-3159), so ctx_dft skips the hybrid wrapper
  (guard at :3174) and gets a PLAIN llama_kv_cache with filter
  `il >= hparams.n_layer()` (src/llama-model.cpp:3296-3298): exactly the ONE
  nextn slot. The draft's attention (qwen35.cpp graph_mtp, :824 build_attn_inp_kv,
  cpy_k/cpy_v stores :865-866) reads only rows the draft itself computed. It never
  touches the target's looped KV planes. That is the gap this spike closes.
- Draft ctx sizing: common.cpp:1274 sets ctx_type; speculative.cpp:4356-4370 creates
  ctx_dft and SHRINKS n_ctx when --spec-draft-window / --spec-draft-depth-max are used.
- Draft cache lifecycle in the driver: common_speculative_impl_draft_mtp
  (common/speculative.cpp:2457); stale trim at :2940-2961 (llama_memory_seq_pos_max +
  seq_rm); draft-region reset on re-draft at :3355-3361
  (llama_memory_seq_rm(mem_dft, seq_id, pos0, -1)) - prefix rows below pos0 survive,
  which is exactly the window a conditioned prefix must live in.
- rs_rollback whitelist already contains QWEN35_LOOPED (src/llama-arch.cpp:1423-1441);
  it governs the MAIN ctx GDN state rollback, not the draft ctx (the draft has no
  recurrent part). No whitelist change needed for this spike.
- Target KV planes are reachable from the driver: llama_memory_hybrid::get_mem_attn()
  (src/llama-memory-hybrid.h:83) gives the target llama_kv_cache; per-layer storage via
  get_k_storage/get_v_storage (src/llama-kv-cache.h:192) and per-seq cell indices via
  get_cells(seq_id) (src/llama-kv-cache.h:194). The existing cross-cache copy pattern
  in llama-context.cpp:3908 (ggml_backend_tensor_copy of state tensors) shows the idiom.

## 2. Mechanism options

Option A - per-round row copy (CHOSEN for v1):
  Once per draft round, before the draft decodes, copy the target's final-pass
  attention-layer K/V rows for the accepted prefix into ctx_dft's own cache cells,
  matching by position. The draft then attends: copied prefix rows + its own fresh
  rows for the current draft block. On reject, the driver already seq_rm's the draft
  region (speculative.cpp:3355-3361); copy the prefix again next round (cheap, see
  cost below).
  Surface: a new function (e.g. llama_kv_condition_from_target(ctx_dft, ctx_tgt, slot,
  n_rows)) called from common_speculative_impl_draft_mtp::draft(); no graph change.
  Pros: no risk to target cache integrity; draft cache semantics untouched (its own
  cells, its own seq bookkeeping); trivially gated; measurable copy cost.
  Cons: O(prefix) copy per round; draft ctx must be full-size (disable the
  window/depth shrink, speculative.cpp:4366-4370).

Option B - memory share/alias (REJECTED for v1):
  The repo has the mechanism: llama_kv_cache supports mem_other + layer_share_cb
  (src/llama-kv-cache.cpp:84-100 ctor `other` view; :186-197 shares the K/V tensor
  POINTERS into the new cache's layer list). Used today only by GEMMA4_ASSISTANT
  (src/llama-model.cpp:3313-3341). Pointing the draft's single layer at a target
  final-pass tensor looks free (zero copy) but is unsafe here:
  - the draft WRITES its own rows (cpy_k/cpy_v, qwen35.cpp:865-866) into the shared
    tensor -> corrupts the target's final-pass rows that the target's next verify
    decode still attends on;
  - llama_kv_cache::seq_cp is a silent no-op when `other` is set
    (src/llama-kv-cache.cpp:514-518), and cell allocation is shared
    (llama-kv-cache.cpp:84-90: v_cells_impl of the source) - the driver's seq_rm
    lifecycle (2940-2961, 3355-3361) would delete target rows.
  A safe v2 needs write isolation (own cells for the draft span, aliased read-only
  view for the prefix) - a new cache mode, not spike-scale.

Option C - graph-input alias (REJECTED for v1):
  Pass the target's K/V storage tensors as extra graph inputs to graph_mtp and rebuild
  attention over a two-segment span. Cross-context tensor use, graph reuse/canary
  invalidation, and the posmask/chain-resolve reuse checks (qwen35.cpp:710-726) all
  fight it. Too invasive for a measurement whose purpose is a yes/no.

## 3. Chosen design (A), detailed contract

1. Which plane: the draft has ONE attention layer, so v1 conditions on ONE target
   plane: the final-pass rows of the DEEPEST core attention layer (physical 39,
   virtual slot `64 + (T-2)*16 + 15`: 79 at T=2, 95 at T=3). Rationale: deepest
   processed prefix, closest analog to LoopMax's "final pass" claim; other planes
   (27/31/35) are follow-up ablations, not spike arms. NOTE (correction to the brief):
   "copy 16 attention layers x seq" cannot feed a 1-layer head; only the 4 core
   attention layers have per-pass rows at all (section 1).
2. Copy step, in common_speculative_impl_draft_mtp::draft() (common/speculative.cpp
   :2457), before the first llama_process(ctx_dft) of each round:
   - rm draft cache rows [p_first_prefix, -1) on the draft mem (same call shape as
     :3359);
   - walk the target mem_attn final-pass slot cells for seq (get_cells,
     llama-kv-cache.h:194), and for each live cell with pos < current prompt length,
     ggml_backend_tensor_copy the K row and V row into the draft cache's own cells at
     the matching position (row stride = n_embd_k_gqa = n_head_kv * d_head; types must
     match - spike pins f16 KV, no -ctk/-ctv overrides);
   - count copied rows; log once per binding:
     `kvcond: bound pass=%d slot=%d rows=%d` at LLAMA_LOG_INFO.
3. Draft ctx size: when the gate is on, force `cparams_dft.n_ctx = llama_n_ctx(ctx_tgt)`
   (skip the shrink at speculative.cpp:4366-4370) and reject --spec-draft-window /
   --spec-draft-depth-max with a clear error. Positions are preserved, so no re-RoPE
   (section 1).
4. Copy cost: 2 (K,V) x prefix x n_head_kv x d_head x 2 bytes. 1K prefix, kv-heads 8 x
   head 256: 2 x 1024 x 2048 x 2 = 8 MiB per round -> sub-ms device-to-device; 2K ~ 16
   MiB. Measure it in the spike (log sum + wall delta vs arm-off).
5. Kill-switch / flag design:
   - Opt-in env, value-checked, read PER BUILD (not static), mirroring
     LLAMA_MTP_STAGED (src/models/qwen35-looped.cpp:573-576 explicitly chose per-build
     reads so both routes can A/B in one process): `LLAMA_MTP_KVCOND=1` enables;
     unset or =0 keeps today's exact graph and cache behavior, zero new work.
   - Hard no-op at T=1: extra-pass slots do not exist (looped_n_slots = n_phys,
     :18-23); the gate must return before any copy and the binding line must NOT
     appear. This is the control arm in leaf 03.
   - Activation proof is the binding log line (rows > 0, slot in the final-pass set,
     pass index = T-1). A run without it is VOID (project vacuity discipline, same
     rule as plans/kvq/06-hip-kvq-port.md:36).
6. Failure containment: any copy-side precondition miss (type mismatch, slot out of
   range, target memory not hybrid) logs `kvcond: disabled (<reason>)` once and runs
   the plain legacy path - the feature can never corrupt the target cache.

## 4. Effort estimate

- Driver + copy primitive + gate + logs: ~250 lines across common/speculative.cpp and
  one new src/ helper; 2 person-days for someone who knows the spec-decode loop.
- Small ctest-style gate (T=1 identity, binding line presence): 0.5 day.
- Spike execution (leaf 03): ~1.5 h GPU on socrates V100, script already drafted
  (scripts/loopmax-kvspike.sh).
- Total to a promote/no-promote decision: ~3 days engineering + one GPU window.

## 5. Risks / open questions

- Deep-layer-only conditioning may understate LoopMax (their drafter is multi-layer and
  sees ALL final-pass planes). If the spike is negative, file on #30 with this caveat;
  do NOT lower the bar (master.md:22-25).
- RoPE base match assumed between nextn layer and core layers (single inp_pos_m,
  one rope config) - verified in graph (section 1), but the spike's T=1 identity gate
  plus tau-vs-baseline is the empirical backstop.
- Draft ctx memory: full-size draft cache on V100 32 GB with the ternary model + MTP
  head is ~32 MiB today (issue #30 measurement); full-prefix f16 at 4096 ctx is
  2 x 4096 x 2048 x 2 = 32 MiB - fits, check the fit log (llama-kv-cache.cpp:94-100
  warns when an `other` view forces size; option A is not an `other` view, so size is
  our own n_ctx).
- v2 (alias with write isolation) stays on the drawing board unless A wins.
