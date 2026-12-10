# POSMASK findings digest (companion to plans/posmask/, OUTSIDE the tree dir on purpose)

Sources: /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/posmask-survey-ours.md (fork map) and
/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/posmask-survey-theirs.md (JetBrains spec). Both authoritative;
this digest pins the decisions the tree encodes.

## JetBrains mechanism (adopted)
- No new op: FLASH_ATTN_EXT gains src[6]=rel_table, src[7]=kpos I32,
  src[8]=qpos I32, op_params n_window; kq_mask pointer becomes NULL when
  posmask active. We DROP the rel_table slot (Inkling bias table not ported -
  decouple posmask from table gating; their code gates on table != nullptr,
  ours gates on kpos != nullptr). Slot indices changed to 6/7 accordingly.
- visibility(q,k) = kpos[k] != INT32_MAX && 0 <= qpos[q]-kpos[k] < n_window.
  INT32_MAX = empty/foreign cell (their cross-seq padding mechanism, which we
  keep even at n_seq_max=1 because our cache slots pre-allocate).
- window: INT32_MAX full layers; hparams.n_swa SWA layers; sinks stay on the
  separate FA sinks input (no mask term) - same as their design.
- Speed beyond memory: rb_q_min/rb_q_max/rb_k_lo per query-tile precompute +
  tile_visible() loop skip (both fattn-vec and fattn-mma-f16). Kernel math is
  pure integer/scalar - portable to sm_70/RDNA3 (no cp.async dependency).
- Escape hatch: LLAMA_ATTN_POS_MASK_DISABLE env + eligibility predicate
  (FA-only, causal, no ALiBi, 1D pos, single seq) -> dense mask fallback.
  -fa off untouched (dense returns).
- Their numbers (RTX4090/PRO6000, their model): -16 KiB/token kq_mask buffer,
  prefill 2.1x @128K, 5.9x @384K attributed to posmask + GQA-3 vec fixes.

## Our-fork map (anchors leaves consume)
- Mask builder: build_attn_inp_kq_mask llama-graph.cpp:31-47 (F16 FA / F32
  off; [n_kv, n_tps, 1, n_stream]); ~10 allocation sites (attn_kv/attn_k/
  iswa/dsa/dsv4/cross/no-cache). n_kv padded to 256 (llama-kv-cache.cpp:1345).
- Hot fill: set_input_kq_mask_impl llama-kv-cache.cpp:1826-1974 (templated
  causal/swa/2d/alibi, row-reuse shortcut).
- Looped graph: ONE mask input shared across replay passes
  (models/qwen35-looped.cpp:477/497/750) -> fills don't scale with T.
- MTP chain slices mask VIEWS per step (models/qwen35.cpp:1083-1141) ->
  posmask replaces this with a qpos row-offset read.
- Kernel mask reads: fattn-mma-f16.cuh :601-689 load, :863-876 + :925-953
  apply (RDNA3 branch separate); fattn-tile.cuh:639 (Volta small-batch);
  fattn-vec.cuh:113/280 (decode). mask==nullptr fast paths already exist
  mechanically on all three; llama never triggers them.
- Two mask SCANNERS to replace analytically: sparse-KV compaction + KV_max
  tile-skip in fattn-mma-f16 (read the mask to find non-inf regions).
- Batch-invariant: routes <=8-query FA to VEC (fattn.cu:695), freezes softmax
  split (fattn-common.cuh:1296). Ship combo WS47 = -fa on + BI=1 + T=3.
- HIP globs fattn sources (no hipify step); sparse FA NVIDIA-only abort
  stays off; gfx1151 = RDNA3.5 ISA.
- Metal already mechanically mask-free (function-constant has_mask) - graph
  change alone flips it once llama passes NULL; no Metal kernel work in tree.
- 4 hard blockers for pure derivation (fallback keeps dense mask): per-cell
  seq-membership/emptiness, M-RoPE 2D tie-break, DSV4 compaction prefix, DSA
  top-k overlay.
- Graph-reuse epoch hazard: today's mask freezes state at fill time; kpos is
  live per forward -> MUST re-upload every set_input (non-param src).
- Memory honesty: 16 KiB/token only at -c 8192 FA-on (their 262K ctx is
  where GB-scale lives). Our wins: buffer headroom, CPU fill cost, H2D, tile
  skip. NOT GB-scale at our context sizes.

## Decisions
1. Parity bar = greedy token identity posmask-on vs off (representation
   change). If flips appear they are bugs, not tolerance.
2. CPU keeps dense path (C2 false) - tests compare against CPU-evaluated
   dense reference graphs, not a CPU posmask kernel.
3. n_window param index frozen by leaf 01 (C1b amendment) - base predates
   upstream rows-variant, slot audit is mandatory.
4. qpos for looped: logical position per pass is the SAME token position
   (pass replicas share position semantics); looped replay must not shift
   qpos. Leaf 03 verifies against mask-fill behavior.
5. Prefill K-tile skip is the perf headline; decode vec gains are minor.
6. Gate matrix reuses shipped configs (V100 socrates ws1-mtp-map binary,
   borg HIP build) - no bespoke rigs.
