# KVQ findings digest (companion to plans/kvq/, OUTSIDE the tree dir on purpose)

Sources: /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/kvq-survey/ (vendor branch snapshot 2026-12-04, read-only: kvq-attn.cu 2309 L,
kvq-fit.cu 1079 L, llama-kvq-store.{h,cpp} 550/2635 L, llama-kvq-pool.h 165 L, llama-kvq-fit.h 204 L,
llama-kvq-codec.{h,cpp} 47/596 L, llama-memory-hybrid-kvq.cpp 1623 L, tests/kvq-ref.h 317 L,
theirs-ggml.h op contract 2585-2700), /Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/posmask-survey/kvq-algorithm.md (196 L vendor doc),
/Users/caimlas/git/prismml-looped-llama.cpp/home-archive/2026-12-08-home-cleanup/loopedqwen-link-assessment.md, gh issue #9 + #12 thread, and grep anchors in our fork
(looped-qwen35 @ adf0a2c86). This digest pins the decisions the tree encodes. The structural scanner
treats every .md under plans/kvq/ as a leaf - keep this file here; do not "fix" it by adding fake sections.

## s1 Vendor mechanism (what --kvq actually is)
Two tiers per sequence: coarse region [0, n_coarse) in 8192-row chunks; each chunk fitted with a
metric-weighted K2V1 codec (K: query-Gram metric, V: o_proj-Gram metric; Cholesky+eig whitening F=L·U,
reverse water-filling bit allocation ~2b/dim K ~1b/dim V, mid-rise quantizer, bit-packed i32 rows +
per-(chunk,kv-head) i8 table blobs). Codes live in VRAM; an EXACT Q8_0 mirror lives in pinned host RAM
(page pool with holder counts + background alloc/free). Decode: N-2 layer lookahead early-query scored
against codes (GGML_KVQ_SCORE_TOPK, striped to bound scratch), top-1024 rows prefetched per (g,token),
deduped by a CPU worker against a 4096-slot Q8_0 VRAM LRU (+4 pinned sinks +1 trash slot), misses
(~300 KiB/layer) H2D on a copy stream, branchless scatter into rkv, then ONE fused op evaluates:
code-domain MMA attention on non-resident coarse rows (resmap rows forced -inf = disjointness), exact
Q8_0 on resident + recent tail, log-sum-exp merge per chunk (kvq_prep/coarse/precise/merge/combine/final,
kvq-attn.cu:312/625/1021). Prefill streams exact Q8 one layer at a time from RAM (KIND_SCR_UP/JOIN/RB).
The whole thing rides a NEW ggml op (GGML_OP_KVQ_ATTN, 10 srcs - GGML_MAX_SRC exactly) + a new
ggml_backend_sched_set_copy_callback_early API.

## s2 Verdicts that changed the plan vs a naive port
1. It is an OP, not a cache tweak: there is no way to "port just the store" - the fused code-domain op is
   the mechanism (their kernels never decompress K/V rows; inverse transform applied once per chunk).
2. CUDA constraint (theirs-ggml.h:2634): D in {128,256}, L<=8, (n_head/G)*L<=48, nwk/nwv<=32; Ampere+
   only (cp.async staging + mma layout; ampere_mma_available gate at kvq-attn.cu:2272). No sm_70 path
   exists in their tree at all -> 02b is genuinely new kernel work, NOT a port.
3. Vendor-stock measurement on OUR hardware = their CPU reference (tests/kvq-ref.h ported) because NO
   fleet GPU runs their kernel: socrates sm_70, borg HIP. The tree's Phase-0 band gate (00T) is defined
   around the simulated-kvq (codec roundtrip in-graph) measurement, not a GPU run. THIS is the biggest
   framing delta vs #9's "reproduce their published config on our hardware (R9700 first)".
4. The Hadamard asset is real: our weights already store keys Hadamard-rotated in the prism.hadamard
   basis (src/models/qwen35.cpp:832-835, 1235; src/llama-model.h:1008-1011), the same basis the vendor
   codec metric operates in - the K whitening may partially collapse (OQ1: measure off-diagonal energy
   of F_K before assuming fit cost). V also passes through llama_mul_mat_hadamard (:835) - OQ2 (NO_VGAIN
   eligibility) must check norm structure, not Inkling's RMSNorm-V assumption.
5. rel_table coupling (posmask survey item): their posmask window rides inside rel_bias; the KVQ op does
   NOT - it carries its own f16 mask src (slot 9). CA-2 records whether our shipped posmask path (which
   NULLs the mask) can coexist with a kvq node that wants a mask; kvq falls back to materialized mask
   when its own eligibility needs it - posmask tree C5 tolerance math is the precedent for any band talk.
6. Their q8 KV assumption: --kvq auto-sets -ctk q8_0 -ctv q8_0. Our fork ALREADY offers PQ2_0M as a
   cache type (common/arg.cpp:314, ggml.h:438) - a DIFFERENT codec (fixed group-128 min/max, not
   per-chunk fitted). Do not confuse them; kvq's vc/kc are i32 payload tensors inside the op, not a
   ggml_type. (Verified: no GGML_TYPE for K2V1 exists in either tree.)
7. Base drift confirmed: vendor sits ~100 commits over recent mainline; their store expects recent
   llama-memory APIs + the early-copy-callback ggml addition (our ggml-backend.h:380 has only the plain
   variant - CA-3). Port to OUR cache objects (llama_kv_cache ctor src/llama-kv-cache.cpp:68;
   llama_memory_hybrid owns mem_attn at src/llama-memory-hybrid.cpp:34) rather than rebasing their files.

## s3 Fleet realities baked into leaves
- #9 bar: >=1.15x decode @>=128K on R9700; <=32K expect ~0/negative and SHIP THE ROW. GDN: 48/64 layers
  recurrent (qwen35.cpp:19-23) -> kvq memory win is on the 16-layer minority; measured 512 MiB f16 KV at
  -c 8192 whole-cache -> full stack ~20x on attention layers, NOT the headline 4x-whole-cache.
- socrates 2x V100 sm_70 (no cp.async, no Triton-Volta); borg R9700 gfx1201 + Strix gfx1151 unified
  (hip:0/hip:1; Strix host-tier = same LPDDR5x -> no memory win, downgrade per 06 T3); shared hosts ->
  ~/git/kvq-eval per-tree dir, unique ports, load-avg<1, kill-discipline. rsync DENIED: git push origin
  + clone/fetch; borg via bundle+scp.
- Gate protocols reused: paired same-session medians of 3; chat-vs-completion harness labels (WS51);
  activation-proof-per-cell (vacuous-cell rule); WS47 combo regression 13/20+-1 / 0 pos-0 poisons with
  kvq ABSENT; LCB n=20 executed tests, no LLM judges; test-looped-config 58/58.
- Losslessness doctrine: default OFF (C4 env+flag), quality band as Contract Amendment BEFORE kernel
  dispatch (posmask C5 pattern), STOPPED-WITH-EVIDENCE is a legal tree outcome (#9 revisit rule).
- Looped engine: T=2/T=3 replays the SAME 16 attention layers 2-3x per token
  (qwen35-looped.cpp:25-31, clone from layer 3 per :177) - vendor's once-per-layer prefetch assumption
  breaks; master rules gate-on-T=1-first, 05 owns the redesign-or-not decision with recall data.

## s4 Methodology items from link-assessment adopted
- Fidelity harness = teacher-forcing KLD + top-1 agreement vs f16-KV ref at matched prompts (item 9) -
  it IS the C5 gate mechanism, built once in 00T and reused by 02a/02b/06/07.
- Vendor claims kept honest: 97.8% top-1 / KL 0.0082 are THEIR model, THEIR sampler, and ~2.2% greedy
  flips by their own numbers (assessment s6) - thresholds must be re-measured on qwen35_looped, never
  copied.
- Prefill layer-streaming (item 2) = SKIP (weights fit VRAM always); only decode path + VRAM tier ported.

## s5 Numbers/defaults pinned from vendor sources
chunk C=8192 rows (page layout llama-kvq-pool.h:30-45); resident_cap 4096, n_sink 4, +1 trash row
(store.h:33, :108 ctor order resident_cap,n_sink,layer_bufs,n_gate,shared_min); prefetch_n 1024, lead 2
(store.h:41, store.cpp:1171 log fields max_batch/prefetch_n/resident/lead); KVQ_T=64, KVQ_NBUF=2,
KVQ_RROWS=256, KVQ_PROWS=64 (kvq-attn.cu:23-30); GGML_KVQ_MAX_STREAM 8 (theirs-ggml.h:2656);
N_TRASH=1024 host staging rows (store.h:520); bits_k/bits_v validated 1..4 (store.cpp:368) - K2V1
defaults 2/1; NO_VGAIN flag 0x100 (theirs-ggml.h:2653). Env knobs on theirs: GGML_KVQ_SCORE_TOPK is an
op MODE (not env; theirs-ggml.h:2652), LLAMA_KVQ_UP_REPEAT is their bus-slowdown test knob
(store.cpp:451) - port as optional, not required.

## s6 Files that must NOT be copied as-is
- llama-memory-hybrid-kvq.cpp: built for their memory_i + Inkling 48-cache looped design; we integrate
  inside llama_kv_cache/llama_memory_hybrid instead (03/04 own the integration; only the store/pool
  STATE MACHINERY concepts port).
- Their fitter graph (kvq-fit.cu 1079 L GPU fitting): deferred; CPU C3 fit is fine until 07 shows fit
  cost in decode gaps (their poll() runs between ubatches - same scheduling point, later optimization).
- Their DSpark/sampling/WDDM companions (algorithm doc s7 rows 2-5): out of scope for #9.

## s7 Corrections/anchors still (unverified)
- Whether our cache retains enough host-side truth per row for zero-extra-copy write-through
  (04 T2 verifies; fallback = explicit async D2H mirror copy, already budgeted).
(Resolved at authoring time: cparams injection point = src/llama-cparams.h:55 internal struct;
test-looped-config target = tests/CMakeLists.txt:441.)

## Decisions log
1. 00T is a GATE leaf: C5b numbers + CA-2 come from it; tree BLOCKED until recorded. Band authored on
   simulated-kvq (CPU codec roundtrip) because no fleet GPU runs vendor kernels (s2.3).
2. Two CUDA kernel leaves: 02a = vendor port (sm_80+, runs nowhere in fleet but stays the reference
   path + cloud/upgrade future), 02b = new Volta SIMT coarse path (socrates ship-relevant). The F4 GPU
   correctness cells execute on borg via the HIP port (06) until an sm_80+ box exists; leaf 02a states
   this, does not fake it.
3. Stage 1 = VRAM-only tier (03) is independently shippable: answers #9's memory question for the
   attention minority with compressed-KV decode; host tier (04) is the bandwidth/long-ctx play.
4. Looped redesign deferred by default (gate T=1) - 05 can only flip that with recall@1024 evidence.
5. Parity doctrine: kvq is NOT a representation change - it is lossy-by-design and lives or dies by the
   C5 band + default-OFF. No claim of greedy identity on the kvq-on path, ever.
