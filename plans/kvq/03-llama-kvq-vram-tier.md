# KVQ llama layer: VRAM-only tier + flags + fit hook - Implementation Leaf (03)

> DISPATCH INSTRUCTION: Implement this leaf in the execution worktree.
> Follow tasks, self-verify, report. Do NOT commit.

## Meta
- Parent: plans/kvq/master.md (C1, C2, C4, C6 probe, C5 coexistence per CA-2; you own src/llama-kvq-params.h)
- Scope: llama-side integration of the VRAM-only tier (K2V1 codes resident in VRAM, no host mirror yet)
  + CLI/env surface + eligibility. This is stage-1 of #9 and ships standalone (answers the memory question
  for the 16 attention layers).
- Dependencies: 01 COMPLETE
- Estimated Context: 110K
- **Budget:** wall 60m | tool calls 120 | thinking full
- **Concurrency Group:** B (with 02a, file-disjoint)
- **Audit references:** findings s5-s6; posmask 03 (same wiring surface, reuse its shape)

## Goal
1. C4 surface: llama_kvq_params struct + plumbing from common params -> cparams-equivalent (follow how
   cache_type_k flows: common/params -> llama-context -> kv cache ctor at src/llama-kv-cache.cpp:68);
   CLI flags in common/arg.cpp next to the -ctk block (:2464) with --kvq implying -ctk q8_0 -ctv q8_0 +
   -fa required; env LLAMA_KVQ_DISABLE checked ONCE (static, posmask pattern llama-graph.cpp:57-58).
2. Eligibility predicate `llama_kvq_eligible(cparams, model, dev, ubatch)` (exported for tests,
   llama-graph.h): enabled && !env && flash_attn && causal && n_seq_max==1 && !ctx_shift &&
   head_dim in {128,256} && looped passes == 1 (stage gate; 05 relaxes) && C6 device && per-node build probe
   (C3b lesson: after attaching all 10 srcs to the kvq node, call ggml_backend_dev_supports_op on the cache
   device; on decline fall back to the plain FLASH_ATTN_EXT dense-mask build for that layer - the dense
   tensors are built anyway today at the attn-kv inputs, keep that path intact).
3. VRAM-tier state in the attention-layer memory: a slim llama_kvq_vram (own file src/llama-kvq-vram.{h,cpp})
   that owns per-sequence kc/vc/tab device tensors + a per-chunk fit trigger: when a chunk boundary is
   crossed during append, fit the chunk via C3 CPU codec on the host side of the KV mirror OR reuse the
   EXISTING set_input_kpos-style host staging (findings: our cache already keeps host-side cell data;
   verify before adding a copy) -> quantize -> H2D the codes + tab. NO pinned pool yet (04). Tail rows stay
   exact in the normal cache cells and are passed to the op as k/v (the op's tail srcs); resident rkv tier =
   empty (cap 0 legal per C1 - rkv NULL).
4. Graph wiring for the 16 attention layers only (is_recr filter): in the qwen35/qwen35_looped attention
   build path (build_attn_mha, llama-graph.cpp:3220; model input classes llama-graph.h:459), when eligible
   build ggml_kvq_attn instead of ggml_flash_attn_ext, with q from the existing Q projection output (f32,
   pre-RoPE-into-cache basis: the op consumes RAW q in the Hadamard-rotated basis per C3 note - verify
   against qwen35.cpp:1235 where Qcur is hadamard-rotated BEFORE rope; get this exactly right, it is the
   #1 correctness trap of the port), k/v tail views = cache cells, mask = existing kq_mask input.
5. Init logging: tier, bits, chunk count, VRAM estimate (must show ~20x shrink on the 16 attn layers vs
   q8 at -c 262144: measured 512 MiB f16 full-stack -> compute expectation in the log).
6. Tests: test-llama-kvq-eligibility (12-row table incl. env kill, T>=2 refusal, multi-seq refusal,
   D=64 refusal), tiny-GGUF smoke that builds a kvq node against the CPU forward (end-to-end graph green
   on Mac).

## Context
This leaf deliberately does NOT build prefetch/LRU/pinned RAM - it must run the fused op over
codes(older chunks) + exact tail(recent) with an empty resident tier, i.e. "lossy-but-simple", so stage-1
band + memory numbers exist before 04's complexity. Keep everything behind eligibility so default runs are
byte-identical (R8).

## Verified Anchors
- [src/llama-kv-cache.cpp:68] llama_kv_cache ctor - type_k/type_v flow entry
- [src/llama-kv-cache.cpp:1361] set_input_kpos - host-staging pattern to imitate for code upload
- [src/llama-graph.cpp:3220] build_attn_mha - kvq node insertion point
- [src/llama-graph.h:459] llm_graph_input_attn_kv - input class to extend (kvq srcs hang here)
- [src/models/qwen35.cpp:186,832-835,1235] build_inp_mem_hybrid; K/V/Q Hadamard rotation sites
- [src/models/qwen35.cpp:19-23] is_recr / full_attn_interval - the 16-layer filter
- [src/models/qwen35-looped.cpp:25-31] looped_layer_phys - replay clones attention layers (gate reason)
- [common/arg.cpp:2464-2486] -ctk/-ctv flag block; common/arg.cpp:314 PQ2_0M in kv_cache_types list
- [src/llama-graph.cpp:57-58] env kill-switch static pattern
- [src/llama-cparams.h:55] internal cparams struct (flash_attn field neighborhood; kvq params hang here,
  not in public include/llama.h - verified)

## Interface Contracts (From Parent)
### What This Leaf Exposes
llama_kvq_params + llama_kvq_eligible() + llama_kvq_vram class (04 wraps/extends it into the full store),
CLI/env names frozen per C4, init-log format line (07 greps it as activation proof).
### What This Leaf Consumes
C1 op (01), C2 layout, C3 codec (01), C6 probe pair, CA-2 ruling (00T), C4 from master.

## Tasks
| Task ID | Objective | Files | Verify command | RED reason | PASS state | Given/When/Then |
|---|---|---|---|---|---|---|
| T1 | params + CLI + env + plumbing | Create: src/llama-kvq-params.h; Modify: common/arg.cpp, common/params.cpp, src/llama-context.cpp (grep cache_type_k route), include/llama.h or internal cparams equivalent | ./llama-cli --help shows --kvq | - | flags parse, default off | Given no flags; When run; Then zero kvq symbols touched |
| T2 | eligibility + build probe + fallback | Create: src/llama-kvq-elig.{h,cpp} or fn in llama-graph.cpp; Modify: src/llama-graph.cpp | ctest -R kvq-elig | missing | 12 rows green incl. C6 decline -> dense | Given each hostile config; When build; Then dense path output identical to HEAD |
| T3 | vram-tier state + fit trigger | Create: src/llama-kvq-vram.{h,cpp} | unit in test-kvq-vram (create) | - | chunk at boundary -> codes+tab on device, sizes logged | Given append crosses 8192; When poll after ubatch; Then chunk fitted, -lv 4 shows kc/vc bytes |
| T4 | graph wiring attention layers only | Modify: src/llama-graph.cpp (build_attn_mha + attn_kv input), src/models/qwen35.cpp (q basis hook if needed) | scripts/kvq-parity.sh tiny cell | - | tiny GGUF kvq-on runs, band vs off within C5b on fixture | Given qwen35 arch; When eligible+on; Then kvq nodes replace FA on the 16 attn layers only (log count == 16) |
| T5 | stage-1 measurement cells | scripts/kvq-parity.sh extension | run on socrates + borg if 02a/02b landed, else CPU | - | -c 262144 VRAM delta table + KLD/top1 vs off | Given 32K+ contexts; When decode; Then numbers recorded (no bar here; bar is 07) |

## Self-Verification Checklist
- [ ] Default-off byte-identity regression run (Integration Test Plan step 1, one cell)
- [ ] kvq node count == n non-recurrent attn layers in log (activation proof format)
- [ ] q-basis decision documented with the qwen35.cpp:1235 line cited + a unit asserting basis agreement
- [ ] eligibility refuses T>=2, multi-seq, ctx-shift; refuses BEFORE any tensor alloc (no wasted VRAM)
- [ ] no pinned host memory yet (04 owns that); no prefetch code
- [ ] files == scope; ASCII; GGML_ASSERT only at contract edges

**DO NOT COMMIT.** The orchestrator handles all git operations after review.

## Completion Report Format
1. Files touched 2. Verify + output 3. Deviations 4. q-basis finding (blocker-critical)

## Review Checklist (For Review Agent)
- [ ] C4 names/signatures byte-match; env checked statically once
- [ ] Declined node NEVER reaches placement unmasked (silent-wrong-answer guard)
- [ ] T5 numbers exist (even partial); stage-1 memory win ~20x attn-layers plausible from logs
Output: APPROVED or specific gaps.

## Notes
- Do not touch the MTP chain mask-view slicing (qwen35.cpp:1083-1141 region) beyond what eligibility
  already refuses; spec-verify batches (L up to 8) ride the op's L dim naturally - verify draft cache path
  refuses kvq (draft model has own cache; #9 silent - record assumption).
- llama_kvq_vram is intentionally NOT the vendor's store class (their 2635-line llama-kvq-store.cpp assumes
  their memory subsystem; 04 ports what's reusable - expect heavy re-implementation, findings s6).
