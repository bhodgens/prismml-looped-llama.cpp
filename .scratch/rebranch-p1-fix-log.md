
## P1 post-merge CPU build reconciliation (rebranch/merge-1, session 2026-12-17)

Gate result: `cmake --build /Volumes/tmp/rebranch-cpu-check` - targets ggml, llama (libllama.dylib), llama-common-base build with ZERO errors.
`llama-common` still fails in common/speculative.cpp (see remaining-errors).

### Fixes (file:line at time of edit, decision)

1. src/llama-batch.cpp:988 - removed `udata->decision_order.clear()`. decision_order was a fork WS44 API superseded by the upstream span API (llama_ubatch_get_spans / llama_batch_ext_set_pool_span_type) that the merged vllm-decision2.cpp + server-decision.cpp now use; nothing in the tree reads ubatch.decision_order anymore. Did NOT restore the member.
2. src/llama-kv-cache.h - UNION of fork members into upstream header: added `const uint32_t n_pad = 256` (fork kvq padding), `llama_memory_bufs attn_rot_bufs` (fork rotation-matrix buffers), decls `static uint32_t get_n_kv_slices(const llama_ubatch&)`, `uint32_t get_n_kv_rows(const llama_ubatch&) const`, `build_input_k_rot/v_rot(ggml_context*)` on both llama_kv_cache and llama_kv_cache_context.
3. src/llama-kv-cache.cpp:
   - move_bufs(): `ctxs_bufs` -> `ctxs_bufs.bufs` (llama_memory_bufs holds a .bufs vector upstream); no_alloc gate -> `ctxs_bufs.no_alloc` (llama_hparams::no_alloc was removed upstream).
   - attn-rot device-copy block: same .bufs/.no_alloc treatment.
   - get_n_kv(slot_info): dropped local n_pad shadow, uses member.
   - set_input_k_rot/v_rot: restored fork simple-hadamard-memcpy bodies (the merge had spliced the upstream set_input_kpool body into them).
   - set_input_kpool: restored upstream (32bdc c943331339 hy_v4_flash) full body with its 8-arg signature matching models.h.
   - added llama_kv_cache::get_k_rot/get_v_rot (per-layer k_rot/v_rot vectors) - declared upstream, never defined.
   - added llama_kv_cache_context::get_n_kv_rows() accessor.
4. src/llama-memory-recurrent.cpp/.h - `hparams.no_alloc` -> `ctxs_bufs.no_alloc` (2 sites); state_write layout_only path passes the 5-arg state_write_data({}, {}, 0, 0); added missing `n_pend` local (n_rs_seq + 1, fork d35dc4d9e6 definition); added context decls get_rs_replay/get_rs_snapshots/get_rs_rep that the cpp already defined.
5. src/llama-context.cpp - moe_cache_cpu_share restored end-to-end: include/llama.h field, common/common.h field, common_context_params_to_llama copy, default-params initializer; sched_new({designated-init}) callsites -> sched_new(max_nodes, parallel) 2-arg form; model.hparams.no_alloc -> model.no_alloc(); resolve(conv_2d_dw_probe) gains auto_mode arg; rinfo.ptr -> base_ptr + rinfo.data_offset (WS44 scrub); opt_epoch_iter header decl changed to llama_batch_ext& to match impl; llama_context_default_params sampler/n_sampler fields renamed to samplers/n_samplers; added missing impls get_embeddings_span, output_embd_spans (upstream 08dc1cea9e), sched_sync_family (d316259b11), moe_cache_borrow_reserve (f8b2ea0be0).
6. src/llama-graph.cpp/.h - build_attn_mha gained trailing k_scale/v_scale params (fork a386950136 API the unit_scale block needs); prec_policy init dereferenced (*params.prec_policy); removed dead fork build_moe_cache_slots (used moe_cache API that no longer exists); un-mangled 8 build_attn overloads (no_cache, kv, k, k_iswa, kv_iswa, k_dsa, cross, mem_hybrid_iswa_rel) - restored param lists eaten by the merge, const-qualified, fixed kq_b/bias naming, remapped 4 old-arg-order build_attn_mha callsites; added missing llm_graph_input_mem_hybrid_iswa_rel::set_input/can_reuse; self_k_rot assignments adapt vector->single-tensor via [0]; kq_mask_swa_cnv member added to llm_graph_input_attn_k_iswa (fork dspark block-mask); arch -> model.arch (2 sites); build_rs_inp_impl 2 callsites pass hparams/cparams.
7. src/llama-grammar.cpp - llama_grammar_clone_impl: rules is now shared_ptr<const rules>; clone deep-copies via make_shared and redirects stacks through (*rules)[ir].
8. src/models/delta-net-base.cpp - re-added ARC-LAB locals attn_score_elems = S_v*H_v*n_seq_tokens*n_seqs and state_size_per_snap = S_v*S_v*H_v*n_seqs (fork definition, looped-qwen35).
9. src/models/dflash.cpp - graph<true> ctor signature matched models.h (params only); build_ffn callsites converted fork 14-arg -> current 11-arg form (3 sites); removed mangled duplicate build_dflash2_conv/build_dflash2_selector bodies from dflash.cpp (canonical copies live in dflash2.cpp; build_dflash2_selector/build_lilicorr_scores made class-statics declared in models.h); get_tok_embd restored to upstream body; restored build_inp_tokens (upstream simple form) + graph_base::build_layers (fork body: embd rows, inp_anchor input, log-SNR conditioning, layer loop); split the fork graph_dsv4 body out of graph_dflash ctor into a proper graph_dsv4::graph_dsv4 (hc_pre struct API); added graph_dspark ctor (upstream 32bdc form); dfly/lilicorr head calls moved into build_layers (they need inp_embd_raw/inp_anchor locals), build_logits uses res->t_inp_tokens; restored build_dspark_markov_head (fork dfly-era definition); self_k_rot_swa[il]/self_k_rot fixes for the k_iswa input (single tensor) vs kv_iswa (vectors); kq_scale/n_embd_head_k() member-shadow fixes; stubbed graph_mistral_large4 ctor with GGML_ABORT (upstream-only backbone, body predates the new k_iswa API - P2 port needed).
10. src/models/models.h - added build_dflash2_selector/build_lilicorr_scores static decls; llama_model::gguf_kv_arr member (llama_model_meta_arr_* API needs it).
11. src/models/dflash2.cpp, src/models/lilicorr.cpp - defs qualified as llama_model_dflash:: members to match new decls.
12. src/llama-model-loader.cpp - removed duplicate PTQ1_0 cases (fork grouped-128 variant kept); added get_arr<float> explicit instantiation.
13. src/llama-quant.cpp - tensor_type_fallback un-spliced to the fork return_type version; removed duplicate PTQ1_0 ftype case.
14. src/llama-kvq-store.cpp - local ctz64 renamed kvq_ctz64 (ambiguous with a system decl).
15. common/common.cpp/.h - moe_cache_cpu_share restored; common_fit_params callsite + common_fit_extra_model init adapted to the vector<string> paths_model API; removed stray brace that had swallowed the rest of common_init_result::impl ctor.
16. common/speculative.cpp - PARTIAL. Replaced the merge-corrupted common_speculative_impl_draft_dflash struct with the last-good version (6d44fea7ed 985..1418, fork init()-based design); renamed the old Prism DSpark impl to common_speculative_impl_draft_dspark_prism (name clash with the new dflash-arch DSpark impl); added the DFlash-family base members the derived structs read. STILL BROKEN - see below.

### Verification
- make llama ggml llama-common-base: zero errors (libllama.dylib links).
- make all: only llama-common fails (speculative.cpp).

### Remaining errors (llama-common target only)
- common/speculative.cpp: fork-WIP file that never compiled in HEAD either (verified: dev_rows/n_batch_tgt/verify_row0/i_draft_beg are used but declared nowhere in HEAD). Needs a dedicated reconciliation pass of the DFlash-family drafters against the restored base struct; several downstream structs (mtp/ngram) also reference names from the corrupted region. Not gated by this task's config (LLAMA_BUILD_TOOLS=OFF, no llama-cli/server targets in this build dir; server is ON but server code was not part of the stated gate).
- tools/server graph_mistral_large4: stubbed with GGML_ABORT (see dflash.cpp note).
