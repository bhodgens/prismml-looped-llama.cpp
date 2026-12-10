#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;

    // set when grammar/rbudget fallback may need full vocab logits on the host
    bool needs_full_logits = false;

};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// GPU fast path for tool-calling grammars and multi-row penalties (kill switch LLAMA_SAMPLER_TOOL_GPU=0)
bool llama_sampler_tool_gpu_enabled(void);

bool llama_sampler_grammar_is_awaiting_trigger(const struct llama_sampler * smpl);
bool llama_sampler_grammar_fill_bitmask(const struct llama_sampler * smpl, uint32_t * bitmask, int32_t n_vocab);

bool llama_sampler_chain_set_verify_draft(struct llama_sampler * chain_smpl, const llama_token * draft, size_t n_draft);

bool llama_sampler_penalties_export_state(
        const struct llama_sampler * smpl,
                           int32_t * n_vocab_out,
                             float * repeat_out,
                             float * freq_out,
                             float * present_out,
                           int32_t * ids_out,
                           int32_t * counts_out,
                           int32_t   cap,
                           int32_t * n_active_out);

void llama_sampler_chain_apply_from(struct llama_sampler * smpl, int32_t start_idx, llama_token_data_array * cur_p);

void llama_sampler_chain_set_needs_full_logits(struct llama_sampler * chain, bool needs_full);
bool llama_sampler_chain_needs_full_logits(const struct llama_sampler * chain);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
