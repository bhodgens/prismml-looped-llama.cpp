#pragma once

// kvq (plans/kvq C4): mode enum + params, default OFF (opt-in only).
// CLI surface in common/arg.cpp; plumbing common_params -> llama_cparams::kvq
// (common/common.cpp). Consumed by leaf 04 (host tier) and leaf 07 (docs).
// Note (CA-7 surprise 3): the cb_eval backup sched (llama-context.cpp) registers
// no copy callback, so kvq triggers never fire in eval graphs - acceptable, no
// guard in this leaf.

#include <cstdint>

enum llama_kvq_tier {
    LLAMA_KVQ_TIER_NONE = 0,
    LLAMA_KVQ_TIER_VRAM = 1,
    LLAMA_KVQ_TIER_HOST = 2,
};

struct llama_kvq_params {
    bool     enabled = false;               // --kvq (default OFF; opt-in only)
    bool     auto_bits = false;             // --kvq-bits auto (issue #83 L3; default OFF)
    int32_t  tier = LLAMA_KVQ_TIER_HOST;    // VRAM-only mode is the stage-1 bring-up (03)
    int32_t  bits_k = 2, bits_v = 1;        // explicit = exact fixed bits; auto = the CAP
    int32_t  chunk_rows = 8192;             // frozen by 01 from C2
    int32_t  resident_cap = 4096;           // --kvq-resident-cap
    int32_t  n_sink = 4;                    // pinned attention sinks
    int32_t  lead = 2;                      // N-2 lookahead (T=1 assumption; see 05)
    int32_t  prefetch_n = 1024;
    int32_t  max_batch = 8;                 // spec-verify ubatch width
};
