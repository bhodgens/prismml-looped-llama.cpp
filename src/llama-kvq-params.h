#pragma once

// kvq (plans/kvq C4): mode enum + params, default OFF (opt-in only).
// CLI surface in common/arg.cpp; plumbing common_params -> llama_cparams::kvq
// (common/common.cpp). Consumed by leaf 04 (host tier) and leaf 07 (docs).
// Note (CA-7 surprise 3): the cb_eval backup sched (llama-context.cpp) registers
// no copy callback, so kvq triggers never fire in eval graphs - acceptable, no
// guard in this leaf.

#include <cstdint>
#include <cstdlib>
#include <cstring>

enum llama_kvq_tier {
    LLAMA_KVQ_TIER_NONE = 0,
    LLAMA_KVQ_TIER_VRAM = 1,
    LLAMA_KVQ_TIER_HOST = 2,
};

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

    // #68 phase 4 loopres: later-pass delta planes per chunk page (--kvq-loopres
    // <bk>,<bv>, default OFF; T=3 today -> 2 planes). LLAMA_KVQ_LOOPRES=0 is the
    // kill switch back to the per-pass-slot behavior, byte-for-byte.
    int32_t  loopres_planes = 0;            // delta planes p = 1..T-1, 0 = off
    int32_t  loopres_bits_k = 0;            // delta K avg bits (1..4)
    int32_t  loopres_bits_v = 0;            // delta V avg bits (1..4)
};

// the active loopres plane count: 0 = off (flag unset, incomplete, or killed by
// LLAMA_KVQ_LOOPRES=0 - presence check mirrors the LLAMA_KVQ_DISABLE pattern)
inline int32_t llama_kvq_loopres_active(const llama_kvq_params & p) {
    if (p.loopres_planes <= 0 || p.loopres_bits_k < 1 || p.loopres_bits_k > 4 ||
            p.loopres_bits_v < 1 || p.loopres_bits_v > 4) {
        return 0;
    }
    const char * env = getenv("LLAMA_KVQ_LOOPRES");
    if (env && strcmp(env, "0") == 0) {
        return 0;
    }
    return p.loopres_planes;
}
