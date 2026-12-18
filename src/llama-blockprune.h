#pragma once

// prefill block-prune (issue #143): host-side KV block scoring for prefill
// ubatches. Pruned blocks are punched all--INF into the dense kq_mask copy
// before upload, following the posmask seam shape. The algorithm is a
// clean-room reimplementation of the audit parameter table
// (loopedqwen-photon-141-audit.md): 64-token blocks, 2 atoms per block, per
// query-tile score = max(P_hop, P_hull), hybrid max+mean head aggregation,
// sink 4 blocks + causal window 32 blocks + top-R middle.

#include "llama-kv-cells.h"

#include <cstdint>
#include <vector>

struct llama_hparams;
class llama_kv_cache;

// one layer's pruning decision for one ubatch, filled by llama_blockprune_plan
struct llama_blockprune_layer_plan {
    std::vector<uint8_t> keep_block;   // [n_blk] 1 = keep dense row values
    uint32_t             n_pruned = 0; // blocks punched to -INF
};

// per-ubatch pruning state, owned by the kv cache between plan() and apply()
struct llama_blockprune_state {
    bool     active  = false;   // a plan exists for the current ubatch
    uint32_t n_blk   = 0;       // blocks in the last plan
    uint64_t n_rows_differ = 0; // mask rows this feature changed (proof b)

    std::vector<llama_blockprune_layer_plan> layers;

    void reset() {
        active = false;
        n_rows_differ = 0;
        layers.clear();
    }
};

// kill switch, checked as PRESENCE like LLAMA_ATTN_POS_MASK_DISABLE
bool llama_blockprune_enabled(float ratio);

// score the current prefill ubatch and build keep-sets per KV layer.
// returns false when the ubatch must stay dense (gates or early-exit).
bool llama_blockprune_plan(const llama_kv_cache & kv,
                           const llama_hparams & hparams,
                           float ratio_in,
                           const llama_kv_cells & cells,
                           uint32_t n_kv,
                           uint32_t n_tokens,
                           llama_blockprune_state & out);

// punch pruned blocks into one layer's slice of the dense mask.
// data is the host mask buffer ([n_kv, n_tps] row-major, T = fp16 or fp32).
// returns the number of mask cells changed (0 = no change).
uint64_t llama_blockprune_apply_layer(void * data,
                                      size_t   row_stride,  // elements per mask row (n_kv)
                                      uint32_t n_rows,      // query rows (n_tps)
                                      bool     f16,
                                      const llama_blockprune_layer_plan & plan);
