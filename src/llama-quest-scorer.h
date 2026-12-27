#pragma once

#include <cstdint>

#include "ggml.h"

// Quest page scoring for sparse prefill (plans/sparse-prefill/01-quest-page-scorer.md).
//
// The KV cache view splits into pages of page_cells cells. Per page and KV head
// the scorer keeps the component-wise min/max of the key vectors (the Quest page
// statistics) and scores each page against a block of queries with the Quest
// bound. For a query row q the bound is sum_d max(q_d*kmin_d, q_d*kmax_d), which
// factorizes exactly into relu(q).kmax - relu(-q).kmin, so the whole computation
// is existing GGML ops: pool_2d MAX for the statistics, mul_mat for the bounds,
// top_k for the selection. No new op (the Option B decision of leaf 01).
//
// Per prefill block the per-token bounds are scaled by 1/head_dim (the
// per-query-row normalization), summed over the query heads of each KV head,
// reduced by max over the block tokens, and the top keep_frac of pages are
// selected next to the always kept first page and the neighbor window before
// the block.
//
// The output feeds the kv_rows seam of build_attn_mha. A page picked by both
// the score and the window attends twice under the rows seam; fold the list
// into a mask (top_k_mask) to collapse duplicates.
//
// The statistics cover the completed cells only: the pool reads the cache view
// up to n_cells and pages complete monotonically, so the scores of a ubatch
// never look at cells the block cannot attend. Host-side memoization of the
// pooled statistics across ubatches is left to the wiring leaf (02); the pool
// is one mem-bound pass over the key cache, no qk dots.

struct llama_quest_params {
    int32_t page_cells   = 64;    // cells per page (Controra)
    int32_t window_cells = 512;   // neighbor cells always kept before the block
    float   keep_frac    = 0.10f; // fraction of pages picked by score (ceil)
};

// number of pages a cache view of n_cells splits into
int64_t llama_quest_n_pages(int64_t n_cells, const llama_quest_params & p);

// number of selected pages per KV head for a cache view of n_cells:
// first page + neighbor window + top keep_frac, capped at n_pages
int64_t llama_quest_n_selected(int64_t n_cells, const llama_quest_params & p);

// per page per KV head Quest bound of the query block
// q: f32 [head_dim, n_tok, n_head]      rows contiguous
// k: f32 [head_dim, n_cells, n_head_kv] rows contiguous
// returns f32 [n_pages, n_head_kv]: the per-token bounds of the block, scaled
// by 1/head_dim, summed over the query heads of each KV head and reduced by
// max over the block tokens
ggml_tensor * llama_quest_page_scores(
        ggml_context * ctx,
        ggml_tensor * q,
        ggml_tensor * k,
        const llama_quest_params & p);

// pick the pages of a cache view: the top keep_frac by score, plus the first
// page and the neighbor window. scores: f32 [n_pages, n_head_kv] from
// llama_quest_page_scores. returns I32 [n_selected, n_head_kv], unordered page
// ids, duplicates possible.
ggml_tensor * llama_quest_select_pages(
        ggml_context * ctx,
        ggml_tensor * scores,
        const llama_quest_params & p);
