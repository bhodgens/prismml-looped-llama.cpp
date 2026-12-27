#include "llama-quest-scorer.h"

#include <algorithm>
#include <cmath>

// Option B (leaf 01): the Quest bound factorizes exactly, so the whole scorer
// is existing GGML ops. For a query row q and the component-wise page min/max
// kmin/kmax of one KV head:
//
//   sum_d max(q_d*kmin_d, q_d*kmax_d) = relu(q).kmax - relu(-q).kmin
//
// (per component the max of the two products picks kmax when q_d >= 0 and kmin
// otherwise). The page statistics are a strided pool_2d MAX over the key rows,
// the two bounds are mul_mat against the rectified query halves, and the
// selection is ggml_top_k. Every op here runs on CPU and CUDA.
//
// The mul_mat broadcast maps query head h to kv head h/gqa_ratio, the same
// block-contiguous grouping the FA kernels use.

int64_t llama_quest_n_pages(int64_t n_cells, const llama_quest_params & p) {
    return (n_cells + p.page_cells - 1)/p.page_cells;
}

int64_t llama_quest_n_selected(int64_t n_cells, const llama_quest_params & p) {
    const int64_t n_pages = llama_quest_n_pages(n_cells, p);

    // first page + the neighbor window before the block, rounded up to pages
    const int64_t n_fixed = std::min<int64_t>(n_pages, 1 + (p.window_cells + p.page_cells - 1)/p.page_cells);

    // top keep_frac of the pages, rounded up, never overlapping the fixed pages
    const int64_t n_top = std::min<int64_t>((int64_t) ceilf((float) n_pages*p.keep_frac), n_pages - n_fixed);

    return n_fixed + n_top;
}

ggml_tensor * llama_quest_page_scores(
        ggml_context * ctx,
        ggml_tensor * q,
        ggml_tensor * k,
        const llama_quest_params & p) {
    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32);
    GGML_ASSERT(q->ne[0] == k->ne[0]);
    GGML_ASSERT(q->ne[3] == 1 && k->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous_rows(q) && ggml_is_contiguous_rows(k));

    const int64_t D       = q->ne[0];
    const int64_t n_tok   = q->ne[1];
    const int64_t n_head  = q->ne[2];
    const int64_t n_kv_h  = k->ne[2];
    const int64_t n_cells = k->ne[1];
    const int64_t n_pages = llama_quest_n_pages(n_cells, p);

    GGML_ASSERT(n_kv_h > 0 && n_head % n_kv_h == 0);
    GGML_ASSERT(n_cells > 0 && n_tok > 0 && n_pages > 0);

    // per page per KV head component-wise max of the keys [D, n_pages, n_head_kv];
    // the min comes out of the same pool over the negated keys. a partial last
    // page pools over its completed cells only.
    ggml_tensor * kmax = ggml_pool_2d(ctx, k, GGML_OP_POOL_MAX,
            1, p.page_cells, 1, p.page_cells, 0, 0);
    ggml_tensor * kmin = ggml_neg(ctx, ggml_pool_2d(ctx, ggml_neg(ctx, k), GGML_OP_POOL_MAX,
            1, p.page_cells, 1, p.page_cells, 0, 0));

    // the bound of query row t, page pg, kv head h/gqa: relu(q).kmax - relu(-q).kmin,
    // scaled by 1/head_dim (the per-query-row normalization)
    ggml_tensor * qp = ggml_relu(ctx, q);
    ggml_tensor * qn = ggml_relu(ctx, ggml_neg(ctx, q));

    ggml_tensor * bound = ggml_sub(ctx,
            ggml_mul_mat(ctx, kmax, qp),
            ggml_mul_mat(ctx, kmin, qn)); // [n_pages, n_tok, n_head]
    bound = ggml_scale(ctx, bound, 1.0f/(float) D);

    // sum the query heads of each kv head group. ggml's dim0 is fastest, so a
    // plain reshape of [P, T, H] splits h interleaved (h = g + m*G); move h to
    // dim0 first, then reshape [M, G, T, P] gives the FA block-contiguous
    // grouping h = g*M + m with m under the sum_rows axis
    ggml_tensor * ph     = ggml_cont(ctx, ggml_permute(ctx, bound, 2, 1, 0, 3)); // [H, T, P, 1]
    ggml_tensor * summed = ggml_sum_rows(ctx, ggml_reshape_4d(ctx, ph,
            n_head/n_kv_h, n_kv_h, n_tok, n_pages)); // [1, n_kv_h, n_tok, n_pages]

    // max over the block tokens: pool walks dims 0/1, so bring n_tok back to
    // dim 1; cont first, the pool plane walk assumes a compact tail
    ggml_tensor * summed_t = ggml_cont(ctx, ggml_permute(ctx, summed, 0, 2, 1, 3)); // [1, n_tok, n_kv_h, n_pages]
    ggml_tensor * pooled = ggml_pool_2d(ctx, summed_t, GGML_OP_POOL_MAX,
            1, n_tok, 1, n_tok, 0, 0); // [1, 1, n_kv_h, n_pages]

    // [1, 1, n_kv_h, n_pages] -> [n_pages, n_kv_h]: old dim3 (pages) to new
    // dim0, old dim2 (kv heads) to new dim1
    ggml_tensor * res = ggml_cont(ctx, ggml_permute(ctx, pooled, 2, 3, 1, 0));
    res = ggml_reshape_2d(ctx, res, n_pages, n_kv_h);
    ggml_format_name(res, "quest_scores");

    return res;
}

ggml_tensor * llama_quest_select_pages(
        ggml_context * ctx,
        ggml_tensor * scores,
        const llama_quest_params & p) {
    GGML_ASSERT(scores->type == GGML_TYPE_F32);
    GGML_ASSERT(scores->ne[2] == 1 && scores->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(scores));

    const int64_t n_pages = scores->ne[0];
    const int64_t n_kv_h  = scores->ne[1];

    GGML_ASSERT(n_pages > 0 && n_kv_h > 0);

    const int64_t n_fixed = std::min<int64_t>(n_pages, 1 + (p.window_cells + p.page_cells - 1)/p.page_cells);
    const int64_t n_top   = std::min<int64_t>((int64_t) ceilf((float) n_pages*p.keep_frac), n_pages - n_fixed);

    // the first page and the neighbor window: page ids 0..n_fixed-1, one
    // column per KV head
    ggml_tensor * fixed = ggml_cast(ctx,
            ggml_repeat_4d(ctx, ggml_arange(ctx, 0.0f, (float) n_fixed, 1.0f), n_fixed, n_kv_h, 1, 1),
            GGML_TYPE_I32); // I32 [n_fixed, n_kv_h]

    // the top pages by score, unordered page ids, one column per KV head
    ggml_tensor * res;
    if (n_top > 0) {
        ggml_tensor * top = ggml_top_k(ctx, scores, (int) n_top); // I32 [n_top, n_kv_h]
        res = ggml_concat(ctx, fixed, top, 0);
    } else {
        res = fixed;
    }

    res = ggml_cont(ctx, res);
    ggml_format_name(res, "quest_pages");

    return res;
}
