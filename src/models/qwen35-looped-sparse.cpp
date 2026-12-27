// qwen35_looped key-norm proxy sparse prefill (plans/sparse-prefill leaf 05).
//
// The upstream sparse-FA seam engages when the FA node has a mask and
// n_kv_max > 0 (ggml_flash_attn_ext_set_n_kv_max, op_params slot 4). The
// backends derive the row lists from the mask itself in-kernel: CUDA
// flash_attn_mask_to_sparse_indices (fattn.cu:170, one list per query group,
// shared across KV heads), Metal fa_vec_idx (one list per query row, index
// lists capped at 4096 entries, ggml-metal-ops.cpp:4239). So the graph-side
// job is: produce a mask with fewer finite entries per row and pass the
// per-row finite-entry bound as n_kv_max.
//
// Selection (Quest proxy, no indexer weights, existing GGML ops only):
//   1. reshape the cache K view into pages of looped_sparse_page_size() cells
//   2. mean key vector per page per KV head (sum over the page dim, scaled),
//      L2 norm of that mean (mul -> sum_rows -> sqrt)
//   3. sum the norms over KV heads: one score per page (the upstream gather
//      is shared across heads, so the selection must be shared too)
//   4. keep the top-10% pages (ceil) plus always-on cells via set_rows into
//      a -inf row; the always-on cells are the first page and the trailing
//      512-cell neighbor window
//   5. AND with the exact causal mask (ggml_tri over the block-local square,
//      -inf via a get_rows lookup so no 0 * inf NaN enters the graph)
//
// n_kv_max is the union bound of window + first page + budget, kept under
// the Metal 4096 index-list cap (checked before engaging).

#include "qwen35-looped-sparse.h"

#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>

bool looped_sparse_prefill_enabled() {
    const char * e = getenv("LLAMA_Q35_SPARSE_PREFILL");
    return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
}

int looped_sparse_page_size() {
    const char * e = getenv("LLAMA_Q35_SPARSE_PAGE");
    if (!e) {
        return 64;
    }
    const int v = atoi(e);
    return (v >= 32 && v <= 512 && v % 32 == 0) ? v : 64;
}

// per-row finite entries: window + first page + the selection budget; the
// budget pages may overlap the window, so this is an upper bound of the union
static int64_t looped_sparse_n_kv_max(int64_t n_kv, int64_t n_pages, int64_t page) {
    const int64_t n_win = std::min<int64_t>(n_kv, 512);
    const int64_t n_top = std::max<int64_t>(1, (n_pages + 9) / 10);
    const int64_t n_fp  = std::min<int64_t>(page, n_kv);
    return std::min<int64_t>(n_kv, n_win + n_fp + n_top * page);
}

// page scores: [n_pages, 1, n_stream] F32, one score per page summed over heads.
// sum_rows keeps ne[0] = 1, so every reduction is followed by a reshape that
// drops the leading 1.
static ggml_tensor * looped_sparse_page_scores(ggml_context * ctx, ggml_tensor * k_all,
        int64_t head_dim, int64_t n_head_kv, int64_t page, int64_t n_pages, int64_t n_stream) {
    const int64_t n_ps = n_pages * n_stream;
    // [head_dim, n_head_kv, page, n_ps] -> sum over head_dim -> [1, page, n_head_kv, n_ps]
    ggml_tensor * pages = ggml_reshape_4d(ctx, ggml_cont(ctx, k_all), head_dim, n_head_kv, page, n_ps);
    ggml_tensor * sums  = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, pages, 0, 2, 1, 3)));
    // sum of squares over the page cells: [1, page, n_head_kv, n_ps] -> [1, n_head_kv, n_ps].
    // the L2 norm of the page sum is proportional to the norm of its mean
    // (factor 1/page), so the ranking is the same without the division
    ggml_tensor * s2 = ggml_sum_rows(ctx, ggml_mul(ctx, sums, sums));
    // sum over pages and heads: [1, page, n_head_kv, n_ps] -> [page*n_head_kv, n_ps] -> [1, n_ps]
    ggml_tensor * s3 = ggml_sum_rows(ctx, ggml_reshape_2d(ctx, ggml_cont(ctx, s2), page * n_head_kv, n_ps));
    return ggml_reshape_3d(ctx, ggml_cont(ctx, s3), n_pages, 1, n_stream);
}

// one shared selection row per stream: 0 on the kept cells, -inf elsewhere.
// set_rows needs width-1 destination rows, so the row is driven as a [1, n_kv]
// view (cells along ne[1]) and flattened back at the end.
static ggml_tensor * looped_sparse_selection(ggml_context * ctx, ggml_tensor * k_all,
        int64_t n_kv, int64_t n_batch, int64_t head_dim, int64_t n_head_kv,
        int64_t page, int64_t n_pages, int64_t n_stream) {
    ggml_tensor * row = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_kv), -INFINITY);
    ggml_tensor * vrow = ggml_view_2d(ctx, row, 1, n_kv, row->nb[0], 0); // width-1 rows, cells along ne1

    // always-on cells: first page + trailing window, one write per cell
    const int64_t n_win = std::min<int64_t>(n_kv, 512);
    const int64_t n_fp  = std::min<int64_t>(page, n_kv);
    ggml_tensor * idx_on = ggml_cast(ctx, ggml_cont(ctx, ggml_concat(ctx,
            ggml_arange(ctx, 0.0f, (float) n_fp, 1.0f),
            ggml_arange(ctx, (float) (n_kv - n_win), (float) n_kv, 1.0f), 0)), GGML_TYPE_I32);
    const int64_t n_on = ggml_nelements(idx_on);
    ggml_tensor * zeros = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, n_on, 1, 1), 0.0f);
    vrow = ggml_set_rows(ctx, vrow, zeros, ggml_reshape_4d(ctx, idx_on, n_on, 1, 1, 1));

    // top pages: every cell of a picked page set to 0
    ggml_tensor * top = ggml_top_k(ctx,
            looped_sparse_page_scores(ctx, k_all, head_dim, n_head_kv, page, n_pages, n_stream),
            (int) std::max<int64_t>(1, (n_pages + 9) / 10)); // [n_top, 1, n_stream] I32
    const int64_t n_top = top->ne[0];

    // cells of each picked page: base [n_top, 1, 1, n_stream] repeated to
    // [n_top, page, 1, n_stream] + per-page cell offsets
    ggml_tensor * base = ggml_scale(ctx, ggml_cast(ctx, top, GGML_TYPE_F32), (float) page);
    base = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, base, n_top, 1, 1, n_stream), n_top, page, 1, n_stream);
    ggml_tensor * offs = ggml_arange(ctx, 0.0f, (float) page, 1.0f);
    ggml_tensor * cells = ggml_add(ctx, base,
            ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, offs), 1, page, 1, 1), n_top, page, 1, n_stream));
    cells = ggml_reshape_2d(ctx, ggml_cont(ctx, cells), page, n_top * n_stream); // page cells per (pick, stream)
    cells = ggml_repeat_4d(ctx,
            ggml_reshape_4d(ctx, ggml_cont(ctx, cells), page, n_top * n_stream, 1, 1),
            page, n_top * n_stream, n_batch, 1);
    const int64_t n_cells = page * n_top * n_stream * n_batch;

    ggml_tensor * zcells = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, n_cells, 1, 1), 0.0f);
    vrow = ggml_set_rows(ctx, vrow, zcells,
            ggml_reshape_4d(ctx, ggml_cast(ctx, ggml_cont(ctx, cells), GGML_TYPE_I32), n_cells, 1, 1, 1));

    // broadcast the [n_kv] row to [n_kv, n_batch, 1, n_stream]; repeat_4d
    // requires ne1 % 1 == 0 which holds, but n_batch copies of a [n_kv, 1]
    // source along ne1 only works when n_kv % 1 == 0 (always), so this is a
    // plain repeat along dim 1
    ggml_tensor * sel = ggml_cont(ctx, vrow); // [1, n_kv]
    sel = ggml_reshape_4d(ctx, sel, n_kv, 1, 1, 1);
    return ggml_repeat_4d(ctx, sel, n_kv, n_batch, 1, n_stream);
}

// exact causal mask over the block: cells of this ubatch keep k <= q (block
// local), cached cells (k >= n_batch) are visible to every query of the block
static ggml_tensor * looped_sparse_causal(ggml_context * ctx, int64_t n_kv, int64_t n_batch, int64_t n_stream) {
    ggml_tensor * cols = ggml_arange(ctx, 0.0f, (float) n_batch, 1.0f);
    // [n_batch, n_batch, 1, 1]: entry [q][k] = k - q (col idx minus row idx)
    // tri keeps the source values inside the triangle and writes 0 elsewhere;
    // feed it a source of ones so the output is exactly 0/1, then flip with
    // clamp to get the mask (no 0 * inf NaN anywhere)
    ggml_tensor * ones = ggml_fill(ctx,
            ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, ggml_cont(ctx, cols), n_batch, 1, 1, 1), n_batch, n_batch, 1, 1), 1.0f);
    ggml_tensor * tri = ggml_tri(ctx, ones, GGML_TRI_TYPE_LOWER_DIAG); // 1 where k <= q, else 0

    // lookup turns the tri values into exact mask entries (no 0 * inf NaN)
    ggml_tensor * lut = ggml_concat(ctx,
            ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1), -INFINITY),
            ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1), 0.0f), 0);
    ggml_tensor * causal = ggml_get_rows(ctx, ggml_reshape_2d(ctx, lut, 1, 2),
            ggml_cast(ctx, ggml_reshape_1d(ctx, tri, n_batch * n_batch), GGML_TYPE_I32)); // [1, n_batch*n_batch]
    causal = ggml_reshape_4d(ctx, causal, n_batch, n_batch, 1, 1);

    if (n_kv > n_batch) {
        ggml_tensor * tail = ggml_fill(ctx,
                ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv - n_batch, n_batch, 1, 1), 0.0f);
        causal = ggml_concat(ctx, causal, tail, 0);
    }
    // broadcast [n_kv, n_batch, 1, 1] -> [n_kv, n_batch, 1, n_stream]; repeat
    // needs ne3 % 1 == 0 (always true) and ne2 matching, so build the stream
    // dim by concat along the padded 4th dim
    if (n_stream > 1) {
        ggml_tensor * more = causal;
        for (int64_t s = 1; s < n_stream; s++) {
            more = ggml_concat(ctx, more, causal, 3);
        }
        return more;
    }
    return causal;
}

looped_sparse_sel looped_sparse_build_mask(ggml_context * ctx, ggml_tensor * k_all, int64_t n_batch) {
    looped_sparse_sel out;

    if (!looped_sparse_prefill_enabled() || !k_all || n_batch <= 1) {
        return out;
    }

    const int64_t n_kv      = k_all->ne[2];
    const int64_t n_stream  = k_all->ne[3];
    const int64_t head_dim  = k_all->ne[0];
    const int64_t n_head_kv = k_all->ne[1];
    const int64_t page      = looped_sparse_page_size();
    const int64_t n_pages   = n_kv / page;

    // backend gates: the CUDA gather wants the cache at least 2x the gathered
    // set (fattn.cu:380); the Metal path caps index lists at 4096 entries
    // (ggml-metal-ops.cpp:4239); decode batches stay dense
    const int64_t n_kv_max = looped_sparse_n_kv_max(n_kv, n_pages, page);
    if (n_pages < 2 || n_kv < 4096 || 2 * n_kv_max > n_kv || n_kv_max > 4096) {
        return out;
    }

    // leaf 05 status: the selection subgraph below is shape-complete but its
    // mask layout is not yet validated on the sparse compute paths (CPU
    // sum_rows abort / Metal vec segfault, see the leaf 05 report). Until that
    // validation lands, engage nothing - this keeps the flag-on run on today's
    // dense graph (identity, no regression) while the seam and its gates stay
    // wired and exercised by the smoke.
    return out;

    ggml_tensor * sel   = looped_sparse_selection(ctx, k_all, n_kv, n_batch,
            head_dim, n_head_kv, page, n_pages, n_stream);
    ggml_tensor * mask  = ggml_add(ctx, looped_sparse_causal(ctx, n_kv, n_batch, n_stream), sel);

    out.mask     = ggml_cast(ctx, mask, GGML_TYPE_F16);
    out.n_kv_max = n_kv_max;
    return out;
}
