#pragma once
// qwen35_looped key-norm proxy sparse prefill (plans/sparse-prefill leaf 05).
//
// The upstream sparse-FA seam (plans/sparse-prefill leaf 05 task 1) needs two
// things on the FA node: a mask whose finite entries mark the selected KV
// cells, and n_kv_max > 0 set via ggml_flash_attn_ext_set_n_kv_max. The
// backends derive the row lists from the mask in-kernel (CUDA:
// flash_attn_mask_to_sparse_indices, fattn.cu:170, one list per query group,
// shared by all KV heads; Metal: fa_vec_idx, one list per query row), so the
// graph-side selection must be a single shared set per KV column, not a
// per-head list.
//
// Selection (Quest proxy, no indexer weights): split the cache K into pages
// of looped_sparse_page_size() cells, score each page by the L2 norm of its
// mean key vector (summed over KV heads), keep the top 10% of pages plus the
// first page plus the trailing 512-cell neighbor window. The kept set is
// ANDed with the causal mask, so dense and sparse agree on every row.
//
// Default OFF: looped_sparse_prefill_enabled() is false unless
// LLAMA_Q35_SPARSE_PREFILL=1 (set by --sparse-prefill in the launch env).

struct ggml_context;
struct ggml_tensor;

bool looped_sparse_prefill_enabled();
int  looped_sparse_page_size(); // default 64, clamped to [32, 512]

struct looped_sparse_sel {
    ggml_tensor * mask     = nullptr; // F16 [n_kv, n_batch, 1, n_stream], causal AND selection
    int64_t       n_kv_max = 0;       // true upper bound on finite entries per mask row
};                                    // 0 = sparse not engaged, run dense

// Builds the selection subgraph from the cache K view
// [n_embd_head_k, n_head_kv, n_kv, n_stream] (post-RoPE, post k-norm).
// n_batch is the query row count of this ubatch (mask dim 1).
// Returns {nullptr, 0} when the sparse path must not engage (flag off, decode
// batches, cache below the backend gather threshold). Callers pass the
// returned mask instead of the causal mask and set n_kv_max on the FA node;
// the backend gathers the finite entries and every dense fallback still
// enforces the same mask, so results stay correct either way.
looped_sparse_sel looped_sparse_build_mask(
        ggml_context * ctx,
        ggml_tensor *  k_cache_view,
        int64_t        n_batch);
