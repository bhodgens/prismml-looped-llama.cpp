// gh #114 scalarized-extent contract pins (CPU-only, test-kvq-store driver):
// the packed graph carries a FIXED-capacity tail view + the live extent and
// view offset scalars in op_params[15]/[16] (the GGML_KVQ_TAIL_CAP flag). The
// pins compile the exact host arithmetic the store's build_decode_graph and
// the kernels' extent derivation run, so a drift between the view cap and the
// scalar fails here, not on a GPU.
#ifndef GG114_SCALAR_EXTENT_H
#define GG114_SCALAR_EXTENT_H

#include <algorithm>
#include <cstdint>

// the live tail extent from the scalars, exactly the store's arithmetic
// (build_decode_graph / test_tail_extent): live = max(0, min(hi, cap) - nc)
static inline int64_t gg114_live_tail(int64_t nc, int64_t hi, int64_t cap) {
    return std::max<int64_t>(0, std::min<int64_t>(hi, cap) - nc);
}

// the view's first live row (the published pad prefix): max(0, min(nc, cap))
static inline int64_t gg114_tail_lo(int64_t nc, int64_t cap) {
    return std::max<int64_t>(0, std::min<int64_t>(nc, cap));
}

// the op reads tail-view row r as cache row nc + tail_lo + r
static inline int64_t gg114_tail_row_cache_row(int64_t r, int64_t nc, int64_t tail_lo) {
    return nc + tail_lo + r;
}

// the mask row of tail-view row r (the published prefix of the window is masked;
// pad rows read mask row 0)
static inline int64_t gg114_tail_row_mask_row(int64_t r, int64_t nc, int64_t tail_lo) {
    return nc - tail_lo > 0 && r < nc - tail_lo ? 0 : r;
}

// fixed tail capacity: the ring cells, never a per-token shape
static inline int64_t gg114_tail_cap(int64_t n_cell) {
    return n_cell;
}

// kernel grid numbers with the live extent: frozen tblk (from the cap) sizes
// the grid, dead blocks exit before loading (min(live + lo, block range))
static inline int64_t gg114_frozen_tblk(int64_t cap, int64_t prows) {
    return (cap + prows - 1)/prows;
}

// the build must freeze the view: tail cap == ring cells and the scalars move
// per token while the geometry does not
static inline bool gg114_view_frozen(int64_t cap, int64_t n_cell) {
    return cap == n_cell;
}

// op_params slots (byte-exact with the ctor/launch/forward, all backends):
// [13] = live tail row count, [14] = the view's first live row (ATTN mode only;
// SCORE_TOPK keeps n_top/n_sink there and never takes the flag). The topk ctor
// keeps [13]/[14]; slot 15 is reserved-zero in every mode.
static constexpr int GG114_TAIL_EXTENT_SLOT = 13;
static constexpr int GG114_TAIL_LO_SLOT     = 14;
static constexpr int32_t GG114_KVQ_TAIL_CAP = 0x400; // mode flag: fixed-capacity tail

#endif
