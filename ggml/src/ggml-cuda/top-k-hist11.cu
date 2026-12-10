// Fused single-pass 11-bit radix histogram + in-SMEM radix-select Top-K for wide multi-row
// prefill (OP_TOP_K fast route). Gated: NVIDIA only, F32 src / I32 dst, contiguous,
// ncols 4097..2^24, k 65..1024, k < ncols, nrows 64..65535; anything else falls through
// to the existing sort/select dispatch untouched.
// Kill switch: TOP_K_HIST11=0 (default ON).

#include "top-k-hist11.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_top_k_hist11_try(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#else // NVIDIA CUDA

namespace {

static bool hist11_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("TOP_K_HIST11");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }();
    return on;
}

static __device__ __forceinline__ uint32_t hist11_ord_key(const float v) {
    uint32_t b = __float_as_uint(v);
    // Normalize NaNs strictly below -Inf (0u < ~0xff800000u) and collapse -0.0f to +0.0f.
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0u;
    }
    b = (b == 0x80000000u) ? 0u : b;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

template <int BLOCK>
static __device__ __forceinline__ int hist11_scan_excl(const int v, int * s_warp, int * total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        x += lane >= o ? y : 0;
    }
    if (lane == 31) {
        s_warp[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        int w = lane < (BLOCK / 32) ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            w += lane >= o ? y : 0;
        }
        if (lane < (BLOCK / 32)) {
            s_warp[lane] = w;
        }
    }
    __syncthreads();
    *total = s_warp[BLOCK / 32 - 1];
    const int excl = x - v + (warp > 0 ? s_warp[warp - 1] : 0);
    __syncthreads();
    return excl;
}

template <int BLOCK>
static __device__ __forceinline__ bool hist11_check_uniform(
        uint32_t lmin, uint32_t lmax, uint32_t * s_min, uint32_t * s_max) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
        lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    }
    if (lane == 0) {
        s_min[warp] = lmin;
        s_max[warp] = lmax;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t gmin = (lane < (BLOCK / 32)) ? s_min[lane] : 0xffffffffu;
        uint32_t gmax = (lane < (BLOCK / 32)) ? s_max[lane] : 0u;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gmin = min(gmin, __shfl_xor_sync(0xffffffffu, gmin, o));
            gmax = max(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
        }
        if (lane == 0) {
            s_min[0] = (gmin == gmax) ? 1u : 0u;
        }
    }
    __syncthreads();
    const bool uniform = s_min[0] != 0u;
    __syncthreads();
    return uniform;
}
constexpr int HIST11_BINS = 2048;
constexpr int HIST11_EQ_CAP    = 2048;

static __device__ __forceinline__ void hist11_warp_scan3(
        int w_gt, int w_eq, int w_nan,
        int * s_warp, int * s_eq, int * s_nan, int * s_tot,
        int & tot_gt, int & tot_eq, int & tot_nan) {
    constexpr int W = 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[warp] = w_gt;
        s_eq[warp]   = w_eq;
        s_nan[warp]  = w_nan;
    }
    __syncthreads();
    if (warp == 0) {
        int g = lane < W ? s_warp[lane] : 0;
        int e = lane < W ? s_eq[lane]   : 0;
        int n = lane < W ? s_nan[lane]  : 0;
        const int gv = g, ev = e, nv = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, g, o);
            const int ye = __shfl_up_sync(0xffffffffu, e, o);
            const int yn = __shfl_up_sync(0xffffffffu, n, o);
            if (lane >= o) {
                g += yg;
                e += ye;
                n += yn;
            }
        }
        if (lane < W) {
            s_warp[lane] = g - gv;
            s_eq[lane]   = e - ev;
            s_nan[lane]  = n - nv;
        }
        if (lane == W - 1) {
            s_tot[0] = g;
            s_tot[1] = e;
            s_tot[2] = n;
        }
    }
    __syncthreads();
    tot_gt  = s_tot[0];
    tot_eq  = s_tot[1];
    tot_nan = s_tot[2];
}

static __device__ __forceinline__ int hist11_warp_reduce_sum(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

static __device__ __forceinline__ void hist11_hist_add11(int32_t * s_hist, const uint32_t bin, const bool in) {
    const int lane = threadIdx.x & 31;
    const uint32_t key_bin = in ? bin : 0xffffffffu;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const uint32_t peers = __match_any_sync(0xffffffffu, key_bin);
    if (in && lane == (__ffs((int) peers) - 1)) {
        atomicAdd(&s_hist[bin], __popc(peers));
    }
#else
    if (in) {
        atomicAdd(&s_hist[bin], 1);
    }
#endif
}

static __device__ __forceinline__ void hist11_bitonic_sort_smem(int32_t * s_out, const int k, const int n_sort) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int i = k + tid; i < n_sort; i += 256) {
        s_out[i] = INT_MAX;
    }
    __syncthreads();

    const int n_chunks = n_sort >> 5;
    for (int ch = warp; ch < n_chunks; ch += 8) {
        int32_t val = s_out[ch * 32 + lane];
        const bool chunk_asc = (ch & 1) == 0;
#pragma unroll
        for (int s = 2; s <= 32; s <<= 1) {
#pragma unroll
            for (int st = s >> 1; st > 0; st >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, val, st);
                const bool dir = (s < 32) ? ((lane & s) == 0) : chunk_asc;
                const bool is_hi = (lane & st) != 0;
                if ((val > other) == (dir != is_hi)) {
                    val = other;
                }
            }
        }
        s_out[ch * 32 + lane] = val;
    }
    __syncthreads();

    const int half_n = n_sort >> 1;
    for (int size = 64; size <= n_sort; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (stride < 32) {
                for (int ch = warp; ch < n_chunks; ch += 8) {
                    int32_t val = s_out[ch * 32 + lane];
                    const bool dir = (((ch * 32) & size) == 0);
#pragma unroll
                    for (int st = 16; st > 0; st >>= 1) {
                        const int32_t other = __shfl_xor_sync(0xffffffffu, val, st);
                        const bool is_hi = (lane & st) != 0;
                        if ((val > other) == (dir != is_hi)) {
                            val = other;
                        }
                    }
                    s_out[ch * 32 + lane] = val;
                }
                __syncthreads();
                break;
            }
            for (int p = tid; p < half_n; p += 256) {
                const int lo  = (p & ~(stride - 1)) << 1;
                const int i0  = lo + (p & (stride - 1));
                const int i1  = i0 + stride;
                const bool asc = ((i0 & size) == 0);
                const int32_t a = s_out[i0];
                const int32_t b = s_out[i1];
                if ((a > b) == asc) {
                    s_out[i0] = b;
                    s_out[i1] = a;
                }
            }
            __syncthreads();
        }
    }
}

template <bool HAS_MASK>
static __global__ void __launch_bounds__(256, 3) top_k_hist11_kernel(
        const float   * __restrict__ src,
        const int32_t * __restrict__ mask,
        int           * __restrict__ dst,
        const int                    ncols,
        const int                    k,
        const size_t                 nbm1) {
    constexpr int      BLOCK    = 256;
    constexpr int      W        = BLOCK / 32;
    constexpr int      BINS     = HIST11_BINS;
    constexpr int      BPT      = BINS / BLOCK;
    constexpr uint32_t KEY_NINF = 0x007fffffu;

    __shared__ int32_t  s_hist[BINS];
    __shared__ uint32_t s_eq_key[HIST11_EQ_CAP];
    __shared__ int32_t  s_eq_col[HIST11_EQ_CAP];
    __shared__ int32_t  s_warp[W];
    __shared__ int32_t  s_eq[W];
    __shared__ int32_t  s_nan[W];
    __shared__ int32_t  s_tot[3];
    __shared__ int32_t  s_b_thresh;
    __shared__ int32_t  s_n_gt;
    __shared__ int32_t  s_rem_eq;
    __shared__ int32_t  s_count_eq;
    __shared__ int32_t  s_out_cnt;
    __shared__ int32_t  s_eq_cnt;
    __shared__ uint32_t s_digit;
    __shared__ int32_t  s_rank;
    __shared__ int32_t  s_done;

    const int      tid    = threadIdx.x;
    const int      lane   = tid & 31;
    const int      warp   = tid >> 5;
    const uint32_t lt     = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int      row_id = blockIdx.x;

    const float * row = src + (size_t) row_id * ncols;
    int         * out = dst + (size_t) row_id * k;

    int lo = 0;
    int hi = ncols;
    if constexpr (HAS_MASK) {
        const int32_t * mr = (const int32_t *) ((const char *) mask + (size_t) row_id * nbm1);
        lo = max(0, min(ncols, (int) mr[0]));
        hi = max(lo, min(ncols, (int) mr[1]));
    }
    const int span = hi - lo;

    if (k == ncols || span == 0) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = i;
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < BPT; ++i) {
        s_hist[tid + i * BLOCK] = 0;
    }
    __syncthreads();

    const uintptr_t base_addr = (uintptr_t) (row + lo);
    const int mis = (int) ((base_addr >> 2) & 3u);
    const int head_n = (mis == 0) ? 0 : min(span, 4 - mis);
    const int vec_c0 = lo + head_n;
    const int vec_n4 = (hi - vec_c0) >> 2;
    const int vec_c1 = vec_c0 + (vec_n4 << 2);

    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
    int my_gt  = 0;
    int my_eq  = 0;
    int my_nan = 0;

    auto process_one = [&](const float fv, const bool in) {
        const uint32_t key = in ? hist11_ord_key(fv) : 0u;
        if (in) {
            lmin = min(lmin, key);
            lmax = max(lmax, key);
            if constexpr (HAS_MASK) {
                my_gt  += (key > KEY_NINF);
                my_eq  += (key == KEY_NINF);
                my_nan += (key == 0u);
            }
        }
        hist11_hist_add11(s_hist, key >> 21, in);
    };

    if (head_n > 0) {
        const bool in = tid < head_n;
        process_one(in ? __ldg(row + lo + tid) : 0.0f, in);
    }
    const int n_vec_iters = (vec_n4 + BLOCK - 1) >> 8;
    for (int it = 0; it < n_vec_iters; ++it) {
        const int idx4 = it * BLOCK + tid;
        const bool in = idx4 < vec_n4;
        const float4 fv = in ? __ldg((const float4 *) (row + vec_c0 + (idx4 << 2))) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        process_one(fv.x, in);
        process_one(fv.y, in);
        process_one(fv.z, in);
        process_one(fv.w, in);
    }
    const int tail_n = hi - vec_c1;
    if (tail_n > 0) {
        const bool in = tid < tail_n;
        process_one(in ? __ldg(row + vec_c1 + tid) : 0.0f, in);
    }
    __syncthreads();

    if constexpr (HAS_MASK) {
        const int w_gt  = hist11_warp_reduce_sum(my_gt);
        const int w_eq  = hist11_warp_reduce_sum(my_eq);
        const int w_nan = hist11_warp_reduce_sum(my_nan);
        int tot_gt = 0, tot_eq = 0, tot_nan = 0;
        hist11_warp_scan3(w_gt, w_eq, w_nan, s_warp, s_eq, s_nan, s_tot, tot_gt, tot_eq, tot_nan);
        if (tot_gt < k) {
            const int need_ninf     = k - tot_gt;
            const int take_pre      = min(lo, need_ninf);
            const int rem1          = need_ninf - take_pre;
            const int take_mid_ninf = min(tot_eq, rem1);
            const int rem2          = rem1 - take_mid_ninf;
            const int take_suf      = min(ncols - hi, rem2);
            const int need_nan      = rem2 - take_suf;

            for (int i = tid; i < take_pre; i += BLOCK) {
                out[i] = i;
            }

            const int seg    = (((span + W - 1) / W) + 31) & ~31;
            const int sc0    = min(span, warp * seg);
            const int sc1    = min(span, sc0 + seg);
            int sg = 0, se = 0, sn = 0;
            for (int c = sc0 + lane; c - lane < sc1; c += 32) {
                const bool in = c < sc1;
                const uint32_t key = in ? hist11_ord_key(__ldg(row + lo + c)) : 0u;
                sg += __popc(__ballot_sync(0xffffffffu, in && key > KEY_NINF));
                se += __popc(__ballot_sync(0xffffffffu, in && key == KEY_NINF));
                sn += __popc(__ballot_sync(0xffffffffu, in && key == 0u));
            }
            int d_gt = 0, d_eq = 0, d_nan = 0;
            hist11_warp_scan3(sg, se, sn, s_warp, s_eq, s_nan, s_tot, d_gt, d_eq, d_nan);
            int gt_off = s_warp[warp], eq_off = s_eq[warp], nan_off = s_nan[warp];
            for (int c = sc0 + lane; c - lane < sc1; c += 32) {
                const bool     in       = c < sc1;
                const uint32_t key      = in ? hist11_ord_key(__ldg(row + lo + c)) : 0u;
                const bool     is_gt    = in && key > KEY_NINF;
                const bool     is_eq    = in && key == KEY_NINF;
                const bool     is_nan   = in && key == 0u;
                const unsigned bg       = __ballot_sync(0xffffffffu, is_gt);
                const unsigned be       = __ballot_sync(0xffffffffu, is_eq);
                const unsigned bn       = __ballot_sync(0xffffffffu, is_nan);
                const bool     keep_eq  = is_eq  && (eq_off  + __popc(be & lt) < take_mid_ninf);
                const bool     keep_nan = is_nan && (nan_off + __popc(bn & lt) < need_nan);
                const unsigned bs       = bg | __ballot_sync(0xffffffffu, keep_eq) | __ballot_sync(0xffffffffu, keep_nan);
                if (is_gt || keep_eq || keep_nan) {
                    const int pos = take_pre + gt_off + min(eq_off, take_mid_ninf) + min(nan_off, need_nan) + __popc(bs & lt);
                    out[pos] = lo + c;
                }
                gt_off  += __popc(bg);
                eq_off  += __popc(be);
                nan_off += __popc(bn);
            }
            const int suf_off = take_pre + tot_gt + take_mid_ninf + need_nan;
            for (int i = tid; i < take_suf; i += BLOCK) {
                out[suf_off + i] = hi + i;
            }
            return;
        }
    }

    if (hist11_check_uniform<BLOCK>(lmin, lmax, (uint32_t *) s_warp, (uint32_t *) s_eq)) {
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = lo + i;
        }
        return;
    }

    int own = 0;
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        own += s_hist[BINS - 1 - BPT * tid - j];
    }
    int total = 0;
    int above = hist11_scan_excl<BLOCK>(own, s_warp, &total);
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
        const int b = BINS - 1 - BPT * tid - j;
        const int h = s_hist[b];
        if (above < k && above + h >= k) {
            s_b_thresh = b;
            s_n_gt     = above;
            s_rem_eq   = k - above;
            s_count_eq = h;
        }
        above += h;
    }
    if (tid == 0) {
        s_out_cnt = 0;
        s_eq_cnt  = 0;
    }
    __syncthreads();

    const int  b_thresh    = s_b_thresh;
    const int  n_gt        = s_n_gt;
    const int  rem_eq      = s_rem_eq;
    const int  count_eq    = s_count_eq;
    const bool eq_fits     = (count_eq <= HIST11_EQ_CAP);
    const bool take_all_eq = (count_eq == rem_eq);
    const uint32_t key_min_eq = (uint32_t) b_thresh << 21;

    int32_t * s_out      = s_hist;
    int32_t * s_rad_hist = s_hist + 1024;

    if (eq_fits) {
        auto emit_scalar = [&](const uint32_t key, const int col, const bool in) {
            const int  bin   = in ? (int) (key >> 21) : -1;
            const bool is_gt = in && (take_all_eq ? (bin >= b_thresh) : (bin > b_thresh));
            const bool is_eq = in && (!take_all_eq) && (bin == b_thresh);
            const uint32_t bg = __ballot_sync(0xffffffffu, is_gt);
            if (bg != 0u) {
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_out_cnt, __popc(bg));
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_gt) {
                    s_out[base + __popc(bg & lt)] = col;
                }
            }
            if (!take_all_eq) {
                const uint32_t be = __ballot_sync(0xffffffffu, is_eq);
                if (be != 0u) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_eq_cnt, __popc(be));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (is_eq) {
                        const int pos = base + __popc(be & lt);
                        s_eq_key[pos] = key;
                        s_eq_col[pos] = col;
                    }
                }
            }
        };

        if (head_n > 0) {
            const bool in = tid < head_n;
            const uint32_t key = in ? hist11_ord_key(__ldg(row + lo + tid)) : 0u;
            emit_scalar(key, lo + tid, in);
        }
        for (int it = 0; it < n_vec_iters; ++it) {
            const int idx4 = it * BLOCK + tid;
            const bool in = idx4 < vec_n4;
            const int c0 = vec_c0 + (idx4 << 2);
            const float4 fv = in ? __ldg((const float4 *) (row + c0)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t k0 = in ? hist11_ord_key(fv.x) : 0u;
            const uint32_t k1 = in ? hist11_ord_key(fv.y) : 0u;
            const uint32_t k2 = in ? hist11_ord_key(fv.z) : 0u;
            const uint32_t k3 = in ? hist11_ord_key(fv.w) : 0u;
            const uint32_t kmax = max(max(k0, k1), max(k2, k3));
            if (__any_sync(0xffffffffu, in && kmax >= key_min_eq)) {
                emit_scalar(k0, c0 + 0, in && k0 >= key_min_eq);
                emit_scalar(k1, c0 + 1, in && k1 >= key_min_eq);
                emit_scalar(k2, c0 + 2, in && k2 >= key_min_eq);
                emit_scalar(k3, c0 + 3, in && k3 >= key_min_eq);
            }
        }
        if (tail_n > 0) {
            const bool in = tid < tail_n;
            const uint32_t key = in ? hist11_ord_key(__ldg(row + vec_c1 + tid)) : 0u;
            emit_scalar(key, vec_c1 + tid, in);
        }
        __syncthreads();

        if (!take_all_eq) {
            const int n_eq_iters = (count_eq + BLOCK - 1) >> 8;
            uint32_t prefix = (uint32_t) b_thresh << 21;
            uint32_t pmask  = 0xffe00000u;
            int      rank   = rem_eq;
            int      done   = 0;

            constexpr int      pass_shifts[3] = { 13, 5, 0 };
            constexpr uint32_t pass_masks[3]  = { 0xffu, 0xffu, 0x1fu };

            for (int pass = 0; pass < 3; ++pass) {
                const int      shift = pass_shifts[pass];
                const uint32_t dmask = pass_masks[pass];
                s_rad_hist[tid] = 0;
                __syncthreads();

                for (int it = 0; it < n_eq_iters; ++it) {
                    const int i = it * BLOCK + tid;
                    const bool in = i < count_eq;
                    const uint32_t key = in ? s_eq_key[i] : 0u;
                    const bool valid = in && ((key & pmask) == prefix);
                    const uint32_t bin = valid ? ((key >> shift) & dmask) : 0xffffffffu;
                    hist11_hist_add11(s_rad_hist, bin, valid);
                }
                __syncthreads();

                const int b = 255 - tid;
                const int h = s_rad_hist[b];
                int tsum = 0;
                const int abv = hist11_scan_excl<BLOCK>(h, s_warp, &tsum);
                if (abv < rank && abv + h >= rank) {
                    s_digit = (uint32_t) b;
                    s_rank  = rank - abv;
                    s_done  = (h == rank - abv) ? 1 : 0;
                }
                __syncthreads();
                prefix |= (s_digit << shift);
                pmask  |= (dmask << shift);
                rank    = s_rank;
                done    = s_done;
                __syncthreads();
                if (done) {
                    break;
                }
            }

            uint32_t col_prefix = 0u;
            uint32_t col_pmask  = 0u;
            if (!done) {
                int col_rank = rank;
                for (int pass = 0; pass < 3; ++pass) {
                    const int shift = 16 - 8 * pass;
                    s_rad_hist[tid] = 0;
                    __syncthreads();

                    for (int it = 0; it < n_eq_iters; ++it) {
                        const int i = it * BLOCK + tid;
                        const bool in = i < count_eq;
                        const uint32_t key = in ? s_eq_key[i] : 0u;
                        const uint32_t col = in ? (uint32_t) s_eq_col[i] : 0u;
                        const bool valid = in && ((key & pmask) == prefix) && ((col & col_pmask) == col_prefix);
                        const uint32_t bin = valid ? ((col >> shift) & 0xffu) : 0xffffffffu;
                        hist11_hist_add11(s_rad_hist, bin, valid);
                    }
                    __syncthreads();

                    const int h = s_rad_hist[tid];
                    int tsum = 0;
                    const int below = hist11_scan_excl<BLOCK>(h, s_warp, &tsum);
                    if (below < col_rank && below + h >= col_rank) {
                        s_digit = (uint32_t) tid;
                        s_rank  = col_rank - below;
                        s_done  = (h == col_rank - below) ? 1 : 0;
                    }
                    __syncthreads();
                    col_prefix |= (s_digit << shift);
                    col_pmask  |= (0xffu << shift);
                    col_rank    = s_rank;
                    const int cdone = s_done;
                    __syncthreads();
                    if (cdone) {
                        break;
                    }
                }
            }

            for (int it = 0; it < n_eq_iters; ++it) {
                const int i = it * BLOCK + tid;
                const bool in = i < count_eq;
                const uint32_t key = in ? s_eq_key[i] : 0u;
                const int32_t  col = in ? s_eq_col[i] : -1;
                const uint32_t mk  = key & pmask;
                const bool take = in && (mk > prefix || (mk == prefix && (done || (((uint32_t) col & col_pmask) <= col_prefix))));
                const uint32_t bt = __ballot_sync(0xffffffffu, take);
                if (bt != 0u) {
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&s_out_cnt, __popc(bt));
                    }
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (take) {
                        s_out[base + __popc(bt & lt)] = col;
                    }
                }
            }
            __syncthreads();
        }

        const int n_sort = (k <= 128) ? 128 : ((k <= 256) ? 256 : ((k <= 512) ? 512 : 1024));
        hist11_bitonic_sort_smem(s_out, k, n_sort);
        for (int i = tid; i < k; i += BLOCK) {
            out[i] = s_out[i];
        }
        return;
    }

    uint32_t prefix = (uint32_t) b_thresh << 21;
    uint32_t pmask  = 0xffe00000u;
    int      rank   = rem_eq;
    constexpr int      pass_shifts[3] = { 13, 5, 0 };
    constexpr uint32_t pass_masks[3]  = { 0xffu, 0xffu, 0x1fu };

    const int n_fb_iters = (span + BLOCK - 1) >> 8;
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass_shifts[pass];
        const uint32_t dmask = pass_masks[pass];
        s_rad_hist[tid] = 0;
        __syncthreads();

        for (int it = 0; it < n_fb_iters; ++it) {
            const int c = lo + it * BLOCK + tid;
            const bool in = c < hi;
            const uint32_t key = in ? hist11_ord_key(__ldg(row + c)) : 0u;
            const bool valid = in && ((key & pmask) == prefix);
            const uint32_t bin = valid ? ((key >> shift) & dmask) : 0xffffffffu;
            hist11_hist_add11(s_rad_hist, bin, valid);
        }
        __syncthreads();

        const int b = 255 - tid;
        const int h = s_rad_hist[b];
        int tsum = 0;
        const int abv = hist11_scan_excl<BLOCK>(h, s_warp, &tsum);
        if (abv < rank && abv + h >= rank) {
            s_digit = (uint32_t) b;
            s_rank  = rank - abv;
            s_done  = (h == rank - abv) ? 1 : 0;
        }
        __syncthreads();
        prefix |= (s_digit << shift);
        pmask  |= (dmask << shift);
        rank    = s_rank;
        const int done = s_done;
        __syncthreads();
        if (done) {
            break;
        }
    }

    const int seg = (((span + W - 1) / W) + 31) & ~31;
    const int sc0 = min(span, warp * seg);
    const int sc1 = min(span, sc0 + seg);
    int c_gt = 0, c_eq = 0;
    for (int c = sc0 + lane; c - lane < sc1; c += 32) {
        const bool in = c < sc1;
        const uint32_t mk = in ? (hist11_ord_key(__ldg(row + lo + c)) & pmask) : 0u;
        c_gt += __popc(__ballot_sync(0xffffffffu, in && mk > prefix));
        c_eq += __popc(__ballot_sync(0xffffffffu, in && mk == prefix));
    }
    int d_gt = 0, d_eq = 0, d_nan = 0;
    hist11_warp_scan3(c_gt, c_eq, 0, s_warp, s_eq, s_nan, s_tot, d_gt, d_eq, d_nan);
    int gt_off = s_warp[warp];
    int eq_off = s_eq[warp];
    int gt_rem = c_gt;
    for (int c = sc0 + lane; c - lane < sc1 && (gt_rem > 0 || eq_off < rank); c += 32) {
        const bool     in      = c < sc1;
        const uint32_t mk      = in ? (hist11_ord_key(__ldg(row + lo + c)) & pmask) : 0u;
        const bool     is_gt   = in && mk > prefix;
        const bool     is_eq   = in && mk == prefix;
        const unsigned bg      = __ballot_sync(0xffffffffu, is_gt);
        const unsigned be      = __ballot_sync(0xffffffffu, is_eq);
        const bool     keep_eq = is_eq && (eq_off + __popc(be & lt) < rank);
        const unsigned bs      = bg | __ballot_sync(0xffffffffu, keep_eq);
        if (is_gt || keep_eq) {
            out[gt_off + min(eq_off, rank) + __popc(bs & lt)] = lo + c;
        }
        const int cnt_gt = __popc(bg);
        gt_off += cnt_gt;
        gt_rem -= cnt_gt;
        eq_off += __popc(be);
    }
    (void) n_gt;
}

} // namespace

bool ggml_cuda_top_k_hist11_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst) {
    if (!hist11_enabled() || dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }

    const ggml_tensor * src0  = dst->src[0];
    const int64_t       ncols = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int64_t       k     = dst->ne[0];

    // Wide prefill rows only (nrows >= 64): narrow/decode shapes stay on the existing paths.
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) ||
        ncols <= 4096 || ncols > (1 << 24) || k < 65 || k > 1024 || k >= ncols ||
        nrows < 64 || nrows > 65535) {
        return false;
    }

    const ggml_tensor * range_mask = nullptr;
    if (src0->op == GGML_OP_LIGHTNING_INDEXER && src0->view_src == nullptr &&
        src0->ne[1] == nrows && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src0->src[3] != nullptr) {
        const ggml_tensor * m = src0->src[3];
        const bool m_immut = m->op == GGML_OP_NONE ||
            (m->op == GGML_OP_VIEW && m->view_src != nullptr && m->view_src->op == GGML_OP_NONE);
        if (m_immut && m->type == GGML_TYPE_I32 && m->data != nullptr &&
            m->ne[0] == 2 && m->ne[1] == nrows && m->ne[2] == 1 && m->ne[3] == 1 &&
            m->nb[0] == sizeof(int32_t)) {
            range_mask = m;
        }
    }

    cudaStream_t stream = ctx.stream();
    const float * src_d = (const float *) src0->data;
    int         * dst_d = (int *) dst->data;

    if (range_mask != nullptr) {
        top_k_hist11_kernel<true><<<(unsigned) nrows, 256, 0, stream>>>(
            src_d, (const int32_t *) range_mask->data, dst_d, (int) ncols, (int) k, range_mask->nb[1]);
    } else {
        top_k_hist11_kernel<false><<<(unsigned) nrows, 256, 0, stream>>>(
            src_d, nullptr, dst_d, (int) ncols, (int) k, 0);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)