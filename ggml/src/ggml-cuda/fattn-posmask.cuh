#pragma once

// posmask (plans/posmask C1): device helpers for position-derived attention masks.
// Included by fattn-vec.cuh (leaf 02a); 02b may consume these helpers read-only.
// Include AFTER fattn-common.cuh (shares FATTN_KQ_STRIDE, warp reduces, launch types).

#include <climits>

static __device__ __forceinline__ int ggml_cuda_fattn_posmask_warp_max_i32(int x) {
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        x = max(x, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, x, offset, WARP_SIZE));
    }
    return x;
}

static __device__ __forceinline__ int ggml_cuda_fattn_posmask_warp_min_i32(int x) {
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        x = min(x, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, x, offset, WARP_SIZE));
    }
    return x;
}

// Visibility predicate (master.md C1, normative). int64 intermediates: INT32_MAX sentinel cells overflow int32 subtraction.
static __device__ __forceinline__ bool ggml_cuda_fattn_posmask_visible(
        const int * GGML_CUDA_RESTRICT kpos, const int * GGML_CUDA_RESTRICT qpos, const int n_window, const int q, const int k) {
    const int kpos_k = kpos[k];
    if (kpos_k == INT32_MAX) {
        return false; // empty / foreign-sequence cell
    }
    const int64_t d = (int64_t) qpos[q] - (int64_t) kpos_k;
    return d >= 0 && d < (int64_t) n_window;
}

// Replace for flash_attn_mask_to_KV_max under posmask: per (query tile, sequence) the row count after the last
// KV tile (FATTN_KQ_STRIDE wide) that ANY query of the tile can possibly see. Interior window holes stay in range,
// same granularity as the mask scanner: rows past the bound are provably invisible to every query of the tile.
// Depends only on qpos/kpos contents, never on grid width or batch size -> batch-invariant (WS47 rule).
//   klen: K rows (multiple of FATTN_KQ_STRIDE, enforced at dispatch)
//   n_queries: Q->ne[1]; tail tiles may be partial, qpos indices clamped (duplicates cannot widen the bound)
template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_kpos_to_KV_max(
        const int * kpos_ptr, const int * qpos_ptr, int * KV_max_ptr, const int klen, const int n_queries, const int n_window) {
    const int * GGML_CUDA_RESTRICT kpos   = kpos_ptr;
    const int * GGML_CUDA_RESTRICT qpos   = qpos_ptr;
    int *       GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int64_t q0       = (int64_t) blockIdx.x*ncols1;
    const int     sequence = blockIdx.y;
    const int     tid      = threadIdx.x;

    __shared__ int qvals[ncols1];
    if (tid < ncols1) {
        const int64_t qi = (q0 + tid) < (int64_t) n_queries ? (q0 + tid) : ((int64_t) n_queries - 1);
        qvals[tid] = qpos[qi];
    }

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 0;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int qmin = INT_MAX;
    int qmax = INT_MIN;
#pragma unroll
    for (int j = 0; j < ncols1; ++j) {
        qmin = min(qmin, qvals[j]);
        qmax = max(qmax, qvals[j]);
    }

    const int nwarps_block = (FATTN_KQ_STRIDE/2)/WARP_SIZE;

    int KV_max_sj = (klen/FATTN_KQ_STRIDE - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        // max/min over non-sentinel kpos in the tile, 2 cells per thread (FATTN_KQ_STRIDE/2 threads):
        int kmax_v = INT_MIN;
        int kmin_v = INT_MAX;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int k = KV_max_sj + 2*tid + s;
            const int kp = (k < klen) ? kpos[k] : INT32_MAX;
            if (kp != INT32_MAX) {
                kmax_v = max(kmax_v, kp);
                kmin_v = min(kmin_v, kp);
            }
        }
        kmax_v = ggml_cuda_fattn_posmask_warp_max_i32(kmax_v);
        kmin_v = ggml_cuda_fattn_posmask_warp_min_i32(kmin_v);

        // Over-approximate "tile has a visible cell": false => every (q,k) pair is out of range for all four reasons
        // (all-sentinel, all d<0, or all d>=n_window via the int64 bound below). True may still be fully invisible
        // (interleaved positions); that only loses a skip, never correctness.
        const bool warp_visible = kmin_v != INT_MAX &&
            (int64_t) kmin_v <= (int64_t) qmax &&
            (int64_t) qmin - (int64_t) kmax_v < (int64_t) n_window;

        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = warp_visible;
        }
        __syncthreads();

        int tile_visible = 0;
        for (int w = 0; w < nwarps_block; ++w) {
            tile_visible = tile_visible || buf_iw[w];
        }
        __syncthreads();

        if (tile_visible) {
            break;
        }
    }

    // Loop ended on the first (lowest-index) trailing-visible tile, or ran past 0 => no visible tile, KV_max = 0.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (tid != 0) {
        return;
    }

    KV_max[int64_t(sequence)*gridDim.x + blockIdx.x] = KV_max_sj;
}

// Extended vec kernel arg list: legacy fattn_kernel_t (fattn-common.cuh) + posmask tail. Keep in sync with flash_attn_ext_vec.
// posmask vec kernel ABI = upstream fattn_kernel_t + the posmask tail (kpos/qpos/n_window).
using fattn_posmask_vec_kernel_t = void (*)(
        const float2 * __restrict__ Q,
        const char   * __restrict__ K,
        const char   * __restrict__ V,
        const half   * __restrict__ mask,
        const float  * __restrict__ sinks,
        const int    * __restrict__ KV_max,
        const int    * __restrict__ KV_rows,
        float        * __restrict__ dst,
        float2       * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias,
        const int * __restrict__ kpos, const int * __restrict__ qpos, const int n_window);
