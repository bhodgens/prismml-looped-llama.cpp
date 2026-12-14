// kvq WMMA resident-tile scan (issue #67 round 3, HIP gfx12 only)
//
// Reads the pre-decoded f16 resident tiles written at publish time (llama-kvq-store)
// instead of scalar-decoding q8_0 rows per lane, removing the fill-bound decode of the
// resident scan. The WMMA feeds are the rev-2 probe's validated fill maps
// (.scratch/wmma-r2-report.md, nmse 0.0 on gfx1201):
//   fragment element (lane L, elem f) = logical cell [8*(L/16)+f][L%16]
//   A operand fed transposed ((i,j) <- X[j][i]), B direct, D = A*B
//   online softmax with a GLOBAL running max (a shrinking tile max overflows at
//   the f16 logit scales), alpha of the output tile folded into the carried fragment
// K tiles are row-major [D, cap16] (the A feed reads them transposed), V tiles are
// dim-major [cap16, D] (the A feed reads the V^T chunk in the probe's exact shape).
// Rows are gated by ridx like the SIMT resident scan: a slot is live iff
// 0 <= ridx[slot] < ncs, so stale tile content of forgotten/empty slots never lands.
// The partials go to the exact slots of the SIMT resident scan (po/pm/pz, the
// dim-domain layout), so kvq_final and the rest of the shared op body are unchanged.
//
// CUDA never compiles the device bodies (NO_DEVICE_CODE stubs); the sm_70 and Ampere
// paths are untouched.

// kvq-attn-wmma.cuh - HIP/RDMA4 WMMA resident-tile kernel + the tile launcher policy
// for the kvq packed attention (issue #67 round 3). Textually included by
// kvq-coarse-sm70.cu after kvq-attn-launch.cuh (the shared op body and kvq_args live
// there; kvq_launch_simt is a static of that TU). On CUDA/non-RDNA4 targets the
// WMMA kernel compiles to stubs and the tile policy aborts if ever dispatched.
#ifndef KVQ_ATTN_WMMA_CUH
#define KVQ_ATTN_WMMA_CUH

#include "kvq-attn.cuh"
#include "kvq-attn-launch.cuh"

// RDNA4 w32 only (CA-12: the RDNA3 builtin fails to compile for gfx1201)
// HIP build: the policy + kernel are compiled on gfx1201 targets (the builtin is
// gfx12-only); the kernel body self-guards on __gfx1201__ so non-RDNA4 HIP targets
// (gfx1151 Strix) get a trap instead of wrong code. The dispatcher additionally
// checks cc via kvq_attn_tile_wmma_ready_cc at runtime.
#if defined(GGML_USE_HIP)
#define KVQ_TILE_WMMA_AVAILABLE 1
#else
#define KVQ_TILE_WMMA_AVAILABLE 0
#endif

#if KVQ_TILE_WMMA_AVAILABLE
using kvq_halfx8_t  = __attribute__((ext_vector_type(8))) _Float16;
using kvq_floatx8_t = __attribute__((ext_vector_type(8))) float;

// the gfx12 builtin: D = A*B (NOT A*B^T), w32
static __device__ __forceinline__ kvq_floatx8_t kvq_tile_mma(kvq_floatx8_t acc,
        const kvq_halfx8_t & a, const kvq_halfx8_t & b) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
}

// fill one A fragment transposed ((i,j) <- X[j][i]) from an image X [16][LD]:
// along f runs i (the fragment row half), j (lane) is the other index. With
// X = K [row][dim] this is the L-stage recipe; with X = V [dim][row] it is the
// V-stage recipe (V^T chunk) - both proven in the rev-2 probe.
template <int LD>
static __device__ __forceinline__ kvq_halfx8_t kvq_tile_feed_a(const _Float16 * x, const int lane) {
    _Float16 t[8] __attribute__((aligned(16)));
    const int i = 8*(lane/16);
    const int j = lane % 16;
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        t[f] = x[(size_t) j*LD + i + f]; // X[j][i + f]
    }
    return *(const kvq_halfx8_t *) t;
}

// V-stage A feed: dim-major tile X = V [row][dim] with RUNTIME row stride (cap16).
// Fragment (lane L, elem f) -> A[8*(L/16)+f][L%16] = X[L%16][8*(L/16)+f].
static __device__ __forceinline__ kvq_halfx8_t kvq_tile_feed_a_rows(const _Float16 * x, const int ld, const int lane) {
    _Float16 t[8] __attribute__((aligned(16)));
    const int i = 8*(lane/16);
    const int j = lane % 16;
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        t[f] = x[(size_t)(i + f)*ld + j]; // X[j][i + f] = V[row i+f][dim j]
    }
    return *(const kvq_halfx8_t *) t;
}

// fill one B fragment direct ((i,j) <- Y[i][j]) from an image Y [16][LD]
template <int LD>
static __device__ __forceinline__ kvq_halfx8_t kvq_tile_feed_b(const _Float16 * y, const int lane) {
    _Float16 t[8] __attribute__((aligned(16)));
    const int i = 8*(lane/16);
    const int j = lane % 16;
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        t[f] = y[(size_t) (i + f)*LD + j]; // Y[i + f][j]
    }
    return *(const kvq_halfx8_t *) t;
}
#endif // KVQ_TILE_WMMA_AVAILABLE

// WMMA resident scan: one 4-warp block per KVQ_RROWS row block, warp = one 16-column
// group (N is a multiple of 16 by the gate; columns past a.cols are padding: masked
// dead, their partials never reach the output). Per 16-row tile: chained L mma over
// D/16 dim chunks, online softmax (U read: lane lc holds one column's 8 rows plus its
// half-twin at lane^16), V mma with the tile alpha folded into the carried fragment.
template <int KVQ_D, int N, bool MS>
static __global__ void __launch_bounds__(KVQ_NTHREADS) kvq_resident_wmma(const kvq_args a0,
        const ggml_fp16_t * tk16, const ggml_fp16_t * tv16, const int part0, const int rows_blk) {
#if KVQ_TILE_WMMA_AVAILABLE && defined(__gfx1201__)
    constexpr int KVQ_NGRP  = KVQ_NTHREADS/32; // warps = column groups of 16
    constexpr int KVQ_PITCH = 17;              // LDS pitch of the 16x16 P tile (bank spread)
    constexpr int KVQ_MI    = KVQ_D/16;        // chained mma per tile

    static_assert(KVQ_D % 16 == 0, "the tile scan chains D/16 mma");

    const int bx   = blockIdx.x;
    const int g    = blockIdx.y;
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int tid  = threadIdx.x;
    const int w    = tid/32;
    const int lane = tid % 32;
    const int c0   = w*16; // the group's first column of N

    const int r0 = bx*rows_blk;
    const int r1 = min(a.cap, r0 + rows_blk);

    __shared__ _Float16 sP[KVQ_NGRP][16*KVQ_PITCH]; // P tile of the group, row pitch 17
    __shared__ float    sAl[KVQ_NGRP][16];          // per-column alpha of the tile
    __shared__ _Float16 sQ16[KVQ_NGRP][16*KVQ_D];   // f16 q of the group's columns

    const int rh  = lane/16;
    const int lc  = lane % 16;
    const int col = c0 + lc;

    // stage the f16 q of the group's 16 columns once (the B feed of the L mma)
    for (int e = lane; e < 16*KVQ_D; e += 32) {
        const int n  = e/KVQ_D;
        const int d  = e % KVQ_D;
        const int nn = c0 + n;
        float qv = 0.0f;
        if (nn < a.cols) {
            const int h = g*a.n_rep + nn % a.n_rep;
            qv = a.q[d + h*a.q_nb1 + (nn/a.n_rep)*a.q_nb2];
        }
        sQ16[w][n*KVQ_D + d] = (_Float16) qv;
    }

    float mU = -INFINITY, zU = 0.0f;
    kvq_floatx8_t oacc[KVQ_MI];
#pragma unroll
    for (int k = 0; k < KVQ_MI; ++k) {
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            oacc[k][f] = 0.0f;
        }
    }

    const _Float16 * tk = (const _Float16 *) a.tk16 + (int64_t) g*a.tk_nb2;
    const _Float16 * tv = (const _Float16 *) a.tv16 + (int64_t) g*a.tv_nb2;
    const bool      vgain = !a.no_vgain;
    const _Float16 * vg   = (const _Float16 *) a.tk16 + (int64_t) g*a.tk_nb2 + (int64_t) (a.tk_cap - 1)*KVQ_D; // the gain words: tk16's last tile row

    __syncthreads(); // sQ16 visible to the whole block before the tile loop

    for (int tr = r0; tr < r1; tr += 16) {
        const int nr = (int) min(16, r1 - tr);
        // liveness of my 8 rows (the U read): in the block range and ridx-listed.
        // Stale tile content of forgotten slots never lands, exactly like the SIMT
        // resident scan's row = -1 gate.
        int live[8];
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            const int rr = 8*rh + f;
            bool ok = rr < nr;
            if (ok) {
                const int32_t idx = a.ridx[(int64_t) (tr + rr) + g*a.ridx_nb1];
                ok = idx >= 0 && idx < a.ncs;
            }
            live[f] = ok ? 1 : 0;
        }
        // phase L: logits[16 rows][16 cols] = sum_d K[tr + r][d] * Q[c][d], chained D/16 mma.
        // A = K chunk [16 rows x 16 dims], fed transposed; B = Q chunk [16 dims x 16 cols], direct.
        kvq_floatx8_t acc = {};
        for (int kc = 0; kc < KVQ_MI; ++kc) {
            acc = kvq_tile_mma(acc,
                kvq_tile_feed_a<KVQ_D>(tk + (int64_t) tr*KVQ_D + kc*16, lane),
                kvq_tile_feed_b<KVQ_D>(sQ16[w] + kc*16, lane));
        }
        // phase S: the fragment logits to f32 with the mask term, online softmax over
        // the tile rows with a GLOBAL running max (the rev-2 overflow fix)
        float x[8];
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            const int rr = 8*rh + f;
            x[f] = live[f] ? acc[f]*a.scale2
                + (col < a.cols && a.mask ? KVQ_LOG2E*__half2float(a.mask[(int64_t) (tr + rr) + (col/a.n_rep)*a.mask_nb1]) : 0.0f)
                : -INFINITY;
        }
        float mx = x[0];
#pragma unroll
        for (int f = 1; f < 8; ++f) {
            mx = fmaxf(mx, x[f]);
        }
        mx = fmaxf(mx, kvq_shfl_xor_full(mx, 16)); // the half-twin lane completes the column max
        const float mxg = fmaxf(mU, mx);
        const float al  = mU == -INFINITY ? 0.0f : exp2f(mU - mxg);
        float zs = 0.0f;
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            zs += live[f] && x[f] > -INFINITY ? exp2f(x[f] - mxg) : 0.0f;
        }
        zs += kvq_shfl_xor_full(zs, 16);
        mU = mxg;
        zU = zU*al + zs;
        sAl[w][lc] = al;
        // P into LDS, dead rows weighted 0, the V gain folded (the SIMT shape)
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            const int rr = 8*rh + f;
            const float p  = live[f] && col < a.cols ? exp2f(x[f] - mxg) : 0.0f;
            const float ga = live[f] && vgain ? __half2float(vg[tr + rr]) : 1.0f;
            sP[w][(8*rh + f)*KVQ_PITCH + lc] = (_Float16) (p*ga);
        }
        __syncwarp();
        // phase V: O[dim chunk][16 cols] = sum_row V[tr + row][dim] * P[row][col], one mma
        // per dim chunk. A = V^T chunk [16 dims x 16 rows]: the probe's V recipe feeds
        // A(i,j) <- V[dim kc*16 + j][row i] - i.e. kvq_tile_feed_a over the DIM-MAJOR
        // tile X = V ([dim][row], LD = cap16) with the same transposed rule. B = P direct.
        for (int kc = 0; kc < KVQ_MI; ++kc) {
            kvq_floatx8_t o = kvq_tile_mma({},
                kvq_tile_feed_a_rows(tv + (int64_t) kc*16*a.tv_cap + tr, a.tv_cap, lane),
                kvq_tile_feed_b<KVQ_PITCH>(sP[w], lane));
            const float ai = sAl[w][lc];
#pragma unroll
            for (int f = 0; f < 8; ++f) {
                oacc[kc][f] = oacc[kc][f]*ai + o[f];
            }
        }
        __syncwarp();
    }

    // epilogue: the exact partial slots of the SIMT resident scan
    const int64_t ip = (int64_t) g*a.n_part + part0 + bx;
    if (col < a.cols) {
        a.pm[ip*a.N + col] = mU;
        a.pz[ip*a.N + col] = zU;
#pragma unroll
        for (int k = 0; k < KVQ_MI; ++k) {
#pragma unroll
            for (int f = 0; f < 8; ++f) {
                a.po[(ip*a.N + col)*KVQ_D + k*16 + 8*rh + f] = oacc[k][f];
            }
        }
    }
#else
    GGML_UNUSED_VARS(a0, tk16, tv16, part0, rows_blk);
    // compiled for a non-gfx1201 HIP target: trap rather than compute garbage
    GGML_UNUSED_VARS(a0, tk16, tv16, part0, rows_blk);
    NO_DEVICE_CODE;
#endif // KVQ_TILE_WMMA_AVAILABLE
}

// the launch-seam policy of the shared op body for a tile-ready device: the resident
// scan swaps to the WMMA tile kernel; everything else (coarse, tail, score, prep,
// merge, final) runs through the proven SIMT launcher of kvq-coarse-sm70.cu.
struct kvq_launcher_tile_wmma {
    template <int KVQ_D, int N, bool MS>
    static void call(const kvq_args & a, const bool attn, const bool score, const bool topk, const int n_top,
            const int stripe_chunks, const kvq_src & src_res, const kvq_src & src_tail,
            ggml_cuda_pool & pool, float * dst_d, cudaStream_t stream, cudaStream_t side) {
#if KVQ_TILE_WMMA_AVAILABLE
        if constexpr (N % 16 != 0) {
            // the resident wmma kernel needs one warp per 16 columns; odd column
            // counts (the D=128 arm instantiates N=8) stay on the plain SIMT scan
            kvq_launch_simt<KVQ_D, N, MS>(a, attn, score, topk, n_top, stripe_chunks,
                    src_res, src_tail, pool, dst_d, stream, side, nullptr);
            return;
        }
        kvq_launch_simt<KVQ_D, N, MS>(a, attn, score, topk, n_top, stripe_chunks,
                src_res, src_tail, pool, dst_d, stream, side,
                a.tk16 != nullptr ? &kvq_resident_wmma<KVQ_D, N, MS> : nullptr);
#else
        GGML_UNUSED_VARS(a, attn, score, topk, n_top, stripe_chunks, src_res, src_tail, pool, dst_d, stream, side);
        GGML_UNUSED_VARS(a, attn, score, topk, n_top, stripe_chunks, src_res, src_tail, pool, dst_d, stream, side);
        NO_DEVICE_CODE;
#endif
    }
};

#endif // KVQ_ATTN_WMMA_CUH
