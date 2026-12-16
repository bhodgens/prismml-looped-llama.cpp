// kvq two-tier attention: shared host/kernel seam (plans/kvq leaf 02a)
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// (ported from the JetBrains-Hardware/llama.cpp kvq-attn.cu snapshot, see kvq-attn.cu provenance)
//
// Everything in here is arch-neutral (no cp.async / mma / ldmatrix): the argument
// layout, the per-tile softmax helpers, the prep / merge / combine / final / score
// kernels and the launch plumbing around them. Leaf 02b (sm_70 SIMT kernels in
// kvq-coarse-sm70.cu) consumes this header read-only and composes its own launch
// sequence from the same pieces; the Ampere-only kernels live in kvq-attn.cu.

#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"

#include "kvq-attn.cuh" // common.cuh + the per-cc capability gate (kvq_attn_supported_cc)
#include "cp-async.cuh" // CP_ASYNC_AVAILABLE (NVIDIA-only, common.cuh:332) for the commit-group shim

#include <algorithm>
#include <cstdlib>

#define KVQ_T        64          // rows per tile
#define KVQ_WARPS    4
#define KVQ_NTHREADS (KVQ_WARPS*WARP_SIZE)
#define KVQ_LDP      (KVQ_T + 8) // halves per column of the P tile
#define KVQ_LDR      (KVQ_T + 8) // words per word of the word-major staging of packed rows
#define KVQ_NBUF     2           // staging buffers of the coarse kernel
#define KVQ_PROWS    64          // precise rows per block (tail rows)
#define KVQ_RROWS    256         // q8_0 resident rows per block of kvq_precise_m
#define KVQ_LOG2E    1.4426950408889634f
#define KVQ_FB       32          // precise partials per batch of loads in kvq_final

#define KVQ_MAX_STREAM GGML_KVQ_MAX_STREAM

// #68 loopres leaf 03 (design 4.3, audit sec 3): the decode double-read. The
// flag + delta-plane bits ride op mode (GGML_KVQ_LOOPRES in ggml.h, plane =
// op_params[15]); the alias operand set is src[10..12] (GGML_MAX_SRC 13, this
// tree). today's behavior off the flag: byte-for-byte.
// Streams (the sequences of a ubatch). The host fields below are the LAYOUT: the largest numbers over the streams, they size the
// grids and the scratch buffers (one slice of each buffer per stream). Each kernel block works on one stream s = a grid index
// and first builds its view (kvq_sview): the pointers of the stream, and the LOGICAL numbers of the stream (ncs ... cblk), the
// values a single-stream call with the n_coarse of this stream would have. The arithmetic of a stream only depends on its own
// logical numbers, so its output is the same bits as that of a call without the other streams.
struct kvq_args {
    int G, n_rep, L, cols, N, n_head;
    int n_coarse, n_crow, n_chunk, n_cbpc, rows_blk, n_tiles_blk, n_cblk; // layout: n_coarse, n_chunk, ... are the largest of the streams
    int n_tail, cap, n_rblk, n_tblk, n_part;
    int S;
    int nc_s[KVQ_MAX_STREAM];       // coarse rows of each stream
    int rows_s[KVQ_MAX_STREAM];     // rows per coarse block of each stream (kvq_rows_per_block of its n_coarse)
    int64_t q_nb3, mask_nb3, pt_nb1, ridx_nb2; // stream strides, in elements
    // logical numbers of the stream of a block (kvq_sview)
    int s, ncs, nck, cbpc, rows, tiles, cblk;
    int nwk, nwv, nrk, nrv; // words per packed K/V row, word rows of the K/V staging
    bool no_vgain;
    float scale2;           // scale*log2(e)

    const float * q; int64_t q_nb1, q_nb2;          // in elements
    const char  * kc; int64_t kc_nb1, kc_nb2, kc_nb3; // kc_nb3: one page
    const char  * vc; int64_t vc_nb1, vc_nb2, vc_nb3;
    // #68 loopres (GGML_KVQ_LOOPRES): the pass-p delta rows of the same page/row
    // index space (L1 aliasing), decode: row_hat = dequant(anchor) + dequant(delta_p)
    const char  * dk; int64_t dk_nb1, dk_nb2, dk_nb3; // i32 [nwdk, C, G, n_pages]
    const char  * dv; int64_t dv_nb1, dv_nb2, dv_nb3; // i32 [nwvd + 1, C, G, n_pages] (gain word last)
    const int8_t * dtab;                              // refit_slot [2*G][1] kernel-layout rows: step*scale f32[D] + bits u8[D]
    int64_t dtab_nb1;                                 // in bytes, one (head, K/V) row
    int loopres;                                      // 0: anchor only (today), 1: pass-p double-read
    int lr_plane;                                     // 0-based delta plane (op_params[15])
    int nwdk, nwvd;                                   // delta K words, delta V words (no gain)
    int n_planes;                                     // delta planes per dtab slot group
    int nst_dk, nst_dv;                               // stored components of the delta K/V tables
    const int32_t * pt;                             // logical chunk -> physical page of the codes and tables
    const int8_t * tinv; int64_t tinv_nb2, tinv_nb3; // in elements
    const float * taux; int64_t taux_nb2, taux_nb3; // in elements
    const int32_t * ridx; int64_t ridx_nb1;         // in elements
    const half  * mask; int64_t mask_nb1;           // in elements
    bool          mask_tail_only;

    // issue #67 round 3: pre-decoded f16 resident tiles (null = the q8_0 resident scan).
    // tk16 row-major [D, cap16] + the gain words of V in the last tile row, tv16 dim-major
    // [cap16, D]; the strides are in elements.
    const void * tk16 = nullptr;
    const void * tv16 = nullptr;
    int64_t      tk_nb1 = 0, tk_nb2 = 0;
    int64_t      tv_nb2 = 0;
    int          tk_cap = 0, tv_cap = 0;

    float    * qtf;   // [n_chunk*G][N][D] qt in f32
    float    * kmax;  // [n_chunk*G][D/32][N] max |qt| per slice of 32 components
    float    * kmu;   // [n_chunk*G][N] q . mu
    uint4    * kpair; // [n_chunk*G][D/2] per component pair: word*LDR, shift | bits of the first << 8, masks, offsets (half2)
    uint2    * vfld;  // [n_chunk*G][D] per component: word*LDR | shift << 16 | mask << 24, offset (half2)
    int      * nst;   // [n_chunk*G][2]: stored components of K, V
    uint32_t * resmap; int nres_words;

    float * po; float * pm; float * pz; // partials [G][n_part][N][D], [G][n_part][N]
    float * pmc; float * pzc;           // coarse score normalizers [G][n_cblk][N]
    float * cy;                         // merged coarse partials y = O*step [G][n_chunk][N][D]
    float * co; float * cm; float * cz; // chunks [G][n_chunk][N][D], [G][n_chunk][N]
    half  * scp; float * scm;           // score weights [G][scp_rows][N], tile max [G][scm_cblk*n_tiles_blk][cols]
    float * scs;                        // score normalizers [G][2][N]
    int scp_rows, scm_cblk, score_rows, n_sink;

    float * dst_attn;
    float * dst_lse;
    int64_t dst_nb3;
    float * dst_score;
};

// precise row source: resident slots (row index from ridx) or tail rows
struct kvq_src {
    const char * k; int64_t k_nb1, k_nb2, k_nb3; // k_nb3, v_nb3: bytes from stream to stream
    const char * v; int64_t v_nb1, v_nb2, v_nb3;
    int  n_rows;
    bool res;
};

// the view of stream s: pointers moved to the stream, logical numbers set (see kvq_args)
template <int KVQ_D>
static __device__ __forceinline__ kvq_args kvq_sview(const kvq_args & a0, const int s) {
    kvq_args a = a0;
    const int64_t G = a0.G, N = a0.N;
    const int64_t tabs = (int64_t) a0.n_chunk*G;

    a.s    = s;
    a.ncs  = a0.nc_s[s];
    a.nck  = (a.ncs + a0.n_crow - 1)/a0.n_crow;
    a.rows = a0.rows_s[s];
    a.tiles = a.rows/KVQ_T;
    a.cbpc = a.nck > 0 ? (min(a0.n_crow, a.ncs) + a.rows - 1)/a.rows : 0;
    a.cblk = a.nck*a.cbpc;

    a.q    = a0.q + s*a0.q_nb3;
    a.mask = a0.mask ? a0.mask + s*a0.mask_nb3 : nullptr;
    a.pt   = a0.pt ? a0.pt + s*a0.pt_nb1 : nullptr;
    a.ridx = a0.ridx ? a0.ridx + s*a0.ridx_nb2 : nullptr;

    a.qtf   = a0.qtf   + s*tabs*N*KVQ_D;
    a.kmax  = a0.kmax  + s*tabs*(KVQ_D/WARP_SIZE)*N;
    a.kmu   = a0.kmu   + s*tabs*N;
    a.kpair = a0.kpair + s*tabs*(KVQ_D/2);
    a.vfld  = a0.vfld  + s*tabs*KVQ_D;
    a.nst   = a0.nst   + s*tabs*2;
    a.resmap = a0.resmap + s*G*a0.nres_words;
    a.po  = a0.po  + s*G*a0.n_part*N*KVQ_D;
    a.pm  = a0.pm  + s*G*a0.n_part*N;
    a.pz  = a0.pz  + s*G*a0.n_part*N;
    a.pmc = a0.pmc + s*G*a0.n_cblk*N;
    a.pzc = a0.pzc + s*G*a0.n_cblk*N;
    a.cy  = a0.cy  + s*G*a0.n_chunk*N*KVQ_D;
    a.co  = a0.co  + s*G*a0.n_chunk*N*KVQ_D;
    a.cm  = a0.cm  + s*G*a0.n_chunk*N;
    a.cz  = a0.cz  + s*G*a0.n_chunk*N;
    a.scp = a0.scp ? a0.scp + s*G*a0.scp_rows*N : nullptr;
    a.scm = a0.scm ? a0.scm + s*G*a0.scm_cblk*a0.n_tiles_blk*a0.cols : nullptr;
    a.scs = a0.scs + s*G*2*N;
    a.dst_attn  = a0.dst_attn  ? a0.dst_attn  + s*a0.dst_nb3 : nullptr;
    a.dst_lse   = a0.dst_lse   ? a0.dst_lse   + s*a0.dst_nb3 : nullptr;
    a.dst_score = a0.dst_score ? a0.dst_score + s*(int64_t) a0.score_rows*G*a0.L : nullptr;
    return a;
}

// MS: the call has several streams, every block builds its view; one stream: the host fields are the logical numbers (kvq_args::s ... cblk
// are set by the host), the arguments are used as they are, the code of the single-stream call
template <int KVQ_D, bool MS>
static __device__ __forceinline__ const kvq_args & kvq_view(const kvq_args & a0, const int s, kvq_args & tmp) {
    if constexpr (MS) {
        tmp = kvq_sview<KVQ_D>(a0, s);
        return tmp;
    } else {
        return a0;
    }
}

// f16 scale of the qt of one column: max |qt| to [2^14, 2^15)
template <int KVQ_D>
static __device__ __forceinline__ float kvq_qscale(const float * kmax, const int N) {
    float mx = 0.0f;
#pragma unroll
    for (int sl = 0; sl < KVQ_D/32; ++sl) {
        mx = fmaxf(mx, kmax[sl*N]);
    }
    int e = 0;
    frexpf(mx, &e);
    return mx > 0.0f ? ldexpf(1.0f, 15 - e) : 1.0f;
}

static __device__ __forceinline__ float kvq_exp2(const float x) {
    return x == -INFINITY ? 0.0f : exp2f(x);
}

// HIP (leaf 06): the fork treats __byte_perm as NVIDIA-side-only (mmq-load-tiles.cuh:52-83 guards
// it with ggml_hip_perm, mmq.cuh:1571 excludes its funnelshift user from HIP) - hip-feasibility.md
// R5's "native under clang-HIP" cites that NVIDIA-only file, so do not rely on it. Re-derived vs the
// PTX prmt/byteperm semantics: CUDA nibble k of sel (0-3 -> byte k of a, 4-7 -> byte k-4 of b) maps
// 1:1 onto ggml_hip_perm(hi=b, lo=a) with the nibble widened to a selector byte (0-3 -> lo=a bytes,
// 4-7 -> hi=b bytes); call sites pass 0x5410 = (a.lo16 | b.lo16<<16), equal on both arms.
static __device__ __forceinline__ uint32_t kvq_byte_perm(const uint32_t a, const uint32_t b, const uint32_t sel) {
#if defined(GGML_USE_HIP)
    // CUDA __byte_perm indexes bytes with a 4-bit nibble per output byte (bits 4*i..4*i+3);
    // v_perm_b32 uses a full byte per output byte (vecdotq call sites pass 0x07070707-style
    // selectors). 0x5410 is nibbles 0,1,4,5 = the two halves of one 32-bit field: byte i of the
    // AMD selector must carry the nibble, else the high output bytes read the wrong lanes.
    const uint32_t amd = ((sel      ) & 7u)       | (((sel >>  4) & 7u) <<  8)
                       | ((sel >>  8) & 7u) << 16 | (((sel >> 12) & 7u) << 24);
    return ggml_hip_perm(b, a, amd);
#else
    return __byte_perm(a, b, sel);
#endif // defined(GGML_USE_HIP)
}

// (b:a) >> sh truncated to 32 bits. CUDA __funnelshift_r = shf.r.wrap (shift & 31; the clamp form
// is __funnelshift_rc, min(sh,32)); kvq call sites pack bits/sel info above bit 7 (m.y = (o%32) |
// (b0 << 8)), all real shifts are 0..31, so mask-the-low-byte + clamp-to-32 equals the wrap arm.
static __device__ __forceinline__ uint32_t kvq_funnelshift_r(const uint32_t a, const uint32_t b, const uint32_t sh) {
#if defined(GGML_USE_HIP)
    const uint32_t s = (sh & 0xFFu) > 32 ? 32 : (sh & 0xFFu);
    return s == 0 ? a : (s == 32 ? b : ((a >> s) | (b << (32 - s))));
#else
    return __funnelshift_r(a, b, sh);
#endif // defined(GGML_USE_HIP)
}

// a field u is extracted one bit early (the staging has a leading word) into bits 1.. of a 16-bit lane,
// 0x6001 | u << 1 is the f16 value 512 + u + 0.5, minus sub = 512 + 2^(bits-1) (512.5 for 0 bits) gives code + 0.5 exactly
static __device__ __forceinline__ uint32_t kvq_to_half2(const uint32_t y, const uint32_t sub) {
    const half2 h = __hsub2(*(const half2 *) &y, *(const half2 *) &sub);
    return *(const uint32_t *) &h;
}

// code + 0.5 of a component pair from the 32 bits at its offset
static __device__ __forceinline__ uint32_t kvq_pair(const uint32_t lo, const uint32_t hi, const uint4 m) {
    const uint32_t x = kvq_funnelshift_r(lo, hi, m.y);
    const uint32_t y = (kvq_byte_perm(x, x >> (m.y >> 8), 0x5410) & m.z) | 0x60016001u;
    return kvq_to_half2(y, m.w);
}

// code + 0.5 of one component in two rows (lo/hi words of both rows), sh = shift, mk = masks
static __device__ __forceinline__ uint32_t kvq_rows(const uint2 lo, const uint2 hi, const uint32_t sh, const uint32_t mk, const uint32_t sub) {
    const uint32_t ua = kvq_funnelshift_r(lo.x, hi.x, sh);
    const uint32_t ub = kvq_funnelshift_r(lo.y, hi.y, sh);
    return kvq_to_half2((kvq_byte_perm(ua, ub, 0x5410) & mk) | 0x60016001u, sub);
}

// full-warp xor shuffle: CUDA's 3-arg form is fine, but the fork's hip.h macro takes the width
// argument (3-arg call sites are NVIDIA-only, see top-k-select.cuh); width = WARP_SIZE = 32 =
// the RDNA wave32 lane groups this code assumes, so both forms move the same lanes
template <typename T>
static __device__ __forceinline__ T kvq_shfl_xor_full(const T x, const int offset) {
#if defined(GGML_USE_HIP)
    return __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, x, offset, WARP_SIZE);
#else
    return __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, x, offset);
#endif // defined(GGML_USE_HIP)
}

// issue #67 round 3: the optional WMMA tile resident scan (kvq-attn-wmma.cu). The
// launcher policy hands in the kernel (or null for the proven SIMT resident scan);
// everything downstream of the partials is shared.
template <int KVQ_D, int N, bool MS>
using kvq_res_scan = void (*)(const kvq_args, const ggml_fp16_t *, const ggml_fp16_t *, const int, const int);

// max over the rows of a tile per column of this lane, written to s_red [WARPS][N] by lanes 0..3
// NS: row stride of s_red (columns of the block)
template <int NT, int NS = NT*8>
static __device__ __forceinline__ void kvq_tile_max(const float (&x)[NT][4], float * s_red, const int w, const int lane) {
    constexpr int N = NS;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float mx = fmaxf(x[j][c], x[j][c + 2]);
            mx = fmaxf(mx, kvq_shfl_xor_full(mx, 4));
            mx = fmaxf(mx, kvq_shfl_xor_full(mx, 8));
            mx = fmaxf(mx, kvq_shfl_xor_full(mx, 16));
            if (lane < 4) {
                s_red[w*N + 8*j + 2*lane + c] = mx;
            }
        }
    }
}

// online softmax update after kvq_tile_max and a barrier; x is overwritten with p, returns whether any alpha != 1 in the warp
template <int NT, int NS = NT*8>
static __device__ __forceinline__ bool kvq_tile_update(float (&x)[NT][4], float (&m)[NT][2], float (&z)[NT][2], float (&alpha)[NT][2],
        const float * s_red, const int lane) {
    constexpr int N = NS;
    const int t4 = lane % 4;
    bool rescale = false;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float mx = m[j][c];
#pragma unroll
            for (int ww = 0; ww < KVQ_WARPS; ++ww) {
                mx = fmaxf(mx, s_red[ww*N + 8*j + 2*t4 + c]);
            }
            alpha[j][c] = mx == m[j][c] ? 1.0f : kvq_exp2(m[j][c] - mx);
            rescale = rescale || mx != m[j][c];
            m[j][c] = mx;
            const float pa = mx == -INFINITY ? 0.0f : kvq_exp2(x[j][c]     - mx);
            const float pb = mx == -INFINITY ? 0.0f : kvq_exp2(x[j][c + 2] - mx);
            x[j][c]     = pa;
            x[j][c + 2] = pb;
            z[j][c] = z[j][c]*alpha[j][c] + pa + pb;
        }
    }
    return __any_sync(GGML_CUDA_FULL_THREAD_MASK, rescale);
}

// sum of z over the rows of the block, written by the lanes of warp 0 that own the columns
template <int NT, int NS = NT*8>
static __device__ __forceinline__ void kvq_write_mz(const float (&m)[NT][2], const float (&z)[NT][2], float * s_red, float * pm, float * pz,
        const int w, const int lane) {
    constexpr int N = NS;
    const int t4 = lane % 4;

    __syncthreads();
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float s = z[j][c];
            s += kvq_shfl_xor_full(s, 4);
            s += kvq_shfl_xor_full(s, 8);
            s += kvq_shfl_xor_full(s, 16);
            if (lane < 4) {
                s_red[w*N + 8*j + 2*t4 + c] = s;
            }
        }
    }
    __syncthreads();
    if (w == 0 && lane < 4) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = 8*j + 2*t4 + c;
                float s = 0.0f;
#pragma unroll
                for (int ww = 0; ww < KVQ_WARPS; ++ww) {
                    s += s_red[ww*N + n];
                }
                pm[n] = m[j][c];
                pz[n] = s;
            }
        }
    }
}

// per (chunk, kv head) and slice of 32 components: qt = (inv q)*step in f32, max |qt| per column;
// slice 0 also q . mu, slice 1 the unpack fields; grid (n_chunk*G, D/32), D threads, warp w sums dims [32w, 32w + 32)
template <int KVQ_D, int N, bool MS>
static __global__ void __launch_bounds__(KVQ_D) kvq_prep(const kvq_args a0, const bool attn) {
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int tab   = blockIdx.x;
    const int t     = tab / a.G;
    const int g     = tab % a.G;
    if (MS && t >= a.nck) {
        return;
    }
    const int slice = blockIdx.y;
    const int tid   = threadIdx.x;
    const int lane  = tid % WARP_SIZE;
    const int w     = tid / WARP_SIZE;

    extern __shared__ __align__(16) char kvq_smem[];
    float * s_q   = (float *) kvq_smem;   // [N][D]
    float * s_acc = s_q + N*KVQ_D;        // [D/32][N][32], per warp

    const int8_t * invk = a.tinv + (int64_t) a.pt[t]*a.tinv_nb3 + (2*g)*a.tinv_nb2;
    const float * auxk = a.taux + (int64_t) a.pt[t]*a.taux_nb3 + (2*g)*a.taux_nb2;
    const float * auxv = auxk + a.taux_nb2;

    for (int e = tid; e < N*KVQ_D; e += KVQ_D) {
        const int n = e / KVQ_D;
        const int i = e % KVQ_D;
        float qv = 0.0f;
        if (n < a.cols) {
            const int h = g*a.n_rep + n % a.n_rep;
            qv = a.q[i + h*a.q_nb1 + (n / a.n_rep)*a.q_nb2];
        }
        s_q[e] = qv;
    }
    __syncthreads();

    {
        const int c = WARP_SIZE*slice + lane;
        float acc[N];
#pragma unroll
        for (int n = 0; n < N; ++n) {
            acc[n] = 0.0f;
        }
        float x[WARP_SIZE];
#pragma unroll
        for (int ii = 0; ii < WARP_SIZE; ++ii) {
            x[ii] = (float) invk[c + KVQ_D*(WARP_SIZE*w + ii)];
        }
#pragma unroll
        for (int ii = 0; ii < WARP_SIZE; ++ii) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                acc[n] += x[ii]*s_q[n*KVQ_D + WARP_SIZE*w + ii];
            }
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            s_acc[(w*N + n)*WARP_SIZE + lane] = acc[n];
        }
    }
    __syncthreads();

    {
        const int   c    = WARP_SIZE*slice + lane;
        const float step = auxk[2*KVQ_D + c] > 0.0f ? auxk[c] : 0.0f;
        for (int n = w; n < N; n += KVQ_D/WARP_SIZE) {
            // the sums of the warps in a fixed order, the same bits from run to run (float atomics add in the order of arrival)
            float sa = 0.0f;
#pragma unroll
            for (int ww = 0; ww < KVQ_D/WARP_SIZE; ++ww) {
                sa += s_acc[(ww*N + n)*WARP_SIZE + lane];
            }
            const float qt = sa*step;
            a.qtf[((int64_t) tab*N + n)*KVQ_D + c] = qt;
            const float mx = warp_reduce_max(fabsf(qt));
            if (lane == 0) {
                a.kmax[((int64_t) tab*(KVQ_D/WARP_SIZE) + slice)*N + n] = mx;
            }
        }
    }

    if (slice == 0) {
        for (int n = w; n < N; n += KVQ_D/WARP_SIZE) {
            float sm = 0.0f;
            for (int i = lane; i < KVQ_D; i += WARP_SIZE) {
                sm += s_q[n*KVQ_D + i]*auxk[KVQ_D + i];
            }
            sm = warp_reduce_sum(sm);
            if (lane == 0) {
                a.kmu[tab*N + n] = sm;
            }
        }
    }

    if (slice == 2 && t == 0 && attn && a.cap > 0) {
        uint32_t * rm = a.resmap + (int64_t) g*a.nres_words;
        for (int i = tid; i < a.nres_words; i += KVQ_D) {
            rm[i] = 0;
        }
        __syncthreads();
        for (int sl = tid; sl < a.cap; sl += KVQ_D) {
            const int32_t idx = a.ridx[sl + g*a.ridx_nb1];
            if (idx >= 0 && idx < a.ncs) {
                atomicOr(&rm[idx/32], 1u << (idx % 32));
            }
        }
    }

    if (slice == 1) {
        int * s_bits = (int *) s_q;          // [2][D], s_q is no longer used
        int * s_off  = s_bits + 2*KVQ_D;     // [2][D]
        int * s_nst  = s_off + 2*KVQ_D;      // [2]
        __syncthreads();
        s_bits[tid]         = (int) auxk[2*KVQ_D + tid];
        s_bits[KVQ_D + tid] = attn ? (int) auxv[2*KVQ_D + tid] : 0;
        if (tid < 2) {
            s_nst[tid] = 0;
        }
        __syncthreads();
        if (tid < 2) {
            int o = 0;
            for (int i = 0; i < KVQ_D; ++i) {
                s_off[tid*KVQ_D + i] = o;
                o += s_bits[tid*KVQ_D + i];
            }
        }
        __syncthreads();
        for (int kv = 0; kv < 2; ++kv) {
            if (s_bits[kv*KVQ_D + tid] > 0) {
                atomicMax(&s_nst[kv], tid + 1);
            }
        }

        auto sub = [](const int b) { return b > 0 ? 512.0f + (float) (1 << (b - 1)) : 512.5f; };

        // offsets one bit early in the staging with its leading word: o + 31 = 32*(word) + shift
        if (tid < KVQ_D/2) {
            const int b0 = s_bits[2*tid];
            const int b1 = s_bits[2*tid + 1];
            const int o  = s_off[2*tid] + 31;
            const half2 sb = __floats2half2_rn(sub(b0), sub(b1));
            a.kpair[tab*(KVQ_D/2) + tid] = make_uint4((o / 32)*KVQ_LDR, (o % 32) | (b0 << 8),
                (((1u << b0) - 1) << 1) | (((1u << b1) - 1) << 17), *(const uint32_t *) &sb);
        }
        if (attn) {
            const int b = s_bits[KVQ_D + tid];
            const int o = s_off[KVQ_D + tid] + 31;
            const half2 sb = __floats2half2_rn(sub(b), sub(b));
            a.vfld[tab*KVQ_D + tid] = make_uint2((o / 32)*KVQ_LDR | ((o % 32) << 16) | (((1u << b) - 1) << 24), *(const uint32_t *) &sb);
        }
        __syncthreads();
        if (tid < 2) {
            a.nst[tab*2 + tid] = s_nst[tid];
        }
    }
}

// prep with one thread per component c: qt of NG columns per block, summed over the dims in the order of kvq_prep
// (each 32 dims from 0, then the 8 partial sums in order), so the bits are the same;
// grid (n_chunk*G, groups + 1), the last block of a table does q . mu, the unpack fields and the resident bitmap
template <int KVQ_D, int NG, bool MS>
static __global__ void __launch_bounds__(KVQ_D) kvq_prep_c(const kvq_args a0, const bool attn) {
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int tab   = blockIdx.x;
    const int t     = tab / a.G;
    const int g     = tab % a.G;
    if (MS && t >= a.nck) {
        return;
    }
    const int grp   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int lane  = tid % WARP_SIZE;
    const int w     = tid / WARP_SIZE;

    extern __shared__ __align__(16) char kvq_smem[];
    float * s_q = (float *) kvq_smem; // [NG][D]

    const int8_t * invk = a.tinv + (int64_t) a.pt[t]*a.tinv_nb3 + (2*g)*a.tinv_nb2;
    const float * auxk = a.taux + (int64_t) a.pt[t]*a.taux_nb3 + (2*g)*a.taux_nb2;
    const float * auxv = auxk + a.taux_nb2;

    if (grp < (int) gridDim.y - 1) {
        const int n0 = grp*NG;
        for (int e = tid; e < NG*KVQ_D; e += KVQ_D) {
            const int n = n0 + e / KVQ_D;
            const int i = e % KVQ_D;
            float qv = 0.0f;
            if (n < a.cols) {
                const int h = g*a.n_rep + n % a.n_rep;
                qv = a.q[i + h*a.q_nb1 + (n / a.n_rep)*a.q_nb2];
            }
            s_q[e] = qv;
        }
        __syncthreads();

        const int c = tid;
        float sa[NG];
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            sa[n] = 0.0f;
        }
        for (int ww = 0; ww < KVQ_D/WARP_SIZE; ++ww) {
            float acc[NG];
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                acc[n] = 0.0f;
            }
#pragma unroll
            for (int ii = 0; ii < WARP_SIZE; ++ii) {
                const float x = (float) invk[c + KVQ_D*(WARP_SIZE*ww + ii)];
#pragma unroll
                for (int n = 0; n < NG; ++n) {
                    acc[n] += x*s_q[n*KVQ_D + WARP_SIZE*ww + ii];
                }
            }
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                sa[n] += acc[n];
            }
        }
        const float step = auxk[2*KVQ_D + c] > 0.0f ? auxk[c] : 0.0f;
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            if (n0 + n < a.N) {
                const float qt = sa[n]*step;
                a.qtf[((int64_t) tab*a.N + n0 + n)*KVQ_D + c] = qt;
                const float mx = warp_reduce_max(fabsf(qt));
                if (lane == 0) {
                    a.kmax[((int64_t) tab*(KVQ_D/WARP_SIZE) + w)*a.N + n0 + n] = mx;
                }
            }
        }
        return;
    }

    for (int n = w; n < a.N; n += KVQ_D/WARP_SIZE) {
        const int h = g*a.n_rep + n % a.n_rep;
        float sm = 0.0f;
        for (int i = lane; i < KVQ_D; i += WARP_SIZE) {
            const float qv = n < a.cols ? a.q[i + h*a.q_nb1 + (n / a.n_rep)*a.q_nb2] : 0.0f;
            sm += qv*auxk[KVQ_D + i];
        }
        sm = warp_reduce_sum(sm);
        if (lane == 0) {
            a.kmu[tab*a.N + n] = sm;
        }
    }

    if (t == 0 && attn && a.cap > 0) {
        uint32_t * rm = a.resmap + (int64_t) g*a.nres_words;
        for (int i = tid; i < a.nres_words; i += KVQ_D) {
            rm[i] = 0;
        }
        __syncthreads();
        for (int sl = tid; sl < a.cap; sl += KVQ_D) {
            const int32_t idx = a.ridx[sl + g*a.ridx_nb1];
            if (idx >= 0 && idx < a.ncs) {
                atomicOr(&rm[idx/32], 1u << (idx % 32));
            }
        }
    }

    {
        int * s_bits = (int *) s_q;          // [2][D]
        int * s_off  = s_bits + 2*KVQ_D;     // [2][D]
        int * s_nst  = s_off + 2*KVQ_D;      // [2]
        s_bits[tid]         = (int) auxk[2*KVQ_D + tid];
        s_bits[KVQ_D + tid] = attn ? (int) auxv[2*KVQ_D + tid] : 0;
        if (tid < 2) {
            s_nst[tid] = 0;
        }
        __syncthreads();
        if (tid < 2) {
            int o = 0;
            for (int i = 0; i < KVQ_D; ++i) {
                s_off[tid*KVQ_D + i] = o;
                o += s_bits[tid*KVQ_D + i];
            }
        }
        __syncthreads();
        for (int kv = 0; kv < 2; ++kv) {
            if (s_bits[kv*KVQ_D + tid] > 0) {
                atomicMax(&s_nst[kv], tid + 1);
            }
        }

        auto sub = [](const int b) { return b > 0 ? 512.0f + (float) (1 << (b - 1)) : 512.5f; };

        // offsets one bit early in the staging with its leading word: o + 31 = 32*(word) + shift
        if (tid < KVQ_D/2) {
            const int b0 = s_bits[2*tid];
            const int b1 = s_bits[2*tid + 1];
            const int o  = s_off[2*tid] + 31;
            const half2 sb = __floats2half2_rn(sub(b0), sub(b1));
            a.kpair[tab*(KVQ_D/2) + tid] = make_uint4((o / 32)*KVQ_LDR, (o % 32) | (b0 << 8),
                (((1u << b0) - 1) << 1) | (((1u << b1) - 1) << 17), *(const uint32_t *) &sb);
        }
        if (attn) {
            const int b = s_bits[KVQ_D + tid];
            const int o = s_off[KVQ_D + tid] + 31;
            const half2 sb = __floats2half2_rn(sub(b), sub(b));
            a.vfld[tab*KVQ_D + tid] = make_uint2((o / 32)*KVQ_LDR | ((o % 32) << 16) | (((1u << b) - 1) << 24), *(const uint32_t *) &sb);
        }
        __syncthreads();
        if (tid < 2) {
            a.nst[tab*2 + tid] = s_nst[tid];
        }
    }
}

// merge the coarse partials of a chunk: y = O*step, per column the max and the sum of weights
// grid (n_chunk*G, N), D threads (component)
template <int KVQ_D, bool MS>
static __global__ void __launch_bounds__(KVQ_D) kvq_merge(const kvq_args a0) {
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int tab = blockIdx.x;
    const int t   = tab / a.G;
    const int g   = tab % a.G;
    const int n   = blockIdx.y;
    const int c   = threadIdx.x;
    const int N   = a.N;

    // a chunk the stream does not have: no weight (kvq_final skips its output)
    if (MS && t >= a.nck) {
        if (c == 0) {
            const int64_t ic = (int64_t) g*a.n_chunk + t;
            a.cm[ic*N + n] = -INFINITY;
            a.cz[ic*N + n] = 0.0f;
        }
        return;
    }

    const float * aux = a.taux + (int64_t) a.pt[t]*a.taux_nb3 + (2*g + 1)*a.taux_nb2;

    const int64_t ip0 = (int64_t) g*a.n_part + (int64_t) t*a.cbpc;
    const int64_t ic  = (int64_t) g*a.n_chunk + t;

    float mx = -INFINITY;
    for (int b = 0; b < a.cbpc; ++b) {
        mx = fmaxf(mx, a.pm[(ip0 + b)*N + n]);
    }
    float oc = 0.0f;
    float zs = 0.0f;
    for (int b = 0; b < a.cbpc && mx > -INFINITY; ++b) {
        const float wb = kvq_exp2(a.pm[(ip0 + b)*N + n] - mx);
        oc += wb*a.po[((ip0 + b)*N + n)*KVQ_D + c];
        zs += wb*a.pz[(ip0 + b)*N + n];
    }
    a.cy[(ic*N + n)*KVQ_D + c] = aux[2*KVQ_D + c] > 0.0f ? oc*aux[c] : 0.0f;
    if (c == 0) {
        a.cm[ic*N + n] = mx;
        a.cz[ic*N + n] = zs;
    }
}

// out = y inv + z mu per chunk; grid (n_chunk*G, D/32), D threads: lane = dim of the slice, warp w sums components [32w, 32w + 32)
template <int KVQ_D, int N, bool MS>
static __global__ void __launch_bounds__(KVQ_D) kvq_combine(const kvq_args a0) {
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int tab   = blockIdx.x;
    const int t     = tab / a.G;
    const int g     = tab % a.G;
    const int slice = blockIdx.y;
    const int tid   = threadIdx.x;
    const int lane  = tid % WARP_SIZE;
    const int w     = tid / WARP_SIZE;
    if (MS && t >= a.nck) {
        return;
    }

    __shared__ float s_y[8][KVQ_D];
    __shared__ float s_out[KVQ_D/WARP_SIZE][8][WARP_SIZE]; // per warp, summed in a fixed order

    const int8_t * inv = a.tinv + (int64_t) a.pt[t]*a.tinv_nb3 + (2*g + 1)*a.tinv_nb2;
    const float * aux = a.taux + (int64_t) a.pt[t]*a.taux_nb3 + (2*g + 1)*a.taux_nb2;

    const int64_t ic = (int64_t) g*a.n_chunk + t;
    const int     i  = WARP_SIZE*slice + lane;

    float x[WARP_SIZE];
#pragma unroll
    for (int k = 0; k < WARP_SIZE; ++k) {
        x[k] = (float) inv[i + KVQ_D*(WARP_SIZE*w + k)];
    }

    for (int n0 = 0; n0 < N; n0 += 8) {
        for (int e = tid; e < 8*KVQ_D; e += KVQ_D) {
            s_y[e / KVQ_D][e % KVQ_D] = a.cy[(ic*N + n0)*KVQ_D + e];
        }
        __syncthreads();

        float acc[8] = { 0.0f };
#pragma unroll
        for (int k = 0; k < WARP_SIZE; ++k) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] += s_y[j][WARP_SIZE*w + k]*x[k];
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_out[w][j][lane] = acc[j];
        }
        __syncthreads();

        for (int j = w; j < 8; j += KVQ_D/WARP_SIZE) {
            const int n = n0 + j;
            float o = 0.0f;
#pragma unroll
            for (int ww = 0; ww < KVQ_D/WARP_SIZE; ++ww) {
                o += s_out[ww][j][lane];
            }
            a.co[(ic*N + n)*KVQ_D + i] = o + a.cz[ic*N + n]*aux[KVQ_D + i];
        }
        __syncthreads();
    }
}

// block-wide max and sum over the D threads of kvq_final
template <int KVQ_D>
static __device__ __forceinline__ float kvq_block_max(float x, float * s_r) {
    x = warp_reduce_max(x);
    __syncthreads();
    if (threadIdx.x % WARP_SIZE == 0) {
        s_r[threadIdx.x / WARP_SIZE] = x;
    }
    __syncthreads();
    x = -INFINITY;
#pragma unroll
    for (int w = 0; w < KVQ_D/WARP_SIZE; ++w) {
        x = fmaxf(x, s_r[w]);
    }
    return x;
}

template <int KVQ_D>
static __device__ __forceinline__ float kvq_block_sum(float x, float * s_r) {
    x = warp_reduce_sum(x);
    __syncthreads();
    if (threadIdx.x % WARP_SIZE == 0) {
        s_r[threadIdx.x / WARP_SIZE] = x;
    }
    __syncthreads();
    x = 0.0f;
#pragma unroll
    for (int w = 0; w < KVQ_D/WARP_SIZE; ++w) {
        x += s_r[w];
    }
    return x;
}

// grid (cols, G), D threads
// sources of the output: the chunks (m, z, out in cm, cz, co) and the precise partials (pm, pz, po from n_cblk on)
template <int KVQ_D, bool ATTN, bool SCORE, bool MS>
static __global__ void __launch_bounds__(KVQ_D) kvq_final(const kvq_args a0) {
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int n   = blockIdx.x;
    const int g   = blockIdx.y;
    const int tid = threadIdx.x;
    const int N   = a.N;

    __shared__ float s_r[KVQ_D/WARP_SIZE];

    const int64_t ip0 = (int64_t) g*a.n_part;
    const int64_t ic0 = (int64_t) g*a.n_chunk;
    const int     n_p = a.n_part - a.n_cblk;   // precise partials
    const int     n_s = a.nck + n_p;           // all sources (the chunks of this stream)

    // source s: chunk s < nck, else precise partial (the precise partials start at n_cblk of the layout)
    auto src_m = [&](const int s) { return s < a.nck ? a.cm[(ic0 + s)*N + n] : a.pm[(ip0 + a.n_cblk + s - a.nck)*N + n]; };
    auto src_z = [&](const int s) { return s < a.nck ? a.cz[(ic0 + s)*N + n] : a.pz[(ip0 + a.n_cblk + s - a.nck)*N + n]; };

    if (ATTN) {
        float mx = -INFINITY;
        for (int s = tid; s < n_s; s += KVQ_D) {
            mx = fmaxf(mx, src_m(s));
        }
        mx = kvq_block_max<KVQ_D>(mx, s_r);

        float zs = 0.0f;
        for (int s = tid; s < n_s && mx > -INFINITY; s += KVQ_D) {
            zs += kvq_exp2(src_m(s) - mx)*src_z(s);
        }
        zs = kvq_block_sum<KVQ_D>(zs, s_r);

        float acc = 0.0f;
        if (mx > -INFINITY) {
#pragma unroll 4
            for (int t = 0; t < a.nck; ++t) {
                acc += kvq_exp2(a.cm[(ic0 + t)*N + n] - mx)*a.co[((ic0 + t)*N + n)*KVQ_D + tid];
            }
            // the loads of KVQ_FB partials first (more loads in flight), then the sum in the same order
            for (int p0 = a.n_cblk; p0 < a.n_part; p0 += KVQ_FB) {
                float mp[KVQ_FB];
                float pv[KVQ_FB];
#pragma unroll
                for (int k = 0; k < KVQ_FB; ++k) {
                    const int p = min(p0 + k, a.n_part - 1);
                    mp[k] = p0 + k < a.n_part ? a.pm[(ip0 + p)*N + n] : -INFINITY;
                    pv[k] = a.po[((ip0 + p)*N + n)*KVQ_D + tid];
                }
#pragma unroll
                for (int k = 0; k < KVQ_FB; ++k) {
                    // an empty partial does not write po
                    if (mp[k] > -INFINITY) {
                        acc += kvq_exp2(mp[k] - mx)*pv[k];
                    }
                }
            }
        }
        const int h = g*a.n_rep + n % a.n_rep;
        const int l = n / a.n_rep;
        a.dst_attn[tid + KVQ_D*(h + (int64_t) a.n_head*l)] = zs > 0.0f ? acc/zs : 0.0f;
        if (a.dst_lse && tid == 0) {
            a.dst_lse[h + (int64_t) a.n_head*l] = (mx > -INFINITY && zs > 0.0f) ? (mx/KVQ_LOG2E + logf(zs)) : -INFINITY;
        }
    }

    if (SCORE) {
        // all coarse rows (coarse normalizers of the coarse blocks) and the tail partials
        const int nt0 = a.n_cblk + a.n_rblk;
        const int n_c = a.cblk + (a.n_part - nt0);
        auto sc_m = [&](const int s) { return s < a.cblk ? a.pmc[((int64_t) g*a.n_cblk + s)*N + n] : a.pm[(ip0 + nt0 + s - a.cblk)*N + n]; };
        auto sc_z = [&](const int s) { return s < a.cblk ? a.pzc[((int64_t) g*a.n_cblk + s)*N + n] : a.pz[(ip0 + nt0 + s - a.cblk)*N + n]; };

        float mx = -INFINITY;
        for (int s = tid; s < n_c; s += KVQ_D) {
            mx = fmaxf(mx, sc_m(s));
        }
        mx = kvq_block_max<KVQ_D>(mx, s_r);
        float zs = 0.0f;
        for (int s = tid; s < n_c && mx > -INFINITY; s += KVQ_D) {
            zs += kvq_exp2(sc_m(s) - mx)*sc_z(s);
        }
        zs = kvq_block_sum<KVQ_D>(zs, s_r);
        if (tid == 0) {
            a.scs[(g*2 + 0)*N + n] = mx;
            a.scs[(g*2 + 1)*N + n] = zs;
        }
    }
}

// grid (ceil(n_coarse/256), G), 256 threads; a thread reads the weights of its row (stride N) in 16-byte loads,
// so no thread depends on L1 keeping its row between loads (2-byte loads of rows 96 bytes apart thrash L1 at 48 columns)
template <int KVQ_D, bool MS>
static __global__ void kvq_score(const kvq_args a0, const int c0, const int n_rows_st, const bool mask_sinks) {
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int64_t j_local = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int     g       = blockIdx.y;
    if (j_local >= n_rows_st) {
        return;
    }
    const int64_t j = (int64_t) c0*a.n_crow + j_local;
    if ((mask_sinks && j < a.n_sink) || j >= a.ncs) {
        const float fill = mask_sinks ? -INFINITY : 0.0f;
        for (int l = 0; l < a.L; ++l) {
            a.dst_score[j_local + (int64_t) a.score_rows*(g + (int64_t) a.G*l)] = fill;
        }
        return;
    }
    const int t_local = (int) (j_local / a.n_crow);
    const int jj      = (int) (j_local - (int64_t) t_local*a.n_crow);
    const int b       = jj / a.rows;
    const int tile    = (t_local*a.cbpc + b)*a.tiles + (jj - b*a.rows)/KVQ_T;

    const uint4 * p  = (const uint4 *) (a.scp + ((int64_t) g*a.scp_rows + j_local)*a.N);
    const float * mt = a.scm + ((int64_t) g*a.scm_cblk*a.n_tiles_blk + tile)*a.cols;
    float       * ds = a.dst_score + j_local + (int64_t) a.score_rows*g;

    // n = r + n_rep*l in ascending order: the same sums as a loop over r per l
    float s = 0.0f;
    int   r = 0;
    int   l = 0;
    for (int k = 0; 8*k < a.cols; ++k) {
        const uint4 v = p[k];
        const half * h = (const half *) &v;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = 8*k + i;
            if (n >= a.cols) {
                break;
            }
            const float mx = a.scs[(g*2 + 0)*a.N + n];
            const float zs = a.scs[(g*2 + 1)*a.N + n];
            if (zs > 0.0f) {
                s += __half2float(h[i])*kvq_exp2(mt[n] - mx)/zs;
            }
            if (++r == a.n_rep) {
                ds[(int64_t) a.score_rows*a.G*l] = s;
                s = 0.0f;
                r = 0;
                l++;
            }
        }
    }
}

static __global__ void kvq_topk_gather_stripe(
        const int32_t * __restrict__ tmp_ids,
        const float   * __restrict__ stripe_scores,
        int32_t       * __restrict__ cand_ids,
        float         * __restrict__ cand_vals,
        const int r_base, const int n_rows_st, const int k_st, const int cand_off, const int n_cand_total, const int nrows_gl) {
    const int i   = blockIdx.x*blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= k_st || row >= nrows_gl) {
        return;
    }
    const int local_id = tmp_ids[(int64_t) row*k_st + i];
    cand_ids[(int64_t) row*n_cand_total + cand_off + i]  = r_base + local_id;
    cand_vals[(int64_t) row*n_cand_total + cand_off + i] = stripe_scores[(int64_t) row*n_rows_st + local_id];
}

static __global__ void kvq_topk_gather_final(
        const int32_t * __restrict__ final_pos,
        const int32_t * __restrict__ cand_ids,
        const float   * __restrict__ cand_vals,
        int32_t       * __restrict__ dst_ids,
        float         * __restrict__ dst_vals,
        const int n_cand_total, const int n_top, const int nrows_gl) {
    const int i   = blockIdx.x*blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= n_top || row >= nrows_gl) {
        return;
    }
    const int pos = final_pos[(int64_t) row*n_top + i];
    if (cand_ids) {
        dst_ids[(int64_t) row*n_top + i] = cand_ids[(int64_t) row*n_cand_total + pos];
    }
    dst_vals[(int64_t) row*n_top + i] = cand_vals[(int64_t) row*n_cand_total + pos];
}

// coarse rows per block: 1024, halved down to 256 while the grid has fewer than 2 blocks per SM
static int kvq_rows_per_block(const int n_coarse, const int G, const int nsm) {
    int rows = 1024;
    while (rows > 256 && (int64_t) n_coarse*G/rows < 2*nsm) {
        rows /= 2;
    }
    return rows;
}

template <auto kernel>
static void kvq_set_smem(size_t nbytes) {
#if defined(GGML_USE_HIP)
    // HIP has no NVIDIA opt-in semantics: hipFuncSetAttribute(MaxDynamicSharedMemorySize, smpbo)
    // returns invalid argument on RDNA (smpbo = the full 64 KB LDS, static __shared__ arrays leave
    // no room). Same precedent as CUDA_SET_SHARED_MEMORY_LIMIT in common.cuh: no-op under HIP,
    // the launches stay under the default per-block limit.
    GGML_UNUSED(kernel);
    GGML_UNUSED(nbytes);
#else
    // raise the dynamic smem limit to the launch size only when it exceeds the 48 KB default;
    // requesting the full opt-in max fails with invalid argument on kernels that carry static
    // __shared__ arrays (static + dynamic may not exceed the opt-in max) (#126)
    static const size_t smem_default = [] {
        int v = 48*1024;
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlock, ggml_cuda_get_device());
        return (size_t) v;
    }();
    if (nbytes <= smem_default) {
        GGML_UNUSED(kernel);
        return;
    }
    static bool done[GGML_CUDA_MAX_DEVICES] = { false };
    const int id = ggml_cuda_get_device();
    if (!done[id]) {
        CUDA_CHECK(cudaFuncSetAttribute((const void *) kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        done[id] = true;
    }
#endif
}

template <int KVQ_D>
static size_t kvq_coarse_smem(const int N, const int ld_st, const int L, const bool loopres) {
    constexpr int KVQ_LDT = KVQ_D + 8;
    // + the loopres delta field LUTs (s_dkp [D/2] uint4, s_dvfld [D] uint2)
    return N*KVQ_LDT*sizeof(half) + N*KVQ_LDP*sizeof(half) + KVQ_D/2*sizeof(uint4) + 2*KVQ_WARPS*N*sizeof(float)
        + KVQ_NBUF*ld_st*sizeof(uint32_t) + KVQ_NBUF*L*KVQ_T*sizeof(half)
        + (loopres ? KVQ_D/2*sizeof(uint4) + KVQ_D*sizeof(uint2) : 0);
}

template <int KVQ_D>
static size_t kvq_precise_smem(const int N) {
    constexpr int KVQ_LDT    = KVQ_D + 8;
    constexpr int KVQ_Q8_ROW = (KVQ_D/QK8_0)*sizeof(block_q8_0);
    return N*KVQ_LDT*sizeof(half) + KVQ_T*KVQ_LDT*sizeof(half) + N*KVQ_LDP*sizeof(half) + KVQ_WARPS*N*sizeof(float)
        + KVQ_T*sizeof(int) + KVQ_T*KVQ_Q8_ROW;
}

// prep by measurement (RTX 5090, 100k rows): kvq_prep for 8 columns, else kvq_prep_c with 8 columns per block, 4 from 40 columns on
// (48 columns: 22 us against 59 us)
template <int KVQ_D, int NG, bool MS>
static void kvq_launch_prep_c(const kvq_args & a, const bool attn, cudaStream_t stream) {
    kvq_prep_c<KVQ_D, NG, MS><<<dim3(a.n_chunk*a.G, (a.N + NG - 1)/NG + 1, a.S), KVQ_D, std::max(NG*KVQ_D*sizeof(float), (4*KVQ_D + 2)*sizeof(int)), stream>>>(a, attn);
}

template <int KVQ_D, int N, bool MS>
static void kvq_launch_prep(const kvq_args & a, const bool attn, cudaStream_t stream) {
    if constexpr (N == 8) {
        const size_t smem = (N*KVQ_D + KVQ_D/WARP_SIZE*N*WARP_SIZE)*sizeof(float);
        kvq_set_smem<kvq_prep<KVQ_D, N, MS>>(smem);
        kvq_prep<KVQ_D, N, MS><<<dim3(a.n_chunk*a.G, KVQ_D/WARP_SIZE, a.S), KVQ_D, smem, stream>>>(a, attn);
    } else if constexpr (N <= 32) {
        kvq_launch_prep_c<KVQ_D, 8, MS>(a, attn, stream);
    } else {
        kvq_launch_prep_c<KVQ_D, 4, MS>(a, attn, stream);
    }
}

// table layout adapter (02a adaptation): the vendor kernels read the C2-tab slot with the
// step/bits aux planes in FIELD order (packed position; the kpair/vfld LUTs assume fields
// ascending in bits-desc order = llama_kvq_pack_perm) and the inv plane per theirs-ggml.h:
// K: byte[field + D*dim] ("i0 = component"; kvq_prep loads invk[c + D*(32w + ii)] with
// c = dim-fast lane index, ii-summing the FIELD index - the transpose of a row-major grid),
// V: byte[dim + D*field] ("i0 = dim"; kvq_combine loads inv[i + D*(32w + k)] with i = dim).
// The int8 grid of INV[perm[f]][:] is row-major in src (src[f*D + i]); llama_kvq_pack_table
// (leaf 01) also stores step/bits in CODEC order. The CPU reference forward decodes the leaf
// 01 layout with its own perm reconstruction, so the src tensor stays untouched: this kernel
// rewrites ALL pool pages into a scratch copy with identical strides that a.tinv / a.taux
// point at. grid (2*G, n_pages).
template <int KVQ_D>
static __global__ void __launch_bounds__(KVQ_D) kvq_permute_tab(
        const int8_t * src, int8_t * dst, const int64_t nb1, const int64_t nb2) {
    const int m    = blockIdx.x; // 2*g + kv
    const int page = blockIdx.y;
    const int64_t so = (int64_t) page*nb2 + (int64_t) m*nb1;
    const int8_t * s_inv = src + so;
    const float * s_aux = (const float *) (src + so + KVQ_D*KVQ_D);
    int8_t * d_inv = dst + so;
    float * d_aux = (float *) (dst + so + KVQ_D*KVQ_D);
    const bool is_v = (m & 1) != 0;
    const int tid = threadIdx.x;

    __shared__ int s_perm[KVQ_D];
    if (tid == 0) {
        // stable counting sort of bits descending = llama_kvq_pack_perm (bits 0..8, ties by component)
        const float * faux = s_aux + 2*KVQ_D;
        int p = 0;
        for (int b = 8; b >= 0; --b) {
            for (int c = 0; c < KVQ_D; ++c) {
                if ((int) faux[c] == b) {
                    s_perm[p++] = c;
                }
            }
        }
    }
    __syncthreads();

    for (int c = tid; c < KVQ_D; c += KVQ_D) {
        const int cc = s_perm[c];
        d_aux[c]           = s_aux[cc];           // step by packed position
        d_aux[2*KVQ_D + c] = s_aux[2*KVQ_D + cc]; // bits by packed position
    }
    for (int i = tid; i < KVQ_D; i += KVQ_D) {
        d_aux[KVQ_D + i] = s_aux[KVQ_D + i];      // mu plane unchanged (dim order)
    }
    for (int e = tid; e < KVQ_D*KVQ_D; e += KVQ_D) {
        if (is_v) {
            const int f = e / KVQ_D; // V slot: byte[dim + D*field] = e, row-major permuted
            const int i = e % KVQ_D;
            d_inv[e] = s_inv[(int64_t) s_perm[f]*KVQ_D + i];
        } else {
            const int f = e % KVQ_D; // K slot: byte[field + D*dim] = e, transposed
            const int i = e / KVQ_D;
            d_inv[e] = s_inv[(int64_t) s_perm[f]*KVQ_D + i];
        }
    }
}

// merge / combine / final / score / top-k gathers: arch-neutral, callable from 02b
template <int KVQ_D, int N, bool MS>
static void kvq_launch_merge_combine(const kvq_args & a, cudaStream_t stream) {
    if (a.n_chunk > 0) {
        kvq_merge<KVQ_D, MS><<<dim3(a.n_chunk*a.G, N, a.S), KVQ_D, 0, stream>>>(a);
        kvq_combine<KVQ_D, N, MS><<<dim3(a.n_chunk*a.G, KVQ_D/WARP_SIZE, a.S), KVQ_D, 0, stream>>>(a);
    }
}

template <int KVQ_D, bool ATTN, bool SCORE, bool MS>
static void kvq_launch_final(const kvq_args & a, cudaStream_t stream) {
    const dim3 grid_f(a.cols, a.G, a.S);
    kvq_final<KVQ_D, ATTN, SCORE, MS><<<grid_f, KVQ_D, 0, stream>>>(a);
}

template <int KVQ_D, bool MS>
static void kvq_launch_score(const kvq_args & a, const int c0, const int n_rows_st, const bool mask_sinks, cudaStream_t stream) {
    kvq_score<KVQ_D, MS><<<dim3((n_rows_st + 255)/256, a.G, a.S), 256, 0, stream>>>(a, c0, n_rows_st, mask_sinks);
}

static void kvq_launch_topk_gather_stripe(const int32_t * tmp_ids, const float * stripe_scores, int32_t * cand_ids, float * cand_vals,
        const int r_base, const int n_rows_st, const int k_st, const int cand_off, const int n_cand_total, const int nrows_gl, cudaStream_t stream) {
    kvq_topk_gather_stripe<<<dim3((k_st + 255)/256, nrows_gl), 256, 0, stream>>>(
            tmp_ids, stripe_scores, cand_ids, cand_vals, r_base, n_rows_st, k_st, cand_off, n_cand_total, nrows_gl);
}

static void kvq_launch_topk_gather_final(const int32_t * final_pos, const int32_t * cand_ids, const float * cand_vals,
        int32_t * dst_ids, float * dst_vals, const int n_cand_total, const int n_top, const int nrows_gl, cudaStream_t stream) {
    kvq_topk_gather_final<<<dim3((n_top + 255)/256, nrows_gl), 256, 0, stream>>>(
            final_pos, cand_ids, cand_vals, dst_ids, dst_vals, n_cand_total, n_top, nrows_gl);
}

// -------------------------------------------------------------------------------------------------
// the shared host op body (CA-29 item 3): 02a's ggml_cuda_op_kvq_attn_d, exported here as the
// single copy both paths instantiate - the launch seam is a policy class (LAUNCHER::call<KVQ_D,
// N, MS>, the mma launcher in kvq-attn.cu, the SIMT launcher in kvq-coarse-sm70.cu). The
// duplicated copy in kvq-coarse-sm70.cu is deleted; the old mirror carried the same op_params
// (C1b mapping), the same frozen slot map, and the same shape-independent logic.

template <int KVQ_D, class LAUNCHER>
static void kvq_op_body(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // frozen C1b slot map: 0=q 1=kc 2=vc 3=tab 4=pt 5=k 6=v 7=rkv 8=ridx 9=mask
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * kc   = dst->src[1];
    const ggml_tensor * vc   = dst->src[2];
    const ggml_tensor * tab  = dst->src[3];
    const ggml_tensor * pt   = dst->src[4];
    const ggml_tensor * k    = dst->src[5];
    const ggml_tensor * v    = dst->src[6];
    const ggml_tensor * rkv  = dst->src[7];
    const ggml_tensor * ridx = dst->src[8];
    const ggml_tensor * mask = dst->src[9];
    const ggml_tensor * dk   = dst->src[10];
    const ggml_tensor * dv   = dst->src[11];
    const ggml_tensor * dtb  = dst->src[12];

    const int  mode_raw = ggml_get_op_params_i32(dst, 2);
    const bool no_vgain = (mode_raw & GGML_KVQ_NO_VGAIN) != 0;
    // F16_TILES (gh #67 r3) is an orthogonal flag on the ATTN mode: strip it (and
    // NO_VGAIN) before the base-mode decode, or the tile-carrying ATTN node decodes
    // to no base mode and trips the attn!=score assert
    const int  mode     = mode_raw & ~(GGML_KVQ_NO_VGAIN | GGML_KVQ_F16_TILES);
    const bool lse   = mode == GGML_KVQ_ATTN_LSE;
    const bool attn  = mode == GGML_KVQ_ATTN || lse;
    const bool topk  = mode == GGML_KVQ_SCORE_TOPK;
    const bool score = mode == GGML_KVQ_SCORE || topk;
    // #68 loopres: the delta plane rides op_params[15] (the ctor wrote it); the
    // delta tensors are on device pages like kc/vc, same strides shape
    const int lr_plane = ggml_get_op_params_i32(dst, 15);
    const bool loopres = attn && (mode_raw & GGML_KVQ_LOOPRES) && dk && dv && dtb;
    // C1b reserved slots carry the top-k scalars (the score-topk ctor lands with leaf 03)
    const int  n_top  = topk ? ggml_get_op_params_i32(dst, 13) : 0;
    const int  n_sink = topk ? ggml_get_op_params_i32(dst, 14) : 0;
    GGML_ASSERT(attn != score);

    cudaStream_t stream = ctx.stream();
    cudaStream_t side   = ctx.stream(ctx.device, GGML_CUDA_MAX_STREAMS - 1);
    ggml_cuda_pool & pool = ctx.pool();

    kvq_args a = {};
    a.G        = k ? (int) k->ne[2] : (int) kc->ne[2];
    a.n_head   = (int) q->ne[1];
    a.n_rep    = a.n_head / a.G;
    a.L        = (int) q->ne[2];
    a.cols     = a.n_rep*a.L;
    a.N        = GGML_PAD(a.cols, 8);
    // C1b mapping: [1] = the call's n_coarse (authoritative for S == 1; leaf 01's ctor
    // writes the page-pool capacity into [3], NOT the vendor layout max, so [3] may only
    // size scratch). [3] = layout max over the streams for the streams ctor (leaf 03),
    // [5..12] = per-stream n_coarse, [4] = n_chunk_rows.
    a.S        = (int) q->ne[3];
    const int nc1       = kc ? ggml_get_op_params_i32(dst, 1) : 0;
    const int layout_nc = kc && a.S > 1 ? ggml_get_op_params_i32(dst, 3) : nc1;
    a.n_crow   = ggml_get_op_params_i32(dst, 4);
    a.n_coarse = std::max(layout_nc, nc1);
    a.n_chunk  = kc ? (a.n_coarse + a.n_crow - 1)/a.n_crow : 0;
    if (kc) {
        GGML_ASSERT((int64_t) a.n_chunk <= pt->ne[0]);
    }
    GGML_ASSERT(a.S >= 1 && a.S <= KVQ_MAX_STREAM);
    if (lse) {
        GGML_ASSERT(dst->ne[2] > q->ne[2]); // the lse plane starts at L*nb[2] (C1)
    }
    // layout: the largest numbers of the streams; each stream has its own coarse rows, rows per block, blocks per chunk
    for (int s = 0; s < a.S; ++s) {
        const int nc = a.S > 1 ? ggml_get_op_params_i32(dst, 5 + s) : 0;
        a.nc_s[s] = kc ? (nc > 0 ? nc : nc1) : 0;
        a.rows_s[s] = kvq_rows_per_block(a.nc_s[s], a.G, ggml_cuda_info().devices[ctx.device].nsm);
        const int nck = (a.nc_s[s] + a.n_crow - 1)/a.n_crow;
        a.rows_blk    = std::max(a.rows_blk, a.rows_s[s]);
        a.n_cbpc      = std::max(a.n_cbpc, nck > 0 ? (std::min(a.n_crow, a.nc_s[s]) + a.rows_s[s] - 1)/a.rows_s[s] : 0);
    }
    a.n_tiles_blk = a.rows_blk/KVQ_T;
    a.n_cblk   = a.n_chunk*a.n_cbpc;
    a.n_tail   = k ? (int) k->ne[1] : 0;
    a.cap      = attn && rkv ? (int) rkv->ne[1] : 0;
    a.n_rblk   = (a.cap + KVQ_RROWS - 1)/KVQ_RROWS;
    a.n_tblk   = (a.n_tail + KVQ_PROWS - 1)/KVQ_PROWS;
    a.n_part   = a.n_cblk + a.n_rblk + a.n_tblk;
    a.nwk      = kc ? (int) kc->ne[0] : 1;
    a.nwv      = attn && kc ? (no_vgain ? (int) vc->ne[0] : (int) vc->ne[0] - 1) : 1;
    a.no_vgain = no_vgain;
    a.nrk      = a.nwk + 2;
    a.nrv      = a.nwv + 2;
    a.scale2   = ggml_get_op_params_f32(dst, 0)*KVQ_LOG2E;
    a.loopres  = loopres ? 1 : 0;
    a.lr_plane = lr_plane;
    a.nwdk     = loopres ? (int) dk->ne[0] : 0;
    a.nwvd     = loopres ? (int) dv->ne[0] - 1 : 0; // - the f16 gain word
    a.n_planes = loopres ? (int) (dtb->ne[1]/(2*a.G)) : 0;

    a.q     = (const float *) q->data;
    a.q_nb1 = q->nb[1]/sizeof(float);
    a.q_nb2 = q->nb[2]/sizeof(float);
    a.q_nb3 = q->nb[3]/sizeof(float);
    if (kc) {
        a.kc = (const char *) kc->data; a.kc_nb1 = kc->nb[1]; a.kc_nb2 = kc->nb[2]; a.kc_nb3 = kc->nb[3];
        a.pt = (const int32_t *) pt->data;
        a.pt_nb1 = pt->nb[1]/sizeof(int32_t);
        if (attn) {
            a.vc = (const char *) vc->data; a.vc_nb1 = vc->nb[1]; a.vc_nb2 = vc->nb[2]; a.vc_nb3 = vc->nb[3];
        }
        if (loopres) {
            // #68 loopres delta operands: dkc[p] [nwdk, C, G, n_pages] i32,
            // dvc[p] [nwvd + 1, C, G, n_pages] i32 (f16 gain last), dtab
            // [refit_slot, 2*G*n_planes, n_pages] i8; the kernels index the
            // plane p slice at (int64_t) lr_plane*page_plane_bytes (dk_nb3)
            a.dk = (const char *) dk->data; a.dk_nb1 = dk->nb[1]; a.dk_nb2 = dk->nb[2]; a.dk_nb3 = dk->nb[3];
            a.dv = (const char *) dv->data; a.dv_nb1 = dv->nb[1]; a.dv_nb2 = dv->nb[2]; a.dv_nb3 = dv->nb[3];
            a.dtab = (const int8_t *) dtb->data; a.dtab_nb1 = dtb->nb[1];
        }
    }
    if (a.cap > 0) {
        a.ridx = (const int32_t *) ridx->data;
        a.ridx_nb1 = ridx->nb[1]/sizeof(int32_t);
        a.ridx_nb2 = ridx->nb[2]/sizeof(int32_t);
        // issue #67 round 3: the pre-decoded f16 resident tiles (src 10/11, HIP WMMA
        // resident scan); null = the proven q8_0 resident scan, no behavior change
        const ggml_tensor * tk16 = dst->src[10];
        const ggml_tensor * tv16 = dst->src[11];
        if (tk16 && tv16) {
            a.tk16 = tk16->data;
            a.tv16 = tv16->data;
            a.tk_nb1 = tk16->nb[0]/sizeof(ggml_fp16_t);             // D f16 per tile row
            a.tk_nb2 = tk16->nb[2]/sizeof(ggml_fp16_t);             // per kv head
            a.tv_nb2 = tv16->nb[2]/sizeof(ggml_fp16_t);
            a.tk_cap = (int) (tk16->nb[1]/tk16->nb[0]);             // cap16 (incl. the V gain row)
            a.tv_cap = (int) tv16->ne[0];
        }
    }
    if (mask) {
        a.mask = (const half *) mask->data;
        a.mask_nb1 = mask->nb[1]/sizeof(half);
        a.mask_nb3 = mask->nb[3]/sizeof(half);
        a.mask_tail_only = a.n_tail > 0 && mask->ne[0] == a.n_tail;
    }

    const int N  = a.N;
    const int G  = a.G;
    const int nc = std::max(1, a.n_chunk);
    const size_t S = a.S; // one slice of every scratch buffer per stream (kvq_sview)

    // gh #121: the two-level coarse scan phase-2 hook (STUB). The knob is read
    // once per process; when it flips on, the exact coarse scan below must run
    // only on the selected chunks (a device-side top-M gather over the phase-1
    // chunk scores feeding a per-chunk id list that kvq_coarse/kvq_merge/
    // kvq_combine/kvq_final consult), while kvq_final still normalizes over
    // the exact partials of the scanned chunks. NOT wired: the merge-zeroing
    // for unselected chunks, the combine skip, the final-region restriction
    // and the selection-id scratch are pending the recall cell (exact-vs-full
    // on real dumps, symmetrized KLD basis per #103) and the 127K x3
    // token-period gate on the R9700. With the knob off, nothing changes.
    static const bool two_level_scan = [] {
        const char * e = getenv("LLAMA_KVQ_TWO_LEVEL_SCAN");
        return e && e[0] != '0';
    }();
    GGML_UNUSED(two_level_scan);

    ggml_cuda_pool_alloc<float>    qtf_a(pool, (size_t) S*nc*G*N*KVQ_D);
    ggml_cuda_pool_alloc<float>    kmax_a(pool, (size_t) S*nc*G*(KVQ_D/WARP_SIZE)*N);
    ggml_cuda_pool_alloc<float>    kmu_a(pool, (size_t) S*nc*G*N);
    ggml_cuda_pool_alloc<uint4>    kpair_a(pool, (size_t) S*nc*G*KVQ_D/2);
    ggml_cuda_pool_alloc<uint2>    vfld_a(pool, (size_t) S*nc*G*KVQ_D);
    ggml_cuda_pool_alloc<int>      nst_a(pool, (size_t) S*nc*G*2);
    a.nres_words = (a.n_coarse + 31)/32;
    ggml_cuda_pool_alloc<uint32_t> resmap_a(pool, std::max((size_t) 1, S*G*a.nres_words));
    ggml_cuda_pool_alloc<float>    po_a(pool, attn ? (size_t) S*G*a.n_part*N*KVQ_D : 1);
    ggml_cuda_pool_alloc<float>    pm_a(pool, (size_t) S*G*a.n_part*N);
    ggml_cuda_pool_alloc<float>    pz_a(pool, (size_t) S*G*a.n_part*N);
    ggml_cuda_pool_alloc<float>    pmc_a(pool, std::max((size_t) 1, S*G*a.n_cblk*N));
    ggml_cuda_pool_alloc<float>    pzc_a(pool, std::max((size_t) 1, S*G*a.n_cblk*N));
    ggml_cuda_pool_alloc<float>    cy_a(pool, attn ? (size_t) S*G*nc*N*KVQ_D : 1);
    ggml_cuda_pool_alloc<float>    co_a(pool, attn ? (size_t) S*G*nc*N*KVQ_D : 1);
    ggml_cuda_pool_alloc<float>    cm_a(pool, (size_t) S*G*nc*N);
    ggml_cuda_pool_alloc<float>    cz_a(pool, (size_t) S*G*nc*N);
    const int stripe_chunks = 12;
    const int scp_rows = topk ? std::min(a.n_coarse, stripe_chunks*a.n_crow) : a.n_coarse;
    const int scm_cblk = topk ? std::min(a.n_chunk, stripe_chunks)*a.n_cbpc : a.n_cblk;
    a.scp_rows   = scp_rows;
    a.scm_cblk   = scm_cblk;
    a.score_rows = a.n_coarse;
    a.n_sink     = n_sink;

    ggml_cuda_pool_alloc<half>     scp_a(pool, score ? (size_t) S*G*scp_rows*N : 1);
    ggml_cuda_pool_alloc<float>    scm_a(pool, score ? (size_t) S*G*scm_cblk*a.n_tiles_blk*a.cols : 1);
    ggml_cuda_pool_alloc<float>    scs_a(pool, (size_t) S*G*2*N);
    // kernel-layout tab scratch: kvq_permute_tab rewrites the pool's slots into the field-
    // order/permuted layout the kernels index (02a adaptation, see kvq-attn-launch.cuh)
    ggml_cuda_pool_alloc<int8_t>   tab_a(pool, kc ? (size_t) ggml_nbytes(tab) : 1);

    a.qtf = qtf_a.get(); a.kmax = kmax_a.get(); a.kmu = kmu_a.get();
    a.kpair = kpair_a.get(); a.vfld = vfld_a.get(); a.nst = nst_a.get();

    if (kc) {
        // a slot of the table tensor in the KERNEL layout: the permuted inverse table (D*D
        // bytes, field-order rows, K transposed per theirs-ggml.h) then the aux floats
        kvq_permute_tab<KVQ_D><<<dim3(tab->ne[1], tab->ne[2]), KVQ_D, 0, stream>>>(
                (const int8_t *) tab->data, tab_a.get(), tab->nb[1], tab->nb[2]);
        a.tinv = tab_a.get(); a.tinv_nb2 = tab->nb[1]; a.tinv_nb3 = tab->nb[2];
        a.taux = (const float *) (tab_a.get() + KVQ_D*KVQ_D); a.taux_nb2 = tab->nb[1]/sizeof(float); a.taux_nb3 = tab->nb[2]/sizeof(float);
    }
    a.resmap = resmap_a.get();
    a.po = po_a.get(); a.pm = pm_a.get(); a.pz = pz_a.get(); a.pmc = pmc_a.get(); a.pzc = pzc_a.get();
    a.cy = cy_a.get(); a.co = co_a.get(); a.cm = cm_a.get(); a.cz = cz_a.get();
    a.scp = scp_a.get(); a.scm = scm_a.get(); a.scs = scs_a.get();

    float * dst_d = (float *) dst->data;
    a.dst_attn  = attn ? dst_d : nullptr;
    a.dst_lse   = lse ? (float *) ((char *) dst->data + a.L*dst->nb[2]) : nullptr;
    a.dst_nb3   = dst->nb[3]/sizeof(float);
    a.dst_score = (score && !topk) ? dst_d : nullptr;

    kvq_src src_res = {};
    if (a.cap > 0) {
        src_res.k = (const char *) rkv->data; src_res.k_nb1 = rkv->nb[1]; src_res.k_nb2 = rkv->nb[2]; src_res.k_nb3 = 2*rkv->nb[3];
        src_res.v = (const char *) rkv->data + rkv->nb[3]; src_res.v_nb1 = rkv->nb[1]; src_res.v_nb2 = rkv->nb[2]; src_res.v_nb3 = 2*rkv->nb[3];
        src_res.n_rows = a.cap;
        src_res.res = true;
    }
    kvq_src src_tail = {};
    if (k) {
        src_tail.k = (const char *) k->data; src_tail.k_nb1 = k->nb[1]; src_tail.k_nb2 = k->nb[2]; src_tail.k_nb3 = k->nb[3];
        if (attn) {
            src_tail.v = (const char *) v->data; src_tail.v_nb1 = v->nb[1]; src_tail.v_nb2 = v->nb[2]; src_tail.v_nb3 = v->nb[3];
        }
        src_tail.n_rows = a.n_tail;
        src_tail.res = false;
    }

    // one stream: the numbers of the host are the logical numbers of the stream, the kernels use the arguments as they are
    if (a.S == 1) {
        a.s = 0; a.ncs = a.n_coarse; a.nck = a.n_chunk; a.cbpc = a.n_cbpc; a.rows = a.rows_blk; a.tiles = a.n_tiles_blk; a.cblk = a.n_cblk;
    }
#define KVQ_BODY_CASE(n) case n: if (a.S > 1) { LAUNCHER::template call<KVQ_D, n, true>(a, attn, score, topk, n_top, stripe_chunks, src_res, src_tail, pool, dst_d, stream, side); } else { LAUNCHER::template call<KVQ_D, n, false>(a, attn, score, topk, n_top, stripe_chunks, src_res, src_tail, pool, dst_d, stream, side); } break;
    switch (N) {
        KVQ_BODY_CASE( 8)
        KVQ_BODY_CASE(16)
        KVQ_BODY_CASE(24)
        KVQ_BODY_CASE(32)
        KVQ_BODY_CASE(40)
        KVQ_BODY_CASE(48)
        // C3b audit: unreachable when supports_op gated (kvq_attn_shape_ok bounds cols to <=48,
        // N = PAD(cols,8)); only a graph-forced node the gate refused can abort here
        default: GGML_ABORT("unsupported number of queries per kv head");
    }
#undef KVQ_BODY_CASE
}
