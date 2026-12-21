// kvq Ampere tile resident scan (issue #67 port -> sm_86 dispatch, gh #121b)
//
// The #67 RDNA tile port (kvq-attn-wmma.cuh) proved the pre-decoded f16 resident
// tile scan numerics-green (staged-equivalence nmse 0.0 vs the SIMT scan on
// gfx1201, gate 2e-5), but that kernel is compiled ONLY under GGML_USE_HIP
// (KVQ_TILE_WMMA_AVAILABLE, kvq-attn-wmma.cuh:38) and its feeds are gfx12
// builtins - it cannot execute on CUDA. On sm_86 the op dispatches to the 02a
// mma path whose resident scan (kvq_precise_m, kvq-attn.cu) always
// scalar-decodes q8_0 rows and never touches the published tk16/tv16 tiles.
//
// This header ports the tile algorithm onto the Ampere mma seam (mma.sync
// m16n8k16 + ldmatrix, AMPERE_MMA_AVAILABLE), mirroring kvq_precise_m
// block-for-block:
//   - same launch shape: grid (n_rblk, G, S), KVQ_NTHREADS*(N/8) threads,
//     KVQ_RROWS resident rows per block, warp w covering tile rows [16w, 16w+16);
//   - same A/B ldmatrix maps, same C-fragment readback, and the shared seam's
//     kvq_tile_max / kvq_tile_update / kvq_write_mz with the per-column m/z
//     carry and the o-fragment alpha rescale - the fixed-order determinism
//     contract (kvq-attn.cu provenance) and the EXACT po/pm/pz partial slots
//     of kvq_precise_m (kvq_final and the rest of the shared op body unchanged);
//   - K/V from the published f16 tiles instead of q8_0 dequant: tk16 row-major
//     [D, cap16] (the V gain words ride the last tile row), tv16 dim-major
//     (tv[d*tv_cap + r] = V[row r][dim d], the kvq_resident_wmma layout);
//   - K rows stage row-major into s_tile (the ldmatrix A map unchanged), V rows
//     stage row-major into s_tile after P (the kvq_precise_m pipeline), so the
//     transposed-A V mma is byte-identical to 02a's.
//
// DEFERRED GATES (no CUDA build host in this workspace): 3090 sm_86 A/B -
// kvq_precise_m vs this kernel, tg256 tier-2 x3, per-call nmse (the #67 gates,
// 2e-5 bar). Guard-correctness is verified by inspection in the branch report.
// NOTE: smem (kvq_tile_scan_smem) is ~98.5 KB at D=256/N=48 - under the sm_86
// per-block opt-in ceiling (101376 B) but near it; check occupancy on the A/B.
//
// Dispatch: opt-in ONLY via LLAMA_KVQ_SCAN_FORCE_MMA=1, default OFF (C3b
// decline doctrine). Null-tile calls and every non-Ampere device keep the
// proven paths unchanged. The kernel body follows the kvq_precise_m pattern:
// always defined (the HIP TU compiles this header), device code only under
// AMPERE_MMA_AVAILABLE, NO_DEVICE_CODE stub otherwise (never launched: the
// dispatch gate requires a compiled Ampere arch).

#pragma once

#include "kvq-attn.cuh"
#include "kvq-attn-launch.cuh"

#include <cstdlib>

// host-side knob: LLAMA_KVQ_SCAN_FORCE_MMA=1 swaps the resident scan of a
// tile-carrying Ampere call from kvq_precise_m to the tile kernel below.
// Host-only, plain C++: linkable from CPU tests. Read ONCE (static cache, the
// kvq_simt_timing_enabled precedent, kvq-coarse-sm70.cu:724).
inline bool kvq_scan_force_mma_enabled() {
    static const bool on = getenv("LLAMA_KVQ_SCAN_FORCE_MMA") != nullptr
        && atoi(getenv("LLAMA_KVQ_SCAN_FORCE_MMA")) != 0;
    return on;
}

// the Ampere arm of the forced-mma dispatch: NVIDIA cc whose highest COMPILED
// arch is Ampere or newer (the kernel body lives inside AMPERE_MMA_AVAILABLE,
// so a true here means real device code exists in the cubin). Volta/Turing and
// AMD stay on their own paths.
inline bool kvq_scan_force_mma_ready_cc(const int cc) {
    if (!kvq_scan_force_mma_enabled()) {
        return false;
    }
#if defined(AMPERE_MMA_AVAILABLE)
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

// smem of kvq_resident_tile_mma: the kvq_precise_m geometry with the KVQ_T q8
// row staging replaced by the same slot count of f16 tile rows (KVQ_T*KVQ_LDT
// halves cover both the K and the V tile). Always defined: the launch site
// references it on every path.
template <int KVQ_D>
static constexpr size_t kvq_tile_scan_smem(const int N) {
    constexpr int KVQ_LDT = KVQ_D + 8; // the 02a ldmatrix pad
    return N*KVQ_LDT*sizeof(half)      // s_q
        + 2*KVQ_T*KVQ_LDT*sizeof(half) // s_tile (K rows, then V rows)
        + N*KVQ_LDP*sizeof(half)       // s_p
        + KVQ_WARPS*N*sizeof(float)    // s_red
        + KVQ_T*sizeof(int);           // s_row
}

template <int KVQ_D, int N, int NG, bool ATTN, bool MS>
static __global__ void __launch_bounds__(KVQ_NTHREADS*(N/NG)) kvq_resident_tile_mma(const kvq_args a0,
        const ggml_fp16_t * tk16, const ggml_fp16_t * tv16, const int part0, const int rows_blk) {
#ifdef AMPERE_MMA_AVAILABLE
    static_assert(N % NG == 0 && NG % 8 == 0, "bad column groups");
    constexpr int NT      = NG/8;                 // mma n-tiles per warp
    constexpr int NTH     = KVQ_NTHREADS*(N/NG);
    constexpr int KVQ_LDT = KVQ_D + 8;            // the 02a ldmatrix pad
    constexpr int KVQ_MI  = KVQ_D/(16*KVQ_WARPS); // V mma per 16-dim chunk

    static_assert(KVQ_D % 16 == 0, "the tile scan chains D/16 mma");
    static_assert(N % 8 == 0, "column groups of 8");

    const int bx   = blockIdx.x;
    const int g    = blockIdx.y;
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int w    = (tid / WARP_SIZE) % KVQ_WARPS;
    const int n0   = (tid / KVQ_NTHREADS)*NG;
    const int gid  = lane / 4;
    const int t4   = lane % 4;

    const int r0 = bx*rows_blk;
    const int r1 = min(a.cap, r0 + rows_blk);

    extern __shared__ __align__(16) char kvq_smem[];
    half  * s_q    = (half *) kvq_smem;               // [N][KVQ_LDT]
    half  * s_tile = s_q + N*KVQ_LDT;                 // [KVQ_T][KVQ_LDT] K rows, then V rows
    half  * s_p    = s_tile + KVQ_T*KVQ_LDT;          // [N][KVQ_LDP] (the kvq_precise_m layout)
    float * s_red  = (float *) (s_p + N*KVQ_LDP);     // [KVQ_WARPS][N]
    int   * s_row  = (int *) (s_red + KVQ_WARPS*N);   // [KVQ_T]

    const half * tk = (const half *) tk16 + (int64_t) g*a.tk_nb2;
    const half * tv = (const half *) tv16 + (int64_t) g*a.tv_nb2;
    const half * vg = (const half *) tk16 + (int64_t) g*a.tk_nb2
        + (int64_t) (a.tk_cap - 1)*KVQ_D;             // the V gain words ride the last tile row
    const bool vgain = !a.no_vgain;

    // stage the f16 q of this block's columns once (the B operand of the L mma)
    for (int e = tid; e < N*KVQ_D; e += NTH) {
        const int n = e / KVQ_D;
        const int i = e % KVQ_D;
        float qv = 0.0f;
        if (n < a.cols) {
            const int h = g*a.n_rep + n % a.n_rep;
            qv = a.q[i + h*a.q_nb1 + (n / a.n_rep)*a.q_nb2];
        }
        s_q[n*KVQ_LDT + i] = __float2half_rn(qv);
    }

    float m[NT][2], z[NT][2], alpha[NT][2];
    float o[KVQ_MI][NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            m[j][c] = -INFINITY;
            z[j][c] = 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < KVQ_MI; ++mi) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[mi][j][e] = 0.0f;
            }
        }
    }

    for (int tr = r0; tr < r1; tr += KVQ_T) {
        if (tid < KVQ_T) {
            const int sr = tr + tid;
            int row = -1;
            if (sr < r1) {
                const int32_t idx = a.ridx[sr + g*a.ridx_nb1];
                row = idx >= 0 && idx < a.ncs ? idx : -1;
            }
            s_row[tid] = row;
        }
        __syncthreads();

        // stage the tile's live K rows into smem (f16 row-major, LDT pitch); dead
        // rows zero so their mma contribution is zero
        for (int e = tid; e < KVQ_T*(KVQ_D/8); e += NTH) {
            const int r  = e / (KVQ_D/8);
            const int c8 = (e % (KVQ_D/8))*8;
            if (s_row[r] >= 0) {
                const half * src = tk + (int64_t) (tr + r)*KVQ_D + c8;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_tile[r*KVQ_LDT + c8 + k] = src[k];
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_tile[r*KVQ_LDT + c8 + k] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // phase L: logits for the warp's 8 columns - the kvq_precise_m loop with
        // the q8-decoded s_tile replaced by the staged f16 tile rows; warp w's
        // A rows are [16w, 16w+16)
        float s[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[j][e] = 0.0f;
            }
        }
#pragma unroll
        for (int kk2 = 0; kk2 < KVQ_D/32; ++kk2) {
            uint32_t bq[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                kvq_ldsm_x4(bq[j], s_q + (n0 + 8*j + lane % 8)*KVQ_LDT + 32*kk2 + 8*(lane / 8));
            }
#pragma unroll
            for (int hk = 0; hk < 2; ++hk) {
                uint32_t af[4];
                kvq_ldsm_x4(af, s_tile + (16*w + lane % 16)*KVQ_LDT + 32*kk2 + 16*hk + 8*(lane / 16));
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    kvq_mma(s[j], af, bq[j][2*hk], bq[j][2*hk + 1]);
                }
            }
        }

        // phase S: the kvq_precise_m C-fragment readback - the mma A side carries
        // the tile rows, so this warp's lane holds rows 16*w + gid (c0/c1) and
        // 16*w + gid + 8 (c2/c3), columns 8*j + 2*t4 + (e & 1)
        const int la   = 16*w + gid;      // tile-local row pair base
        const int rowa = s_row[la];
        const int rowb = s_row[la + 8];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n   = n0 + 8*j + 2*t4 + (e & 1);
                const int row = e < 2 ? rowa : rowb;
                float x = -INFINITY;
                if (row >= 0 && n < a.cols) {
                    const float mk = a.mask && !a.mask_tail_only
                        ? KVQ_LOG2E*__half2float(a.mask[row + (n / a.n_rep)*a.mask_nb1])
                        : 0.0f;
                    x = s[j][e]*a.scale2 + mk;
                }
                s[j][e] = x;
            }
        }

        kvq_tile_max<NT, N>(s, s_red + n0, w, lane);
        __syncthreads();
        const bool rescale = kvq_tile_update<NT, N>(s, m, z, alpha, s_red + n0, lane);

        // P into smem in the kvq_precise_m layout ([n][KVQ_LDP], row = tile-local
        // lr) with the V gain folded (the SIMT/tile shape); kvq_tile_update left
        // the softmax weights in s. V rows stage into s_tile right after (the
        // kvq_precise_m pipeline: K was consumed by the L mma above).
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n  = n0 + 8*j + 2*t4 + (e & 1);
                const int lr = la + (e < 2 ? 0 : 8);
                const float ga = vgain ? __half2float(vg[tr + lr]) : 1.0f;
                s_p[n*KVQ_LDP + lr] = __float2half_rn(s[j][e]*ga);
            }
        }
        if (rescale) {
#pragma unroll
            for (int mi = 0; mi < KVQ_MI; ++mi) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        o[mi][j][e] *= alpha[j][e & 1];
                    }
                }
            }
        }
        __syncthreads();

        // stage the tile's V rows into s_tile, transposed out of the dim-major
        // plane: s_tile[r][d] = tv[d*tv_cap + (tr + r)]
        for (int e = tid; e < KVQ_T*(KVQ_D/8); e += NTH) {
            const int r  = e / (KVQ_D/8);
            const int c8 = (e % (KVQ_D/8))*8;
            if (s_row[r] >= 0) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_tile[r*KVQ_LDT + c8 + k] = tv[(size_t) (c8 + k)*a.tv_cap + tr + r];
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_tile[r*KVQ_LDT + c8 + k] = __float2half_rn(0.0f);
                }
            }
        }
        __syncthreads();

        // phase V: byte-identical to the kvq_precise_m V mma - A = V^T chunks
        // through the transposed ldmatrix from the row-major s_tile, B = P
        uint32_t bp[NT][4][2];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int ks2 = 0; ks2 < 2; ++ks2) {
                uint32_t r4[4];
                kvq_ldsm_x4(r4, s_p + (n0 + 8*j + lane % 8)*KVQ_LDP + 32*ks2 + 8*(lane / 8));
                bp[j][2*ks2 + 0][0] = r4[0];
                bp[j][2*ks2 + 0][1] = r4[1];
                bp[j][2*ks2 + 1][0] = r4[2];
                bp[j][2*ks2 + 1][1] = r4[3];
            }
        }
#pragma unroll
        for (int mi = 0; mi < KVQ_MI; ++mi) {
            const int mt = w + 4*mi;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t af[4];
                kvq_ldsm_x4_trans(af, s_tile + (16*ks + lane % 8 + 8*(lane / 16))*KVQ_LDT + 16*mt + 8*((lane / 8) % 2));
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    kvq_mma(o[mi][j], af, bp[j][ks][0], bp[j][ks][1]);
                }
            }
        }
        __syncthreads();
    }

    // epilogue: the exact partial slots of kvq_precise_m (kvq_final unchanged)
    const int64_t ip = (int64_t) g*a.n_part + part0 + bx;
    kvq_write_mz<NT, N>(m, z, s_red + n0, a.pm + ip*N + n0, a.pz + ip*N + n0, w, lane);
    float * po = a.po + (ip*N + n0)*KVQ_D;
#pragma unroll
    for (int mi = 0; mi < KVQ_MI; ++mi) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n  = 8*j + 2*t4 + (e & 1);
                const int cc = 16*(w + 4*mi) + gid + (e < 2 ? 0 : 8);
                po[n*KVQ_D + cc] = o[mi][j][e];
            }
        }
    }
#else
    GGML_UNUSED_VARS(a0, tk16, tv16, part0, rows_blk);
    GGML_UNUSED(NG);
    GGML_UNUSED(ATTN);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}
