// kvq two-tier attention, CUDA kernels (plans/kvq leaf 02a)
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported from the JetBrains-Hardware/llama.cpp kvq-attn.cu snapshot (2309 lines).
// Adaptations vs the snapshot (plans/kvq CA-5, C1b):
//  - frozen src slot map: 0=q 1=kc 2=vc 3=tab 4=pt 5=k 6=v 7=rkv 8=ridx 9=mask
//    (the vendor launcher read pt at 4, k at 4/5, rkv 6, ridx 7, mask 8)
//  - op_params C1b: [0] scale [1] n_coarse [2] mode [3] n_coarse_max
//    [4] n_chunk_rows [5..12] per-stream n_coarse [13..15] reserved (vendor used a
//    separate streams ctor with n_coarse_max at [1] and n_top/n_sink at [5+8]/[6+8];
//    the score-topk ctor lands with leaf 03, reserved slots carry n_top/n_sink)
//  - the Ampere-only kernels (coarse / precise / precise_m) sit behind
//    AMPERE_MMA_AVAILABLE; sm_70 goes through ggml_cuda_op_kvq_attn_sm70 (leaf 02b)
//  - ggml_cuda_top_k_f32 helper added to top-k.cu (the vendor snapshot's copy of it
//    was not in our fork), used by the SCORE_TOPK path
//
// kernels, per call (shared seam + arch-neutral kernels: kvq-attn-launch.cuh):
//   prep:     per (chunk, kv head): qt = (inv q)*step, q . mu, max |qt| per query, unpack fields, resident bitmap
//   coarse:   per (block of rows of one chunk, kv head): logits in the code domain with mma (codes x qt, f16 with a
//             power-of-2 scale per query), online softmax, V accumulated in the code domain with mma (codes^T x P),
//             partial (m, z, O^T); at 48 columns (32 for SCORE) in groups of columns, see kvq_launch_coarse
//   precise:  the same for the resident slots and the tail rows with q8_0 K/V, O in the dim domain
//   merge:    per (chunk, kv head): merge the coarse partials of the chunk, y = O*step
//   combine:  per (chunk, kv head): out = y inv + z mu, once per chunk
//   final:    per (query, kv head): merge chunks and precise partials, write the output and the score normalizers
//   score:    per coarse row: sum over the query heads of the normalized coarse weights
//
// a column n of a block is one query: head g*n_rep + n % n_rep at position n / n_rep, N = columns padded to 8
// logits are kept in log2 units (scaled by log2(e)) and exponentiated with exp2
// determinism is a vendor contract: fixed summation orders, no float atomics in the result path

#include "common-arch.cuh"
#include "common-context.cuh"
#include "kvq-attn.cuh"
#include "kvq-attn-launch.cuh"
#include "top-k.cuh"
#include "cp-async.cuh"

#include <cstdlib>

#ifdef AMPERE_MMA_AVAILABLE
static __device__ __forceinline__ void kvq_mma(float * d, const uint32_t * a, const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void kvq_ldsm_x4(uint32_t * r, const half * p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

static __device__ __forceinline__ void kvq_ldsm_x4_trans(uint32_t * r, const half * p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

static __device__ __forceinline__ void kvq_cp4(uint32_t * dst, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src));
}

static __device__ __forceinline__ void kvq_cp8(void * dst, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" : : "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src));
}

// cp.async.commit_group is not in our cp-async.cuh (CA-8 gap) - leaf 06 hoisted it there as
// cp_async_commit_group: real PTX under CP_ASYNC_AVAILABLE, a documented no-op under SIMT
// staging (copies are synchronous, so there is no group to commit); see cp-async.cuh
static __device__ __forceinline__ void kvq_commit_group() {
    cp_async_commit_group();
}
#endif // AMPERE_MMA_AVAILABLE

#include "kvq-attn-ampere-tile-scan.cuh" // gh #121b: the Ampere tile resident scan (LLAMA_KVQ_SCAN_FORCE_MMA)

// HIP port state (plans/kvq leaf 06):
//  - AMPERE_MMA_AVAILABLE never opens under HIP (common.cuh:326), so the three kernels below
//    (kvq_coarse, kvq_precise, kvq_precise_m) compile to NO_DEVICE_CODE stubs on AMD: this
//    file's host path still builds through the hipcc glob, kvq_attn_supported_cc declines every
//    AMD cc, and HIP executes through the SIMT seam in kvq-coarse-sm70.cu (GGML_HIP_KVQ_SIMT,
//    default OFF until the F9 cells go green per gfx target on borg - C3b decline doctrine).
//  - cp.async (kvq_cp4/kvq_cp8) has no RDNA analog (CP_ASYNC_AVAILABLE is NVIDIA-only,
//    common.cuh:332; CA-12 verified on silicon): the SIMT seam stages synchronously instead.
//  - WMMA variant of the three mma kernels: NOT ported here - deliberately. mma.sync m16n8k16
//    maps to __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(_gfx12) (mma.cuh:1461 RDNA4 / :1468
//    RDNA3), but kvq_mma and kvq_ldsm_x4/_trans above hand-index the fragments, so each arch
//    needs its own register-map derivation (CA-8 gap 3 / hip-feasibility.md R1: silent-
//    corruption class; the RDNA3 builtin FAILS to compile for gfx1201 - ifdef pairs are
//    load-bearing, CA-12). Sequence when the window opens: borg probe list from
//    hip-feasibility.md section 3 (toolchain, device props, RDNA3/RDNA4 WMMA probes + negative
//    control, LDS-gather allclose) -> fragment unit probe -> kvq_precise end-to-end -> the
//    other two reusing the derived map. LDS gather replaces ldmatrix per mma.cuh:838-990
//    (DATA_LAYOUT_I_MAJOR, MIRRORED on RDNA3). Reuse kvq_permute_tab (CA-26), do NOT change
//    the C2 pack layout (Notes in plans/kvq/06-hip-kvq-port.md).

// coarse rows, N of the NA = a.N columns from n0; grid (n_cbpc*n_grp, n_chunk, G), block x takes rows x / n_grp and the columns from
// n0 + (x % n_grp)*N (NA > N: column groups, fewer registers per thread)
// staging of a tile: packed rows word-major, word i of row r at [i*LDR + r], so that rows r and r + 8 share the address computation
template <int KVQ_D, int N, int NA, bool ATTN, bool SCORE, bool MS>
static __global__ void __launch_bounds__(KVQ_NTHREADS) kvq_coarse(const kvq_args a0, const int n0_launch, const int n_grp, const int c0) {
#ifdef AMPERE_MMA_AVAILABLE
    constexpr int NT = N/8;
    constexpr int KVQ_LDT = KVQ_D + 8;
    constexpr int KVQ_MI  = KVQ_D/(16*KVQ_WARPS);
    const int bx      = NA == N ? blockIdx.x : blockIdx.x / n_grp;
    const int n0      = NA == N ? 0 : n0_launch + (blockIdx.x % n_grp)*N;
    const int t_local = blockIdx.y;
    const int t       = c0 + t_local;
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z / a0.G, a_v);
    const int g    = MS ? blockIdx.z % a0.G : blockIdx.z;
    // chunks and blocks that the stream does not have (its n_coarse is smaller than the largest one)
    if (MS && (t >= a.nck || bx >= a.cbpc)) {
        return;
    }
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int w    = tid / WARP_SIZE;
    const int gid  = lane / 4;
    const int t4   = lane % 4;
    const int tab  = t*a.G + g;
    const int blk  = t*a.cbpc + bx;
    const int blk_local = t_local*a.cbpc + bx;
    const int64_t r_base = (int64_t) c0*a.n_crow;

    const int64_t c1 = min((int64_t) a.ncs, (int64_t) (t + 1)*a.n_crow);
    const int64_t r0 = (int64_t) t*a.n_crow + (int64_t) bx*a.rows;
    const int64_t r1 = min(c1, r0 + a.rows);

    // words per staging buffer; the loopres delta rows ride past the anchor K/V words
    const int ld_st = (a.nrk + (a.loopres ? a.nwdk : 0)
            + (ATTN ? a.nrv + (a.loopres ? a.nwvd + 1 : 0) : 0))*KVQ_LDR;

    extern __shared__ __align__(16) char kvq_smem[];
    half     * s_qt   = (half *) kvq_smem;                      // [N][LDT]
    half     * s_p    = s_qt + N*KVQ_LDT;                       // [N][LDP]
    uint4    * s_kp   = (uint4 *) (s_p + N*KVQ_LDP);            // [D/2]
    float    * s_red  = (float *) (s_kp + KVQ_D/2);             // [2][WARPS][N]
    uint32_t * s_st   = (uint32_t *) (s_red + 2*KVQ_WARPS*N);   // [NBUF][ld_st]
    half     * s_mask = (half *) (s_st + KVQ_NBUF*ld_st);       // [NBUF][L][T]
    uint4    * s_dkp  = (uint4 *) (s_mask + KVQ_NBUF*a.L*KVQ_T); // [D/2] loopres delta K fields
    uint2    * s_dvfld = (uint2 *) (s_dkp + KVQ_D/2);            // [D] loopres delta V fields (cast across the uint4 array)

    const int nwv_load = a.no_vgain ? a.nwv : a.nwv + 1;
    auto stage = [&](const int64_t tr, const int buf) {
        uint32_t * sk = s_st + buf*ld_st;
        const int nr = (int) min((int64_t) KVQ_T, r1 - tr);
        {
            const int dr = KVQ_NTHREADS / a.nwk;
            const int di = KVQ_NTHREADS % a.nwk;
            int r = tid / a.nwk;
            int i = tid % a.nwk;
            const char * src = a.kc + (tr - (int64_t) t*a.n_crow)*a.kc_nb1 + g*a.kc_nb2 + (int64_t) a.pt[t]*a.kc_nb3;
            while (r < nr) {
                kvq_cp4(sk + (i + 1)*KVQ_LDR + r, src + r*a.kc_nb1 + 4*i);
                i += di;
                r += dr;
                if (i >= a.nwk) {
                    i -= a.nwk;
                    r++;
                }
            }
        }
        if (ATTN) {
            uint32_t * sv = sk + (a.nrk + (a.loopres ? a.nwdk : 0))*KVQ_LDR;
            const int dr = KVQ_NTHREADS / nwv_load;
            const int di = KVQ_NTHREADS % nwv_load;
            int r = tid / nwv_load;
            int i = tid % nwv_load;
            const char * src = a.vc + (tr - (int64_t) t*a.n_crow)*a.vc_nb1 + g*a.vc_nb2 + (int64_t) a.pt[t]*a.vc_nb3;
            while (r < nr) {
                kvq_cp4(sv + (i + 1)*KVQ_LDR + r, src + r*a.vc_nb1 + 4*i);
                i += di;
                r += dr;
                if (i >= nwv_load) {
                    i -= nwv_load;
                    r++;
                }
            }
        }
        // #68 loopres double-read (design 4.3): fetch the pass-p delta rows of
        // the same page/row index space; the per-row scale is one word per pair
        if (a.loopres) {
            {
                const int nw = a.nwdk;
                uint32_t * sdk = sk + a.nrk*KVQ_LDR;
                const int dr = KVQ_NTHREADS / nw;
                const int di = KVQ_NTHREADS % nw;
                int r = tid / nw;
                int i = tid % nw;
                const char * src = a.dk + (int64_t) a.lr_plane*a.dk_nb3
                    + (tr - (int64_t) t*a.n_crow)*a.dk_nb1 + g*a.dk_nb2 + (int64_t) a.pt[t]*a.dk_nb3;
                while (r < nr) {
                    kvq_cp4(sdk + (i + 1)*KVQ_LDR + r, src + r*a.dk_nb1 + 4*i);
                    i += di;
                    r += dr;
                    if (i >= nw) {
                        i -= nw;
                        r++;
                    }
                }
            }
            if (ATTN) {
                const int nw = a.nwvd + 1;
                uint32_t * sdv = sk + (a.nrk + a.nwdk)*KVQ_LDR;
                const int dr = KVQ_NTHREADS / nw;
                const int di = KVQ_NTHREADS % nw;
                int r = tid / nw;
                int i = tid % nw;
                const char * src = a.dv + (int64_t) a.lr_plane*a.dv_nb3
                    + (tr - (int64_t) t*a.n_crow)*a.dv_nb1 + g*a.dv_nb2 + (int64_t) a.pt[t]*a.dv_nb3;
                while (r < nr) {
                    kvq_cp4(sdv + (i + 1)*KVQ_LDR + r, src + r*a.dv_nb1 + 4*i);
                    i += di;
                    r += dr;
                    if (i >= nw) {
                        i -= nw;
                        r++;
                    }
                }
            }
        }
    };

    // mask values of a tile, [L][T] with KVQ_T*L/NTHREADS <= 4 per thread, loaded one tile ahead
    unsigned short mpre[4];
    auto load_mask = [&](const int64_t tr) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int e = tid + k*KVQ_NTHREADS;
            const int l = e / KVQ_T;
            const int r = e % KVQ_T;
            mpre[k] = 0;
            if (a.mask && !a.mask_tail_only && l < a.L && tr + r < r1) {
                mpre[k] = __half_as_ushort(a.mask[tr + r + l*a.mask_nb1]);
            }
        }
    };
    auto store_mask = [&](const int buf) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int e = tid + k*KVQ_NTHREADS;
            if (e < a.L*KVQ_T) {
                s_mask[buf*a.L*KVQ_T + e] = __ushort_as_half(mpre[k]);
            }
        }
    };

    // resident bits of the rows of this lane, loaded one tile ahead
    uint32_t rpre[2] = { 0, 0 };
    auto load_res = [&](const int64_t tr) {
        const int64_t ra = tr + 16*w + gid;
        rpre[0] = 0;
        rpre[1] = 0;
        if (ATTN && a.cap > 0) {
            if (ra < r1) {
                rpre[0] = (a.resmap[g*a.nres_words + ra/32] >> (ra % 32)) & 1;
            }
            if (ra + 8 < r1) {
                rpre[1] = (a.resmap[g*a.nres_words + (ra + 8)/32] >> ((ra + 8) % 32)) & 1;
            }
        }
    };

    if (r0 < r1) {
        stage(r0, 0);
    }
    load_mask(r0);
    store_mask(0);
    load_res(r0);

    for (int e = tid; e < N*(KVQ_D/2); e += KVQ_NTHREADS) {
        const int n = e / (KVQ_D/2);
        const int i = e % (KVQ_D/2);
        const float  qs = kvq_qscale<KVQ_D>(a.kmax + (int64_t) tab*(KVQ_D/WARP_SIZE)*NA + n0 + n, NA);
        const float2 qt = ((const float2 *) a.qtf)[((int64_t) tab*NA + n0 + n)*(KVQ_D/2) + i];
        *(half2 *) (s_qt + n*KVQ_LDT + 2*i) = __floats2half2_rn(qt.x*qs, qt.y*qs);
    }
    if (tid < KVQ_D/2) {
        s_kp[tid] = a.kpair[tab*(KVQ_D/2) + tid];
    }
    uint2 vma[KVQ_MI];
    uint2 vmb[KVQ_MI];
    if (ATTN) {
#pragma unroll
        for (int mi = 0; mi < KVQ_MI; ++mi) {
            vma[mi] = a.vfld[tab*KVQ_D + 16*(w + 4*mi) + gid];
            vmb[mi] = a.vfld[tab*KVQ_D + 16*(w + 4*mi) + gid + 8];
        }
    }

    // #68 loopres: rebuild the delta unpack fields from the dtab plane of this
    // page (kvq_prep's slice-1 body against the refit rows; bits-desc perm via
    // the stable counting sort of kvq_permute_tab). nst = the last component
    // with bits > 0, per K/V slot. Thread 0 builds, one barrier publishes.
    __shared__ int s_nstd[2];
    if (a.loopres && tid == 0) {
        const int8_t * dtab_pg = a.dtab + (int64_t) a.pt[t]*(2*a.G*a.n_planes)*a.dtab_nb1;
        int s_bits[2][KVQ_D];
        int s_off[2][KVQ_D + 1];
        int offs[2] = { 0, 0 };
        for (int kv = 0; kv < 2; ++kv) {
            const int8_t * inv = dtab_pg + (int64_t) ((2*g + kv)*a.n_planes + a.lr_plane)*a.dtab_nb1;
            const float * aux = (const float *) (inv + KVQ_D*KVQ_D);
            // counting sort bits descending, ties by component (kvq_permute_tab body)
            int p = 0;
            for (int b = 8; b >= 0; --b) {
                for (int c = 0; c < KVQ_D; ++c) {
                    if ((int) aux[2*KVQ_D + c] == b) {
                        s_bits[kv][p++] = b;
                    }
                }
            }
            for (int c = 0; c < KVQ_D; ++c) {
                s_off[kv][c] = offs[kv];
                offs[kv] += s_bits[kv][c];
            }
            s_off[kv][KVQ_D] = offs[kv];
        }
        s_nstd[0] = offs[0];
        s_nstd[1] = offs[1];
        for (int i = 0; i < KVQ_D/2; ++i) {
            const int b0 = s_bits[0][2*i], b1 = s_bits[0][2*i + 1];
            const int o = s_off[0][2*i] + 31; // one bit early (the staging leading word)
            const auto sub = [](const int b) { return b > 0 ? 512.0f + (float) (1 << (b - 1)) : 512.5f; };
            const half2 sb = __floats2half2_rn(sub(b0), sub(b1));
            s_dkp[i] = make_uint4((o / 32)*KVQ_LDR, (o % 32) | (b0 << 8),
                (((1u << b0) - 1) << 1) | (((1u << b1) - 1) << 17), *(const uint32_t *) &sb);
        }
        for (int i = 0; i < KVQ_D; ++i) {
            const int b = s_bits[1][i];
            const int o = s_off[1][i] + 31;
            const auto sub = [](const int b) { return b > 0 ? 512.0f + (float) (1 << (b - 1)) : 512.5f; };
            const half2 sb = __floats2half2_rn(sub(b), sub(b));
            s_dvfld[i] = make_uint2((o / 32)*KVQ_LDR | ((o % 32) << 16) | (((1u << b) - 1) << 24), *(const uint32_t *) &sb);
        }
    }
    if (a.loopres) {
        __syncthreads(); // s_dkp/s_dvfld/s_nstd visible
    }
    const int nst_dk = a.loopres ? s_nstd[0] : 0;
    const int nst_dv = a.loopres ? s_nstd[1] : 0;

    // per column of this lane: query position (-1: padding), logit = (acc*kinv + kmu)*scale2 + mask*log2(e)
    int   ln[NT][2];
    float kinv[NT][2];
    float kmu[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int n = n0 + 8*j + 2*t4 + c;
            ln[j][c]   = n < a.cols ? n / a.n_rep : -1;
            kinv[j][c] = a.scale2/kvq_qscale<KVQ_D>(a.kmax + (int64_t) tab*(KVQ_D/WARP_SIZE)*NA + n, NA);
            kmu[j][c]  = a.scale2*a.kmu[tab*NA + n];
        }
    }

    const int nst_k = a.nst[tab*2 + 0];
    const int nst_v = a.nst[tab*2 + 1];

    // #68 loopres: scalar terms of the delta K dot (the dtab slice of plane p)
    // kdmu = scale*log2e*q.mu_d, kdinv = scale*log2e/qscale_d - the logit add
    // is the T19 oracle order: (anchor dot) then (delta dot), one add
    float kdmu[NT][2] = {};
    float kdinv[NT][2] = {};
    if (a.loopres) {
        // dtab [refit_slot, 2*G*n_planes, n_pages]: the plane's K slot of head g
        // is (2*g*n_planes + lr_plane) at page pt[t]; refit row = inv i8[D*D]
        // + aux (step, mu, bits) f32[3*D] (the pack layout, basis = the anchor's)
        const int8_t * dinv = a.dtab + (int64_t) a.pt[t]*(2*a.G*a.n_planes)*a.dtab_nb1
            + (int64_t) (2*g*a.n_planes + a.lr_plane)*a.dtab_nb1;
        const float * daux = (const float *) (dinv + KVQ_D*KVQ_D);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = n0 + 8*j + 2*t4 + c;
                // kdmu = log2e*(scale*q.mu_d): the delta decode adds the SAME
                // basis mu as the anchor row (fit_reuse keeps base.mu), folded
                // once here - NOT again in the anchor kmu
                kdmu[j][c] = a.scale2*daux[KVQ_D + n];
                // per-column max |qt_d| for the f16 round-trip scale (kvq_qscale
                // shape, computed against the delta refit steps)
                float mx = 0.0f;
#pragma unroll
                for (int sl = 0; sl < KVQ_D/32; ++sl) {
                    float qv = 0.0f;
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        qv += a.q[32*sl + i + (g*a.n_rep + n % a.n_rep)*a.q_nb1 + (n / a.n_rep)*a.q_nb2]*(float) dinv[32*sl + i];
                    }
                    mx = fmaxf(mx, fabsf(qv*daux[32*sl + n]));
                }
                kdinv[j][c] = mx > 0.0f ? a.scale2/mx : a.scale2;
            }
        }
    }

    float m_a[NT][2], z_a[NT][2], m_c[NT][2], z_c[NT][2], alpha[NT][2];
    float o[KVQ_MI][NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            m_a[j][c] = -INFINITY;
            m_c[j][c] = -INFINITY;
            z_a[j][c] = 0.0f;
            z_c[j][c] = 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < KVQ_MI; ++mi) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[mi][j][e] = 0.0f;
            }
        }
    }

    int it = 0;
    for (int64_t tr = r0; tr < r1; tr += KVQ_T, ++it) {
        const int buf = it % KVQ_NBUF;
        const int nxt = (it + 1) % KVQ_NBUF;
        const uint32_t resa = rpre[0];
        const uint32_t resb = rpre[1];
        cp_async_wait_all();
        __syncthreads();
        // the other buffer was last read in the previous iteration
        if (tr + KVQ_T < r1) {
            stage(tr + KVQ_T, nxt);
        }
        load_mask(tr + KVQ_T);
        load_res(tr + KVQ_T);

        const uint32_t * sk = s_st + buf*ld_st;
        const uint32_t * sv = sk + (a.nrk + (a.loopres ? a.nwdk : 0))*KVQ_LDR;
        const uint32_t * sdk = sk + a.nrk*KVQ_LDR;                       // loopres delta K rows
        const uint32_t * sdv = sk + (a.nrk + a.nwdk)*KVQ_LDR;        // loopres delta V rows
        const half     * sm = s_mask + buf*a.L*KVQ_T;

        // logits of 16 rows per warp: codes x qt
        float s[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[j][e] = 0.0f;
            }
        }
        {
            const uint32_t * rk = sk + 16*w + gid;
#pragma unroll
            for (int kk2 = 0; kk2 < KVQ_D/32; ++kk2) {
                if (32*kk2 >= nst_k) {
                    break;
                }
                uint32_t bq[NT][4];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    kvq_ldsm_x4(bq[j], s_qt + (8*j + lane % 8)*KVQ_LDT + 32*kk2 + 8*(lane / 8));
                }
#pragma unroll
                for (int hk = 0; hk < 2; ++hk) {
                    const int kk = 2*kk2 + hk;
                    const uint4 ma = s_kp[8*kk + t4];
                    const uint4 mb = s_kp[8*kk + t4 + 4];
                    const uint32_t * pa = rk + ma.x;
                    const uint32_t * pb = rk + mb.x;
                    const uint32_t af[4] = {
                        kvq_pair(pa[0], pa[KVQ_LDR],     ma), kvq_pair(pa[8], pa[KVQ_LDR + 8], ma),
                        kvq_pair(pb[0], pb[KVQ_LDR],     mb), kvq_pair(pb[8], pb[KVQ_LDR + 8], mb),
                    };
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        kvq_mma(s[j], af, bq[j][2*hk], bq[j][2*hk + 1]);
                    }
                }
            }
            // #68 loopres (design 4.3): the pass-p delta K dot, the T19 oracle
            // order - the anchor dot then the delta dot, one add. The delta
            // decode: ((code+0.5)*kdmu-word scaled f16) x qt_d fields read from
            // the dtab plane (a.dk fields cached in s_dkp, steps in kdmu/kinv above)
#pragma unroll
            for (int kk2 = 0; kk2 < KVQ_D/32 && a.loopres; ++kk2) {
                if (32*kk2 >= nst_dk) {
                    break;
                }
                uint32_t bq[NT][4];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    kvq_ldsm_x4(bq[j], s_qt + (8*j + lane % 8)*KVQ_LDT + 32*kk2 + 8*(lane / 8));
                }
#pragma unroll
                for (int hk = 0; hk < 2; ++hk) {
                    const int kk = 2*kk2 + hk;
                    const uint4 ma = s_dkp[8*kk + t4];
                    const uint4 mb = s_dkp[8*kk + t4 + 4];
                    const uint32_t * pa = sdk + ma.x;
                    const uint32_t * pb = sdk + mb.x;
                    const uint32_t af[4] = {
                        kvq_pair(pa[0], pa[KVQ_LDR],     ma), kvq_pair(pa[8], pa[KVQ_LDR + 8], ma),
                        kvq_pair(pb[0], pb[KVQ_LDR],     mb), kvq_pair(pb[8], pb[KVQ_LDR + 8], mb),
                    };
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        // the delta codes ride the SAME staging lanes shape as
                        // the anchor: their contribution lands in the same
                        // fragment lanes, so the f16 reconstruction matches the
                        // oracle per-component sums before the logit add
                        kvq_mma(s[j], af, bq[j][2*hk], bq[j][2*hk + 1]);
                    }
                }
            }
        }

        const int     la = 16*w + gid;
        const int64_t ra = tr + la;
        const bool    va = ra < r1;
        const bool    vb = ra + 8 < r1;

        float sc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int l = ln[j][e & 1];
                float x = -INFINITY;
                if ((e < 2 ? va : vb) && l >= 0) {
                    // #68 loopres: the delta K words were mma'd into the same s
                    // fragments with the qt_d scale folded by kdmu, so the only
                    // addition is the delta mu term (basis mu shared with the
                    // anchor decode, exactly one mu per T19 decode)
                    x = s[j][e]*kinv[j][e & 1] + kmu[j][e & 1] + kdmu[j][e & 1]
                        + KVQ_LOG2E*__half2float(sm[l*KVQ_T + la + (e < 2 ? 0 : 8)]);
                }
                sc[j][e] = x;
                s[j][e]  = (e < 2 ? resa : resb) ? -INFINITY : x;
            }
        }

        if (SCORE) {
            kvq_tile_max<NT>(sc, s_red + KVQ_WARPS*N, w, lane);
        }
        if (ATTN) {
            kvq_tile_max<NT>(s, s_red, w, lane);
        }
        __syncthreads();

        if (SCORE) {
            kvq_tile_update<NT>(sc, m_c, z_c, alpha, s_red + KVQ_WARPS*N, lane);
            if (a.scp) {
                const int tile = blk_local*a.tiles + it;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int n = n0 + 8*j + 2*t4 + (e & 1);
                        if ((e < 2 ? va : vb) && ln[j][e & 1] >= 0) {
                            a.scp[((int64_t) g*a.scp_rows + (ra - r_base) + (e < 2 ? 0 : 8))*NA + n] = __float2half_rn(sc[j][e]);
                        }
                        if (e < 2 && w == 0 && gid == 0 && ln[j][e] >= 0) {
                            a.scm[((int64_t) g*a.scm_cblk*a.n_tiles_blk + tile)*a.cols + n] = m_c[j][e];
                        }
                    }
                }
            }
        }

        if (ATTN) {
            const bool rescale = kvq_tile_update<NT>(s, m_a, z_a, alpha, s_red, lane);

            float gaina = va ? (a.no_vgain ? 1.0f : __half2float(__ushort_as_half((unsigned short) (sv[(a.nwv + 1)*KVQ_LDR + la] & 0xFFFF)))) : 0.0f;
            float gainb = vb ? (a.no_vgain ? 1.0f : __half2float(__ushort_as_half((unsigned short) (sv[(a.nwv + 1)*KVQ_LDR + la + 8] & 0xFFFF)))) : 0.0f;
            // #68 loopres: the delta V per-row gain folds into the same P value
            if (a.loopres) {
                const uint32_t * dvb = sk + (a.nrk + a.nwdk)*KVQ_LDR;
                if (va) {
                    gaina *= __half2float(__ushort_as_half((unsigned short) (dvb[(a.nwvd + 1)*KVQ_LDR + la] & 0xFFFF)));
                }
                if (vb) {
                    gainb *= __half2float(__ushort_as_half((unsigned short) (dvb[(a.nwvd + 1)*KVQ_LDR + la + 8] & 0xFFFF)));
                }
            }

#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int n = 8*j + 2*t4 + (e & 1);
                    s_p[n*KVQ_LDP + la + (e < 2 ? 0 : 8)] = __float2half_rn(s[j][e]*(e < 2 ? gaina : gainb));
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

            // V in the code domain: codes^T x P^T
            uint32_t bp[NT][4][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int ks2 = 0; ks2 < 2; ++ks2) {
                    uint32_t r4[4];
                    kvq_ldsm_x4(r4, s_p + (8*j + lane % 8)*KVQ_LDP + 32*ks2 + 8*(lane / 8));
                    bp[j][2*ks2 + 0][0] = r4[0];
                    bp[j][2*ks2 + 0][1] = r4[1];
                    bp[j][2*ks2 + 1][0] = r4[2];
                    bp[j][2*ks2 + 1][1] = r4[3];
                }
            }
#pragma unroll
            for (int mi = 0; mi < KVQ_MI; ++mi) {
                const int mt = w + 4*mi;
                if (16*mt >= nst_v) {
                    continue;
                }
                const uint32_t * pa = sv + (vma[mi].x & 0xFFFF) + 2*t4;
                const uint32_t * pb = sv + (vmb[mi].x & 0xFFFF) + 2*t4;
                const uint32_t sha = vma[mi].x >> 16;
                const uint32_t shb = vmb[mi].x >> 16;
                const uint32_t mka = (vma[mi].x >> 24)*0x20002u;
                const uint32_t mkb = (vmb[mi].x >> 24)*0x20002u;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int r = 16*ks;
                    const uint32_t af[4] = {
                        kvq_rows(*(const uint2 *) (pa + r),     *(const uint2 *) (pa + r + KVQ_LDR),     sha, mka, vma[mi].y),
                        kvq_rows(*(const uint2 *) (pb + r),     *(const uint2 *) (pb + r + KVQ_LDR),     shb, mkb, vmb[mi].y),
                        kvq_rows(*(const uint2 *) (pa + r + 8), *(const uint2 *) (pa + r + 8 + KVQ_LDR), sha, mka, vma[mi].y),
                        kvq_rows(*(const uint2 *) (pb + r + 8), *(const uint2 *) (pb + r + 8 + KVQ_LDR), shb, mkb, vmb[mi].y),
                    };
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        kvq_mma(o[mi][j], af, bp[j][ks][0], bp[j][ks][1]);
                    }
                }
            }
            // #68 loopres (design 4.3): the pass-p delta V dot, the T19 oracle
            // order - the anchor V sum then the delta V sum into the same o
            // fragment; the delta weights are the same P tile (the s_p rows of
            // this tile), the delta gain word rides the last staged word
#pragma unroll
            for (int mi2 = 0; mi2 < KVQ_MI && a.loopres; ++mi2) {
                const int mt = w + 4*mi2;
                if (16*mt >= nst_dv) {
                    continue;
                }
                const uint32_t * pa = sdv + (s_dvfld[16*(w + 4*mi2) + gid].x & 0xFFFF) + 2*t4;
                const uint32_t * pb = sdv + (s_dvfld[16*(w + 4*mi2) + gid + 8].x & 0xFFFF) + 2*t4;
                const uint32_t sha = s_dvfld[16*(w + 4*mi2) + gid].x >> 16;
                const uint32_t shb = s_dvfld[16*(w + 4*mi2) + gid + 8].x >> 16;
                const uint32_t mka = (s_dvfld[16*(w + 4*mi2) + gid].x >> 24)*0x20002u;
                const uint32_t mkb = (s_dvfld[16*(w + 4*mi2) + gid + 8].x >> 24)*0x20002u;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int r = 16*ks;
                    const uint32_t af[4] = {
                        kvq_rows(*(const uint2 *) (pa + r),     *(const uint2 *) (pa + r + KVQ_LDR),     sha, mka, s_dvfld[16*(w + 4*mi2) + gid].y),
                        kvq_rows(*(const uint2 *) (pb + r),     *(const uint2 *) (pb + r + KVQ_LDR),     shb, mkb, s_dvfld[16*(w + 4*mi2) + gid + 8].y),
                        kvq_rows(*(const uint2 *) (pa + r + 8), *(const uint2 *) (pa + r + 8 + KVQ_LDR), sha, mka, s_dvfld[16*(w + 4*mi2) + gid].y),
                        kvq_rows(*(const uint2 *) (pb + r + 8), *(const uint2 *) (pb + r + 8 + KVQ_LDR), shb, mkb, s_dvfld[16*(w + 4*mi2) + gid + 8].y),
                    };
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        kvq_mma(o[mi2][j], af, bp[j][ks][0], bp[j][ks][1]);
                    }
                }
            }
        }
        store_mask(nxt);
    }
    cp_async_wait_all();

    if (SCORE && a.pmc) {
        kvq_write_mz<NT>(m_c, z_c, s_red, a.pmc + ((int64_t) g*a.n_cblk + blk)*NA + n0, a.pzc + ((int64_t) g*a.n_cblk + blk)*NA + n0, w, lane);
    }
    if (ATTN) {
        const int64_t ip = (int64_t) g*a.n_part + blk;
        kvq_write_mz<NT>(m_a, z_a, s_red, a.pm + ip*NA + n0, a.pz + ip*NA + n0, w, lane);
        float * po = a.po + (ip*NA + n0)*KVQ_D;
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
    }
#else
    GGML_UNUSED_VARS(a0, n0_launch, n_grp, c0);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// precise rows: resident slots or tail rows, one tile of KVQ_PROWS rows per block; grid (n_blocks, G)
// the N columns in N/NG groups of 4 warps, each group computes its NG columns as a block of NG columns would (the same sums);
// the groups share the K and V tiles (q8_0): K is fetched while q is staged, V while K . q is computed
template <int KVQ_D, int N, int NG, bool ATTN, bool MS>
static __global__ void __launch_bounds__(KVQ_NTHREADS*(N/NG)) kvq_precise(const kvq_args a0, const kvq_src src, const int part0) {
#ifdef AMPERE_MMA_AVAILABLE
    static_assert(N % NG == 0 && NG % 8 == 0 && KVQ_PROWS == KVQ_T, "bad column groups");
    constexpr int NT         = NG/8;
    constexpr int NTH        = KVQ_NTHREADS*(N/NG);
    constexpr int KVQ_LDT    = KVQ_D + 8;
    constexpr int KVQ_Q8_ROW = (KVQ_D/QK8_0)*sizeof(block_q8_0);
    constexpr int KVQ_MI     = KVQ_D/(16*KVQ_WARPS);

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

    const int r0 = bx*KVQ_PROWS;
    const int r1 = min(src.n_rows, r0 + KVQ_PROWS);

    // tail rows that are masked for every position (e.g. the free cells of a ring cache): an empty partial, no loads
    if (!src.res && a.mask) {
        bool live = false;
        for (int e = tid; e < (r1 - r0)*a.L; e += NTH) {
            const int64_t row = (a.mask_tail_only ? 0 : a.ncs) + r0 + e / a.L;
            live = live || __half2float(a.mask[row + (int64_t) (e % a.L)*a.mask_nb1]) != -INFINITY;
        }
        if (!__syncthreads_or(live)) {
            const int64_t ip = (int64_t) g*a.n_part + part0 + bx;
            if (tid < N) {
                a.pm[ip*N + tid] = -INFINITY;
                a.pz[ip*N + tid] = 0.0f;
            }
            return;
        }
    }

    extern __shared__ __align__(16) char kvq_smem[];
    half  * s_q    = (half *) kvq_smem;             // [N][LDT]
    half  * s_tile = s_q + N*KVQ_LDT;               // [T][LDT]
    half  * s_p    = s_tile + KVQ_T*KVQ_LDT;        // [N][LDP]
    float * s_red  = (float *) (s_p + N*KVQ_LDP);   // [WARPS][N]
    int   * s_row  = (int *) (s_red + KVQ_WARPS*N); // [T]
    char  * s_st   = (char *) (s_row + KVQ_T);      // [T][KVQ_Q8_ROW]

    const char * kbase = src.k + g*src.k_nb2 + a.s*src.k_nb3;
    const char * vbase = ATTN ? src.v + g*src.v_nb2 + a.s*src.v_nb3 : nullptr;

    // q8_0: the raw rows into s_st (async), after a wait and a barrier dequant_q8 writes them to s_tile as f16
    auto fetch_q8 = [&](const char * base, const int64_t nb1) {
        if constexpr (KVQ_Q8_ROW % 16 == 0) {
            constexpr int nseg = KVQ_Q8_ROW/16;
            for (int e = tid; e < KVQ_T*nseg; e += NTH) {
                const int r = e / nseg;
                const int i = e % nseg;
                if (r0 + r < r1) {
                    cp_async_cg_16<0>((unsigned int) __cvta_generic_to_shared(s_st + r*KVQ_Q8_ROW + 16*i), base + (int64_t) (r0 + r)*nb1 + 16*i);
                }
            }
        } else {
            constexpr int nseg = KVQ_Q8_ROW/8;
            for (int e = tid; e < KVQ_T*nseg; e += NTH) {
                const int r = e / nseg;
                const int i = e % nseg;
                if (r0 + r < r1) {
                    kvq_cp8(s_st + r*KVQ_Q8_ROW + 8*i, base + (int64_t) (r0 + r)*nb1 + 8*i);
                }
            }
        }
        kvq_commit_group();
    };
    auto dequant_q8 = [&]() {
        for (int e = tid; e < KVQ_T*(KVQ_D/QK8_0); e += NTH) {
            const int r = e / (KVQ_D/QK8_0);
            const int ib = e % (KVQ_D/QK8_0);
            half2 * dst = (half2 *) (s_tile + r*KVQ_LDT + QK8_0*ib);
            if (r0 + r < r1) {
                const char * blkp = s_st + r*KVQ_Q8_ROW + ib*sizeof(block_q8_0);
                const half   d  = *(const half *) blkp;
                const int8_t * qs = (const int8_t *) (blkp + sizeof(half));
#pragma unroll
                for (int i = 0; i < QK8_0/2; ++i) {
                    dst[i] = __hmul2(__halves2half2(__int2half_rn(qs[2*i]), __int2half_rn(qs[2*i + 1])), __half2half2(d));
                }
            } else {
#pragma unroll
                for (int i = 0; i < QK8_0/2; ++i) {
                    dst[i] = __float2half2_rn(0.0f);
                }
            }
        }
    };

    fetch_q8(kbase, src.k_nb1);

    if (tid < KVQ_T) {
        const int sr = r0 + tid;
        int row = -1;
        if (sr < r1) {
            if (src.res) {
                const int32_t idx = a.ridx[sr + g*a.ridx_nb1];
                row = idx >= 0 && idx < a.ncs ? idx : -1;
            } else {
                row = a.ncs + sr;
            }
        }
        s_row[tid] = row;
    }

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

    cp_async_wait_all();
    __syncthreads();
    dequant_q8();
    __syncthreads();
    // s_st is free again: V is fetched during K . q
    if constexpr (ATTN) {
        fetch_q8(vbase, src.v_nb1);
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

    const int la = 16*w + gid;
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
                const float mk = a.mask && (!a.mask_tail_only || !src.res)
                    ? KVQ_LOG2E*__half2float(a.mask[(a.mask_tail_only ? row - a.ncs : row) + (n / a.n_rep)*a.mask_nb1])
                    : 0.0f;
                x = s[j][e]*a.scale2 + mk;
            }
            s[j][e] = x;
        }
    }

    kvq_tile_max<NT, N>(s, s_red + n0, w, lane);
    __syncthreads();
    const bool rescale = kvq_tile_update<NT, N>(s, m, z, alpha, s_red + n0, lane);

    if (ATTN) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n = n0 + 8*j + 2*t4 + (e & 1);
                s_p[n*KVQ_LDP + la + (e < 2 ? 0 : 8)] = __float2half_rn(s[j][e]);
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
        // every group has read K from s_tile before V replaces it
        __syncthreads();
        cp_async_wait_all();
        __syncthreads();
        dequant_q8();
        __syncthreads();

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
    }

    const int64_t ip = (int64_t) g*a.n_part + part0 + bx;
    kvq_write_mz<NT, N>(m, z, s_red + n0, a.pm + ip*N + n0, a.pz + ip*N + n0, w, lane);
    if (ATTN) {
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
    }
#else
    GGML_UNUSED_VARS(a0, src, part0);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// q8_0 resident slots, several tiles of KVQ_T rows per block (rows_blk rows), online softmax over the tiles of the block
// (another summation order than one partial per tile); q8_0 only. The columns in N/NG groups of 4 warps as in kvq_precise.
// Pipeline with one staging buffer: V of tile t is fetched during K . q of tile t, K of tile t + 1 during P V of tile t
template <int KVQ_D, int N, int NG, bool ATTN, bool MS>
static __global__ void __launch_bounds__(KVQ_NTHREADS*(N/NG)) kvq_precise_m(const kvq_args a0, const kvq_src src, const int part0, const int rows_blk) {
#ifdef AMPERE_MMA_AVAILABLE
    static_assert(N % NG == 0 && NG % 8 == 0, "bad column groups");
    constexpr int NT         = NG/8;
    constexpr int NTH        = KVQ_NTHREADS*(N/NG);
    constexpr int KVQ_LDT    = KVQ_D + 8;
    constexpr int KVQ_Q8_ROW = (KVQ_D/QK8_0)*sizeof(block_q8_0);
    constexpr int KVQ_MI     = KVQ_D/(16*KVQ_WARPS);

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
    const int r1 = min(src.n_rows, r0 + rows_blk);

    extern __shared__ __align__(16) char kvq_smem[];
    half  * s_q    = (half *) kvq_smem;             // [N][LDT]
    half  * s_tile = s_q + N*KVQ_LDT;               // [T][LDT]
    half  * s_p    = s_tile + KVQ_T*KVQ_LDT;        // [N][LDP]
    float * s_red  = (float *) (s_p + N*KVQ_LDP);   // [WARPS][N]
    int   * s_row  = (int *) (s_red + KVQ_WARPS*N); // [T]
    char  * s_st   = (char *) (s_row + KVQ_T);      // [T][KVQ_Q8_ROW]

    const char * kbase = src.k + g*src.k_nb2 + a.s*src.k_nb3;
    const char * vbase = ATTN ? src.v + g*src.v_nb2 + a.s*src.v_nb3 : nullptr;

    auto fetch_q8 = [&](const char * base, const int64_t nb1, const int tr) {
        if constexpr (KVQ_Q8_ROW % 16 == 0) {
            constexpr int nseg = KVQ_Q8_ROW/16;
            for (int e = tid; e < KVQ_T*nseg; e += NTH) {
                const int r = e / nseg;
                const int i = e % nseg;
                if (tr + r < r1) {
                    cp_async_cg_16<0>((unsigned int) __cvta_generic_to_shared(s_st + r*KVQ_Q8_ROW + 16*i), base + (int64_t) (tr + r)*nb1 + 16*i);
                }
            }
        } else {
            constexpr int nseg = KVQ_Q8_ROW/8;
            for (int e = tid; e < KVQ_T*nseg; e += NTH) {
                const int r = e / nseg;
                const int i = e % nseg;
                if (tr + r < r1) {
                    kvq_cp8(s_st + r*KVQ_Q8_ROW + 8*i, base + (int64_t) (tr + r)*nb1 + 8*i);
                }
            }
        }
        kvq_commit_group();
    };
    auto dequant_q8 = [&](const int tr) {
        for (int e = tid; e < KVQ_T*(KVQ_D/QK8_0); e += NTH) {
            const int r = e / (KVQ_D/QK8_0);
            const int ib = e % (KVQ_D/QK8_0);
            half2 * dst = (half2 *) (s_tile + r*KVQ_LDT + QK8_0*ib);
            if (tr + r < r1) {
                const char * blkp = s_st + r*KVQ_Q8_ROW + ib*sizeof(block_q8_0);
                const half   d  = *(const half *) blkp;
                const int8_t * qs = (const int8_t *) (blkp + sizeof(half));
#pragma unroll
                for (int i = 0; i < QK8_0/2; ++i) {
                    dst[i] = __hmul2(__halves2half2(__int2half_rn(qs[2*i]), __int2half_rn(qs[2*i + 1])), __half2half2(d));
                }
            } else {
#pragma unroll
                for (int i = 0; i < QK8_0/2; ++i) {
                    dst[i] = __float2half2_rn(0.0f);
                }
            }
        }
    };

    fetch_q8(kbase, src.k_nb1, r0);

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
        // K of this tile is in s_st (fetched before the loop or during P V of the previous tile)
        cp_async_wait_all();
        __syncthreads();
        dequant_q8(tr);
        __syncthreads();
        if (ATTN) {
            fetch_q8(vbase, src.v_nb1, tr);
        }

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

        const int la = 16*w + gid;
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
                    const float mk = a.mask && (!a.mask_tail_only || !src.res)
                        ? KVQ_LOG2E*__half2float(a.mask[(a.mask_tail_only ? row - a.ncs : row) + (n / a.n_rep)*a.mask_nb1])
                        : 0.0f;
                    x = s[j][e]*a.scale2 + mk;
                }
                s[j][e] = x;
            }
        }

        kvq_tile_max<NT, N>(s, s_red + n0, w, lane);
        __syncthreads();
        const bool rescale = kvq_tile_update<NT, N>(s, m, z, alpha, s_red + n0, lane);

        if (ATTN) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int n = n0 + 8*j + 2*t4 + (e & 1);
                    s_p[n*KVQ_LDP + la + (e < 2 ? 0 : 8)] = __float2half_rn(s[j][e]);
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
            // K in s_tile is read by all groups before V replaces it
            cp_async_wait_all();
            __syncthreads();
            dequant_q8(tr);
            __syncthreads();
            // s_st is free: K of the next tile during P V
            if (tr + KVQ_T < r1) {
                fetch_q8(kbase, src.k_nb1, tr + KVQ_T);
            }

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
        } else if (tr + KVQ_T < r1) {
            __syncthreads();
            fetch_q8(kbase, src.k_nb1, tr + KVQ_T);
        }
        // s_tile, s_p and s_row are rewritten by the next tile
        __syncthreads();
    }

    const int64_t ip = (int64_t) g*a.n_part + part0 + bx;
    kvq_write_mz<NT, N>(m, z, s_red + n0, a.pm + ip*N + n0, a.pz + ip*N + n0, w, lane);
    if (ATTN) {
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
    }
#else
    GGML_UNUSED_VARS(a0, src, part0, rows_blk);
    NO_DEVICE_CODE;
#endif // AMPERE_MMA_AVAILABLE
}

// the columns in groups of 8, 4 warps each (RTX 5090, 8192 slots, test-kvq-attn): 52 us per call at 48 columns, 38 / 30 / 36 us
// at 24 / 12 / 6 columns, against 76 us at 24 and 48 us at 12 columns with one group
template <int KVQ_D, int N, bool ATTN, bool MS>
static void kvq_launch_precise(const kvq_args & a, const kvq_src & src, const int part0, const int n_blk, cudaStream_t stream) {
    if (n_blk == 0) {
        return;
    }
    kvq_set_smem<kvq_precise<KVQ_D, N, 8, ATTN, MS>>(kvq_precise_smem<KVQ_D>(N));
    kvq_precise<KVQ_D, N, 8, ATTN, MS><<<dim3(n_blk, a.G, a.S), KVQ_NTHREADS*(N/8), kvq_precise_smem<KVQ_D>(N), stream>>>(a, src, part0);
}

template <int KVQ_D, int NG, int NA, bool ATTN, bool SCORE, bool MS>
static void kvq_launch_coarse_n(const kvq_args & a, const int n0, const int n_grp, const int c0, const int n_chunk_launch, cudaStream_t stream) {
    // the same width the kernel's stage() fills: anchor K/V rows + loopres delta rows
    const int ld_st = (a.nrk + (a.loopres ? a.nwdk : 0) + (ATTN ? a.nrv + (a.loopres ? a.nwvd + 1 : 0) : 0))*KVQ_LDR;
    const size_t smem = kvq_coarse_smem<KVQ_D>(NG, ld_st, a.L, a.loopres);
    kvq_set_smem<kvq_coarse<KVQ_D, NG, NA, ATTN, SCORE, MS>>(smem);
    kvq_coarse<KVQ_D, NG, NA, ATTN, SCORE, MS><<<dim3(a.n_cbpc*n_grp, n_chunk_launch, a.G*a.S), KVQ_NTHREADS, smem, stream>>>(a, n0, n_grp, c0);
}

// column groups by measurement (RTX 5090, 100k rows, test-kvq-attn): at 48 columns the ATTN kernel spills (255 registers),
// 3 groups of 16 take half the time of one launch, the SCORE kernel is fastest with 2 groups of 24; at 32 columns SCORE with 2 of 16
template <int KVQ_D, int N, bool ATTN, bool SCORE, bool MS>
static void kvq_launch_coarse(const kvq_args & a, const int c0, const int n_chunk_launch, cudaStream_t stream) {
    if constexpr (N == 48 && ATTN) {
        kvq_launch_coarse_n<KVQ_D, 16, 48, ATTN, SCORE, MS>(a, 0, 3, c0, n_chunk_launch, stream);
    } else if constexpr (N == 48) {
        kvq_launch_coarse_n<KVQ_D, 24, 48, ATTN, SCORE, MS>(a, 0, 2, c0, n_chunk_launch, stream);
    } else if constexpr (N == 32 && !ATTN) {
        kvq_launch_coarse_n<KVQ_D, 16, 32, ATTN, SCORE, MS>(a, 0, 2, c0, n_chunk_launch, stream);
    } else {
        kvq_launch_coarse_n<KVQ_D, N, N, ATTN, SCORE, MS>(a, 0, 1, c0, n_chunk_launch, stream);
    }
}

// the precise rows run on a side stream, concurrently with the coarse rows
template <int KVQ_D, int N, bool MS>
static void kvq_launch(const kvq_args & a, const bool attn, const bool score, const bool topk, const int n_top, const int stripe_chunks,
        const kvq_src & src_res, const kvq_src & src_tail, ggml_cuda_pool & pool, float * dst_d, cudaStream_t stream, cudaStream_t side) {
    static cudaEvent_t ev_fork[GGML_CUDA_MAX_DEVICES] = { nullptr };
    static cudaEvent_t ev_join[GGML_CUDA_MAX_DEVICES] = { nullptr };
    const int id = ggml_cuda_get_device();
    if (!ev_fork[id]) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork[id], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join[id], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(ev_fork[id], stream));
    CUDA_CHECK(cudaStreamWaitEvent(side, ev_fork[id], 0));
    if (attn) {
        // q8_0 resident rows: 256 rows per block (RTX 5090, 8192 slots: 31 + 7 us of kvq_precise_m + kvq_final per call at 48 columns
        // against 51 + 17 us with one partial per 64 rows), another summation order than kvq_precise
        if (a.n_rblk > 0) {
            // gh #121b: a tile-carrying call with LLAMA_KVQ_SCAN_FORCE_MMA=1 swaps the resident scan
            // to the Ampere tile kernel (the #67 port's algorithm on the mma seam); identical
            // partial slots, everything else (tail, coarse, score) unchanged
            if (a.tk16 != nullptr && kvq_scan_force_mma_enabled()) {
                kvq_set_smem<kvq_resident_tile_mma<KVQ_D, N, 8, true, MS>>(kvq_tile_scan_smem<KVQ_D>(N));
                kvq_resident_tile_mma<KVQ_D, N, 8, true, MS><<<dim3(a.n_rblk, a.G, a.S), KVQ_NTHREADS*(N/8), kvq_tile_scan_smem<KVQ_D>(N), side>>>(
                        a, (const ggml_fp16_t *) a.tk16, (const ggml_fp16_t *) a.tv16, a.n_cblk, KVQ_RROWS);
            } else {
                kvq_set_smem<kvq_precise_m<KVQ_D, N, 8, true, MS>>(kvq_precise_smem<KVQ_D>(N));
                kvq_precise_m<KVQ_D, N, 8, true, MS><<<dim3(a.n_rblk, a.G, a.S), KVQ_NTHREADS*(N/8), kvq_precise_smem<KVQ_D>(N), side>>>(a, src_res, a.n_cblk, KVQ_RROWS);
            }
        }
        kvq_launch_precise<KVQ_D, N, true, MS>(a, src_tail, a.n_cblk + a.n_rblk, a.n_tblk, side);
    } else {
        kvq_launch_precise<KVQ_D, N, false, MS>(a, src_tail, a.n_cblk + a.n_rblk, a.n_tblk, side);
    }
    CUDA_CHECK(cudaEventRecord(ev_join[id], side));

    const bool striped = topk && a.n_chunk > stripe_chunks;
    if (a.n_chunk > 0) {
        kvq_launch_prep<KVQ_D, N, MS>(a, attn, stream);
        if (attn) {
            kvq_launch_coarse<KVQ_D, N, true, false, MS>(a, 0, a.n_chunk, stream);
        } else if (striped) {
            kvq_args a1 = a;
            a1.scp = nullptr;
            a1.scm = nullptr;
            kvq_launch_coarse<KVQ_D, N, false, true, MS>(a1, 0, a.n_chunk, stream);
        } else {
            kvq_launch_coarse<KVQ_D, N, false, true, MS>(a, 0, a.n_chunk, stream);
        }
    }

    if (attn) {
        kvq_launch_merge_combine<KVQ_D, N, MS>(a, stream);
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join[id], 0));

    if (attn) {
        kvq_launch_final<KVQ_D, true, false, MS>(a, stream);
    } else {
        kvq_launch_final<KVQ_D, false, true, MS>(a, stream);
    }

    if (score && !topk) {
        kvq_launch_score<KVQ_D, MS>(a, 0, a.n_coarse, false, stream);
    } else if (topk) {
        const int nrows_gl = a.G*a.L*a.S;
        int32_t * dst_ids  = (int32_t *) dst_d;
        float   * dst_vals = dst_d + (int64_t) nrows_gl*n_top;
        if (!striped) {
            ggml_cuda_pool_alloc<float> sc_a(pool, (size_t) nrows_gl*a.n_coarse);
            kvq_args a2 = a;
            a2.dst_score = sc_a.get();
            kvq_launch_score<KVQ_D, MS>(a2, 0, a.n_coarse, true, stream);
            ggml_cuda_top_k_f32(pool, sc_a.get(), dst_ids, a.n_coarse, nrows_gl, n_top, stream);
            kvq_launch_topk_gather_final(dst_ids, nullptr, sc_a.get(), dst_ids, dst_vals, a.n_coarse, n_top, nrows_gl, stream);
        } else {
            const int stripe_rows = std::min(a.n_coarse, stripe_chunks*a.n_crow);
            int n_cand_total = 0;
            for (int c0 = 0; c0 < a.n_chunk; c0 += stripe_chunks) {
                const int n_rows_st = std::min(stripe_chunks*a.n_crow, a.n_coarse - c0*a.n_crow);
                n_cand_total += std::min(n_top, n_rows_st);
            }
            ggml_cuda_pool_alloc<float>   sc_a(pool, (size_t) nrows_gl*stripe_rows);
            ggml_cuda_pool_alloc<int32_t> tmp_ids_a(pool, (size_t) nrows_gl*n_top);
            ggml_cuda_pool_alloc<int32_t> cand_ids_a(pool, (size_t) nrows_gl*n_cand_total);
            ggml_cuda_pool_alloc<float>   cand_vals_a(pool, (size_t) nrows_gl*n_cand_total);

            int cand_off = 0;
            for (int c0 = 0; c0 < a.n_chunk; c0 += stripe_chunks) {
                const int nc_st     = std::min(stripe_chunks, a.n_chunk - c0);
                const int r_base    = c0*a.n_crow;
                const int n_rows_st = std::min(nc_st*a.n_crow, a.n_coarse - r_base);
                const int k_st      = std::min(n_top, n_rows_st);

                kvq_args a2 = a;
                a2.pmc        = nullptr;
                a2.pzc        = nullptr;
                a2.scp_rows   = n_rows_st;
                a2.scm_cblk   = nc_st*a.n_cbpc;
                a2.score_rows = n_rows_st;
                a2.dst_score  = sc_a.get();

                kvq_launch_coarse<KVQ_D, N, false, true, MS>(a2, c0, nc_st, stream);
                kvq_launch_score<KVQ_D, MS>(a2, c0, n_rows_st, true, stream);
                ggml_cuda_top_k_f32(pool, sc_a.get(), tmp_ids_a.get(), n_rows_st, nrows_gl, k_st, stream);
                kvq_launch_topk_gather_stripe(tmp_ids_a.get(), sc_a.get(), cand_ids_a.get(), cand_vals_a.get(),
                        r_base, n_rows_st, k_st, cand_off, n_cand_total, nrows_gl, stream);
                cand_off += k_st;
            }
            ggml_cuda_top_k_f32(pool, cand_vals_a.get(), tmp_ids_a.get(), n_cand_total, nrows_gl, n_top, stream);
            kvq_launch_topk_gather_final(tmp_ids_a.get(), cand_ids_a.get(), cand_vals_a.get(), dst_ids, dst_vals, n_cand_total, n_top, nrows_gl, stream);
        }
    }
}

// the launch-seam policy of the shared op body (kvq_op_body in kvq-attn-launch.cuh, CA-29 item 3):
// instantiates the 02a mma launcher for the (KVQ_D, N, MS) case set.
struct kvq_launcher_mma {
    template <int KVQ_D, int N, bool MS>
    static void call(const kvq_args & a, const bool attn, const bool score, const bool topk, const int n_top, const int stripe_chunks,
            const kvq_src & src_res, const kvq_src & src_tail, ggml_cuda_pool & pool, float * dst_d, cudaStream_t stream, cudaStream_t side) {
        kvq_launch<KVQ_D, N, MS>(a, attn, score, topk, n_top, stripe_chunks, src_res, src_tail, pool, dst_d, stream, side);
    }
};

void ggml_cuda_op_kvq_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!kvq_attn_supported_cc(cc)) {
        // C3b audit: unreachable while supports_op gates (ggml-cuda.cu); a forced graph node lands
        // here, hand off to the sm_70 SIMT seam (aborts there unless 02b proved the device)
        ggml_cuda_op_kvq_attn_sm70(ctx, dst);
        return;
    }
    // C3b audit: unreachable when supports_op gated (kvq_attn_shape_ok bounds D to 128/256);
    // only a graph-forced node with an unsupported head dim can abort here
    switch (dst->src[0]->ne[0]) {
        case 128: kvq_op_body<128, kvq_launcher_mma>(ctx, dst); break;
        case 256: kvq_op_body<256, kvq_launcher_mma>(ctx, dst); break;
        default: GGML_ABORT("unsupported head dimension in kvq_attn");
    }
}

bool ggml_cuda_kvq_attn_supported(int device, const ggml_tensor * op) {
    // CA-29 item 2: cc gate AND shape gate (the cc arm in kvq-attn.cuh, the shape arm below -
    // kvq-coarse-sm70.cu's SIMT gate calls the same shape helper)
    return kvq_attn_supported_cc(ggml_cuda_info().devices[device].cc) && kvq_attn_shape_ok(op);
}

bool kvq_attn_shape_ok(const ggml_tensor * op) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * kc   = op->src[1];
    const ggml_tensor * vc   = op->src[2];
    const ggml_tensor * k    = op->src[5];
    const ggml_tensor * v    = op->src[6];
    const ggml_tensor * rkv  = op->src[7];

    const int64_t D = q->ne[0];
    const int64_t G = k ? k->ne[2] : (kc ? kc->ne[2] : 0);
    // 64 rows of mask per thread block of 128 threads: at most 8 positions
    if ((D != 128 && D != 256) || G == 0 || q->ne[2] > 8 || (q->ne[1]/G)*q->ne[2] > 48) {
        return false;
    }
    if (kc && (kc->ne[0] > 32 || kc->nb[1] % 4 != 0 || kc->nb[2] % 4 != 0 || kc->nb[3] % 4 != 0)) {
        return false;
    }
    if (vc && (vc->ne[0] > 33 || vc->nb[1] % 4 != 0 || vc->nb[2] % 4 != 0 || vc->nb[3] % 4 != 0)) {
        return false;
    }
    // the precise rows are q8_0 only
    for (const ggml_tensor * t : { k, v, rkv }) {
        if (t && t->type != GGML_TYPE_Q8_0) {
            return false;
        }
    }
    // precise rows are copied in 16 byte pieces (8 bytes for D=128)
    const size_t align = ((D/QK8_0)*sizeof(block_q8_0)) % 16 == 0 ? 16 : 8;
    for (const ggml_tensor * t : { k, v, rkv }) {
        if (t && (t->nb[1] % align != 0 || t->nb[2] % align != 0 || t->nb[3] % align != 0)) {
            return false;
        }
    }
    return true;
}
