// kvq sm_70 (Volta) SIMT coarse + precise kernels (plans/kvq leaf 02b)
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported from the JetBrains-Hardware/llama.cpp kvq-attn.cu snapshot (see kvq-attn.cu provenance).
// The three Ampere-only vendor kernels (kvq_coarse, kvq_precise, kvq_precise_m) need cp.async and
// ldmatrix (sm_80+); V100 (sm_70) has neither, so this file replaces them with SIMT versions per
// plans/kvq CA-14: synchronous staging through registers, f32 accumulation over the exact f16
// decode values, fixed summation orders. V accumulation stays in the dim domain and writes the
// vendor po[(ip*N + n)*(KVQ_D) + cc] layout, so the arch-neutral kvq_merge/kvq_combine/kvq_final
// of kvq-attn-launch.cuh consume SIMT partials unchanged.
//
// Determinism contract (vendor): every reduction is a fixed unrolled pattern, no atomics in the
// result path. The SIMT summation order differs from the Ampere mma order (CA-14 section 4: the
// binding constraints are run-to-run bitwise stability and NMSE 2e-5, not cross-arch equality).
//
// Staging deltas vs the vendor (CA-14 section 1): the ldmatrix pads are dropped (the coarse s_q is
// f32 [NG][D+2], the precise f16 tiles use LDT = D+2); the P tile keeps KVQ_LDP = T+8. The packed
// K/V word-major staging is byte-exact vendor: word i of row r at sk[(i+1)*KVQ_LDR + r],
// KVQ_LDR = 72; the leading word row (i = -1 of the one-bit-early decode) is never staged - the
// decode masks bit 0 away before OR-ing the f16 tag bits, so the untouched smem word never
// reaches a result bit (same argument as the vendor cp4 staging, which reads past row 0 too).
//
// The host body mirrors 02a's ggml_cuda_op_kvq_attn_d/kvq_launch (both static in kvq-attn.cu, not
// exposed; the serialization rule forbids editing 02a's files) with the launch seam swapped to the
// SIMT kernels. Merge adaptations needed in 02a's files are reported, not made.

#include "kvq-attn.cuh"        // the C6 per-cc capability gate
#include "kvq-attn-launch.cuh" // the 02a seam: kvq_args, decode + softmax helpers, arch-neutral kernels and launchers
#include "top-k.cuh"           // ggml_cuda_top_k_f32 (the SCORE_TOPK path, same as the 02a launcher)

#include <cstdlib>
#include <cstdio>

// the SIMT sm_70 kernels: no arch-specific instruction, Volta through Turing (sm_80+ runs the 02a
// mma kernels; the host dispatch picks the path with the same cc range as kvq_attn_simt_ready_cc).
// HIP (leaf 06): the same arch-neutral bodies compile for RDNA3/RDNA4 (wave32 lane math) and are
// the fallback/decline path of the mma kernels. The device code is always compiled (build-green);
// the HOST gate stays false until the F9 cells go green per gfx target on borg (C3b) - flip by
// defining GGML_HIP_KVQ_SIMT_PROVEN (one line, kvq_attn_simt_ready_cc below; CA-12 verified the
// staging/gather pattern this path uses on both archs).
#if defined(GGML_USE_HIP)
#if defined(RDNA3) || defined(RDNA4)
#define KVQ_SIMT_AVAILABLE 1
#else
#define KVQ_SIMT_AVAILABLE 0
#endif
#else
#define KVQ_SIMT_AVAILABLE (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ <= GGML_CUDA_CC_TURING)
#endif

// code + 0.5 of one component pair as f32 lanes (the SIMT twin of kvq_pair, same exact f16 values)
static __device__ __forceinline__ float2 kvq_pair_f32(const uint32_t lo, const uint32_t hi, const uint4 m) {
    const uint32_t h2 = kvq_pair(lo, hi, m);
    return __half22float2(*(const half2 *) &h2);
}

// code + 0.5 of one component in two rows as f32 lanes (the SIMT twin of kvq_rows)
static __device__ __forceinline__ float2 kvq_rows_f32(const uint2 lo, const uint2 hi, const uint32_t sh, const uint32_t mk, const uint32_t sub) {
    const uint32_t h2 = kvq_rows(lo, hi, sh, mk, sub);
    return __half22float2(*(const half2 *) &h2);
}

// exp2(x - mx) with the vendor guard (kvq_tile_update): a dead tile (mx = -INF) gives 0, never NaN
static __device__ __forceinline__ float kvq_exp2_to(const float x, const float mx) {
    return mx == -INFINITY ? 0.0f : kvq_exp2(x - mx);
}

// q8_0 dequant of one block to f16 (the vendor body verbatim: __int2half_rn of the q8 ints is
// exact and the f16 d multiply is the value the mma consumed, so the SIMT dot sees the same f16s)
static __device__ __forceinline__ void kvq_dequant_q8_f16(const char * blkp, half2 * dst) {
    const half     d  = *(const half *) blkp;
    const int8_t * qs = (const int8_t *) (blkp + sizeof(half));
#pragma unroll
    for (int i = 0; i < QK8_0/2; ++i) {
        dst[i] = __hmul2(__halves2half2(__int2half_rn(qs[2*i]), __int2half_rn(qs[2*i + 1])), __half2half2(d));
    }
}

// synchronous staging of a tile's packed rows into the word-major buffer (CA-14 pattern). The
// word-major destination makes consecutive rows of one word contiguous, the source makes
// consecutive words of one row contiguous, so no 8B access serves both: staging is per-word uint
// (the vendor cp4 shape without cp.async), e-major so a warp covers a row's words contiguously
// (one 128B global transaction per pass). Word-granular reads never cross a row boundary and
// never read past the last element; src is 4B-aligned (the supports_op gate, nb % 4 == 0).
static __device__ __forceinline__ void kvq_stage_words(uint32_t * sk, const char * src, const int64_t nb1, const int nr, const int NW, const int tid) {
    for (int e = tid; e < nr*NW; e += KVQ_NTHREADS) {
        const int r = e / NW;
        const int i = e - r*NW;
        sk[(i + 1)*KVQ_LDR + r] = *(const uint32_t *) (src + (int64_t) r*nb1 + 4*i);
    }
}

// stage one tile (K rows, and V rows for ATTN) of a packed-code chunk
template <bool ATTN>
static __device__ __forceinline__ void kvq_stage_tile(const kvq_args & a, const int tab, const int g, const int64_t tr0,
        uint32_t * sk, uint32_t * sv, const int nr, const int tid) {
    const char * ksrc = a.kc + (tr0 - (int64_t) (tab/a.G)*a.n_crow)*a.kc_nb1 + g*a.kc_nb2 + (int64_t) a.pt[tab/a.G]*a.kc_nb3;
    kvq_stage_words(sk, ksrc, a.kc_nb1, nr, a.nwk, tid);
    if constexpr (ATTN) {
        const char * vsrc = a.vc + (tr0 - (int64_t) (tab/a.G)*a.n_crow)*a.vc_nb1 + g*a.vc_nb2 + (int64_t) a.pt[tab/a.G]*a.vc_nb3;
        kvq_stage_words(sv, vsrc, a.vc_nb1, nr, a.no_vgain ? a.nwv : a.nwv + 1, tid);
    }
}

// SIMT coarse scan: one block of packed-code rows of one (chunk, kv head, stream), in column
// groups exactly like the vendor kvq_launch_coarse split: grid x = n_cbpc*n_grp, block x / n_grp
// takes the rows, x % n_grp the NG-column group (NG divides KVQ_NTHREADS, NA = a.N total columns).
//
// Work decomposition (CA-14 1.1 column groups; its lane-slice variant rejected - it needs all NA
// column partials per thread, far over the register budget): thread = one column nn of the group,
// the tile's rows split across its NT = KVQ_NTHREADS/NG sub-threads, the column's dims across the
// same NT threads (DPB = KVQ_D/NT dims each). Per tile:
//   L: my rows, rows ascending, component pairs ascending, exact f16 decode in f32 -> s_log
//   S: online softmax over the tile rows in the halves order (the fixed pair shape of
//      kvq_tile_update), run by all NT sub-threads with identical inputs and identical loop ->
//      identical bits, no cross-thread exchange; P = exp2(x - m)*vgain -> s_p by the row's owner
//   V: my DPB dims, rows ascending in pairs, the kvq_rows decode (one component, two rows)
// Epilogue: pm/pz/pmc/pzc by sub 0 of the column, po in the vendor (ip*NA + n)*KVQ_D + cc.
template <int KVQ_D, int NG, int NA, bool ATTN, bool SCORE, bool MS>
static __global__ void __launch_bounds__(KVQ_NTHREADS) kvq_coarse_simt(const kvq_args a0, const int n0_launch, const int n_grp, const int c0) {
#if KVQ_SIMT_AVAILABLE
    constexpr int NT  = KVQ_NTHREADS/NG;  // sub-threads per column
    constexpr int DPB = KVQ_D/NT;         // dims per thread of phase V
    static_assert(NA % NG == 0 && KVQ_NTHREADS % NG == 0 && NT*DPB == KVQ_D, "bad coarse column group");
    constexpr int KVQ_LDT_S = KVQ_D + 2;  // floats per row of s_q (the odd stride spreads the float2 banks)

    const int bx        = blockIdx.x / n_grp;
    const int n0        = n0_launch + (blockIdx.x % n_grp)*NG;
    const int t_local   = blockIdx.y;
    const int t         = c0 + t_local;
    kvq_args a_v;
    const kvq_args & a  = kvq_view<KVQ_D, MS>(a0, blockIdx.z / a0.G, a_v);
    const int g         = MS ? blockIdx.z % a0.G : blockIdx.z;
    if (MS && (t >= a.nck || bx >= a.cbpc)) {
        return;
    }
    const int tid       = threadIdx.x;
    const int tab       = t*a.G + g;
    const int blk       = t*a.cbpc + bx;
    const int blk_local = t_local*a.cbpc + bx;
    const int64_t r_base = (int64_t) c0*a.n_crow;

    const int64_t c1 = min((int64_t) a.ncs, (int64_t) (t + 1)*a.n_crow);
    const int64_t r0 = (int64_t) t*a.n_crow + (int64_t) bx*a.rows;
    const int64_t r1 = min(c1, r0 + a.rows);

    const int ld_st = (a.nrk + (ATTN ? a.nrv : 0))*KVQ_LDR; // words per staging buffer

    extern __shared__ __align__(16) char kvq_smem[];
    float    * s_q    = (float *) kvq_smem;                       // [NG][KVQ_LDT_S] rounded qt as f32
    half     * s_p    = (half *) (s_q + NG*KVQ_LDT_S);            // [NG][KVQ_LDP] (ATTN)
    float    * s_log  = (float *) (s_p + (ATTN ? NG*KVQ_LDP : 0)); // [T][NG] logits of the tile
    uint4    * s_kp   = (uint4 *) (s_log + KVQ_T*NG);             // [D/2]
    uint32_t * s_st   = (uint32_t *) (s_kp + KVQ_D/2);            // [NBUF][ld_st]
    half     * s_mask = (half *) (s_st + KVQ_NBUF*ld_st);         // [NBUF][L][T]

    // zero-fill the whole staging area once per block (the vendor cp.async zfill semantics): the
    // one-bit-early decode reads the leading word row (bit 31, masked) and, when a field ends at
    // the last staged bit of a row, the word row past the staged range - both would otherwise be
    // uninitialized smem (CA-14 determinism: every result bit is a fixed function of the inputs)
    for (int e = tid; e < KVQ_NBUF*ld_st; e += KVQ_NTHREADS) {
        s_st[e] = 0;
    }

    const int nn   = tid % NG; // column within the group
    const int sub  = tid / NG; // sub-thread of the column (its row slice / dim slice)
    const int n    = n0 + nn;  // global column of the call

    const int nwv_load = a.no_vgain ? a.nwv : a.nwv + 1;

    auto sk_of = [&](const int buf) { return s_st + buf*ld_st; };
    auto sv_of = [&](const int buf) { return sk_of(buf) + a.nrk*KVQ_LDR; };

    if (r0 < r1) {
        const int nr = (int) min((int64_t) KVQ_T, r1 - r0);
        kvq_stage_tile<ATTN>(a, tab, g, r0, sk_of(0), sv_of(0), nr, tid);
    }

    // mask values of a tile, [L][T], loaded one tile ahead into registers (the vendor mpre scheme)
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
    load_mask(r0);
    store_mask(0);

    // qt of my column rounded to f16 (the vendor site :757) and held as f32 for the dots
    const float qs = kvq_qscale<KVQ_D>(a.kmax + (int64_t) tab*(KVQ_D/WARP_SIZE)*NA + n, NA);
    {
        const float2 * qg = ((const float2 *) a.qtf) + ((int64_t) tab*NA + n)*(KVQ_D/2);
        for (int i = sub; i < KVQ_D/2; i += NT) {
            const float2 qt = qg[i];
            const half2  hr = __floats2half2_rn(qt.x*qs, qt.y*qs);
            const half * hh = (const half *) &hr;
            *(float2 *) (s_q + nn*KVQ_LDT_S + 2*i) = make_float2(__half2float(hh[0]), __half2float(hh[1]));
        }
    }
    if (tid < KVQ_D/2) {
        s_kp[tid] = a.kpair[tab*(KVQ_D/2) + tid];
    }
    __syncthreads(); // s_q, s_kp, staging buffer 0, mask buffer 0 visible

    const int ln     = n < a.cols ? n / a.n_rep : -1;
    const float kinv = a.scale2/qs;
    const float kmu  = a.scale2*a.kmu[tab*NA + n];
    const int nst_k  = a.nst[tab*2 + 0];
    const int nst_v  = a.nst[tab*2 + 1];

    // the phase-V decode fields of my dims (vfld: word*LDR | shift << 16 | bits << 24, sub half2)
    uint2 vf[DPB];
    if (ATTN) {
        for (int c = 0; c < DPB; ++c) {
            vf[c] = a.vfld[tab*KVQ_D + sub*DPB + c];
        }
    }

    float m = -INFINITY, z = 0.0f;   // ATTN online state of my column
    float mc = -INFINITY, zc = 0.0f; // SCORE online state
    float acc[DPB];
#pragma unroll
    for (int c = 0; c < DPB; ++c) {
        acc[c] = 0.0f;
    }

    int it = 0;
    for (int64_t tr = r0; tr < r1; tr += KVQ_T, ++it) {
        const int buf = it % KVQ_NBUF;
        const int nxt = (it + 1) % KVQ_NBUF;
        const int nr  = (int) min((int64_t) KVQ_T, r1 - tr);

        // the previous iteration staged this buffer's rows and mask at its tail: publish them
        // (iteration 0 was published by the barrier above)
        if (it > 0) {
            __syncthreads();
        }

        const uint32_t * sk = sk_of(buf);
        const uint32_t * sv = sv_of(buf);
        const half     * sm = s_mask + buf*a.L*KVQ_T;

        // phase L: my rows, ascending; two components per k step, the pair decode exact in f32
        for (int rr = sub; rr < nr; rr += NT) {
            float dot = 0.0f;
#pragma unroll 4
            for (int i = 0; i < KVQ_D/2; ++i) {
                if (2*i >= nst_k) {
                    break;
                }
                const uint4 kp = s_kp[i];
                const uint32_t * pa = sk + kp.x + rr;
                const float2 c = kvq_pair_f32(pa[0], pa[KVQ_LDR], kp);
                const float2 q2 = *(const float2 *) (s_q + nn*KVQ_LDT_S + 2*i);
                dot += c.x*q2.x + c.y*q2.y;
            }
            float x = -INFINITY;
            if (ln >= 0) {
                x = dot*kinv + kmu + KVQ_LOG2E*__half2float(sm[ln*KVQ_T + rr]);
                if (ATTN && a.cap > 0 && ((a.resmap[g*a.nres_words + (tr + rr)/32] >> ((tr + rr) % 32)) & 1)) {
                    x = -INFINITY; // resident rows are scored by the precise kernels
                }
            }
            s_log[(int64_t) rr*NG + nn] = x;
        }
        __syncthreads(); // the tile's logits visible to all sub-threads of the column

        // phase S: online softmax over the tile rows in the halves order (pairs left to right,
        // the fixed shape of kvq_tile_update). The running max folds in the prior state first
        // (vendor: mx = max(m, tile rows)), so alpha = exp2(m - mx) <= 1 never overflows.
        float alpha = 1.0f;
        if (ATTN) {
            float mx = m;
            for (int rr = 0; rr < nr; rr += 2) {
                mx = fmaxf(mx, fmaxf(s_log[(int64_t) rr*NG + nn],
                                     rr + 1 < nr ? s_log[(int64_t) (rr + 1)*NG + nn] : -INFINITY));
            }
            alpha = mx == m ? 1.0f : kvq_exp2(m - mx);
            m = mx;
            float zs = 0.0f;
            for (int rr = 0; rr < nr; rr += 2) {
                zs += kvq_exp2_to(s_log[(int64_t) rr*NG + nn], mx)
                    + (rr + 1 < nr ? kvq_exp2_to(s_log[(int64_t) (rr + 1)*NG + nn], mx) : 0.0f);
            }
            z = z*alpha + zs;
            // P weights of my rows into s_p, vgain folded (the vendor store site :928)
            for (int rr = sub; rr < nr; rr += NT) {
                const float p  = kvq_exp2_to(s_log[(int64_t) rr*NG + nn], mx);
                const float ga = a.no_vgain ? 1.0f : __half2float(__ushort_as_half((unsigned short) (sv[nwv_load*KVQ_LDR + rr] & 0xFFFF)));
                s_p[nn*KVQ_LDP + rr] = __float2half_rn(p*ga);
            }
        }
        if (SCORE) {
            float mxs = mc;
            for (int rr = 0; rr < nr; rr += 2) {
                mxs = fmaxf(mxs, fmaxf(s_log[(int64_t) rr*NG + nn],
                                       rr + 1 < nr ? s_log[(int64_t) (rr + 1)*NG + nn] : -INFINITY));
            }
            const float al = mxs == mc ? 1.0f : kvq_exp2(mc - mxs);
            mc = mxs;
            float zs = 0.0f;
            for (int rr = 0; rr < nr; rr += 2) {
                zs += kvq_exp2_to(s_log[(int64_t) rr*NG + nn], mxs)
                    + (rr + 1 < nr ? kvq_exp2_to(s_log[(int64_t) (rr + 1)*NG + nn], mxs) : 0.0f);
            }
            zc = zc*al + zs;
        }

        // score outputs: WEIGHTS exp2(logit - mc) into scp (the vendor telescoping: kvq_score
        // multiplies by exp2(scm - mx_final), so scp must carry the per-tile-max-subtracted
        // weight), one writer per (row, column) slot, the running max by sub 0
        if (SCORE && a.scp && ln >= 0) {
            for (int rr = sub; rr < nr; rr += NT) {
                const int64_t ra = tr + rr;
                if (ra - r_base < a.scp_rows) {
                    a.scp[((int64_t) g*a.scp_rows + (ra - r_base))*NA + n] = __float2half_rn(kvq_exp2_to(s_log[(int64_t) rr*NG + nn], mc));
                }
            }
            if (sub == 0) {
                const int tile = blk_local*a.tiles + it;
                a.scm[((int64_t) g*a.scm_cblk*a.n_tiles_blk + tile)*a.cols + n] = mc;
            }
        }

        // stage the next tile into the other buffer (its previous content was read last iteration)
        if (tr + KVQ_T < r1) {
            const int nrn = (int) min((int64_t) KVQ_T, r1 - (tr + KVQ_T));
            kvq_stage_tile<ATTN>(a, tab, g, tr + KVQ_T, sk_of(nxt), sv_of(nxt), nrn, tid);
        }
        load_mask(tr + KVQ_T);

        // phase V: my dims of the column, rows ascending in pairs (the gain already folded in s_p)
        if (ATTN) {
            __syncthreads(); // my column's s_p rows written by all its sub-threads
            if (alpha != 1.0f) {
#pragma unroll
                for (int c = 0; c < DPB; ++c) {
                    acc[c] *= alpha;
                }
            }
            if (sub*DPB < nst_v) {
                const half * pcol = s_p + nn*KVQ_LDP;
#pragma unroll 1
                for (int rr = 0; rr + 1 < nr; rr += 2) {
                    const float2 p2 = __half22float2(*(const half2 *) (pcol + rr));
#pragma unroll 2
                    for (int c = 0; c < DPB; ++c) {
                        if (sub*DPB + c < nst_v) {
                            const uint32_t * pa = sv + (vf[c].x & 0xFFFF) + rr;
                            const uint2 lo = make_uint2(pa[0], pa[1]);
                            const uint2 hi = make_uint2(pa[KVQ_LDR], pa[KVQ_LDR + 1]);
                            const float2 v2 = kvq_rows_f32(lo, hi, vf[c].x >> 16, (vf[c].x >> 24)*0x20002u, vf[c].y);
                            acc[c] += p2.x*v2.x + p2.y*v2.y;
                        }
                    }
                }
                if (nr & 1) {
                    const int rr = nr - 1;
                    const float p = __half2float(pcol[rr]);
#pragma unroll 2
                    for (int c = 0; c < DPB; ++c) {
                        if (p != 0.0f && sub*DPB + c < nst_v) {
                            const uint32_t * pa = sv + (vf[c].x & 0xFFFF) + rr;
                            const uint32_t x = kvq_funnelshift_r(pa[0], pa[KVQ_LDR], vf[c].x >> 16);
                            const uint32_t y = ((x & ((vf[c].x >> 24)*0x2u)) | 0x6001u); // lane 0 only (row rr)
                            const uint32_t h = kvq_to_half2(y, vf[c].y & 0xFFFFu);
                            acc[c] += p*__half2float(*(const half *) &h);
                        }
                    }
                }
            }
        }
        store_mask(nxt);
    }

    // epilogue: one (m, z) per (block, column), the dim-domain partials of my dim slice
    if (SCORE && a.pmc && sub == 0) {
        a.pmc[((int64_t) g*a.n_cblk + blk)*NA + n] = mc;
        a.pzc[((int64_t) g*a.n_cblk + blk)*NA + n] = zc;
    }
    if (ATTN) {
        const int64_t ip = (int64_t) g*a.n_part + blk;
        if (sub == 0) {
            a.pm[ip*NA + n] = m;
            a.pz[ip*NA + n] = z;
        }
        float * po = a.po + (ip*NA + n)*KVQ_D + sub*DPB;
#pragma unroll
        for (int c = 0; c < DPB; ++c) {
            po[c] = acc[c];
        }
    }
#else
    GGML_UNUSED_VARS(a0, n0_launch, n_grp, c0);
    NO_DEVICE_CODE;
#endif
}

// SIMT precise scan: q8_0 rows of one block - KVQ_PROWS rows (the kvq_precise shape: tail rows,
// one partial per 64 rows) or KVQ_RROWS rows (the kvq_precise_m shape: resident slots, one online
// pass across the block's tiles - a deliberately different summation order, CA-14 1.3). Both
// partial shapes index (g, part0 + bx, n, cc) exactly as the vendor, so kvq_final merges them.
//
// Thread layout: NTH_P threads (sized so each thread owns <= 16 phase-V accumulator registers,
// CA-14 R1). L: (row, column) cells strided; S: thread n < N runs the halves-order max / pair-sum
// over the tile rows (one online pass per block, s_al carries the alpha to the V threads); the
// P column is written by the same thread (sole writer of s_p[n]); V: (column, dim) cells strided,
// rows ascending, one partial rescale per tile via s_al.
template <int KVQ_D, int N, int NTH_P, bool ATTN, bool RES, bool MS>
static __global__ void __launch_bounds__(NTH_P) kvq_precise_simt(const kvq_args a0, const kvq_src src, const int part0, const int rows_blk) {
#if KVQ_SIMT_AVAILABLE
    constexpr int KVQ_LDT_P  = KVQ_D + 2; // halfes per f16 tile row (the SIMT bank-spread pad)
    constexpr int KVQ_Q8_ROW = (KVQ_D/QK8_0)*sizeof(block_q8_0);
    constexpr int NCELL      = N*KVQ_D;   // phase-V output cells
    constexpr int MAXACC     = (NCELL + NTH_P - 1)/NTH_P; // per-thread V accumulators (<= 16)
    static_assert(N <= NTH_P && MAXACC <= 16, "bad precise thread count");

    const int bx   = blockIdx.x;
    const int g    = blockIdx.y;
    kvq_args a_v;
    const kvq_args & a = kvq_view<KVQ_D, MS>(a0, blockIdx.z, a_v);
    const int tid  = threadIdx.x;

    const int r0 = bx*rows_blk;
    const int r1 = min(src.n_rows, r0 + rows_blk);

    // tail rows masked for every position: an empty partial, no loads (the vendor early-out)
    if (!RES && a.mask && r0 < r1) {
        bool live = false;
        for (int e = tid; e < (r1 - r0)*a.L; e += NTH_P) {
            const int64_t row = (a.mask_tail_only ? 0 : a.ncs) + r0 + e / a.L;
            live = live || __half2float(a.mask[row + (int64_t) (e % a.L)*a.mask_nb1]) != -INFINITY;
        }
        if (!__syncthreads_or(live)) { // HIP: proven in the fork (mmf.cuh:165 compiles under AMD_WMMA_AVAILABLE, CA-12 smoke)
            const int64_t ip = (int64_t) g*a.n_part + part0 + bx;
            if (tid < N) {
                a.pm[ip*N + tid] = -INFINITY;
                a.pz[ip*N + tid] = 0.0f;
            }
            return;
        }
    }

    extern __shared__ __align__(16) char kvq_smem[];
    half  * s_q    = (half *) kvq_smem;                // [N][KVQ_LDT_P]
    half  * s_tile = s_q + N*KVQ_LDT_P;                // [T][KVQ_LDT_P] f16 (K, then V)
    half  * s_p    = s_tile + KVQ_T*KVQ_LDT_P;         // [N][KVQ_LDP]
    float * s_log  = (float *) (s_p + N*KVQ_LDP);      // [T][N]
    float * s_al   = (float *) (s_log + KVQ_T*N);      // [N] rescale alpha of the tile
    int   * s_row  = (int *) (s_al + N);               // [T] logical row of each tile row
    char  * s_st   = (char *) ((((uintptr_t) (s_row + KVQ_T)) + 7) & ~(uintptr_t) 7); // [T][KVQ_Q8_ROW] raw q8_0 staging (8B: uint2)

    const char * kbase = src.k + g*src.k_nb2 + a.s*src.k_nb3;
    const char * vbase = ATTN ? src.v + g*src.v_nb2 + a.s*src.v_nb3 : nullptr;

    // synchronous staging of the tile's raw q8_0 rows (uint2 through registers, CA-14 pattern;
    // the supports_op gate bounds the strides by 8; the row size 136/272 is a multiple of 8)
    auto fetch_q8 = [&](const char * base, const int64_t nb1, const int tr) {
        const int nr   = min(KVQ_T, r1 - tr);
        const int nseg = KVQ_Q8_ROW/8;
        for (int e = tid; e < nr*nseg; e += NTH_P) {
            const int r = e / nseg;
            const int i = e - r*nseg;
            *(uint2 *) (s_st + r*KVQ_Q8_ROW + 8*i) = *(const uint2 *) (base + (int64_t) (tr + r)*nb1 + 8*i);
        }
    };
    auto dequant_q8 = [&](const int tr) {
        const int nr = min(KVQ_T, r1 - tr);
        for (int e = tid; e < KVQ_T*(KVQ_D/QK8_0); e += NTH_P) {
            const int r  = e / (KVQ_D/QK8_0);
            const int ib = e - r*(KVQ_D/QK8_0);
            half2 * dst = (half2 *) (s_tile + r*KVQ_LDT_P + QK8_0*ib);
            if (r < nr) {
                kvq_dequant_q8_f16(s_st + r*KVQ_Q8_ROW + ib*sizeof(block_q8_0), dst);
            } else {
#pragma unroll
                for (int i = 0; i < QK8_0/2; ++i) {
                    dst[i] = __float2half2_rn(0.0f);
                }
            }
        }
    };

    // q of all columns, rounded to f16 (the vendor store), staged once before the tile loop
    for (int e = tid; e < N*KVQ_D; e += NTH_P) {
        const int n = e / KVQ_D;
        const int i = e - n*KVQ_D;
        float qv = 0.0f;
        if (n < a.cols) {
            const int h = g*a.n_rep + n % a.n_rep;
            qv = a.q[i + h*a.q_nb1 + (n / a.n_rep)*a.q_nb2];
        }
        s_q[n*KVQ_LDT_P + i] = __float2half_rn(qv);
    }

    float m = -INFINITY, z = 0.0f;   // the online state of my column (thread n, written by n < N)
    float acc[MAXACC];
#pragma unroll
    for (int k = 0; k < MAXACC; ++k) {
        acc[k] = 0.0f;
    }

    fetch_q8(kbase, src.k_nb1, r0);

    for (int tr = r0; tr < r1; tr += KVQ_T) {
        const int nr = min(KVQ_T, r1 - tr);
        __syncthreads(); // everything of the previous iteration done; the staged K tile published
        if (tid < KVQ_T) {
            const int sr = tr + tid;
            int row = -1;
            if (sr < r1) {
                if (RES) {
                    const int32_t idx = a.ridx[sr + g*a.ridx_nb1];
                    row = idx >= 0 && idx < a.ncs ? idx : -1;
                } else {
                    row = a.ncs + sr;
                }
            }
            s_row[tid] = row;
        }
        dequant_q8(tr); // K: s_st -> s_tile
        __syncthreads(); // s_tile (K) + s_row visible

        // phase L: my cells of the tile (row-major cell order, one writer per s_log slot)
        for (int e = tid; e < nr*N; e += NTH_P) {
            const int rr  = e / N;
            const int n   = e - rr*N;
            const int row = s_row[rr];
            float x = -INFINITY;
            if (row >= 0 && n < a.cols) {
                float dot = 0.0f;
                const half2 * kp = (const half2 *) (s_tile + rr*KVQ_LDT_P);
                const half2 * qp = (const half2 *) (s_q + n*KVQ_LDT_P);
#pragma unroll 4
                for (int i = 0; i < KVQ_D/2; ++i) {
                    const float2 k2 = __half22float2(kp[i]);
                    const float2 q2 = __half22float2(qp[i]);
                    dot += k2.x*q2.x + k2.y*q2.y;
                }
                const float mk = a.mask && (!a.mask_tail_only || !RES)
                    ? KVQ_LOG2E*__half2float(a.mask[(a.mask_tail_only ? row - a.ncs : row) + (n / a.n_rep)*a.mask_nb1])
                    : 0.0f;
                x = dot*a.scale2 + mk;
            }
            s_log[e] = x;
        }
        __syncthreads(); // the tile's logits visible, K's s_tile reads done

        // phase S: thread n runs the halves-order max / pair-sum over the rows and writes P;
        // one online pass per rows_blk block (precise vs precise_m = the rows_blk parameter)
        if (tid < N) {
            const int n = tid;
            float mx = m;
            for (int rr = 0; rr < nr; rr += 2) {
                mx = fmaxf(mx, fmaxf(s_log[(int64_t) rr*N + n],
                                     rr + 1 < nr ? s_log[(int64_t) (rr + 1)*N + n] : -INFINITY));
            }
            const float alpha = mx == m ? 1.0f : kvq_exp2(m - mx);
            m = mx;
            float zs = 0.0f;
            for (int rr = 0; rr < nr; rr += 2) {
                zs += kvq_exp2_to(s_log[(int64_t) rr*N + n], mx)
                    + (rr + 1 < nr ? kvq_exp2_to(s_log[(int64_t) (rr + 1)*N + n], mx) : 0.0f);
            }
            z = z*alpha + zs;
            if (ATTN) {
                for (int rr = 0; rr < nr; ++rr) {
                    s_p[n*KVQ_LDP + rr] = __float2half_rn(kvq_exp2_to(s_log[(int64_t) rr*N + n], mx));
                }
                s_al[n] = alpha;
            }
        }

        if (ATTN) {
            fetch_q8(vbase, src.v_nb1, tr);  // V into s_st (K's dequant reads finished at the barrier)
            __syncthreads(); // V staged; P written; K's s_tile reads done
            dequant_q8(tr); // V: s_st -> s_tile (overwrites K)
            __syncthreads(); // V tile + s_p + s_al visible
            // phase V: my (column, dim) cells, rows ascending (dim domain, no frag plumbing)
            for (int e = tid; e < NCELL; e += NTH_P) {
                const int n  = e / KVQ_D;
                const int cc = e - n*KVQ_D;
                const int k  = e / NTH_P;
                const half * pcol = s_p + n*KVQ_LDP;
                if (s_al[n] != 1.0f) {
                    acc[k] *= s_al[n];
                }
                const half * vp = s_tile + cc;
                for (int rr = 0; rr < nr; ++rr) {
                    acc[k] += __half2float(pcol[rr])*__half2float(vp[(int64_t) rr*KVQ_LDT_P]);
                }
            }
            // s_st is free again (every thread passed the dequant barrier): stage K of the next tile
            if (tr + KVQ_T < r1) {
                fetch_q8(kbase, src.k_nb1, tr + KVQ_T);
            }
        } else if (tr + KVQ_T < r1) {
            fetch_q8(kbase, src.k_nb1, tr + KVQ_T);
        }
    }

    // epilogue: (m, z) by the column owner thread, po in the vendor (ip*N + n)*KVQ_D + cc layout
    const int64_t ip = (int64_t) g*a.n_part + part0 + bx;
    if (tid < N) {
        a.pm[ip*N + tid] = m;
        a.pz[ip*N + tid] = z;
    }
    if (ATTN) {
        for (int e = tid; e < NCELL; e += NTH_P) {
            const int n  = e / KVQ_D;
            const int cc = e - n*KVQ_D;
            a.po[(ip*N + n)*KVQ_D + cc] = acc[e/NTH_P];
        }
    }
#else
    GGML_UNUSED_VARS(a0, src, part0, rows_blk);
    NO_DEVICE_CODE;
#endif
}

// -------------------------------------------------------------------------------------------------
// host side: smem sizes, the SIMT launchers, the op body (mirror of 02a's, launch seam swapped)

template <int KVQ_D, int NG>
static size_t kvq_coarse_simt_smem(const kvq_args & a, const bool attn) {
    const int ld_st = (a.nrk + (attn ? a.nrv : 0))*KVQ_LDR;
    return (size_t) NG*(KVQ_D + 2)*sizeof(float) + (attn ? (size_t) NG*KVQ_LDP*sizeof(half) : 0)
        + (size_t) KVQ_T*NG*sizeof(float) + KVQ_D/2*sizeof(uint4)
        + (size_t) KVQ_NBUF*ld_st*sizeof(uint32_t) + (size_t) KVQ_NBUF*a.L*KVQ_T*sizeof(half);
}

template <int KVQ_D, int N>
static size_t kvq_precise_simt_smem() {
    constexpr int KVQ_LDT_P  = KVQ_D + 2;
    constexpr int KVQ_Q8_ROW = (KVQ_D/QK8_0)*sizeof(block_q8_0);
    return N*KVQ_LDT_P*sizeof(half) + KVQ_T*KVQ_LDT_P*sizeof(half) + N*KVQ_LDP*sizeof(half)
        + (size_t) KVQ_T*N*sizeof(float) + N*sizeof(float) + KVQ_T*sizeof(int) + 8 + (size_t) KVQ_T*KVQ_Q8_ROW; // +8: s_st 8B rounding
}

// precise threads: one V cell <= 16 per thread (CA-14 R1 register budget), capped at the 1024
// thread-block maximum (D=128 N=48 lands at 24 accumulators/thread, V100 has no such shape: the
// 48-column calls are D=256 with N=8 -> 128 threads)
template <int KVQ_D, int N>
static constexpr int kvq_precise_simt_threads() {
    constexpr int NCELL = N*KVQ_D;
    return NCELL/16 < 128 ? 128 : (NCELL/16 > 1024 ? 1024 : NCELL/16);
}

// coarse launch with the vendor-style column group split; the group widths are divisors of
// KVQ_NTHREADS (the SIMT sub-thread layout), narrowed vs the vendor by register pressure (CA-14
// R1): D=128 uses groups of 16 where N allows, D=256 groups of 8 (16 would put DPB=32 acc regs).
template <int KVQ_D, int N, bool ATTN, bool SCORE, bool MS>
static void kvq_launch_coarse_simt(const kvq_args & a, const int c0, const int n_chunk_launch, cudaStream_t stream) {
    if constexpr (N == 8) {
        kvq_set_smem<kvq_coarse_simt<KVQ_D, 8, N, ATTN, SCORE, MS>>();
        kvq_coarse_simt<KVQ_D, 8, N, ATTN, SCORE, MS><<<dim3(a.n_cbpc, n_chunk_launch, a.G*a.S), KVQ_NTHREADS,
                kvq_coarse_simt_smem<KVQ_D, 8>(a, ATTN), stream>>>(a, 0, 1, c0);
    } else if constexpr (KVQ_D == 128 && N % 16 == 0) {
        kvq_set_smem<kvq_coarse_simt<KVQ_D, 16, N, ATTN, SCORE, MS>>();
        kvq_coarse_simt<KVQ_D, 16, N, ATTN, SCORE, MS><<<dim3(a.n_cbpc*(N/16), n_chunk_launch, a.G*a.S), KVQ_NTHREADS,
                kvq_coarse_simt_smem<KVQ_D, 16>(a, ATTN), stream>>>(a, 0, N/16, c0);
    } else {
        kvq_set_smem<kvq_coarse_simt<KVQ_D, 8, N, ATTN, SCORE, MS>>();
        kvq_coarse_simt<KVQ_D, 8, N, ATTN, SCORE, MS><<<dim3(a.n_cbpc*(N/8), n_chunk_launch, a.G*a.S), KVQ_NTHREADS,
                kvq_coarse_simt_smem<KVQ_D, 8>(a, ATTN), stream>>>(a, 0, N/8, c0);
    }
}

template <int KVQ_D, int N, bool ATTN, bool RES, bool MS>
static void kvq_launch_precise_simt(const kvq_args & a, const kvq_src & src, const int part0, const int n_blk, const int rows_blk, cudaStream_t stream) {
    if (n_blk == 0) {
        return;
    }
    constexpr int NTH_P = kvq_precise_simt_threads<KVQ_D, N>();
    kvq_set_smem<kvq_precise_simt<KVQ_D, N, NTH_P, ATTN, RES, MS>>();
    kvq_precise_simt<KVQ_D, N, NTH_P, ATTN, RES, MS><<<dim3(n_blk, a.G, a.S), NTH_P, kvq_precise_simt_smem<KVQ_D, N>(), stream>>>(a, src, part0, rows_blk);
}

// KVQ_SIMT_TIMING=1: cudaEvent split of the coarse vs precise launch groups per call, printed to
// stderr (CA-14: the coarse-vs-precise timing evidence before freezing the launch configs).
// The coarse span covers prep/coarse/merge/combine/final on the main stream; the precise span
// covers the resident + tail launches on the side stream (overlapping, so the two are not summed).
static bool kvq_simt_timing_enabled() {
    static const bool on = getenv("KVQ_SIMT_TIMING") != nullptr && atoi(getenv("KVQ_SIMT_TIMING")) != 0;
    return on;
}

template <int KVQ_D, int N, bool MS>
static void kvq_launch_simt(const kvq_args & a, const bool attn, const bool score, const bool topk, const int n_top, const int stripe_chunks,
        const kvq_src & src_res, const kvq_src & src_tail, ggml_cuda_pool & pool, float * dst_d, cudaStream_t stream, cudaStream_t side) {
    static cudaEvent_t ev_fork[GGML_CUDA_MAX_DEVICES] = { nullptr };
    static cudaEvent_t ev_join[GGML_CUDA_MAX_DEVICES] = { nullptr };
    static cudaEvent_t ev_tc0[GGML_CUDA_MAX_DEVICES]  = { nullptr };
    static cudaEvent_t ev_tc1[GGML_CUDA_MAX_DEVICES]  = { nullptr };
    static cudaEvent_t ev_tp0[GGML_CUDA_MAX_DEVICES]  = { nullptr };
    static cudaEvent_t ev_tp1[GGML_CUDA_MAX_DEVICES]  = { nullptr };
    const int id = ggml_cuda_get_device();
    if (!ev_fork[id]) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork[id], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join[id], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreate(&ev_tc0[id]));
        CUDA_CHECK(cudaEventCreate(&ev_tc1[id]));
        CUDA_CHECK(cudaEventCreate(&ev_tp0[id]));
        CUDA_CHECK(cudaEventCreate(&ev_tp1[id]));
    }
    bool tm = kvq_simt_timing_enabled();
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap); // the event readback below cannot run inside a graph capture
    tm = tm && cap == cudaStreamCaptureStatusNone;
#else
    // hip.h does not alias the capture-status API; the timing dump is a dev tool, off on HIP
    tm = false;
#endif
    CUDA_CHECK(cudaEventRecord(ev_fork[id], stream));
    CUDA_CHECK(cudaStreamWaitEvent(side, ev_fork[id], 0));

    if (tm) {
        CUDA_CHECK(cudaEventRecord(ev_tp0[id], side));
    }
    if (attn) {
        // the resident slots in 256-row blocks (the kvq_precise_m shape, one online pass per block)
        if (a.n_rblk > 0) {
            kvq_launch_precise_simt<KVQ_D, N, true, true, MS>(a, src_res, a.n_cblk, a.n_rblk, KVQ_RROWS, side);
        }
        kvq_launch_precise_simt<KVQ_D, N, true, false, MS>(a, src_tail, a.n_cblk + a.n_rblk, a.n_tblk, KVQ_PROWS, side);
    } else {
        kvq_launch_precise_simt<KVQ_D, N, false, false, MS>(a, src_tail, a.n_cblk + a.n_rblk, a.n_tblk, KVQ_PROWS, side);
    }
    if (tm) {
        CUDA_CHECK(cudaEventRecord(ev_tp1[id], side));
    }
    CUDA_CHECK(cudaEventRecord(ev_join[id], side));

    const bool striped = topk && a.n_chunk > stripe_chunks;
    if (tm) {
        CUDA_CHECK(cudaEventRecord(ev_tc0[id], stream));
    }
    if (a.n_chunk > 0) {
        kvq_launch_prep<KVQ_D, N, MS>(a, attn, stream);
        if (attn) {
            kvq_launch_coarse_simt<KVQ_D, N, true, false, MS>(a, 0, a.n_chunk, stream);
        } else if (striped) {
            kvq_args a1 = a;
            a1.scp = nullptr;
            a1.scm = nullptr;
            kvq_launch_coarse_simt<KVQ_D, N, false, true, MS>(a1, 0, a.n_chunk, stream);
        } else {
            kvq_launch_coarse_simt<KVQ_D, N, false, true, MS>(a, 0, a.n_chunk, stream);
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

                kvq_launch_coarse_simt<KVQ_D, N, false, true, MS>(a2, c0, nc_st, stream);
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

    if (tm) {
        CUDA_CHECK(cudaEventRecord(ev_tc1[id], stream));
        CUDA_CHECK(cudaEventSynchronize(ev_tc1[id]));
        float ms_c = 0.0f, ms_p = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_c, ev_tc0[id], ev_tc1[id]));
        CUDA_CHECK(cudaEventElapsedTime(&ms_p, ev_tp0[id], ev_tp1[id]));
        fprintf(stderr, "kvq-sm70 timing D=%d N=%d rows=%d tail=%d cap=%d attn=%d: coarse+prep+merge+final %.1f us, precise(res+tail) %.1f us\n",
                KVQ_D, N, a.n_coarse, a.n_tail, a.cap, (int) attn, ms_c*1000.0f, ms_p*1000.0f);
    }
}

template <int KVQ_D>
static void ggml_cuda_op_kvq_attn_sm70_d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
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

    const int  mode_raw = ggml_get_op_params_i32(dst, 2);
    const bool no_vgain = (mode_raw & GGML_KVQ_NO_VGAIN) != 0;
    const int  mode     = mode_raw & ~GGML_KVQ_NO_VGAIN;
    const bool lse   = mode == GGML_KVQ_ATTN_LSE;
    const bool attn  = mode == GGML_KVQ_ATTN || lse;
    const bool topk  = mode == GGML_KVQ_SCORE_TOPK;
    const bool score = mode == GGML_KVQ_SCORE || topk;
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
    // C1b mapping (identical to 02a): [1] call n_coarse, [3] layout max, [4] n_chunk_rows,
    // [5..12] per-stream n_coarse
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
    // layout: the largest numbers of the streams; each stream has its own rows/blocks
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
    }
    if (a.cap > 0) {
        a.ridx = (const int32_t *) ridx->data;
        a.ridx_nb1 = ridx->nb[1]/sizeof(int32_t);
        a.ridx_nb2 = ridx->nb[2]/sizeof(int32_t);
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
    // kernel-layout tab scratch: kvq_permute_tab rewrites the pool's slots (the 02a adaptation)
    ggml_cuda_pool_alloc<int8_t>   tab_a(pool, kc ? (size_t) ggml_nbytes(tab) : 1);

    a.qtf = qtf_a.get(); a.kmax = kmax_a.get(); a.kmu = kmu_a.get();
    a.kpair = kpair_a.get(); a.vfld = vfld_a.get(); a.nst = nst_a.get();

    if (kc) {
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

    // one stream: the numbers of the host are the logical numbers of the stream
    if (a.S == 1) {
        a.s = 0; a.ncs = a.n_coarse; a.nck = a.n_chunk; a.cbpc = a.n_cbpc; a.rows = a.rows_blk; a.tiles = a.n_tiles_blk; a.cblk = a.n_cblk;
    }
#define KVQ_SIMT_CASE(n) case n: if (a.S > 1) { kvq_launch_simt<KVQ_D, n, true>(a, attn, score, topk, n_top, stripe_chunks, src_res, src_tail, pool, dst_d, stream, side); } else { kvq_launch_simt<KVQ_D, n, false>(a, attn, score, topk, n_top, stripe_chunks, src_res, src_tail, pool, dst_d, stream, side); } break;
    switch (N) {
        KVQ_SIMT_CASE( 8)
        KVQ_SIMT_CASE(16)
        KVQ_SIMT_CASE(24)
        KVQ_SIMT_CASE(32)
        KVQ_SIMT_CASE(40)
        KVQ_SIMT_CASE(48)
        default: GGML_ABORT("unsupported number of queries per kv head");
    }
#undef KVQ_SIMT_CASE
}

// the cc range of the SIMT path: NVIDIA Volta/Turing with a matching compiled arch (the kernels
// exist in the cubin with device code); cc >= 800 stays on the 02a mma path.
// HIP (leaf 06): RDNA3/RDNA4 SIMT kernels PROVEN green on borg 2026-12-07 (F9 rc=0 both targets:
// gfx1201 + gfx1151, nmse <=7.3e-07 per cell, 30/30 repeats/shuffle bitwise per device, streams
// fused-vs-single diffs 0; decline-proof unchanged; ctest -L kvq 5/5 on the HIP build). Flip done
// in-source per the closeout note (CMAKE_HIP_FLAGS was fragile). The WMMA mma port remains a
// separate per-target TODO (HIP port state note in kvq-attn.cu).
#define GGML_HIP_KVQ_SIMT_PROVEN
static bool kvq_attn_simt_ready_cc(const int cc) {
    if (GGML_CUDA_CC_IS_AMD(cc)) {
#ifdef GGML_HIP_KVQ_SIMT_PROVEN
        const int arch = ggml_cuda_highest_compiled_arch(cc);
        return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
               (GGML_CUDA_CC_IS_RDNA3(arch) || GGML_CUDA_CC_IS_RDNA4(arch));
#else
        return false; // until the F9 cells go green per gfx target (plans/kvq leaf 06)
#endif // GGML_HIP_KVQ_SIMT_PROVEN
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false;
    }
    const int arch = ggml_cuda_highest_compiled_arch(cc);
    return arch >= GGML_CUDA_CC_VOLTA && arch <= GGML_CUDA_CC_TURING;
}

// the shape gates of ggml_cuda_kvq_attn_supported (kvq-attn.cu) MINUS its cc gate: the SIMT
// kernels have the same shape/alignment requirements (D, G, L, word counts, q8_0 rows, strides -
// the uint2 precise staging needs the same 16/8B alignment the vendor gate already bounds).
// Kept as a mirror because that function checks cc first and declines; "split cc from shape" is
// reported to 02a as the seam cleanup (the serialization rule: 02b does not edit kvq-attn.cu).
static bool kvq_attn_simt_shape_ok(const ggml_tensor * op) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * kc   = op->src[1];
    const ggml_tensor * vc   = op->src[2];
    const ggml_tensor * k    = op->src[5];
    const ggml_tensor * v    = op->src[6];
    const ggml_tensor * rkv  = op->src[7];

    const int64_t D = q->ne[0];
    const int64_t G = k ? k->ne[2] : (kc ? kc->ne[2] : 0);
    if ((D != 128 && D != 256) || G == 0 || q->ne[2] > 8 || (q->ne[1]/G)*q->ne[2] > 48) {
        return false;
    }
    if (kc && (kc->ne[0] > 32 || kc->nb[1] % 4 != 0 || kc->nb[2] % 4 != 0 || kc->nb[3] % 4 != 0)) {
        return false;
    }
    if (vc && (vc->ne[0] > 33 || vc->nb[1] % 4 != 0 || vc->nb[2] % 4 != 0 || vc->nb[3] % 4 != 0)) {
        return false;
    }
    for (const ggml_tensor * t : { k, v, rkv }) {
        if (t && t->type != GGML_TYPE_Q8_0) {
            return false;
        }
    }
    const size_t align = ((D/QK8_0)*sizeof(block_q8_0)) % 16 == 0 ? 16 : 8;
    for (const ggml_tensor * t : { k, v, rkv }) {
        if (t && (t->nb[1] % align != 0 || t->nb[2] % align != 0 || t->nb[3] % align != 0)) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_kvq_attn_supported_sm70(int device, const ggml_tensor * op) {
    return kvq_attn_simt_ready_cc(ggml_cuda_info().devices[device].cc) && kvq_attn_simt_shape_ok(op);
}

bool ggml_cuda_kvq_attn_sm70_ready(int device) {
    return kvq_attn_simt_ready_cc(ggml_cuda_info().devices[device].cc);
}

void ggml_cuda_op_kvq_attn_sm70(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // GGML_ABORT not GGML_ASSERT: an NDEBUG release build must not launch unproven kernels
    // (the C3b class); only reachable when a graph forces a node the supports_op gate declined
    if (!kvq_attn_simt_ready_cc(ggml_cuda_info().devices[ctx.device].cc)) {
        GGML_ABORT("kvq_attn: no SIMT kernel enabled for this device (HIP: awaiting leaf 06 F9 proof)");
    }
    switch (dst->src[0]->ne[0]) {
        case 128: ggml_cuda_op_kvq_attn_sm70_d<128>(ctx, dst); break;
        case 256: ggml_cuda_op_kvq_attn_sm70_d<256>(ctx, dst); break;
        default: GGML_ABORT("unsupported head dimension in kvq_attn");
    }
}
