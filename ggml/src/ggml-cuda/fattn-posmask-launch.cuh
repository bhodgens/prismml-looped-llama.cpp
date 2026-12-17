#pragma once

// posmask launch support for the mma-f16 and tile kernel families (plans/posmask leaf 02b).
// Separate from 02a's fattn-posmask.cuh (vec family + C1 predicate): this file owns the extended
// prefill kernel ABI, the analytic KV_max scanner, and the posmask launcher for the mma/tile
// families. Include AFTER common.cuh and fattn-common.cuh.
// The C1 visibility predicate lives in the consuming .cuh files (00T case7 pins the formula
// against 02a's copy); this header only needs the scanner, which inlines the same int64 rule.

#ifndef GGML_CUDA_FATTN_POSMASK_LAUNCH_CUH
#define GGML_CUDA_FATTN_POSMASK_LAUNCH_CUH

// Analytic replacement for flash_attn_mask_to_KV_max (the dense-mask tile scanner).
// Per (query tile jt, sequence): KV_max = end row of the highest `tile`-aligned K range that any real query
// of the tile can possibly see, i.e. containing some real (non-sentinel) kpos in [q_lo - n_window + 1, q_hi],
// q_lo/q_hi = min/max qpos over the tile. `tile` must be the kernel's nbatch_fa so the bound divides the
// kernel tile grid exactly (a FATTN_KQ_STRIDE bound would not for nbatch_fa 40/48/56 head sizes).
// Interval arithmetic over-approximates C1 per cell, so a skipped tile never holds a visible cell.
// Reads only kpos/qpos/n_window/tile indices, never grid width or batch counts (master WS47 rule).
// Block: WARP_SIZE threads; reductions go through shared memory (wavefront64-safe, no partial masks).
template <int ncols1>
__launch_bounds__(WARP_SIZE, 1)
static __global__ void flash_attn_kpos_to_KV_max_prefill(
        const int * kpos_ptr, const int * qpos_ptr, int * KV_max_ptr,
        const int n_rows, const int n_queries, const int n_window, const int tile) {
    const int jt       = blockIdx.x;
    const int sequence = blockIdx.y;

    ggml_cuda_pdl_sync(); // kpos/qpos come from upstream kernels (H2D copy), same as the mask scanner

    __shared__ int q_lo_s;
    __shared__ int q_hi_s;
    __shared__ int any_s;

    // Query-tile qpos bounds over real columns only (last tile partial); ncols1 may exceed the block (64):
    int q_lo = INT_MAX;
    int q_hi = INT_MIN;
    for (int t = threadIdx.x; t < ncols1; t += WARP_SIZE) {
        const int q = jt*ncols1 + t;
        if (q < n_queries) {
            const int v = qpos_ptr[q];
            q_lo = min(q_lo, v);
            q_hi = max(q_hi, v);
        }
    }
    __shared__ int qlo_red[WARP_SIZE];
    __shared__ int qhi_red[WARP_SIZE];
    qlo_red[threadIdx.x] = q_lo;
    qhi_red[threadIdx.x] = q_hi;
    __syncthreads();
    if (threadIdx.x == 0) {
        int lo = INT_MAX;
        int hi = INT_MIN;
        for (int i = 0; i < WARP_SIZE; ++i) {
            lo = min(lo, qlo_red[i]);
            hi = max(hi, qhi_red[i]);
        }
        q_lo_s = lo;
        q_hi_s = hi;
    }
    __syncthreads();
    if (q_hi_s == INT_MIN) {
        return; // no real queries in this tile: grid.x covers only real tiles, slot unused
    }

    // Walk down kernel-aligned K tiles from n_rows; the top tile may be partial when n_rows % tile != 0.
    int KV_max_sj = n_rows;
    for (;;) {
        const int k_lo = (KV_max_sj == n_rows && n_rows % tile != 0) ? (n_rows/tile)*tile : KV_max_sj - tile;
        if (k_lo < 0) {
            break; // walked off the bottom: no visible tile, KV_max = 0 (fully-masked rows)
        }
        int any = 0;
        for (int t = threadIdx.x; t < KV_max_sj - k_lo; t += WARP_SIZE) {
            const int kp = kpos_ptr[k_lo + t];
            any |= (kp != INT32_MAX &&
                    (int64_t) kp <= (int64_t) q_hi_s &&
                    (int64_t) kp >= (int64_t) q_lo_s - (int64_t) n_window + 1) ? 1 : 0;
        }
        __shared__ int any_red[WARP_SIZE];
        any_red[threadIdx.x] = any;
        __syncthreads();
        if (threadIdx.x == 0) {
            int a = 0;
            for (int i = 0; i < WARP_SIZE; ++i) {
                a |= any_red[i];
            }
            any_s = a;
        }
        __syncthreads();
        if (any_s) {
            break; // visible tile: everything at/above KV_max_sj stays computed, rest is cut
        }
        KV_max_sj = k_lo;
    }

    if (threadIdx.x == 0) {
        KV_max_ptr[int64_t(sequence)*gridDim.x + jt] = KV_max_sj;
    }
}

// Extended prefill kernel ABI: legacy fattn_kernel_t args + posmask tail.
// Keep in sync with the posmask wrappers of flash_attn_ext_f16 (mma) and flash_attn_tile.
// posmask kernel ABI = upstream fattn_kernel_t + the posmask tail (kpos/qpos/n_window).
using fattn_posmask_prefill_kernel_t = void (*)(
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

// Posmask launcher for the mma-f16 / tile families: the launch_fattn subset those kernels need.
// Differences vs launch_fattn: K/V always f16 via the pool (quantized in-place posmask DECLINED),
// analytic KV_max scan instead of the mask scan, no sparse and no stream-K path (KV split +
// flash_attn_combine_results instead, matching the tile family), mask args zeroed with ne33 = 1
// (kernels compute sequence % ne33 before the mask guard), extended arg tail.
template <int DV, int ncols1, int ncols2>
static void launch_fattn_posmask_prefill(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_posmask_prefill_kernel_t fattn_kernel,
        const int nwarps, const size_t nbytes_shared, const int nbatch_fa, const int warp_size = WARP_SIZE,
        const bool stream_k = true, const bool async_kv_preload = false) {
    static_assert(ncols2 == 1, "posmask prefill runs the no-GQA-tiling instances only");
    constexpr int ncols = ncols1 * ncols2;

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kpos  = dst->src[6];
    const ggml_tensor * qpos  = dst->src[7];

    const int32_t n_window = ggml_get_op_params_i32(dst, GGML_FLASH_ATTN_EXT_N_WINDOW_PARAM_INDEX);

    // C1 contract (caller checked src[6] first): mask NULL under posmask, both pos tensors present.
    GGML_ASSERT(mask == nullptr);
    GGML_ASSERT(kpos != nullptr && qpos != nullptr);
    GGML_ASSERT(kpos->type == GGML_TYPE_I32 && qpos->type == GGML_TYPE_I32);
    GGML_ASSERT(kpos->ne[0] == K->ne[1] && qpos->ne[0] == Q->ne[1]);
    GGML_ASSERT(ggml_is_contiguous(kpos) && ggml_is_contiguous(qpos));
    // qpos is [n_tps] without a stream dim (leaf 01): posmask prefill needs single-stream graphs (C3):
    GGML_ASSERT(Q->ne[3] == 1);
    // the analytic scanner walks kernel tiles (nbatch_fa) from ne11, no 256-alignment needed:
    GGML_ASSERT(nbatch_fa >= 1);

    // the posmask predicate carries no ALiBi term: the dispatch gate must keep max_bias == 0 nodes here only
    float max_bias_check = 0.0f;
    memcpy(&max_bias_check, (const float *) dst->op_params + 1, sizeof(float));
    GGML_ASSERT(max_bias_check == 0.0f);

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int cc  = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;

    ggml_cuda_pool_alloc<half> K_f16_pool(pool);
    ggml_cuda_pool_alloc<half> V_f16_pool(pool);
    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    // Quantized or f32 caches are converted to f16 in pool memory: the posmask kernels only run the
    // type_KV == GGML_TYPE_F16 instances (in-place quantized reads + sparse decline stay dense-mask only).
    if (K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        half * K_f16 = K_f16_pool.alloc(ggml_nelements(K));
        GGML_ASSERT(K_f16 != nullptr);
        if (ggml_is_contiguously_allocated(K)) {
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
            to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);

            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
        } else {
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3], s01, s02, s03, main_stream);

            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16;
    }

    if (V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            half * V_f16 = V_f16_pool.alloc(ggml_nelements(V));
            GGML_ASSERT(V_f16 != nullptr);
            if (ggml_is_contiguously_allocated(V)) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
                V_data = (char *) V_f16;

                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
            } else {
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                const int64_t s01 = nb21 / ts;
                const int64_t s02 = nb22 / ts;
                const int64_t s03 = nb23 / ts;
                to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3], s01, s02, s03, main_stream);

                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16;
        }
    }

    const int ntiles_x     = ((Q->ne[1] + ncols1 - 1) / ncols1);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);

    // analytic trailing-tile bounds from kpos/qpos, one per (query tile, sequence), tile = kernel nbatch_fa:
    KV_max.alloc(size_t(ntiles_x) * Q->ne[3]);
    {
        const dim3 blocks_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params lp_KV_max(blocks_KV_max, block_dim_KV_max, 0, main_stream);
        ggml_cuda_kernel_launch(flash_attn_kpos_to_KV_max_prefill<ncols1>, lp_KV_max,
            (const int *) kpos->data, (const int *) qpos->data, KV_max.ptr,
            (int) K->ne[1], (int) Q->ne[1], (int) n_window, nbatch_fa);
        CUDA_CHECK(cudaGetLastError());
    }

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int64_t n_kv = K->ne[1];
    const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa;
    const int ntiles_dst = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    dim3 blocks_num;
    if (stream_k) {
        // Same sizing as launch_fattn: analytic KV_max always present -> prefer whole tiles on DGX Spark when pipelined.
        const bool prefer_whole_tiles = GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK && async_kv_preload;

        auto should_use_stream_k = [prefer_whole_tiles](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
            const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
            const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

            if (prefer_whole_tiles && tiles_efficiency_percent >= 75) {
                return false;
            }
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return true;
            }
            if (amd_wmma_available(cc) && DKQ == 64) {
                return true; // TODO better configuration
            }
            return tiles_efficiency_percent < 75;
        };

        const int max_blocks = max_blocks_per_sm*nsm;
        const bool use_stream_k = should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);

        blocks_num.x = ntiles_dst;
        blocks_num.y = 1;
        blocks_num.z = 1;

        if (use_stream_k) {
            const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable.
            const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            const int max_efficiency_loss_percent = 5;
            const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                : 100;
            const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
                ? nblocks_stream_k_rounded
                : nblocks_stream_k_raw;

            blocks_num.x = nblocks_stream_k;
        }

        if (ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            dst_tmp_meta.alloc((size_t(blocks_num.x) * ncols * (2 + DV/2)));
        }
    } else {
        // KV split sizing matches launch_fattn's non-stream-K path incl. the batch-invariant freeze
        // (master rule WS47). The freeze reads tile counts, not cell values: skip decisions in the
        // kernels stay partition-independent, so which tiles are skipped never changes with grid shape.
        parallel_blocks = std::min(parallel_blocks, ntiles_KV);
        const int ntiles_dst_eff = ggml_cuda_batch_invariant() ? ntiles_dst / ntiles_x : ntiles_dst;
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst_eff * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

            // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }

            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                parallel_blocks = parallel_blocks_test;
            }
        }

        blocks_num.x = ntiles_x;
        blocks_num.y = parallel_blocks;
        blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

        if (parallel_blocks > 1) {
            dst_tmp.alloc(parallel_blocks*ggml_nelements(dst));
            dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(dst));
        }
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    GGML_ASSERT(block_dim.x % warp_size == 0);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
    ggml_cuda_kernel_launch(fattn_kernel, launch_params,
        (const float2 *) Q->data,
        (const char *) K_data,
        (const char *) V_data,
        nullptr, // mask: NULL under posmask (C1)
        sinks ? ((const float *) sinks->data) : nullptr,
        KV_max.ptr,
        nullptr, // KV_rows: no sparse/kv_rows under posmask
        !stream_k && parallel_blocks > 1 ? dst_tmp.ptr : (float *) dst->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01, Q->ne[2], Q->ne[3],
        int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
        K->ne[0], n_kv, K->ne[2], K->ne[3],
        int32_t(nb11 / sizeof(half)), int32_t(nb12 / sizeof(half)), int64_t(nb13 / sizeof(half)),
        int32_t(nb21 / sizeof(half)), int32_t(nb22 / sizeof(half)), int64_t(nb23 / sizeof(half)),
        0, 0, 1, 0, (int64_t) 0, (int64_t) 0,
        fattn_bias_indexed{nullptr, nullptr, 0, 0, 0},
        (const int *) kpos->data, (const int *) qpos->data, (int) n_window);
    CUDA_CHECK(cudaGetLastError());

    if (stream_k) {
        if ((int)blocks_num.x % ntiles_dst == 0 && (int)blocks_num.x > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const int nblocks_sk  = (int)blocks_num.x;
            const int bpt         = nblocks_sk / ntiles_dst;

            const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
            const uint3 fd2 = init_fastdiv_values(ntiles_x);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)ntiles_dst, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2>, lp,
                (float *) dst->data, dst_tmp_meta.ptr,
                Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                gqa_ratio, bpt, fd0, fd1, fd2);
        } else if (ntiles_dst % blocks_num.x != 0) {
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_KV * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<DV, ncols1, ncols2>, lp,
                (float *) dst->data, dst_tmp_meta.ptr,
                Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
        }
    } else if (parallel_blocks > 1) {
        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, lp, dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // GGML_CUDA_FATTN_POSMASK_LAUNCH_CUH
