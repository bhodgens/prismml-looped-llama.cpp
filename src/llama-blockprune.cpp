#include "llama-blockprune.h"

#include "llama-cparams.h"
#include "llama-hparams.h"
#include "llama-kv-cache.h"
#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

// block geometry (audit table: 64-token blocks, 2 atoms per block)
static constexpr uint32_t BP_BLK        = 64;
static constexpr uint32_t BP_N_ATOMS    = 2;
// forced-open regions in block units (audit table: sink 4 blocks = 256 tok,
// local causal window 32 blocks = 2048 tok)
static constexpr uint32_t BP_SINK_BLKS  = 4;
static constexpr uint32_t BP_WIN_BLKS   = 32;
static constexpr uint32_t BP_MIN_MID    = 4;

// feature-wide kill switch, checked as PRESENCE like LLAMA_ATTN_POS_MASK_DISABLE
// kill switch + ratio gate. ratio comes from the cache's mirrored member
// (the cache itself holds no cparams reference)
bool llama_blockprune_enabled(float ratio) {
    if (ratio <= 0.0f) {
        return false;
    }
    if (getenv("LLAMA_BLOCKPRUNE_DISABLE") != nullptr) {
        return false;
    }
    return true;
}

namespace {

struct bp_atom {
    float k[BP_N_ATOMS][512]; // per-atom K mean (HSK <= 512 contract)
    float log_cnt[BP_N_ATOMS];
};

struct bp_block {
    bp_atom      atom;
    float        k_min[512];
    float        k_max[512];
    bool         full;      // all BP_BLK cells present and visible
    uint32_t     n_cells;   // valid cells actually summed
};

// build atoms + hull box for one block from host-visible K rows.
// row(j) points at K cell j for one kv head: [hsk] floats dequantized by caller.
// cells outside the block or empty are skipped; a partially filled block is
// never summarized (audit persistency rule) and scores as not-full.
template <typename GetK>
static bool bp_build_block(const GetK & get_k, uint32_t j0, uint32_t n_cells_max,
                           uint32_t hsk, bp_block & out) {
    std::memset(&out, 0, sizeof(out));
    out.n_cells = 0;

    float sum[BP_N_ATOMS][512] = {};
    float cnt[BP_N_ATOMS] = {};
    float mean[512] = {};

    const uint32_t n = std::min(n_cells_max, BP_BLK);
    if (n < BP_BLK) {
        return false; // tail block: never summarize
    }

    // pass 1: block mean + hull box
    for (uint32_t j = 0; j < n; ++j) {
        const float * row = get_k(j0 + j);
        if (!row) {
            return false; // empty cell: block not full
        }
        for (uint32_t d = 0; d < hsk; ++d) {
            const float v = row[d];
            mean[d] += v;
            out.k_min[d] = j == 0 ? v : std::min(out.k_min[d], v);
            out.k_max[d] = j == 0 ? v : std::max(out.k_max[d], v);
        }
    }
    for (uint32_t d = 0; d < hsk; ++d) {
        mean[d] /= (float) n;
    }

    // pass 2: furthest-point axis from the mean (deterministic 2-means split)
    float axis[512];
    float best_dist = -1.0f;
    uint32_t best_j = 0;
    for (uint32_t j = 0; j < n; ++j) {
        const float * row = get_k(j0 + j);
        float dist = 0.0f;
        for (uint32_t d = 0; d < hsk; ++d) {
            const float diff = row[d] - mean[d];
            dist += diff * diff;
        }
        if (dist > best_dist) {
            best_dist = dist;
            best_j = j;
        }
    }
    for (uint32_t d = 0; d < hsk; ++d) {
        axis[d] = get_k(j0 + best_j)[d] - mean[d];
    }

    // pass 3: hard sign partition, exact cluster means + log(count)
    for (uint32_t j = 0; j < n; ++j) {
        const float * row = get_k(j0 + j);
        float dot = 0.0f;
        for (uint32_t d = 0; d < hsk; ++d) {
            dot += (row[d] - mean[d]) * axis[d];
        }
        const uint32_t a = dot >= 0.0f ? 1 : 0;
        for (uint32_t d = 0; d < hsk; ++d) {
            sum[a][d] += row[d];
        }
        cnt[a] += 1.0f;
    }

    for (uint32_t a = 0; a < BP_N_ATOMS; ++a) {
        if (cnt[a] > 0.0f) {
            for (uint32_t d = 0; d < hsk; ++d) {
                out.atom.k[a][d] = sum[a][d] / cnt[a];
            }
            out.atom.log_cnt[a] = std::log(cnt[a]);
        } else {
            out.atom.log_cnt[a] = -1.0e20f;
        }
    }

    out.full = true;
    out.n_cells = n;
    return true;
}

// dequantize one K cell row to f32 scratch. only f16/f32 K caches are
// supported in v1: other quant types leave the feature off (dense untouched).
static bool bp_dequant_k_row(const ggml_tensor * k_storage,
                             uint32_t cell, uint32_t head, uint32_t n_embd_head,
                             uint32_t n_embd_k_gqa, std::vector<float> & scratch) {
    const auto * base = (const uint8_t *) k_storage->data;

    if (k_storage->type == GGML_TYPE_F16) {
        auto * row = (const ggml_fp16_t *) base
            + (size_t) cell * n_embd_k_gqa + (size_t) head * n_embd_head;
        for (uint32_t d = 0; d < n_embd_head; ++d) {
            scratch[d] = ggml_fp16_to_fp32(row[d]);
        }
        return true;
    }
    if (k_storage->type == GGML_TYPE_F32) {
        auto * row = (const float *) base
            + (size_t) cell * n_embd_k_gqa + (size_t) head * n_embd_head;
        for (uint32_t d = 0; d < n_embd_head; ++d) {
            scratch[d] = row[d];
        }
        return true;
    }
    return false;
}

} // namespace

bool llama_blockprune_plan(const llama_kv_cache & kv,
                           const llama_hparams & hparams,
                           float ratio_in,
                           const llama_kv_cells & cells,
                           uint32_t n_kv,
                           uint32_t n_tokens,
                           llama_blockprune_state & out) {
    out.reset();

    if (!llama_blockprune_enabled(ratio_in)) {
        return false;
    }

    // v1 gates: f16/f32 K cache, single stream (posmask-style gating); prefill
    // ubatches only (decode n_tokens == 1 has no query tiles to score)
    if (n_tokens < BP_BLK) {
        return false;
    }
    if (kv.get_n_stream() != 1) {
        return false;
    }

    const float ratio = std::min(std::max(ratio_in, 0.0f), 1.0f);
    const uint32_t n_blk = n_kv / BP_BLK;
    if (n_blk <= BP_SINK_BLKS + BP_WIN_BLKS + BP_MIN_MID) {
        return false; // span fits inside sink+window: early-exit to dense
    }

    const uint32_t n_qtile = n_tokens / BP_BLK;

    out.layers.resize(kv.get_layer_ids().size());

    // decode-side head contract check (HSK <= 512, % 8 == 0, HSK == HSV)
    uint32_t n_layers_scored = 0;
    uint64_t rows_differ_total = 0;

    std::vector<float> krow(512);

    std::vector<float> q_tile_mean(512);
    std::vector<float> q_tile_min(512);
    std::vector<float> q_tile_max(512);

    uint32_t il_cache = 0;
    for (int32_t il : kv.get_layer_ids()) {
        if (hparams.is_recr((uint32_t) il)) {
            ++il_cache;
            continue; // GDN / recurrent layers have no KV to prune
        }

        ggml_tensor * k_storage = kv.get_k_storage(il);
        if (!k_storage || !k_storage->data || !ggml_backend_buffer_is_host(k_storage->buffer)) {
            continue;
        }
        if (k_storage->type != GGML_TYPE_F16 && k_storage->type != GGML_TYPE_F32) {
            continue;
        }

        const uint32_t n_head_kv = hparams.n_head_kv(il);
        const uint32_t hsk = hparams.n_embd_head_k(il);
        const uint32_t hsv = hparams.n_embd_head_v(il);
        if (hsk != hsv || hsk > 512 || (hsk % 8) != 0) {
            continue;
        }

        const uint32_t n_embd_k_gqa = n_head_kv * hsk;

        // per-layer block structures
        std::vector<bp_block> blocks(n_blk);

        // build blocks up to the used span; the padded tail (n_kv is padded)
        // is empty and already masked by the dense fill, so it is never scored.
        // a ragged block INSIDE the used span keeps the whole layer dense.
        const uint32_t used_p1 = cells.used_max_p1();
        const uint32_t n_blk_used = std::min(n_blk, (used_p1 + BP_BLK - 1) / BP_BLK);
        if (n_blk_used <= BP_SINK_BLKS + BP_WIN_BLKS + BP_MIN_MID) {
            ++il_cache;
            continue; // active span fits inside sink+window: dense
        }
        bool all_blocks_built = true;
        for (uint32_t b = 0; b < n_blk_used && all_blocks_built; ++b) {
            auto get_k = [&](uint32_t cell) -> const float * {
                if (cells.is_empty(cell)) {
                    return nullptr;
                }
                if (!bp_dequant_k_row(k_storage, cell, 0, hsk, n_embd_k_gqa, krow)) {
                    return nullptr;
                }
                return krow.data();
            };
            if (!bp_build_block(get_k, b * BP_BLK, BP_BLK, hsk, blocks[b])) {
                // partially-filled tail block: never summarized (audit rule), but
                // it stays dense via keep; an empty hole BEFORE used_p1 is a real
                // ragged cache and keeps the whole layer dense
                bool tail = true;
                for (uint32_t c = b * BP_BLK; c < used_p1; ++c) {
                    if (cells.is_empty(c)) {
                        tail = false;
                        break;
                    }
                }
                if (!tail) {
                    all_blocks_built = false;
                }
            }
        }

        if (!all_blocks_built) {
            ++il_cache;
            continue; // ragged cache: stay dense this ubatch
        }

        // score per query tile per head: max over blocks of max(P_hop, P_hull)
        // and head-aggregated mass; then select keep set.
        auto & plan = out.layers[il_cache];

        // forced-open set: sink blocks, causal-window blocks, tail blocks.
        // blocks beyond the used span stay dense (they are empty/already masked)
        const uint32_t last_active = n_blk_used - 1; // prefill attends the used span
        std::vector<uint8_t> keep(n_blk, 0);
        for (uint32_t b = 0; b < std::min(BP_SINK_BLKS, n_blk); ++b) {
            keep[b] = 1;
        }
        for (uint32_t b = (last_active + 1 >= BP_WIN_BLKS ? last_active + 1 - BP_WIN_BLKS : 0); b <= last_active; ++b) {
            keep[b] = 1;
        }

        // middle candidates: full blocks not already forced open
        std::vector<uint32_t> mid;
        for (uint32_t b = 0; b < n_blk; ++b) {
            if (!keep[b] && blocks[b].full) {
                mid.push_back(b);
            }
        }

        uint32_t k_req = (uint32_t) std::ceil((float) mid.size() * ratio);
        k_req = std::max(k_req, BP_MIN_MID);
        k_req = std::min<uint32_t>(k_req, mid.size());

        if (!mid.empty()) {
            // per head normalization bounds + per-block hybrid mass
            std::vector<float> mass(mid.size(), 0.0f);

            for (uint32_t qt = 0; qt < n_qtile; ++qt) {
                // query tiles: K rows stand in for query statistics (host-side
                // scoring has no Q access here; the tile mean of K is the same
                // statistic the atom build uses, so P_hop/P_hull compare like
                // for like). v1 deviation, documented in the report.
                const uint32_t q0 = qt * BP_BLK;
                for (uint32_t d = 0; d < hsk; ++d) {
                    q_tile_min[d] = 0.0f;
                    q_tile_max[d] = 0.0f;
                    q_tile_mean[d] = 0.0f;
                }
                for (uint32_t j = 0; j < BP_BLK; ++j) {
                    if (cells.is_empty(q0 + j) ||
                            !bp_dequant_k_row(k_storage, q0 + j, 0, hsk, n_embd_k_gqa, krow)) {
                        continue;
                    }
                    for (uint32_t d = 0; d < hsk; ++d) {
                        const float v = krow[d];
                        q_tile_mean[d] += v / (float) BP_BLK;
                        q_tile_min[d] = j == 0 ? v : std::min(q_tile_min[d], v);
                        q_tile_max[d] = j == 0 ? v : std::max(q_tile_max[d], v);
                    }
                }

                for (uint32_t h = 0; h < n_head_kv; ++h) {
                    float s_hop_max = -1.0e30f;
                    float s_hull_max = -1.0e30f;
                    std::vector<float> p_hop(mid.size());
                    std::vector<float> p_hull(mid.size());

                    for (size_t mi = 0; mi < mid.size(); ++mi) {
                        const bp_block & blk = blocks[mid[mi]];

                        // P_hop = max over atoms of (q . ak + log count)
                        float hop = -1.0e30f;
                        for (uint32_t a = 0; a < BP_N_ATOMS; ++a) {
                            if (blk.atom.log_cnt[a] < -1.0e19f) {
                                continue;
                            }
                            float dot = 0.0f;
                            for (uint32_t d = 0; d < hsk; ++d) {
                                dot += q_tile_mean[d] * blk.atom.k[a][d];
                            }
                            hop = std::max(hop, dot + blk.atom.log_cnt[a]);
                        }

                        // P_hull: exact interval upper bound
                        float qrad[512];
                        float krad[512];
                        for (uint32_t d = 0; d < hsk; ++d) {
                            qrad[d] = (q_tile_max[d] - q_tile_min[d]) * 0.5f;
                            krad[d] = (blk.k_max[d] - blk.k_min[d]) * 0.5f;
                        }
                        float hull = 0.0f;
                        for (uint32_t d = 0; d < hsk; ++d) {
                            const float qmid_d = (q_tile_max[d] + q_tile_min[d]) * 0.5f;
                            const float kmid_d = (blk.k_max[d] + blk.k_min[d]) * 0.5f;
                            hull += qmid_d * kmid_d
                                + std::fabs(qmid_d) * krad[d]
                                + qrad[d] * std::fabs(kmid_d)
                                + qrad[d] * krad[d];
                        }

                        p_hop[mi] = hop;
                        p_hull[mi] = hull;
                        s_hop_max = std::max(s_hop_max, hop);
                        s_hull_max = std::max(s_hull_max, hull);
                    }

                    // hybrid max+mean head aggregation (audit fdacdced policy)
                    float sum = 0.0f;
                    float mx = -1.0e30f;
                    for (size_t mi = 0; mi < mid.size(); ++mi) {
                        const float ph = std::max(std::exp(p_hop[mi] - s_hop_max),
                                                  std::exp(p_hull[mi] - s_hull_max));
                        sum += ph;
                        mx = std::max(mx, ph);
                    }
                    const float head_mass = mx + sum * (1.0f / (float) mid.size());
                    for (size_t mi = 0; mi < mid.size(); ++mi) {
                        mass[mi] += head_mass;
                    }
                }
            }

            // top-R by mass (stable tie-break: earlier block wins)
            std::vector<uint32_t> order(mid.size());
            for (size_t i = 0; i < order.size(); ++i) {
                order[i] = (uint32_t) i;
            }
            std::stable_sort(order.begin(), order.end(),
                    [&](uint32_t a, uint32_t b) { return mass[a] > mass[b]; });
            for (uint32_t i = 0; i < k_req; ++i) {
                keep[mid[order[i]]] = 1;
            }
        }

        uint32_t n_pruned = 0;
        for (uint32_t b = 0; b < n_blk; ++b) {
            if (!keep[b]) {
                ++n_pruned;
            }
        }
        if (n_pruned == 0) {
            continue;
        }

        plan.keep_block = std::move(keep);
        plan.n_pruned = n_pruned;
        ++n_layers_scored;

        // differing rows estimate: every pruned block's cells differ for every
        // query row; the exact per-row count is computed at punch time
        rows_differ_total += (uint64_t) n_pruned * BP_BLK * n_tokens;
    }

    if (n_layers_scored == 0) {
        out.reset();
        return false;
    }

    out.active = true;
    out.n_blk = n_blk;
    out.n_rows_differ = rows_differ_total;

    LLAMA_LOG_INFO("prefill block-prune: on ratio=%.3f layers=%u rows_differ=%llu\n",
            (double) ratio, n_layers_scored, (unsigned long long) out.n_rows_differ);

    return true;
}

uint64_t llama_blockprune_apply_layer(void * data,
                                      size_t   row_stride,
                                      uint32_t n_rows,
                                      bool     f16,
                                      const llama_blockprune_layer_plan & plan) {
    if (plan.n_pruned == 0 || plan.keep_block.empty()) {
        return 0;
    }

    uint64_t changed = 0;
    const uint32_t n_blk = (uint32_t) plan.keep_block.size();

    for (uint32_t b = 0; b < n_blk; ++b) {
        if (plan.keep_block[b]) {
            continue;
        }
        for (uint32_t r = 0; r < n_rows; ++r) {
            for (uint32_t j = 0; j < BP_BLK; ++j) {
                const size_t idx = (size_t) r * row_stride + (size_t) b * BP_BLK + j;
                if (f16) {
                    auto * p = ((ggml_fp16_t *) data) + idx;
                    if (ggml_fp16_to_fp32(*p) != -INFINITY) {
                        *p = ggml_fp32_to_fp16(-INFINITY);
                        ++changed;
                    }
                } else {
                    auto * p = ((float *) data) + idx;
                    if (*p != -INFINITY) {
                        *p = -INFINITY;
                        ++changed;
                    }
                }
            }
        }
    }

    return changed;
}
