#pragma once

// gh #121: two-level coarse selection, CPU prototype.
//
// Simulates the fix shape of issue #121 (tier-2 scan term 132 -> ~35 ms/token
// on AMD SIMT): score all chunks cheaply first (level 1: a per-chunk
// statistic over a small deterministic sample of coarse rows), then run the
// full exact scoring + top-k only on the candidate chunks (level 2). The
// kernel this mirrors is the SCORE_TOPK striped path (kvq-attn.cu stripe
// loop at :1140-1183, kvq_score in kvq-attn-launch.cuh:884): today every
// coarse row of every published chunk is full-scored per token; two-level
// striping pays the full scoring kernel only inside candidate chunks.
//
// CPU-only, header-only, deterministic: the same fixture scores always give
// the same selection. The level-1 statistic is a strided subsample of the
// row scores within a chunk (fixed stride, row 0 always included), so the
// real kernel can implement it as a kvq_score variant visiting
// n_crow/l1_stride rows instead of n_crow - no extra pass over the packed
// codes, same per-row weight reads the score kernel already does.
//
// This file proves the reduction SHAPE on fixture data. It is not a GPU
// cell: absolute ms/token come from the extrapolation table in
// .scratch/gh121-striping-design.md with assumptions stated explicitly.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

struct kvq_stripe_cfg {
    int n_crow    = 8192; // coarse rows per published chunk (looped-qwen35)
    int n_top     = 32;   // final top-k rows per (g, l) cell
    int n_chunks  = 15;   // published chunks at the 127.5K cell (122880 rows)
    int m_cand    = 4;    // chunks advanced to level 2 (issue #121: M = 4)
    int l1_stride = 64;   // level-1 sample stride within a chunk (128 rows)
};

// level 1: cheap per-chunk statistic - mean of the strided row-score sample
static inline float kvq_l1_chunk_stat(const std::vector<float> & scores, const kvq_stripe_cfg & cfg, int chunk) {
    const int64_t base = (int64_t) chunk*cfg.n_crow;
    double acc = 0.0;
    int n = 0;
    for (int r = 0; r < cfg.n_crow; r += cfg.l1_stride) {
        acc += scores[base + r];
        ++n;
    }
    return (float) (acc/(n > 0 ? n : 1));
}

// rows the level-1 pass visits per token (all chunks)
static inline int64_t kvq_l1_rows(const kvq_stripe_cfg & cfg) {
    int per_chunk = (cfg.n_crow + cfg.l1_stride - 1)/cfg.l1_stride;
    return (int64_t) per_chunk*cfg.n_chunks;
}

// exact top-n_top over one row range (the full-scoring kernel's semantics)
// fills out_ids/out_vals sorted descending; returns rows examined
static inline int64_t kvq_exact_top_range(const std::vector<float> & scores, int64_t base, int64_t nrows,
        int n_top, std::vector<int> & out_ids, std::vector<float> & out_vals) {
    out_ids.assign(n_top, -1);
    out_vals.assign(n_top, -INFINITY);
    for (int64_t r = 0; r < nrows; ++r) {
        const float s = scores[base + r];
        if (!(s > out_vals.back())) {
            continue; // also drops NaN: NaN fails the comparison either way
        }
        out_vals[n_top - 1]  = s;
        out_ids[n_top - 1]   = (int) (base + r);
        for (int i = n_top - 2; i >= 0 && out_vals[i] < out_vals[i + 1]; --i) {
            std::swap(out_vals[i], out_vals[i + 1]);
            std::swap(out_ids[i], out_ids[i + 1]);
        }
    }
    return nrows;
}

struct kvq_stripe_result {
    int64_t rows_l1 = 0;         // rows visited by the level-1 pass
    int64_t rows_l2 = 0;         // rows full-scored by the level-2 pass
    int     cand_chunks = 0;     // chunks advanced to level 2
    float   bar = 0.0f;          // level-1 bar (the m_cand-th chunk stat)
    std::vector<int>   top_ids;
    std::vector<float> top_vals;
};

// one simulated token: level 1 over all chunks, candidates = top-m_cand
// chunks by the level-1 statistic, level 2 = exact top-k over candidate rows
static inline kvq_stripe_result kvq_stripe_token(const std::vector<float> & scores, const kvq_stripe_cfg & cfg) {
    kvq_stripe_result res;
    std::vector<float> stats(cfg.n_chunks);
    for (int c = 0; c < cfg.n_chunks; ++c) {
        stats[c] = kvq_l1_chunk_stat(scores, cfg, c);
    }
    res.rows_l1 = kvq_l1_rows(cfg);

    // candidate set: the m_cand chunk indices with the largest stats
    // (deterministic: ties broken by lower chunk index via stable sort)
    std::vector<int> order(cfg.n_chunks);
    for (int c = 0; c < cfg.n_chunks; ++c) {
        order[c] = c;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return stats[a] > stats[b]; });
    const int m = std::min(cfg.m_cand, cfg.n_chunks);
    order.resize(m);
    std::sort(order.begin(), order.end());
    res.cand_chunks = m;
    res.bar = stats[order.back()];

    // level 2: exact scoring over candidate chunk rows only, global top-k
    res.top_ids.assign(cfg.n_top, -1);
    res.top_vals.assign(cfg.n_top, -INFINITY);
    for (int c : order) {
        std::vector<int> ids;
        std::vector<float> vals;
        res.rows_l2 += kvq_exact_top_range(scores, (int64_t) c*cfg.n_crow, cfg.n_crow, cfg.n_top, ids, vals);
        // merge into the running global top-k
        std::vector<int>   mid(cfg.n_top);
        std::vector<float> mval(cfg.n_top);
        for (int i = 0; i < cfg.n_top; ++i) {
            // tag each candidate with its source so ties keep earlier chunks
            mid[i]   = vals[i] > res.top_vals[i] ? ids[i] : res.top_ids[i];
            mval[i]  = std::max(vals[i], res.top_vals[i]);
        }
        // sort the merged pair descending
        std::vector<int> idx(cfg.n_top);
        for (int i = 0; i < cfg.n_top; ++i) {
            idx[i] = i;
        }
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return mval[a] > mval[b]; });
        for (int i = 0; i < cfg.n_top; ++i) {
            res.top_ids[i]  = mid[idx[i]];
            res.top_vals[i] = mval[idx[i]];
        }
    }
    return res;
}

// recall of the two-level selection vs the exact full scan: fraction of the
// exact global top-n_top rows present in the two-level top-n_top
static inline double kvq_recall(const std::vector<int> & exact_ids, const std::vector<int> & sel_ids) {
    int hit = 0;
    for (int id : exact_ids) {
        if (id >= 0 && std::find(sel_ids.begin(), sel_ids.end(), id) != sel_ids.end()) {
            ++hit;
        }
    }
    const int n = (int) std::count_if(exact_ids.begin(), exact_ids.end(), [](int id) { return id >= 0; });
    return n > 0 ? (double) hit/n : 1.0;
}

// ms/token extrapolation at the measured campaign slope. The gh114 memo
// (docs/gh114-64-110-tier2-mechanism.md) measures the tier-2 coarse scan at
// ~1.07 ms/token per 1K published rows across 16 layers (132 ms/token at
// 122880 published rows, 127.5K cell, R9700). Assumption: both levels pay
// the same per-row slope (they read the same weight rows); the kernel-level
// launch-count savings (16 stripes -> fewer level-2 launches) is NOT
// credited here, so the extrapolation is conservative on the fixed side and
// exact on the per-row side.
static inline double kvq_ms_per_token(int64_t rows, double slope_ms_per_1k = 1.07) {
    return (double) rows/1000.0*slope_ms_per_1k;
}
