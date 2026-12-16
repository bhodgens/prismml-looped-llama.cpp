// gh #121 two-level coarse selection, host half (see the header).

#include "llama-kvq-scan-sel.h"

#include <algorithm>
#include <cmath>

std::vector<int32_t> llama_kvq_scan_select_chunks(const float * score, int n_coarse,
        int n_crow, int n_sink, int top_m) {
    std::vector<int32_t> out;
    if (!score || n_coarse <= 0 || n_crow <= 0 || top_m <= 0) {
        return out;
    }
    // top-M rows among the non-sink rows, fixed order (row id ascending
    // tie-break); the first top-m DISTINCT chunks of that order (one chunk can
    // dominate the top rows - taking distinct chunks spreads the phase-2
    // budget over M chunks, which is what the exact scan of phase 2 visits).
    // -inf rows (sinks and the exact scan's masked rows) never select.
    std::vector<std::pair<float, int32_t>> cand; // (score, row)
    cand.reserve(n_coarse);
    for (int j = 0; j < n_coarse; ++j) {
        if (j >= n_sink && score[j] > -INFINITY) {
            cand.emplace_back(score[j], j);
        }
    }
    std::stable_sort(cand.begin(), cand.end(),
        [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
            return a.first > b.first; // stable: row id ascending on ties
        });
    for (const auto & c : cand) {
        const int32_t t = c.second/n_crow;
        if (out.empty() || out.back() != t) {
            out.push_back(t);
            if ((int) out.size() == top_m) {
                break;
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

llama_kvq_scan_sel llama_kvq_scan_score_rows(const float * q, int64_t q_nb1, int64_t q_nb2,
        int D, int L, int G, int n_rep, float score_log2,
        const float * row_q, int n_coarse, int n_sink) {
    llama_kvq_scan_sel sel;
    sel.score.resize(std::max(0, n_coarse), 0.0f);
    if (n_coarse <= 0) {
        return sel;
    }
    // coarse-row score: max over the queries that share the kv head of the
    // exp2 logit (the kvq_score kernel sums the per-query normalized weights;
    // the max of the exp logits is the same selection order per head).
    for (int g = 0; g < G; ++g) {
        for (int l = 0; l < L; ++l) {
            const float * ql = q + l*q_nb2 + (int64_t) g*n_rep*q_nb1;
            for (int j = 0; j < n_coarse; ++j) {
                if (j < n_sink) {
                    sel.score[j] = -INFINITY;
                    continue;
                }
                float best = -INFINITY;
                for (int r = 0; r < n_rep; ++r) {
                    const float * qr = ql + r*q_nb1;
                    const float * row = row_q + (int64_t) j*D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += qr[d]*row[d];
                    }
                    best = std::max(best, exp2f(score_log2*dot));
                }
                sel.score[j] = std::max(sel.score[j], best);
            }
        }
    }
    return sel;
}
