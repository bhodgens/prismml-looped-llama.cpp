#pragma once

// gh #121: two-level coarse selection, host half (knob + chunk scoring + top-M
// selection). Score all coarse rows cheaply, then run the exact coarse scan
// only on the chunks of the top-M rows. The device half (top-M hook in the
// coarse launch seam) is NOT wired in this leaf: the knob stays default OFF
// and the hook is a stub until the recall cell (exact-vs-full on real dumps,
// C5b basis per #103) and the 127K x3 token-period cell land. The design and
// the exact kernel edits are in the branch report (gh121-impl report file).

#include <cstdint>
#include <cstdlib>
#include <vector>

// The gating knob + the top-M count: default OFF (quality-affecting selection
// change; the issue is explicit that the recall cell gates the default).
// LLAMA_KVQ_TWO_LEVEL_SCAN=<M>: M >= 1 enables with top-M chunks ("1" == the
// issue's M=4 shape only if M is set to 4; the default M when the value is
// not a positive integer is 4). "0" or garbage is OFF.
struct llama_kvq_scan_cfg {
    bool enabled = false;
    int  top_m   = 4; // scan exactly only the top-M chunks by cheap score

    static llama_kvq_scan_cfg from_env() {
        llama_kvq_scan_cfg c;
        const char * e = getenv("LLAMA_KVQ_TWO_LEVEL_SCAN");
        if (!e || e[0] == '\0') {
            return c; // off unless the env names a positive M
        }
        const int m = atoi(e);
        if (m <= 0) {
            return c; // "0" and garbage are off
        }
        c.enabled = true;
        c.top_m   = m;
        return c;
    }
};

// Result of the phase-1 scoring pass: one f32 score per coarse row (sinks
// -inf, layout [n_coarse]), plus the deduped ascending chunk ids that hold
// the top-M rows (the exact scan of phase 2 visits exactly these chunks).
struct llama_kvq_scan_sel {
    std::vector<float> score;   // [n_coarse]
    std::vector<int32_t> chunks; // ascending, deduped, size <= M
};

// Host reference of the phase-1 scorer: score row j as the max over its
// n_rep queries of exp2f(score_log2 * q_dot_row) with -inf rows passed
// through. Same math the kvq_score device kernel folds after the coarse
// weights are in; the sync with the real per-chunk softmax is what the
// recall cell has to prove. n_rep queries share one coarse-row score.
llama_kvq_scan_sel llama_kvq_scan_score_rows(const float * q, int64_t q_nb1, int64_t q_nb2,
    int D, int L, int G, int n_rep, float score_log2,
    const float * row_q, // [n_coarse, D] row q . components (host-computed)
    int n_coarse, int n_sink);

// The selection half, standalone on any score vector: the first top-M
// DISTINCT chunks by best-row score (descending, row id ascending on ties).
// Distinct chunks: one chunk can dominate the top rows, and phase 2's exact
// budget is M chunks - so the selection spreads it over M chunks. This is
// the piece the CPU pins exercise: given the scores the full exact scan
// would see, the selected chunk set must contain the chunk of the globally
// best row and stay deterministic; the device kernel's cheap scores are
// what the recall cell measures.
std::vector<int32_t> llama_kvq_scan_select_chunks(const float * score, int n_coarse,
    int n_crow, int n_sink, int top_m);
