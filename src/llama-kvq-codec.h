#pragma once

// transform codec for cached K/V rows (plans/kvq C3, leaf 01).
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported from the vendor snapshot (llama-kvq-codec.{h,cpp}, llama-kvq-pack.h).
// One table per (layer, kv head), separately for K and V. The rows are coded
// by the fitter on the CPU; the ggml_kvq_attn op decodes them in-graph.
// Byte-matches the 00T gate stub (tests/kvq-stubs/kvq-stubs.h).

#include "ggml.h"

#include "llama.h"

#include <cstdint>
#include <vector>

struct llama_kvq_table {
    int32_t il   = -1;
    int32_t head = -1;
    bool    is_v = false; // per-token gain
    int32_t n    = 0;

    float gain_den = 0.0f; // sum of component variances before the gain split

    std::vector<float>   mu;    // [n]
    std::vector<float>   fwd;   // [n*n], y[c] = sum_i (x[i] - mu[i]) * fwd[i*n + c]
    std::vector<float>   inv;   // [n*n], x[i] = sum_c y[c] * inv[c*n + i] + mu[i]
    std::vector<float>   sigma; // [n], scale of y (after the gain split for V)
    std::vector<float>   step;  // [n], 0 if bits == 0
    std::vector<uint8_t> bits;  // [n]
};

// out[n*n] += sum over rows of x x^T, row r starts at x + r*stride
LLAMA_API void llama_kvq_gram(const float * x, int64_t n_rows, int32_t n, int64_t stride, double * out, int n_threads);

// symmetric eigen decomposition: a[n*n] row-major in, eigenvectors as columns out; w = eigenvalues, ascending
LLAMA_API bool llama_kvq_eigh(int32_t n, std::vector<double> & a, std::vector<double> & w);

// integer bits per component, sum == round(avg_bits * n), each in [0, max_bits]
LLAMA_API std::vector<uint8_t> llama_kvq_alloc_bits(const std::vector<double> & var, float avg_bits, int max_bits = 8);

// the fit from the moments of the rows: mu [n] the mean of the n_tok rows, cov [n*n] the sum over the rows of (x - mu)(x - mu)^T
// sets all but bits and step; V: sigma is the scale of y before the gain split, the shape scale replaces it before llama_kvq_fit_bits
LLAMA_API bool llama_kvq_fit_cov(llama_kvq_table & t, const float * mu, const double * cov, int64_t n_tok,
                                 int32_t n, const double * metric, bool is_v);

// bits (reverse water-filling of sigma^2) and step from sigma
LLAMA_API void llama_kvq_fit_bits(llama_kvq_table & t, float avg_bits);

// #68 phase 4 anchor-BASIS reuse (loopres delta planes): t takes base's mu/fwd/inv
// (the fit basis), its bits/step are refit at the delta rows' own variances and
// avg_bits; is_v rows get the two-pass gain split on the reused basis. Mirrors the
// sim kvq_ref_fit_reuse; x is n_tok rows of n floats (the delta rows).
LLAMA_API bool llama_kvq_fit_reuse(llama_kvq_table & t, const llama_kvq_table & base, const float * x,
                                   int64_t n_tok, float avg_bits, bool is_v);

// perm[c] = codec component at packed position c: bits descending, ties by codec component
LLAMA_API std::vector<int32_t> llama_kvq_pack_perm(const llama_kvq_table & t);

// words of the codes of a packed row, ceil(sum(bits)/32); a V row in vc has one more word for the gain
LLAMA_API int32_t llama_kvq_pack_words(const llama_kvq_table & t);

// one table in the layout of ggml_kvq_attn: inv [t.n*t.n] i8 (one i2 slice of tab_inv),
// aux [3*t.n] f32 (one i2 slice of tab_aux); row inv[c][:] is stored as int8 with one
// scale per component, the stored step holds the scale
LLAMA_API void llama_kvq_pack_table(const llama_kvq_table & t, int8_t * inv, float * aux);
