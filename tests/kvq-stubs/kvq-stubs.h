// kvq stub declarations - leaf 00T test gate (plans/kvq/master.md).
//
// Declares the C1/C3 contracts byte-exactly as ggml/src will expose them
// after leaf 01 lands. The real headers lack them today, so the kvq tests
// compile against these declarations. Unlike the posmask gate, the C3 CPU
// codec symbols ARE provided (by tests/kvq-ref.h) so the codec math is
// assertable green today; only the C1 op rows are RED-BY-API: they route
// through stub definitions (tests/kvq-stubs/kvq-stubs.cpp) that fail the
// case instead of passing vacuously while GGML_OP_KVQ_ATTN is absent.
//
// Leaf 01 flips KVQ_API_AVAILABLE (ggml.h defines GGML_OP_KVQ_ATTN + the
// ggml_kvq_attn declaration; src/llama-kvq-codec.h lands) - this header then
// defers to the real declarations and the stub TU compiles away.
//
// Included by tests only. Do NOT include from production code.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// flip marker: leaf 01 defines GGML_KVQ_API in ggml/include/ggml.h
// (a #define - enum values are not visible to the preprocessor)
#if defined(GGML_KVQ_API)
#define KVQ_API_AVAILABLE 1
#else
#define KVQ_API_AVAILABLE 0
#endif

#if !KVQ_API_AVAILABLE

#ifdef __cplusplus
extern "C" {
#endif

// ---- C1: ggml kvq op (byte-match master.md C1) ----
enum ggml_kvq_mode {
    GGML_KVQ_ATTN       = 1,
    GGML_KVQ_SCORE      = 2,
    GGML_KVQ_ATTN_LSE   = 3,
    GGML_KVQ_SCORE_TOPK = 4,
    GGML_KVQ_NO_VGAIN   = 0x100
};
#define GGML_KVQ_MAX_STREAM 8

GGML_API struct ggml_tensor * ggml_kvq_attn(
        struct ggml_context * ctx,
        struct ggml_tensor * q,     // [D, n_head, L, S]       f32
        struct ggml_tensor * kc,    // [nwk, C, G, n_pages]    i32 (packed K codes)
        struct ggml_tensor * vc,    // [nwv(+1), C, G, n_pages] i32 (packed V codes)
        struct ggml_tensor * tab,   // [D*D + 3*D*4, 2*G, n_pages] i8 (codec tables)
        struct ggml_tensor * pt,    // [n_chunk_max, S]        i32 (page table)
        struct ggml_tensor * k,     // [D, n_tail, G, S]       q8_0 tail K
        struct ggml_tensor * v,     // [D, n_tail, G, S]       q8_0 tail V
        struct ggml_tensor * rkv,   // [D, cap, G, 2*S]        q8_0 resident K/V
        struct ggml_tensor * ridx,  // [cap, G, S]             i32
        struct ggml_tensor * mask,  // [n_kv, L, 1, S]         f16, optional NULL
        float scale, int n_coarse, int n_chunk_rows, int mode,
        struct ggml_tensor * loopres_plane_k,
        struct ggml_tensor * loopres_plane_v,
        struct ggml_tensor * loopres_dtab);

#ifdef __cplusplus
}
#endif

// ---- C3: CPU codec API (byte-match master.md C3; defined by tests/kvq-ref.h
// ---- in the ported flavor, so these are declarations only here) ----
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

void     llama_kvq_gram(const float * x, int64_t n_rows, int32_t n, int64_t stride, double * out, int n_threads);
bool     llama_kvq_eigh(int32_t n, std::vector<double> & a, std::vector<double> & w);
std::vector<uint8_t> llama_kvq_alloc_bits(const std::vector<double> & var, float avg_bits, int max_bits = 8);
bool     llama_kvq_fit_cov(llama_kvq_table & t, const float * mu, const double * cov, int64_t n_tok,
                           int32_t n, const double * metric, bool is_v);
void     llama_kvq_fit_bits(llama_kvq_table & t, float avg_bits);
std::vector<int32_t> llama_kvq_pack_perm(const llama_kvq_table & t);
int32_t  llama_kvq_pack_words(const llama_kvq_table & t);
void     llama_kvq_pack_table(const llama_kvq_table & t, int8_t * inv, float * aux);

#endif // !KVQ_API_AVAILABLE
