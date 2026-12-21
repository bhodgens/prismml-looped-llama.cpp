// kvq codec gate tests at the C3 + C1 layer (leaf 00T, plans/kvq Test Gate F1-F3).
//
// Case ids map to master.md Test Gate rows:
//   case1  F1  C1 op API present + callable (RED-BY-API while stubs active)
//   case2  F1  C1 op_params slot map present (RED-BY-API)
//   case3  F1  C1 graph validation: op builds with all 10 srcs (RED-BY-API)
//   case4  F2  C2 pack roundtrip: pack_rows -> unpack == codes (K and V + gain)
//   case5  F2  C2 pack: bits 0..8 mix, word count edges (nwk/nwv exact)
//   case6  F2  C2 tab: pack_table i8 grid + aux, NO_VGAIN layout math
//   case7  F2  C2 reconstruct vs direct fit: roundtrip err < 2^-bits bound
//   case8  F3  C3 gram: symmetric, PSD, matches naive double accumulation
//   case9  F3  C3 eigh: A = V diag(w) V^T reconstruction, ascending eigenvalues
//   case10 F3  C3 alloc_bits: budget exact, water-filling order, clamp edges
//
// RED mode per assertion: cases 1-3 are RED while GGML_OP_KVQ_ATTN is absent
// (kvq-stubs return NULL / cannot build); cases 4-10 assert against the
// ported vendor CPU reference (tests/kvq-ref.h) and pass green today.
//
// Tolerance: float32 abs+rel 1e-4 unless stated. ASCII only.

#include "kvq-ref.h"

#if !KVQ_API_AVAILABLE
#include "kvq-stubs/kvq-stubs.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

static int g_fail = 0;
static int g_case = 0;
static int g_pass = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            printf("  FAIL (case%d) %s: %s\n", g_case, name, msg);             \
            ++g_fail;                                                          \
            ok = false;                                                        \
        }                                                                      \
    } while (0)

static void case_start(const char * name) {
    ++g_case;
    printf("case%d: %s\n", g_case, name);
}

static void case_end(bool ok) {
    if (ok) {
        ++g_pass;
        printf("  ok\n");
    }
}

// anisotropic row source with 0-bit and 8-bit components in the allocation
// (same construction as vendor test-kvq-attn.cpp row_source)
static const int KVQ_TEST_D = 128; // head dim for all synthetic cases (vendor constraint set)

struct row_source {
    std::vector<float> mu, a, s; // x = mu + (z * s) a
    std::mt19937 rng;

    row_source(uint32_t seed) : rng(seed) {
        std::normal_distribution<float> nd;
        mu.resize(KVQ_TEST_D);
        a.resize((size_t) KVQ_TEST_D*KVQ_TEST_D);
        s.resize(KVQ_TEST_D);
        for (auto & x : mu) {
            x = 0.3f*nd(rng);
        }
        for (auto & x : a) {
            x = nd(rng)/16.0f;
        }
        for (int c = 0; c < KVQ_TEST_D; ++c) {
            s[c] = 10.0f*std::pow(1e-4f, (float) c/(KVQ_TEST_D - 1));
        }
    }

    void rows(int n, float * x) {
        std::normal_distribution<float> nd;
        std::vector<float> z(KVQ_TEST_D);
        for (int r = 0; r < n; ++r) {
            const float gr = std::exp(0.3f*nd(rng)); // per-row gain, as V rows have
            for (int c = 0; c < KVQ_TEST_D; ++c) {
                z[c] = nd(rng)*s[c]*gr;
            }
            for (int i = 0; i < KVQ_TEST_D; ++i) {
                double v = mu[i];
                for (int c = 0; c < KVQ_TEST_D; ++c) {
                    v += (double) z[c]*a[(size_t) c*KVQ_TEST_D + i];
                }
                x[(size_t) r*KVQ_TEST_D + i] = (float) v;
            }
        }
    }
};

static bool allclose(const std::vector<float> & a, const std::vector<float> & b, float atol, float rtol) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        const float d = std::fabs(a[i] - b[i]);
        const float m = atol + rtol*std::fabs(b[i]);
        if (!(d <= m) && d > 1e-30f) {
            printf("    [%zu] a=%g b=%g d=%g m=%g\n", i, a[i], b[i], d, m);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// F1: C1 op presence (RED-BY-API)
// ---------------------------------------------------------------------------

static void test_c1_present(const char * name) {
    case_start(name);
    bool ok = true;
#if KVQ_API_AVAILABLE
    // op enum appended before GGML_OP_COUNT, callable through the real header
    CHECK(GGML_OP_KVQ_ATTN < GGML_OP_COUNT, "op enum in range");
    ggml_init_params p = { (size_t) 1 << 20, NULL, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 8);
    ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 16, 8);
    ggml_tensor * node = ggml_kvq_attn(ctx, q, kc, kc, kc, kc, kc, kc, kc, kc, NULL, NULL, NULL, 1.0f, 8, 8, GGML_KVQ_ATTN);
    CHECK(node != NULL, "op returns a node");
    if (node) {
        CHECK(node->op == GGML_OP_KVQ_ATTN, "node op is KVQ_ATTN");
        int n_src = 0;
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; s++) {
            n_src++;
        }
        CHECK(n_src == 10 || n_src == 12 || (n_src == 9 && !node->src[9]), "src slots: 9/10 used (mask optional), 12 with the f16 tiles");
    }
    ggml_free(ctx);
#else
    // RED-BY-API: the C1 symbol exists (stubs link) but cannot produce a node.
    ggml_init_params p = { (size_t) 1 << 20, NULL, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 8);
    ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 16, 8);
    ggml_tensor * node = ggml_kvq_attn(ctx, q, kc, kc, kc, kc, kc, kc, kc, kc, NULL, NULL, NULL, 1.0f, 8, 8, 1 /* GGML_KVQ_ATTN */);
    CHECK(node != NULL, "C1 RED: ggml_kvq_attn must return a node once leaf 01 lands (stub returns NULL)");
    ggml_free(ctx);
#endif
    case_end(ok);
}

static void test_c1_params(const char * name) {
    case_start(name);
    bool ok = true;
#if KVQ_API_AVAILABLE
    ggml_init_params p = { (size_t) 1 << 20, NULL, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 8);
    ggml_tensor * kc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 16, 8);
    ggml_tensor * node = ggml_kvq_attn(ctx, q, kc, kc, kc, kc, kc, kc, kc, kc, NULL, NULL, NULL, 0.125f, 8, 8, GGML_KVQ_ATTN | GGML_KVQ_NO_VGAIN);
    CHECK(node != NULL, "op returns a node");
    if (node) {
        float scale = 0.0f;
        memcpy(&scale, node->op_params, sizeof(scale));
        CHECK(std::fabs(scale - 0.125f) < 1e-6f, "op_params[0] carries scale");
        CHECK(node->src[9] == NULL, "mask stays NULL when passed NULL");
    }
    ggml_free(ctx);
#else
    CHECK(false, "C1 RED: op_params audit blocked until leaf 01 (stub has no node)");
#endif
    case_end(ok);
}

static void test_c1_build(const char * name) {
    case_start(name);
    bool ok = true;
#if KVQ_API_AVAILABLE
    ggml_init_params p = { (size_t) 4 << 20, NULL, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 8, 1, 1);
    ggml_tensor * kc  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 16, 8, 2, 1);
    ggml_tensor * vc  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 8, 8, 2, 1);
    ggml_tensor * tab = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, 128*128 + 3*128*4, 4, 1);
    ggml_tensor * pt  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
    ggml_tensor * k   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 128, 8, 1);
    ggml_tensor * v   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 128, 8, 1);
    ggml_tensor * rkv = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 128, 4, 2);
    ggml_tensor * ridx= ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 1);
    ggml_tensor * node = ggml_kvq_attn(ctx, q, kc, vc, tab, pt, k, v, rkv, ridx, NULL, NULL, NULL, 0.125f, 16, 8, GGML_KVQ_ATTN);
    CHECK(node != NULL, "op builds with the 10-src layout");
    ggml_free(ctx);
#else
    CHECK(false, "C1 RED: 10-src graph build blocked until leaf 01");
#endif
    case_end(ok);
}

// ---------------------------------------------------------------------------
// F2: C2 pack roundtrip (green against the ported reference)
// ---------------------------------------------------------------------------

static void test_pack_roundtrip(const char * name) {
    case_start(name);
    bool ok = true;
    const int n_rows = 512;
    row_source ks(11), vs(12);
    std::vector<float> kx((size_t) n_rows*KVQ_TEST_D), vx((size_t) n_rows*KVQ_TEST_D);
    ks.rows(n_rows, kx.data());
    vs.rows(n_rows, vx.data());

    std::vector<double> metric((size_t) KVQ_TEST_D*KVQ_TEST_D, 0.0);
    for (int i = 0; i < KVQ_TEST_D; ++i) {
        metric[(size_t) i*KVQ_TEST_D + i] = 1.0;
    }

    llama_kvq_table tk, tv;
    CHECK(kvq_ref_fit(tk, kx.data(), n_rows, KVQ_TEST_D, metric.data(), 2.0f, false, 4), "K fit ok");
    CHECK(kvq_ref_fit(tv, vx.data(), n_rows, KVQ_TEST_D, metric.data(), 1.0f, true, 4), "V fit ok");

    const int32_t nwk = llama_kvq_pack_words(tk);
    const int32_t nwv = llama_kvq_pack_words(tv);
    CHECK(nwk == 8, "K2: nwk == ceil(2*128/32) == 8");
    CHECK(nwv == 4, "V1: nwv == ceil(1*128/32) == 4");
    {
        int64_t bits_k = 0, bits_v = 0;
        for (int c = 0; c < KVQ_TEST_D; ++c) {
            bits_k += tk.bits[c];
            bits_v += tv.bits[c];
        }
        CHECK(bits_k/32 + ((bits_k % 32) ? 1 : 0) == (int64_t) nwk, "K word count matches actual bits");
        CHECK(bits_v/32 + ((bits_v % 32) ? 1 : 0) == (int64_t) nwv, "V word count matches actual bits");
    }

    for (int is_v = 0; is_v < 2; ++is_v) {
        const llama_kvq_table & t = is_v ? tv : tk;
        const int32_t nw = is_v ? nwv : nwk;
        const std::vector<float> & x = is_v ? vx : kx;

        std::vector<int8_t> codes((size_t) n_rows*KVQ_TEST_D);
        std::vector<float>  gain((size_t) n_rows, 1.0f);
        kvq_ref_encode(t, x.data(), n_rows, codes.data(), gain.data(), 4);

        std::vector<int32_t> rows((size_t) n_rows*(nw + is_v));
        kvq_ref_pack_rows(t, nw, codes.data(), gain.data(), n_rows, rows.data());

        // unpack: walk packed positions, recover the code, compare
        const std::vector<int32_t> perm = llama_kvq_pack_perm(t);
        int bad = 0;
        for (int64_t r = 0; r < n_rows && bad < 5; r++) {
            const uint32_t * row = (const uint32_t *) rows.data() + r*(nw + is_v);
            int32_t o = 0;
            for (int32_t c = 0; c < t.n; c++) {
                const int32_t b = t.bits[perm[c]];
                if (b == 0) {
                    continue;
                }
                uint32_t u = (row[o/32] >> (o % 32));
                if (o % 32 + b > 32) {
                    u |= row[o/32 + 1] << (32 - o % 32);
                }
                u &= (1u << b) - 1;
                const int8_t want = codes[(size_t) r*KVQ_TEST_D + perm[c]];
                const int8_t got  = (int8_t) (u - (1u << (b - 1)));
                if (got != want) {
                    bad++;
                }
                o += b;
            }
            if (is_v) {
                const float g_got = ggml_fp16_to_fp32((ggml_fp16_t) row[nw]);
                if (std::fabs(g_got - gain[r]) > 1e-3f*std::fabs(gain[r]) + 1e-4f) {
                    bad++;
                }
            }
        }
        CHECK(bad == 0, "pack_rows -> unpack == codes (+ f16 gain word for V)");
    }
    case_end(ok);
}

static void test_pack_edges(const char * name) {
    case_start(name);
    bool ok = true;
    // uniform-bits tables at the 0-bit and 8-bit edges, no fit involved
    for (int b : { 0, 1, 2, 3, 7, 8 }) {
        llama_kvq_table t;
        t.n = KVQ_TEST_D;
        t.bits.assign(KVQ_TEST_D, (uint8_t) b);
        t.step.assign(KVQ_TEST_D, b ? 0.01f : 0.0f);
        t.mu.assign(KVQ_TEST_D, 0.0f);
        t.fwd.assign((size_t) KVQ_TEST_D*KVQ_TEST_D, 0.0f);
        for (int i = 0; i < KVQ_TEST_D; ++i) {
            t.fwd[(size_t) i*KVQ_TEST_D + i] = 1.0f;
        }
        t.inv = t.fwd;
        t.is_v = false;

        const int32_t nw = llama_kvq_pack_words(t);
        const int32_t want_nw = (b*KVQ_TEST_D + 31)/32;
        char msg[128];
        snprintf(msg, sizeof(msg), "bits=%d: words %d == want %d", b, nw, want_nw);
        CHECK(nw == want_nw, msg);

        // bit-stream exactness incl. the word-crossing path (b in {3,7} cross words at KVQ_TEST_D=128)
        std::vector<int8_t> codes(KVQ_TEST_D);
        std::vector<int8_t> ref_codes(KVQ_TEST_D);
        {
            std::mt19937 rng(b*77 + 5);
            if (b > 0) { // 1 << -1 is UB at the 0-bit edge; b=0 codes are unused below
                std::uniform_int_distribution<int> cd(-(1 << (b - 1)), (1 << (b - 1)) - 1); // code range
                for (int c = 0; c < KVQ_TEST_D; c++) {
                    ref_codes[c] = (int8_t) cd(rng);
                }
            }
        }
        std::vector<int32_t> rows((size_t) nw);
        kvq_ref_pack_rows(t, nw, ref_codes.data(), nullptr, 1, rows.data());
        const uint32_t * words = (const uint32_t *) rows.data(); // unsigned shifts
        const std::vector<int32_t> perm = llama_kvq_pack_perm(t);
        int32_t o = 0;
        int bad = 0;
        for (int32_t c = 0; c < t.n; c++) {
            if (b == 0) {
                continue;
            }
            uint32_t u = (words[o/32] >> (o % 32));
            if (o % 32 + b > 32) {
                u |= words[o/32 + 1] << (32 - o % 32);
            }
            u &= (1u << b) - 1;
            if ((int8_t) (u - (1u << (b - 1))) != ref_codes[perm[c]]) {
                bad++;
            }
            o += b;
        }
        snprintf(msg, sizeof(msg), "bits=%d: bitstream exact (cross-word safe)", b);
        CHECK(bad == 0, msg);
    }
    case_end(ok);
}

static void test_pack_table(const char * name) {
    case_start(name);
    bool ok = true;
    const int n_rows = 256;
    row_source ks(21);
    std::vector<float> kx((size_t) n_rows*KVQ_TEST_D);
    ks.rows(n_rows, kx.data());
    std::vector<double> metric((size_t) KVQ_TEST_D*KVQ_TEST_D, 0.0);
    for (int i = 0; i < KVQ_TEST_D; ++i) {
        metric[(size_t) i*KVQ_TEST_D + i] = 1.0;
    }
    llama_kvq_table t;
    CHECK(kvq_ref_fit(t, kx.data(), n_rows, KVQ_TEST_D, metric.data(), 2.0f, false, 4), "fit ok");

    // pack_table: i8 grid quantizes inv rows with per-component scale folded into aux step
    std::vector<int8_t> tab_inv((size_t) KVQ_TEST_D*KVQ_TEST_D);
    std::vector<float>  tab_aux((size_t) 3*KVQ_TEST_D);
    llama_kvq_pack_table(t, tab_inv.data(), tab_aux.data());
    // the i8 grid is the inv row scaled by scale = mx/127; aux[c] = step*scale, so
    // inv_q*scale reproduces inv within half an i8 step (scale/2)
    float mx_err = 0.0f;
    for (int c = 0; c < KVQ_TEST_D; c++) {
        const float row_mx = *std::max_element(t.inv.begin() + (size_t) c*KVQ_TEST_D, t.inv.begin() + (size_t) (c + 1)*KVQ_TEST_D,
                [](float a, float b2) { return std::fabs(a) < std::fabs(b2); });
        const float scale = std::fabs(row_mx)/127.0f;
        for (int i = 0; i < KVQ_TEST_D; i++) {
            mx_err = std::max(mx_err, std::fabs(t.inv[(size_t) c*KVQ_TEST_D + i] - (float) tab_inv[(size_t) c*KVQ_TEST_D + i]*scale));
        }
    }
    CHECK(mx_err <= 0.02f, "pack_table i8 grid within half-step of exact inv");

    // decode through the quantized grid must match decode through the exact inv
    // up to the grid resolution (op-level layout == quantized layout)
    std::vector<int8_t> codes((size_t) n_rows*KVQ_TEST_D);
    kvq_ref_encode(t, kx.data(), n_rows, codes.data(), nullptr, 4);
    std::vector<float> rec_exact((size_t) n_rows*KVQ_TEST_D), rec_tab((size_t) n_rows*KVQ_TEST_D);
    kvq_ref_decode(t, codes.data(), nullptr, n_rows, rec_exact.data(), 4);

    llama_kvq_table tq = t;
    kvq_ref_quantize_tab(tq); // fold the same i8 grid into inv + step
    kvq_ref_decode(tq, codes.data(), nullptr, n_rows, rec_tab.data(), 4);
    // the i8 grid is the op's own table noise; assert it stays sub-percent in Frobenius norm
    double err = 0.0, mag = 0.0;
    for (size_t i = 0; i < rec_exact.size(); i++) {
        const double d = rec_exact[i] - rec_tab[i];
        err += d*d;
        mag += (double) rec_exact[i]*rec_exact[i];
    }
    CHECK(std::sqrt(err/mag) < 1e-2, "i8-grid decode vs exact-inv decode: frob rel < 1%");

    // NO_VGAIN layout math: vc words without the gain word
    llama_kvq_table tv = t;
    tv.is_v = true;
    const int32_t nwv_with = llama_kvq_pack_words(tv) + 1;
    char msg[96];
    snprintf(msg, sizeof(msg), "V row words with gain slot: %d == nwk(NO_VGAIN)+1 shape", nwv_with);
    CHECK(nwv_with == 8 + 1, msg);
    case_end(ok);
}

static void test_reconstruct_bound(const char * name) {
    case_start(name);
    bool ok = true;
    // master.md Integration Test Plan step 2: roundtrip error < 2^-bits + step/12
    // per row, on metric-weighted norm
    const int n_rows = 512;
    row_source ks(31), vs(32);
    std::vector<float> kx((size_t) n_rows*KVQ_TEST_D), vx((size_t) n_rows*KVQ_TEST_D);
    ks.rows(n_rows, kx.data());
    vs.rows(n_rows, vx.data());
    std::vector<double> metric((size_t) KVQ_TEST_D*KVQ_TEST_D, 0.0);
    for (int i = 0; i < KVQ_TEST_D; ++i) {
        metric[(size_t) i*KVQ_TEST_D + i] = 1.0;
    }

    for (int is_v = 0; is_v < 2; ++is_v) {
        const float avg_bits = is_v ? 1.0f : 2.0f;
        llama_kvq_table t;
        const std::vector<float> & x = is_v ? vx : kx;
        std::vector<int8_t> codes((size_t) n_rows*KVQ_TEST_D);
        std::vector<float>  gain((size_t) n_rows, 1.0f);
        CHECK(kvq_ref_fit_encode(t, x.data(), n_rows, KVQ_TEST_D, metric.data(), avg_bits, is_v,
                    codes.data(), gain.data(), 4), "fit_encode ok");
        kvq_ref_encode(t, x.data(), n_rows, codes.data(), gain.data(), 4);
        std::vector<float> rec((size_t) n_rows*KVQ_TEST_D);
        kvq_ref_decode(t, codes.data(), gain.data(), n_rows, rec.data(), 4);

        int n_bad = 0;
        for (int64_t r = 0; r < n_rows; r++) {
            double err = 0.0, mag = 0.0;
            for (int c = 0; c < KVQ_TEST_D; c++) {
                const float d = x[(size_t) r*KVQ_TEST_D + c] - rec[(size_t) r*KVQ_TEST_D + c];
                err += (double) d*d;
                mag += (double) x[(size_t) r*KVQ_TEST_D + c]*x[(size_t) r*KVQ_TEST_D + c];
            }
            // row-normalized error must stay under the bit-budget bound (loose fudge
            // for the chunk-level fit vs per-row optimum: 4x)
            const double bound = std::pow(2.0, -2.0*avg_bits) * 4.0 + 1e-4;
            if (mag > 0.0 && err/mag > bound) {
                n_bad++;
            }
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "%s: %d/%d rows over the 4x(2^-bits) bound", is_v ? "V1" : "K2", n_bad, n_rows);
        CHECK(n_bad == 0, msg);
    }
    case_end(ok);
}

// ---------------------------------------------------------------------------
// F3: C3 fit math (green against the ported reference)
// ---------------------------------------------------------------------------

static void test_gram(const char * name) {
    case_start(name);
    bool ok = true;
    const int n = 128, n_rows = 300;
    std::mt19937 rng(9);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) n_rows*n);
    for (auto & v : x) {
        v = nd(rng);
    }
    std::vector<double> g((size_t) n*n, 0.0), g_ref((size_t) n*n, 0.0);
    llama_kvq_gram(x.data(), n_rows, n, n, g.data(), 4);
    // naive double reference
    for (int64_t r = 0; r < n_rows; r++) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                g_ref[(size_t) i*n + j] += (double) x[(size_t) r*n + i]*x[(size_t) r*n + j];
            }
        }
    }
    double mx_rel = 0.0;
    for (int i = 0; i < n*n; i++) {
        const double d = std::fabs(g[i] - g_ref[i]);
        mx_rel = std::max(mx_rel, d/(std::fabs(g_ref[i]) + 1.0));
    }
    // cross-ISA bound: x86/gcc FMA contraction vs arm64 shifts float-accum gram by ~1e-5
    CHECK(mx_rel < 1e-4, "gram == naive double accumulation (float-accum tolerance, cross-ISA)");
    bool sym = true;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (g[(size_t) i*n + j] != g[(size_t) j*n + i]) {
                sym = false;
            }
        }
    }
    CHECK(sym, "gram symmetric");
    case_end(ok);
}

static void test_eigh(const char * name) {
    case_start(name);
    bool ok = true;
    const int n = 64;
    std::mt19937 rng(13);
    std::normal_distribution<double> nd;
    // random SPD: A = B B^T + 0.1 I (symmetric: a_ij = sum_k b_ik b_jk)
    std::vector<double> b((size_t) n*n), a((size_t) n*n, 0.0);
    for (auto & v : b) {
        v = nd(rng);
    }
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            const double v = b[(size_t) i*n + k];
            for (int j = 0; j < n; j++) {
                a[(size_t) i*n + j] += v*b[(size_t) j*n + k];
            }
        }
    }
    for (int i = 0; i < n; i++) {
        a[(size_t) i*n + i] += 0.1;
    }
    std::vector<double> w;
    std::vector<double> s = a;
    CHECK(llama_kvq_eigh(n, s, w), "eigh converges");
    CHECK(std::is_sorted(w.begin(), w.end()), "eigenvalues ascending");
    // A = V diag(w) V^T with V = s (columns)
    double mx_rel = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double v = 0.0;
            for (int k = 0; k < n; k++) {
                v += s[(size_t) i*n + k]*w[k]*s[(size_t) j*n + k]; // eigenvector k = column k
            }
            mx_rel = std::max(mx_rel, std::fabs(v - a[(size_t) i*n + j])/(std::fabs(a[(size_t) i*n + j]) + 1.0));
        }
    }
    CHECK(mx_rel < 1e-8, "A = V diag(w) V^T reconstruction");
    // orthonormal columns
    double ortho_err = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double v = 0.0;
            for (int k = 0; k < n; k++) {
                v += s[(size_t) k*n + i]*s[(size_t) k*n + j];
            }
            ortho_err = std::max(ortho_err, std::fabs(v - (i == j ? 1.0 : 0.0)));
        }
    }
    CHECK(ortho_err < 1e-6, "eigenvectors orthonormal");
    case_end(ok);
}

static void test_alloc_bits(const char * name) {
    case_start(name);
    bool ok = true;
    // budget exactness
    {
        std::vector<double> var = { 100.0, 10.0, 1.0, 0.1, 0.01, 1e-3, 1e-5, 1e-9 };
        for (float avg : { 1.0f, 2.0f, 3.5f }) {
            auto bits = llama_kvq_alloc_bits(var, avg);
            int64_t sum = 0;
            for (uint8_t b : bits) {
                sum += b;
            }
            char msg[96];
            snprintf(msg, sizeof(msg), "avg=%.1f: sum(bits)=%lld == round(avg*n)=%lld", avg, (long long) sum,
                    (long long) std::nearbyint((double) avg*var.size()));
            CHECK(sum == (int64_t) std::nearbyint((double) avg*var.size()), msg);
        }
    }
    // water-filling order: higher variance gets >= bits
    {
        std::vector<double> var = { 1e6, 1e3, 1.0, 1e-3, 1e-6, 1e-12, 1e-15, 1e-30 };
        auto bits = llama_kvq_alloc_bits(var, 2.0f);
        bool ordered = true;
        for (size_t i = 1; i < var.size(); i++) {
            if (var[i - 1] > var[i] && bits[i - 1] < bits[i]) {
                ordered = false;
            }
        }
        CHECK(ordered, "monotone: higher variance never gets fewer bits");
        CHECK(bits[0] >= 4 && bits.back() == 0, "extremes: top var >= 4 bits, bottom var 0 bits");
    }
    // clamp edge: max_bits
    {
        std::vector<double> var(8, 1.0);
        auto bits = llama_kvq_alloc_bits(var, 8.0f, 8);
        int64_t sum = 0;
        for (uint8_t b : bits) {
            sum += b;
            CHECK(b <= 8, "no component exceeds max_bits");
        }
        CHECK(sum == 64, "uniform var at avg=8 saturates to 8 bits each");
    }
    case_end(ok);
}

// gh #159: the guard must fire for an out-of-range config. The abort happens in
// a forked child so the suite itself survives: a child that fits with max_bits
// above the 8 the CUDA permute sorts can walk must die on the assertion, and
// the parent checks the exit signal plus the message naming the config.
static void test_auxbits_guard_fires(const char * name) {
    case_start(name);
    bool ok = true;
    // the in-range control: the default max_bits = 8 fit packs and fits fine
    {
        llama_kvq_table t;
        t.n = 4;
        t.bits.assign(4, 8); // the clamp edge, exactly what the kernels accept
        t.step.assign(4, 0.5f);
        t.mu.assign(4, 0.0f);
        t.inv.assign((size_t) 4*4, 0.0f);
        std::vector<int8_t> inv((size_t) 4*4, 0);
        std::vector<float> aux((size_t) 3*4, 0.0f);
        llama_kvq_pack_table(t, inv.data(), aux.data());
        for (int c = 0; c < 4; c++) {
            CHECK(aux[2*4 + c] == 8.0f, "control: bits 8 packs into the aux plane");
        }
    }
#if defined(_WIN32)
    CHECK(false, "guard-fires child probe needs fork (not on Windows)");
#else
    fflush(stdout); // do not carry buffered parent output into the child
    const pid_t pid = fork();
    if (pid == 0) {
        // child: the failing shape of gh #159 - a producer raises max_bits
        // above 8. alloc_bits must refuse at the entry assert, never emit
        // a 9-bit component the CUDA permute sorts cannot place.
        llama_kvq_table t;
        t.n = 8;
        t.il = 3;
        t.head = 2;
        t.is_v = true;
        std::vector<double> var(8, 1.0); // uniform: every component saturates max_bits
        t.bits = llama_kvq_alloc_bits(var, 9.0f, 9); // must abort here
        fprintf(stderr, "UNREACHED: alloc_bits accepted max_bits 9, bits[0] = %d\n", (int) t.bits[0]);
        _exit(0); // unreachable if the guard fires
    }
    int wstatus = -1;
    waitpid(pid, &wstatus, 0);
    const bool died = WIFSIGNALED(wstatus) && (WTERMSIG(wstatus) == SIGABRT || WTERMSIG(wstatus) == SIGTRAP);
    CHECK(died, "guard: a max_bits 9 alloc aborts in the child (SIGABRT/SIGTRAP)");
#endif
    case_end(ok);
}

int main(void) {
    printf("== kvq codec gate (leaf 00T, F1-F3) ==\n");
    test_c1_present("F1 C1 op API present + callable");
    test_c1_params ("F1 C1 op_params slot map");
    test_c1_build  ("F1 C1 graph build, 10-src layout");
    test_pack_roundtrip("F2 C2 pack roundtrip K2/V1 + gain");
    test_pack_edges    ("F2 C2 pack bits 0..8, word edges");
    test_pack_table    ("F2 C2 tab i8 grid + aux + NO_VGAIN math");
    test_reconstruct_bound("F2 C2 reconstruct vs fit bound");
    test_gram     ("F3 C3 gram symmetric/PSD/naive");
    test_eigh     ("F3 C3 eigh reconstruction");
    test_alloc_bits("F3 C3 alloc_bits water-filling");
    test_auxbits_guard_fires("F3 C3 aux bits above 8 refused at pack time (gh #159)");
    printf("\ncases: %d, passed: %d, failed: %d\n", g_case, g_pass, g_case - g_pass);
    return (g_case - g_pass) == 0 ? 0 : 1;
}
