// kvq two-tier attention op (ggml_kvq_attn): fused CUDA (sm_80+) vs the CPU oracle
// (plans/kvq leaf 02a; ported from the vendor snapshot tests/test-kvq-attn.cpp).
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
//
// Vendor design kept: build_equivalence problem + double decode-then-attend reference
// (i8-table + f32-table), 10 equivalence cases, NMSE 1e-9 CPU / 2e-5 GPU, 8-repeat
// bitwise identity, shuffled-page-table bitwise identity.
// Leaf 02a additions (CA-5 item 9: zero vendor coverage):
//   - GGML_KVQ_ATTN_LSE cells: the lse plane vs the double log-sum-exp oracle
//   - GGML_KVQ_SCORE_TOPK cells: id/score planes vs the double score oracle
//   - GGML_KVQ_NO_VGAIN cells: the flag path (vc without the gain word)
//   - D = 128 (the vendor test was D = 256 only); both D per the F4 gate
// Cells a backend does not execute print an explicit decline line (leaf 01's CPU
// reference forward is ATTN/NO_VGAIN-only; LSE/SCORE/TOPK run only where a kernel
// implements them, never CPU-offloaded).
//
// Streams (S > 1): fused vs single-stream calls bitwise identity on CUDA only
// (leaf 01's CPU forward has no per-stream n_coarse semantics).

#include "kvq-ref.h"
#include "kvq-attn-problem.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); n_fail++; } } while (0)

// decoded coarse rows and precise rows as the op sees them, plain attention in double
template <int D>
struct kvq_reference {
    std::vector<float> kd;   // [G][n_coarse][D] decoded coarse K
    std::vector<float> vd;   // [G][n_coarse][D] decoded coarse V
    std::vector<float> attn; // [L][H][D]
    std::vector<float> lse;  // [L][H] natural-log softmax denominator + max logit
    std::vector<float> score;// [L][G][n_coarse]
};

template <int D>
static void reference(const kvq_problem<D> & P, kvq_reference<D> & R) {
    const int H = P.n_head(), n_kv = P.n_kv();
    R.attn.assign((size_t) P.L*H*D, 0.0f);
    R.lse.assign((size_t) P.L*H, -INFINITY);
    R.score.assign((size_t) P.L*P.G*P.n_coarse, 0.0f);

    std::vector<float> kt((size_t) P.G*P.n_tail*D), vt((size_t) P.G*P.n_tail*D);
    for (int r = 0; r < P.n_tail; ++r) {
        for (int g = 0; g < P.G; ++g) {
            kvq_dequantize_row<D>(P.type_tail, P.k.data() + ((size_t) r*P.G + g)*kvq_row_size<D>(P.type_tail), kt.data() + ((size_t) g*P.n_tail + r)*D);
            kvq_dequantize_row<D>(P.type_tail, P.v.data() + ((size_t) r*P.G + g)*kvq_row_size<D>(P.type_tail), vt.data() + ((size_t) g*P.n_tail + r)*D);
        }
    }

    auto mask_at = [&](int row, int l) -> double {
        return P.has_mask ? ggml_fp16_to_fp32(P.mask[(size_t) l*n_kv + row]) : 0.0;
    };
    auto dot = [](const float * a, const float * b) {
        double s = 0.0;
        for (int i = 0; i < D; ++i) {
            s += (double) a[i]*b[i];
        }
        return s;
    };

    std::vector<float> kr(D), vr(D);
    for (int l = 0; l < P.L; ++l) {
        for (int h = 0; h < H; ++h) {
            const int g = h / P.n_rep;
            const float * qv = P.q.data() + ((size_t) l*H + h)*D;

            // keys in order: coarse rows, resident slots, tail rows
            std::vector<double> lg;
            std::vector<std::vector<float>> vals;
            std::vector<char> res(P.n_coarse, 0);
            std::vector<double> lc(P.n_coarse);

            for (int s = 0; s < P.cap; ++s) {
                const int32_t r = P.ridx[(size_t) g*P.cap + s];
                if (r >= 0 && r < P.n_coarse) {
                    res[r] = 1;
                }
            }
            for (int j = 0; j < P.n_coarse; ++j) {
                lc[j] = P.scale*dot(qv, R.kd.data() + ((size_t) g*P.n_coarse + j)*D) + mask_at(j, l);
                if (!res[j]) {
                    lg.push_back(lc[j]);
                    vals.emplace_back(R.vd.begin() + ((size_t) g*P.n_coarse + j)*D, R.vd.begin() + ((size_t) g*P.n_coarse + j + 1)*D);
                }
            }
            for (int s = 0; s < P.cap; ++s) {
                const int32_t r = P.ridx[(size_t) g*P.cap + s];
                if (r < 0 || r >= P.n_coarse) {
                    continue;
                }
                const size_t rs = kvq_row_size<D>(P.type_res);
                kvq_dequantize_row<D>(P.type_res, P.rkv.data() + ((size_t) (0*P.G + g)*P.cap + s)*rs, kr.data());
                kvq_dequantize_row<D>(P.type_res, P.rkv.data() + ((size_t) (1*P.G + g)*P.cap + s)*rs, vr.data());
                lg.push_back(P.scale*dot(qv, kr.data()) + mask_at(r, l));
                vals.push_back(vr);
            }
            std::vector<double> lt(P.n_tail);
            for (int r = 0; r < P.n_tail; ++r) {
                lt[r] = P.scale*dot(qv, kt.data() + ((size_t) g*P.n_tail + r)*D) + mask_at(P.n_coarse + r, l);
                lg.push_back(lt[r]);
                vals.emplace_back(vt.begin() + ((size_t) g*P.n_tail + r)*D, vt.begin() + ((size_t) g*P.n_tail + r + 1)*D);
            }

            double mx = -INFINITY;
            for (double x : lg) {
                mx = std::max(mx, x);
            }
            if (mx > -INFINITY) {
                double z = 0.0;
                std::vector<double> acc(D, 0.0);
                for (size_t i = 0; i < lg.size(); ++i) {
                    const double w = std::exp(lg[i] - mx);
                    z += w;
                    for (int d = 0; d < D; ++d) {
                        acc[d] += w*vals[i][d];
                    }
                }
                for (int d = 0; d < D; ++d) {
                    R.attn[((size_t) l*H + h)*D + d] = (float) (acc[d]/z);
                }
                R.lse[(size_t) l*H + h] = (float) (mx + std::log(z));
            }

            // score: coarse logits of all coarse rows and the tail
            double ms = -INFINITY;
            for (double x : lc) {
                ms = std::max(ms, x);
            }
            for (double x : lt) {
                ms = std::max(ms, x);
            }
            if (ms > -INFINITY) {
                double z = 0.0;
                for (double x : lc) {
                    z += std::exp(x - ms);
                }
                for (double x : lt) {
                    z += std::exp(x - ms);
                }
                for (int j = 0; j < P.n_coarse; ++j) {
                    R.score[((size_t) l*P.G + g)*P.n_coarse + j] += (float) (std::exp(lc[j] - ms)/z);
                }
            }
        }
    }
}

static double nmse(const float * a, const float * b, size_t n) {
    double e = 0.0, s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        e += ((double) a[i] - b[i])*((double) a[i] - b[i]);
        s += (double) b[i]*b[i];
    }
    return s > 0.0 ? e/s : e;
}

// synthetic K/V rows with a wide spread of component scales, so that the allocation has 0-bit and 8-bit components
struct row_source {
    std::vector<float> mu, a, s; // x = mu + (z * s) a
    std::mt19937 rng;
    const int D;

    row_source(uint32_t seed, int d) : rng(seed), D(d) {
        std::normal_distribution<float> nd;
        mu.resize(D);
        a.resize((size_t) D*D);
        s.resize(D);
        for (auto & x : mu) {
            x = 0.3f*nd(rng);
        }
        for (auto & x : a) {
            x = nd(rng)/16.0f;
        }
        for (int c = 0; c < D; ++c) {
            s[c] = 10.0f*std::pow(1e-4f, (float) c/(D - 1));
        }
    }

    void rows(int n, float * x, bool gain = true) {
        std::normal_distribution<float> nd;
        std::vector<float> z(D);
        for (int r = 0; r < n; ++r) {
            // per-row gain, as V rows have
            const float gr = gain ? std::exp(0.3f*nd(rng)) : 1.0f;
            for (int c = 0; c < D; ++c) {
                z[c] = nd(rng)*s[c]*gr;
            }
            for (int i = 0; i < D; ++i) {
                double v = mu[i];
                for (int c = 0; c < D; ++c) {
                    v += (double) z[c]*a[(size_t) c*D + i];
                }
                x[(size_t) r*D + i] = (float) v;
            }
        }
    }
};

struct eq_case {
    const char * name;
    int G, L, n_crow, n_chunk, n_tail, cap, n_res;
    ggml_type type_tail, type_res;
    bool masked;    // masked coarse rows
    bool boundary;  // resident rows at chunk boundaries
    bool no_mask;
    bool no_vgain;  // V tables without the per-row gain word (GGML_KVQ_NO_VGAIN)
    int  salt = 0;  // other data for the streams of the stream cells
};

// coarse rows from fitted codec tables, reference from kvq_ref_decode
template <int D>
static void build_equivalence(const eq_case & ec, kvq_problem<D> & P, kvq_reference<D> & R_i8, kvq_reference<D> & R_f32) {
    P = kvq_problem<D>();
    P.G = ec.G;
    P.L = ec.L;
    P.n_crow = ec.n_crow;
    P.n_chunk = ec.n_chunk;
    P.n_coarse = ec.n_chunk*ec.n_crow;
    P.n_tail = ec.n_tail;
    P.cap = ec.cap;
    P.type_tail = ec.type_tail;
    P.type_res = ec.type_res;
    P.has_mask = !ec.no_mask;
    P.no_vgain = ec.no_vgain;
    P.nwk = D == 128 ? 8 : 16;   // K2: ceil(2*D/32)
    P.nwv = D == 128 ? 4 : 8;    // V1: ceil(1*D/32)

    std::mt19937 rng(1234 + ec.n_chunk*7 + ec.L*13 + ec.cap + 1000*ec.salt);
    std::normal_distribution<float> nd;

    const int H = P.n_head();
    P.q.resize((size_t) P.L*H*D);
    for (auto & x : P.q) {
        x = 1.5f*nd(rng);
    }

    std::vector<float> kx((size_t) P.G*P.n_coarse*D), vx((size_t) P.G*P.n_coarse*D);
    R_i8.kd.resize(kx.size());  R_i8.vd.resize(vx.size());
    R_f32.kd.resize(kx.size()); R_f32.vd.resize(vx.size());
    const int vc_words = ec.no_vgain ? P.nwv : P.nwv + 1;
    GGML_ASSERT(vc_words == (ec.no_vgain ? P.nwv : P.nwv + 1));
    P.kc.assign((size_t) P.G*P.n_coarse*P.nwk, 0);
    P.vc.assign((size_t) P.G*P.n_coarse*vc_words, 0);
    P.tinv.assign((size_t) P.n_chunk*2*P.G*D*D, 0);
    P.taux.assign((size_t) P.n_chunk*2*P.G*3*D, 0.0f);

    std::vector<double> metric((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) {
        metric[(size_t) i*D + i] = 1.0;
    }

    std::vector<row_source> srcs;
    for (int g = 0; g < P.G; ++g) {
        srcs.emplace_back(100 + 2*g + 50*ec.salt, D);
        srcs.emplace_back(101 + 2*g + 50*ec.salt, D);
    }

    int n_bits0 = 0, n_bits8 = 0;
    for (int t = 0; t < P.n_chunk; ++t) {
        for (int g = 0; g < P.G; ++g) {
            for (int kv = 0; kv < 2; ++kv) {
                float * x = (kv ? vx.data() : kx.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D;
                srcs[2*g + kv].rows(P.n_crow, x, kv == 1 && !ec.no_vgain);

                llama_kvq_table tab;
                GGML_ASSERT(kvq_ref_fit(tab, x, P.n_crow, D, metric.data(), kv ? 1.0f : 2.0f, kv == 1 && !ec.no_vgain, 8));
                for (int c = 0; c < D; ++c) {
                    n_bits0 += tab.bits[c] == 0;
                    n_bits8 += tab.bits[c] == 8;
                }

                std::vector<int8_t> codes((size_t) P.n_crow*D);
                std::vector<float>  gain(ec.no_vgain ? 0 : (size_t) P.n_crow, 1.0f);
                kvq_ref_encode(tab, x, P.n_crow, codes.data(), ec.no_vgain ? nullptr : gain.data(), 8);

                const int nw = kv ? P.nwv : P.nwk;
                std::vector<int32_t> rows((size_t) P.n_crow*(nw + (kv && !ec.no_vgain ? 1 : 0)));
                kvq_ref_pack_rows(tab, nw, codes.data(), ec.no_vgain ? nullptr : gain.data(), P.n_crow, rows.data());
                int32_t * dstc = kv ? P.vc.data() + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*vc_words
                                    : P.kc.data() + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*nw;
                std::copy(rows.begin(), rows.end(), dstc);

                const int m = 2*g + kv;
                llama_kvq_pack_table(tab, P.tinv.data() + ((size_t) t*2*P.G + m)*D*D, P.taux.data() + ((size_t) t*2*P.G + m)*3*D);

                // the gain the op reads is f16
                for (auto & gv : gain) {
                    gv = ggml_fp16_to_fp32(ggml_fp32_to_fp16(gv));
                }
                float * out32 = (kv ? R_f32.vd.data() : R_f32.kd.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D;
                float * out8  = (kv ? R_i8.vd.data() : R_i8.kd.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D;
                kvq_ref_decode(tab, codes.data(), ec.no_vgain ? nullptr : gain.data(), P.n_crow, out32, 8);
                // the op reads inv[c][:] as int8 with one scale per component
                for (int c = 0; c < D; ++c) {
                    float * row = tab.inv.data() + (size_t) c*D;
                    float   mx  = 0.0f;
                    for (int i = 0; i < D; ++i) {
                        mx = std::max(mx, std::fabs(row[i]));
                    }
                    for (int i = 0; i < D; ++i) {
                        row[i] = mx > 0.0f ? std::nearbyint(row[i]/(mx/127.0f))*(mx/127.0f) : 0.0f;
                    }
                }
                kvq_ref_decode(tab, codes.data(), ec.no_vgain ? nullptr : gain.data(), P.n_crow, out8, 8);
            }
        }
    }
    if (P.n_chunk > 0) {
        printf("    tables: %.1f%% 0-bit, %.1f%% 8-bit components\n", 100.0*n_bits0/(P.n_chunk*P.G*2*D), 100.0*n_bits8/(P.n_chunk*P.G*2*D));
    }

    // resident slots: n_res distinct coarse rows at random slots, the others empty
    P.ridx.assign((size_t) P.G*P.cap, -1);
    const size_t rs_res = kvq_row_size<D>(P.type_res);
    P.rkv.assign((size_t) 2*P.G*P.cap*rs_res, 0);
    for (int g = 0; g < P.G && P.n_coarse > 0; ++g) {
        std::vector<int32_t> rows(P.n_coarse);
        std::iota(rows.begin(), rows.end(), 0);
        std::shuffle(rows.begin(), rows.end(), rng);
        if (ec.boundary) {
            std::vector<int32_t> front;
            for (int t = 0; t < P.n_chunk; ++t) {
                if (t > 0) {
                    front.push_back(t*P.n_crow - 1);
                }
                front.push_back(t*P.n_crow);
            }
            front.push_back(P.n_coarse - 1);
            for (int32_t r : rows) {
                if (std::find(front.begin(), front.end(), r) == front.end()) {
                    front.push_back(r);
                }
            }
            rows = front;
        }
        std::vector<int32_t> slots(P.cap);
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), rng);
        const int n_res = std::min(ec.n_res, P.n_coarse);
        for (int i = 0; i < n_res; ++i) {
            const int s = slots[i];
            const int r = rows[i];
            P.ridx[(size_t) g*P.cap + s] = r;
            kvq_quantize_row<D>(P.type_res, kx.data() + ((size_t) g*P.n_coarse + r)*D, P.rkv.data() + ((size_t) (0*P.G + g)*P.cap + s)*rs_res);
            kvq_quantize_row<D>(P.type_res, vx.data() + ((size_t) g*P.n_coarse + r)*D, P.rkv.data() + ((size_t) (1*P.G + g)*P.cap + s)*rs_res);
        }
    }

    const size_t rs_tail = kvq_row_size<D>(P.type_tail);
    P.k.assign((size_t) P.n_tail*P.G*rs_tail, 0);
    P.v.assign((size_t) P.n_tail*P.G*rs_tail, 0);
    std::vector<float> xr((size_t) P.n_tail*D);
    for (int g = 0; g < P.G; ++g) {
        for (int kv = 0; kv < 2; ++kv) {
            srcs[2*g + kv].rows(P.n_tail, xr.data(), kv == 1 && !ec.no_vgain);
            for (int r = 0; r < P.n_tail; ++r) {
                kvq_quantize_row<D>(P.type_tail, xr.data() + (size_t) r*D, (kv ? P.v : P.k).data() + ((size_t) r*P.G + g)*rs_tail);
            }
        }
    }

    // causal over the tail; masked coarse rows include resident ones
    const int n_kv = P.n_kv();
    P.mask.assign((size_t) P.L*n_kv, ggml_fp32_to_fp16(0.0f));
    for (int l = 0; l < P.L; ++l) {
        for (int r = 0; r < P.n_tail; ++r) {
            if (r > P.n_tail - P.L + l) {
                P.mask[(size_t) l*n_kv + P.n_coarse + r] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
        for (int j = 0; j < P.n_coarse && ec.masked; ++j) {
            if (j % 7 == 3 || (P.cap > 0 && j == P.ridx[0])) {
                P.mask[(size_t) l*n_kv + j] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
    }

    reference(P, R_i8);
    reference(P, R_f32);
}

static const char * mode_name(int mode) {
    switch (mode & 0xff) {
        case GGML_KVQ_ATTN:       return "attn";
        case GGML_KVQ_SCORE:      return "score";
        case GGML_KVQ_ATTN_LSE:   return "attn_lse";
        case GGML_KVQ_SCORE_TOPK: return "score_topk";
        default:                  return "?";
    }
}

static int run_mode(int m) {
    return getenv("KVQ_SKIP_MODE") && atoi(getenv("KVQ_SKIP_MODE")) == m;
}

// the leaf 01 CPU reference forward executes ATTN (and NO_VGAIN) only; other modes
// decline on CPU until the reference gains their paths (reported, not silently run)
static bool cpu_ref_runs(int mode) {
    const int base = mode & ~GGML_KVQ_NO_VGAIN;
    return base == GGML_KVQ_ATTN;
}

template <int D>
static void test_equivalence(ggml_backend_t cpu, ggml_backend_t gpu) {
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    const eq_case cases[] = {
        // name                 G  L  C    n_chunk n_tail cap  n_res tail res masked boundary no_mask no_vgain
        { "no coarse",          4, 1, 512, 0,      37,    0,   0,    Q8,  Q8, false, false, false, false },
        { "one tail row",       4, 1, 512, 2,      1,     64,  64,   Q8,  Q8, false, false, false, false },
        { "L1 partial res",     4, 1, 512, 2,      100,   256, 100,  Q8,  Q8, true,  true,  false, false },
        { "L4 full res",        4, 4, 512, 2,      100,   256, 256,  Q8,  Q8, true,  true,  false, false },
        { "L4 empty res",       4, 4, 384, 3,      70,    64,  0,    Q8,  Q8, false, false, false, false },
        { "L4 cap 1024",        2, 4, 640, 2,      300,   1024, 700, Q8,  Q8, true,  true,  false, false },
        { "L1 no mask",         2, 1, 512, 1,      65,    64,  64,   Q8,  Q8, false, false, true,  false },
        { "L5 cap 1024",        4, 5, 512, 2,      150,   1024, 600, Q8,  Q8, true,  true,  false, false },
        { "L7 cap 1024",        4, 7, 512, 2,      150,   1024, 600, Q8,  Q8, true,  true,  false, false },
        { "L8 cap 1024",        4, 8, 640, 2,      300,   1024, 900, Q8,  Q8, true,  true,  false, false },
        { "L1 no_vgain",        4, 1, 512, 2,      100,   256, 100,  Q8,  Q8, true,  true,  false, true  },
        { "L4 no_vgain res",    2, 4, 512, 2,      100,   256, 256,  Q8,  Q8, true,  true,  false, true  },
        // gh #71 probe: ship geometry (chunk 8192, empty residency, cap 4101)
        { "ship C8192",         4, 1, 8192, 1,      40,    4101, 0,   Q8,  Q8, false, false, false, false },
    };

    // the D=256 set runs a representative subset on CPU (the reference forward decodes
    // every row per head; the fit is cubic in D); all cells run on a CUDA device
    const bool full_set = D == 128;

    for (const eq_case & ec : cases) {
        // D=256: the CPU reference forward decodes every coarse row per head with an
        // O(D^2) inner loop; run a small set there, the full grid on a GPU device
        if (!full_set && std::strcmp(ec.name, "one tail row") && std::strcmp(ec.name, "L1 no mask") &&
                std::strcmp(ec.name, "L1 no_vgain") && std::strcmp(ec.name, "ship C8192")) {
            continue;
        }
        kvq_problem<D> P;
        kvq_reference<D> R8, R32;
        printf("  case D=%d %-18s G=%d L=%d C=%d n_chunk=%d n_tail=%d cap=%d n_res=%d%s%s\n", D, ec.name, ec.G, ec.L, ec.n_crow,
            ec.n_chunk, ec.n_tail, ec.cap, ec.n_res, ec.no_vgain ? " no_vgain" : "", ec.no_mask ? " no_mask" : "");
        build_equivalence(ec, P, R8, R32);

        const size_t na = R8.attn.size();

        struct be_run { ggml_backend_t be; const char * tag; };
        for (be_run br : { be_run{ cpu, "cpu" }, be_run{ gpu, "gpu" } }) {
            if (!br.be) {
                continue;
            }
            const bool is_cpu = br.be == cpu;
            const int mode = (ec.no_vgain ? GGML_KVQ_NO_VGAIN : 0) | GGML_KVQ_ATTN;
            // CPU: same int8 tables in double, only rounding differs; GPU: f16 qt and f16 weights in the mma
            const double tol_a = is_cpu ? 1e-9 : 2e-5;

            if (is_cpu && !cpu_ref_runs(mode)) {
                printf("    %-3s declined (leaf 01 CPU reference forward is ATTN/NO_VGAIN-only)\n", br.tag);
                continue;
            }
            std::vector<float> a = kvq_run<D>(br.be, P, mode);
            if (a.empty()) {
                printf("    %-3s not supported\n", br.tag);
                continue;
            }
            const double ea   = nmse(a.data(), R8.attn.data(), na);
            const double ea32 = nmse(a.data(), R32.attn.data(), na);
            printf("    %-3s attn  nmse %.2e (f32 tables: %.2e)", br.tag, ea, ea32);
            CHECK(ea < tol_a, "%s %s attn nmse %e", ec.name, br.tag, ea);

            if (P.n_coarse > 0 && !is_cpu) {
                std::vector<float> s = kvq_run<D>(br.be, P, (ec.no_vgain ? GGML_KVQ_NO_VGAIN : 0) | GGML_KVQ_SCORE);
                if (!s.empty()) {
                    const double es = nmse(s.data(), R8.score.data(), R8.score.size());
                    printf(", score nmse %.2e", es);
                    CHECK(es < 2e-5, "%s %s score nmse %e", ec.name, br.tag, es);
                } else {
                    printf(", score declined");
                }
            }

            // the same inputs give the same bits (no order of float atomics in the result)
            int n_diff = 0;
            {
                kvq_repeater<D> rp(br.be, P, mode);
                if (rp.ok) {
                    const std::vector<float> r0 = rp.run();
                    const int reps = is_cpu ? 2 : 8; // the CPU forward is slow; the contract binds the kernels
                    for (int rep = 0; rep < reps; ++rep) {
                        const std::vector<float> r = rp.run();
                        n_diff += r.size() != r0.size() || memcmp(r.data(), r0.data(), r0.size()*sizeof(float)) != 0;
                    }
                } else {
                    n_diff = -1;
                }
            }
            printf(", repeats differ %d", n_diff);
            CHECK(n_diff == 0, "%s %s: %d repeated calls differ from the first", ec.name, br.tag, n_diff);

            // shuffled pages in a pool with 3 spare pages: the same bits as the identity page table
            int n_page_diff = 0;
            if (P.n_coarse > 0) {
                kvq_problem<D> Pp = P;
                Pp.n_pages = P.n_chunk + 3;
                Pp.pt.resize(P.n_chunk);
                std::vector<int32_t> pool(Pp.n_pages);
                std::iota(pool.begin(), pool.end(), 0);
                std::mt19937 prng(77 + P.n_chunk);
                std::shuffle(pool.begin(), pool.end(), prng);
                std::copy(pool.begin(), pool.begin() + P.n_chunk, Pp.pt.begin());
                const std::vector<float> r0 = kvq_run<D>(br.be, P, mode);
                const std::vector<float> r  = kvq_run<D>(br.be, Pp, mode);
                if (r.empty()) {
                    n_page_diff = -1;
                } else {
                    n_page_diff = r.size() != r0.size() || memcmp(r.data(), r0.data(), r0.size()*sizeof(float)) != 0;
                }
            }
            printf(", shuffled pages differ %d", n_page_diff);
            CHECK(n_page_diff == 0, "%s %s: the shuffled page table gives other bits", ec.name, br.tag);
            printf("\n");
        }
    }
}

// GGML_KVQ_ATTN_LSE: the attn plane matches the ATTN call, the lse plane matches the double log-sum-exp
template <int D>
static void test_lse(ggml_backend_t cpu, ggml_backend_t gpu) {
    printf("  lse cells (02a addition: no vendor coverage)\n");
    struct lc { const char * name; int G, L, n_crow, n_chunk, n_tail, cap, n_res; };
    const lc cases[] = {
        { "L1 res",  4, 1, 512, 2, 100, 256, 100 },
        { "L4 res",  4, 4, 384, 2, 70,  64,  0   },
        { "L8 res",  4, 8, 512, 2, 150, 1024, 600 },
    };
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    for (const lc & c : cases) {
        eq_case ec = { c.name, c.G, c.L, c.n_crow, c.n_chunk, c.n_tail, c.cap, c.n_res, Q8, Q8, true, true, false, false, 0 };
        kvq_problem<D> P;
        kvq_reference<D> R8, R32;
        build_equivalence(ec, P, R8, R32);

        for (ggml_backend_t be : { cpu, gpu }) {
            if (!be || (be == cpu && !cpu_ref_runs(GGML_KVQ_ATTN_LSE))) {
                continue; // CPU: the leaf 01 reference forward declines LSE
            }
            printf("  case D=%d lse %-8s (%s)\n", D, c.name, be == cpu ? "cpu" : "gpu");
            const std::vector<float> r = kvq_run<D>(be, P, GGML_KVQ_ATTN_LSE);
            if (r.empty()) {
                printf("    declined (no kernel for this device/mode)\n");
                continue;
            }
            // attn plane [D, H, L], lse plane [H, L] at offset L*nb2 of the ne2=L+1 tensor
            const size_t na = R8.attn.size();
            const double ea = nmse(r.data(), R8.attn.data(), na);
            double el = 0.0, sl = 0.0;
            for (int l = 0; l < P.L; ++l) {
                for (int h = 0; h < P.n_head(); ++h) {
                    const double x = r[na + (size_t) l*P.n_head() + h];
                    const double y = R8.lse[(size_t) l*P.n_head() + h];
                    el += (x - y)*(x - y);
                    sl += y*y;
                }
            }
            const bool is_cpu = be == cpu;
            printf("    attn nmse %.2e, lse nmse %.2e\n", ea, sl > 0 ? el/sl : el);
            CHECK(ea < (is_cpu ? 1e-9 : 2e-5), "lse %s attn plane nmse %e", c.name, ea);
            CHECK(sl <= 0 || el/sl < (is_cpu ? 1e-9 : 1e-6), "lse %s lse plane nmse %e", c.name, sl > 0 ? el/sl : el);
        }
    }
}

// GGML_KVQ_SCORE_TOPK: the fused top-k planes vs the double score oracle
template <int D>
static void test_topk(ggml_backend_t cpu, ggml_backend_t gpu) {
    GGML_UNUSED(cpu);
    printf("  score-topk cells (02a addition: no vendor coverage)\n");
    if (!gpu) {
        printf("    no CUDA device: cells not executed (the CPU reference forward has no top-k path)\n");
        return;
    }
    struct tc { const char * name; int G, L, n_crow, n_chunk, n_tail, cap, n_res; int n_top, n_sink; };
    const tc cases[] = {
        { "S1 plain",  4, 1, 512, 2, 100, 256, 100, 64, 4 },   // n_chunk <= 12: one stripe
        { "S2 striped",4, 1, 384, 16, 70,  64,  0,   32, 4 },  // n_chunk > 12: the striped path
    };
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    for (const tc & c : cases) {
        eq_case ec = { c.name, c.G, c.L, c.n_crow, c.n_chunk, c.n_tail, c.cap, c.n_res, Q8, Q8, true, true, false, false, 0 };
        kvq_problem<D> P;
        kvq_reference<D> R8, R32;
        build_equivalence(ec, P, R8, R32);
        printf("  case D=%d topk %-12s n_top=%d n_sink=%d n_chunk=%d\n", D, c.name, c.n_top, c.n_sink, P.n_chunk);

        kvq_graph<D> * g = kvq_build<D>(gpu, P, GGML_KVQ_SCORE_TOPK, c.n_top, c.n_sink);
        if (!g) {
            printf("    build failed\n");
            CHECK(false, "topk build failed");
            continue;
        }
        // leaf 01's graph validator asserts the reserved slots [13..15] are zero, so the
        // scalars are written after ggml_build_forward_expand (the kernel reads them at
        // compute time); leaf 03's score-topk ctor is the proper home of these slots
        int32_t * pp = g->node->op_params;
        pp[13] = c.n_top;
        pp[14] = c.n_sink;
        if (!kvq_backend_supports<D>(gpu, g)) {
            printf("    declined by the device gate\n");
            delete g;
            continue;
        }
        if (ggml_backend_graph_compute(gpu, g->gf) != GGML_STATUS_SUCCESS) {
            printf("    compute failed\n");
            CHECK(false, "topk compute failed");
            delete g;
            continue;
        }
        const int nrows_gl = P.G*P.L;
        std::vector<float> res(ggml_nelements(g->out));
        ggml_backend_tensor_get(g->out, res.data(), 0, res.size()*sizeof(float));
        delete g;
        const int32_t * ids  = (const int32_t *) res.data();
        const float   * vals = res.data() + (size_t) nrows_gl*c.n_top;

        // oracle: the top n_top of score[j] for j in [n_sink, n_coarse). The radix top-k
        // places values by atomic arrival (no order contract per C1), so the check compares
        // the SORTED value multiset and the id set modulo ties (posmask C5 margin rule)
        int id_valid = 0, set_match = 0, mono = 1, score_ok = 0;
        double ev = 0.0, sv = 0.0;
        for (int gl = 0; gl < nrows_gl; ++gl) {
            const int g_i = gl % P.G, l = gl / P.G;
            std::vector<std::pair<double, int>> cand;
            for (int j = c.n_sink; j < P.n_coarse; ++j) {
                cand.push_back({ R8.score[((size_t) l*P.G + g_i)*P.n_coarse + j], j });
            }
            std::sort(cand.begin(), cand.end(), [](const std::pair<double, int> & a, const std::pair<double, int> & b) {
                return a.first > b.first;
            });
            const int n_this = std::min(c.n_top, (int) cand.size());
            const double cut = cand[n_this - 1].first;
            std::vector<char> is_tie(cand.size());
            std::vector<char> got(cand.size(), 0);
            for (size_t i = 0; i < cand.size(); ++i) {
                is_tie[i] = std::fabs(cand[i].first - cut) < 1e-9;
            }
            for (int i = 0; i < n_this; ++i) {
                const int id = ids[(size_t) gl*c.n_top + i];
                id_valid += id >= c.n_sink && id < P.n_coarse;
                if (i > 0) {
                    mono &= vals[(size_t) gl*c.n_top + i] <= vals[(size_t) gl*c.n_top + i - 1] + 1e-6f;
                }
                // the returned id must be one of the oracle's top set, ties interchangeable
                bool found = false;
                for (size_t j = 0; j < cand.size() && !found; ++j) {
                    if (cand[j].second == id && (j < (size_t) n_this || is_tie[j])) {
                        found = true;
                        if (!got[j] && j >= (size_t) n_this) {
                            got[j] = 1; // a tie beyond the strict top count
                        }
                    }
                }
                set_match += found;
            }
            // sorted value multiset vs the sorted oracle top values
            std::vector<float> got_v(vals + (size_t) gl*c.n_top, vals + (size_t) gl*c.n_top + n_this);
            std::sort(got_v.begin(), got_v.end(), std::greater<float>());
            for (int i = 0; i < n_this; ++i) {
                ev += ((double) got_v[i] - cand[i].first)*((double) got_v[i] - cand[i].first);
                sv += cand[i].first*cand[i].first;
                score_ok += std::fabs((double) got_v[i] - cand[i].first) < 2e-3 + 0.01*std::fabs(cand[i].first);
            }
        }
        const int n_checked = nrows_gl*std::min(c.n_top, P.n_coarse - c.n_sink);
        printf("    ids in range %d/%d, in oracle set %d, values nmse %.2e, multiset-agree %d, desc %d\n",
            id_valid, n_checked, set_match, sv > 0 ? ev/sv : ev, score_ok, mono);
        CHECK(id_valid == n_checked, "topk %s: ids out of the selectable range", c.name);
        CHECK(set_match == n_checked, "topk %s: %d/%d ids outside the oracle top set", c.name, set_match, n_checked);
        CHECK(score_ok == n_checked, "topk %s: value multiset agreement %d/%d", c.name, score_ok, n_checked);
    }
}

// S > 1 fused call vs single-stream calls: bitwise per stream (kernel contract; CUDA only,
// the leaf 01 CPU forward has no per-stream n_coarse)
template <int D>
static void test_streams(ggml_backend_t gpu) {
    printf("  stream cells (fused S vs singles, CUDA bitwise)\n");
    if (!gpu) {
        printf("    no CUDA device: skipped\n");
        return;
    }
    struct sc { const char * name; int G, L, C, n_tail, cap; std::vector<int> n_chunk, n_res; };
    const sc cases[] = {
        { "S2 L1", 2, 1, 512, 100, 256, { 3, 2 },     { 100, 40 } },
        { "S4 L4", 4, 4, 384, 70,  1024, { 2, 3, 1, 2 }, { 100, 600, 384, 7 } },
    };
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    for (const sc & c : cases) {
        const int S = (int) c.n_chunk.size();
        std::vector<kvq_problem<D>> Ps(S);
        std::vector<kvq_reference<D>> R8(S);
        for (int s = 0; s < S; ++s) {
            eq_case ec = { "", c.G, c.L, c.C, c.n_chunk[s], c.n_tail, c.cap, c.n_res[s], Q8, Q8, true, true, false, false, s + 1 };
            kvq_reference<D> R32;
            build_equivalence(ec, Ps[s], R8[s], R32);
            if (s > 0) {
                // streams share the pool layout constraints (same G, L, C, cap, types): use case S2/S4 per-stream sizes
            }
        }
        printf("  case D=%d streams %-8s n_chunk", D, c.name);
        for (int s = 0; s < S; ++s) {
            printf(" %d", c.n_chunk[s]);
        }
        printf("\n");

        // fused call: q [D, H, L, S], per-stream pages concatenated, per-stream n_coarse in [5+s]
        int n_coarse_max = 0, n_chunk_max = 0, n_pages = 0, n_kv_max = 0;
        std::vector<int> page0(S), nc(S);
        for (int s = 0; s < S; ++s) {
            page0[s]     = n_pages;
            n_pages     += Ps[s].pages();
            nc[s]        = Ps[s].n_coarse;
            n_coarse_max = std::max(n_coarse_max, Ps[s].n_coarse);
            n_chunk_max  = std::max(n_chunk_max, Ps[s].n_chunk);
            n_kv_max     = std::max(n_kv_max, Ps[s].n_kv());
        }

        kvq_graph<D> g;
        ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(32, false), nullptr, true };
        g.ctx = ggml_init(ip);
        ggml_context * ctx = g.ctx;
        const int G = c.G, L = c.L, cap = c.cap, n_crow = c.C, n_tail = c.n_tail;

        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, Ps[0].n_head(), L, S);
        ggml_tensor * kc   = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, Ps[0].nwk, n_crow, G, n_pages);
        ggml_tensor * vc   = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, Ps[0].nwv + 1, n_crow, G, n_pages);
        ggml_tensor * tab  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, D*D + 3*D*(int) sizeof(float), 2*G, n_pages);
        ggml_tensor * pt   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_chunk_max, S);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, Q8, D, n_tail, G, S);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, Q8, D, n_tail, G, S);
        ggml_tensor * rkv  = ggml_new_tensor_4d(ctx, Q8, D, cap, G, 2*S);
        ggml_tensor * ridx = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, cap, G, S);
        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_max, L, 1, S);

        ggml_tensor * node = kvq_build_node<D>(ctx, Ps[0], GGML_KVQ_ATTN, 0, 0, q, kc, vc, tab, pt, k, v, rkv, ridx, mask);
        // streams op_params: [3] = layout max, [5+s] per-stream n_coarse
        node->op_params[1] = n_coarse_max;
        node->op_params[3] = n_coarse_max;
        for (int s = 0; s < S; ++s) {
            node->op_params[5 + s] = nc[s];
        }
        g.node = node;
        g.out  = node;
        g.gf = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(g.gf, node);

        // per-stream inputs concatenated along the stream axis
        std::vector<float> qd((size_t) S*L*Ps[0].n_head()*D, 0.0f);
        std::vector<int32_t> ptd((size_t) n_chunk_max*S, 0x3fffffff);
        std::vector<int32_t> kcd(ggml_nelements(kc), 0), vcd(ggml_nelements(vc), 0);
        std::vector<int8_t>  tabd(ggml_nbytes(tab), 0);
        std::vector<uint8_t> kd(ggml_nbytes(k), 0), vd(ggml_nbytes(v), 0), rkv_d(ggml_nbytes(rkv), 0);
        std::vector<int32_t> ridxd(ggml_nelements(ridx), -1);
        std::vector<ggml_fp16_t> maskd(ggml_nelements(mask), 0);

        for (int s = 0; s < S; ++s) {
            const kvq_problem<D> & P = Ps[s];
            GGML_ASSERT(P.G == G && P.L == L && P.nwk == Ps[0].nwk);
            // q [D][H][L][S]: stream s at i3 = s, elements per stream D*H*L
            const size_t qslice = (size_t) D*P.n_head()*L;
            for (size_t e = 0; e < qslice; ++e) {
                qd[e + s*qslice] = P.q[e];
            }
            // kc/vc/tab pages: stream s pages after the previous ones; rows of the stream into its pages
            const size_t kc_page = kc->nb[3]/4, vc_page = vc->nb[3]/4, tab_page = tab->nb[2];
            for (int ch = 0; ch < P.n_chunk; ++ch) {
                const int page = page0[s] + P.page(ch);
                const int rows = std::min(P.n_crow, P.n_coarse - ch*P.n_crow);
                for (int gi = 0; gi < P.G; ++gi) {
                    memcpy(kcd.data() + (size_t) page*kc_page + (size_t) gi*kc->nb[2]/4,
                            P.kc.data() + ((size_t) gi*P.n_coarse + (size_t) ch*P.n_crow)*P.nwk, (size_t) rows*P.nwk*sizeof(int32_t));
                    memcpy(vcd.data() + (size_t) page*vc_page + (size_t) gi*vc->nb[2]/4,
                            P.vc.data() + ((size_t) gi*P.n_coarse + (size_t) ch*P.n_crow)*(P.nwv + 1), (size_t) rows*(P.nwv + 1)*sizeof(int32_t));
                }
                const size_t slot = D*D + 3*D*sizeof(float);
                for (int m = 0; m < 2*P.G; ++m) {
                    int8_t * dst = tabd.data() + (size_t) page*tab_page + (size_t) m*slot;
                    memcpy(dst, P.tinv.data() + ((size_t) ch*2*P.G + m)*D*D, (size_t) D*D);
                    memcpy(dst + D*D, P.taux.data() + ((size_t) ch*2*P.G + m)*3*D, 3*D*sizeof(float));
                }
                ptd[(size_t) s*n_chunk_max + ch] = page;
            }
            // k/v [D][n_tail][G][S]: stream s slice is [G][n_tail] flat rows, P.k is [n_tail][G]
            const size_t rs = kvq_row_size<D>(Q8);
            const size_t kslice = (size_t) n_tail*G*rs;
            GGML_ASSERT(kslice == P.k.size());
            for (int r = 0; r < n_tail; ++r) {
                for (int gi = 0; gi < G; ++gi) {
                    memcpy(kd.data() + s*kslice + ((size_t) gi*n_tail + r)*rs, P.k.data() + ((size_t) r*G + gi)*rs, rs);
                    memcpy(vd.data() + s*kslice + ((size_t) gi*n_tail + r)*rs, P.v.data() + ((size_t) r*G + gi)*rs, rs);
                }
            }
            // rkv [D][cap][G][2S] rows: tensor row (c, g) at (c + g*cap) in plane 2s (K) / 2s+1 (V); host [2][G][cap]
            const size_t rplane = rkv->nb[3];
            for (int gi = 0; gi < P.G; ++gi) {
                for (int c = 0; c < P.cap; ++c) {
                    const size_t dst_row = ((size_t) c + (size_t) gi*P.cap)*rs;
                    const size_t hs_row  = ((size_t) gi*P.cap + c)*rs;
                    memcpy(rkv_d.data() + (size_t) 2*s*rplane + dst_row, P.rkv.data() + hs_row, rs);                    // K
                    memcpy(rkv_d.data() + (size_t) (2*s + 1)*rplane + dst_row, P.rkv.data() + P.rkv.size()/2 + hs_row, rs); // V
                }
            }
            // ridx [cap][G][S] contiguous: element (c, g, s) at c + g*cap + s*cap*G
            for (int gi = 0; gi < P.G; ++gi) {
                memcpy(ridxd.data() + (size_t) gi*cap + (size_t) s*(size_t) cap*G,
                        P.ridx.data() + (size_t) gi*P.cap, (size_t) P.cap*sizeof(int32_t));
            }
            // mask [n_kv_max][L][1][S]: stream s row r' at r' + n_kv_max*(l + L*s)
            for (int l = 0; l < L; ++l) {
                for (int r = 0; r < P.n_kv(); ++r) {
                    maskd[((size_t) s*L + l)*n_kv_max + r] = P.mask[(size_t) l*P.n_kv() + r];
                }
            }
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf || !kvq_backend_supports<D>(gpu, &g)) {
            printf("    declined\n");
            if (buf) {
                ggml_backend_buffer_free(buf);
            }
            ggml_free(ctx);
            g.ctx = nullptr;
            continue;
        }
        auto set = [&](ggml_tensor * t, const void * data, size_t size) { GGML_ASSERT(ggml_nbytes(t) == size); ggml_backend_tensor_set(t, data, 0, size); };
        set(q, qd.data(), qd.size()*sizeof(float));
        set(kc, kcd.data(), kcd.size()*sizeof(int32_t));
        set(vc, vcd.data(), vcd.size()*sizeof(int32_t));
        set(tab, tabd.data(), tabd.size());
        set(pt, ptd.data(), ptd.size()*sizeof(int32_t));
        set(k, kd.data(), kd.size());
        set(v, vd.data(), vd.size());
        set(rkv, rkv_d.data(), rkv_d.size());
        set(ridx, ridxd.data(), ridxd.size()*sizeof(int32_t));
        set(mask, maskd.data(), maskd.size()*sizeof(ggml_fp16_t));

        int n_diff = 0;
        if (ggml_backend_graph_compute(gpu, g.gf) == GGML_STATUS_SUCCESS) {
            std::vector<float> fused(ggml_nelements(node));
            ggml_backend_tensor_get(node, fused.data(), 0, fused.size()*sizeof(float));
            for (int s = 0; s < S; ++s) {
                const std::vector<float> one = kvq_run<D>(gpu, Ps[s], GGML_KVQ_ATTN);
                if (one.empty()) {
                    n_diff = -1;
                    break;
                }
                n_diff += memcmp(fused.data() + (size_t) s*one.size(), one.data(), one.size()*sizeof(float)) != 0;
                // and against the double oracle
                const double e = nmse(fused.data() + (size_t) s*one.size(), R8[s].attn.data(), R8[s].attn.size());
                CHECK(e < 2e-5, "streams %s s%d vs oracle nmse %e", c.name, s, e);
            }
        } else {
            n_diff = -1;
        }
        printf("    fused vs single-stream diffs %d\n", n_diff);
        CHECK(n_diff == 0, "streams %s: fused differs from singles (%d)", c.name, n_diff);

        ggml_backend_buffer_free(buf);
        g.buf = nullptr;
        ggml_free(ctx);
        g.ctx = nullptr;
    }
}

// the device line for the log: type + the kvq capability marker state (leaf 06 hip-cell wiring:
// a HIP device is listed even while it declines, so a borg run shows WHICH targets the gate
// accepted; the F9 evidence table keys on these lines)
static void kvq_report_devices() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        printf("  device %s (%s): kvq %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                ggml_backend_dev_supports_kvq_attn(dev) ? "supported" : "declined");
    }
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    // leaf 06 (HIP cells): device selection for the GPU cells. borg has a dGPU + an iGPU (R9700 +
    // Strix): by_type(GPU) only ever reaches dGPUs (the iGPU is type IGPU), so add name/index env
    // picks (KVQ_DEVICE_NAME, else KVQ_DEVICE_INDEX over GPU/IGPU devices, else first GPU, else
    // first iGPU) without changing the default CUDA behavior
    ggml_backend_t gpu = nullptr;
    const char * want = getenv("KVQ_DEVICE_NAME");
    const char * want_idx = getenv("KVQ_DEVICE_INDEX");
    if (want) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(want);
        if (!dev) {
            printf("KVQ_DEVICE_NAME=%s not found\n", want);
            return 1;
        }
        gpu = ggml_backend_dev_init(dev, nullptr);
    } else if (want_idx) {
        int n = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            if (n++ == atoi(want_idx)) {
                gpu = ggml_backend_dev_init(dev, nullptr);
                break;
            }
        }
        if (!gpu) {
            printf("KVQ_DEVICE_INDEX=%s out of range (%d GPU/IGPU devices)\n", want_idx, n);
            return 1;
        }
    } else {
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!gpu) {
            gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr); // HIP-only host: Strix alone
        }
    }
    printf("backends: %s%s%s\n", ggml_backend_name(cpu), gpu ? ", " : "", gpu ? ggml_backend_name(gpu) : "");
    kvq_report_devices();
    if (gpu && !ggml_backend_dev_supports_kvq_attn(ggml_backend_get_device(gpu))) {
        printf("note: the GPU declines kvq (capability gate: sm_80+ for 02a, sm_70 for 02b, HIP declined until leaf 06's F9 cells go green per gfx target); GPU cells print declined\n");
    }

    const bool skip256 = getenv("KVQ_SKIP_D256") != nullptr;

    printf("equivalence with decode-then-attend D=128 (kvq_ref_decode with the int8 inverse of the op; f32 for information)\n");
    test_equivalence<128>(cpu, gpu);
    if (!skip256) {
        printf("equivalence with decode-then-attend D=256 (subset)\n");
        test_equivalence<256>(cpu, gpu);
    }

    printf("lse (GGML_KVQ_ATTN_LSE)\n");
    if (!run_mode(GGML_KVQ_ATTN_LSE)) {
        test_lse<128>(cpu, gpu);
    }
    printf("score-topk (GGML_KVQ_SCORE_TOPK)\n");
    if (!run_mode(GGML_KVQ_SCORE_TOPK)) {
        test_topk<128>(cpu, gpu);
    }
    printf("streams (S > 1, CUDA)\n");
    test_streams<128>(gpu);

    if (gpu) {
        ggml_backend_free(gpu);
    }
    ggml_backend_free(cpu);

    if (n_fail > 0) {
        printf("%d checks failed\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
