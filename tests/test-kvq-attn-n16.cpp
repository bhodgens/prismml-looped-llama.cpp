// gh #65/#41 regression: the packed attention ship shape must launch and match the CPU oracle.
// The ship decode shape is D=256 with n_rep=6 and L=2, so cols = 12 and N = PAD(cols, 8) = 16.
// The generic cells in test-kvq-attn.cpp reach N in {8,24,32,48} only, so this file owns N=16.
// Pre-fix the precise SIMT kernel asked 65672 B of LDS at TILE=64 and the dispatch aborted
// (HSA invalid-allocation); the fix selects TILE=32 on HIP. Cells: CPU vs double oracle,
// GPU vs double oracle (HIP/CUDA when the device gate accepts the node), LDS arithmetic.
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT

#include "kvq-ref.h"
#include "kvq-attn-problem.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); n_fail++; } } while (0)

// the ship shape: G=4, n_rep=6, L=2 -> cols=12 -> N=16 (kvq-attn-launch.cuh: a.N = PAD(n_rep*L, 8))
static const int N16_G      = 4;
static const int N16_NHEAD  = 24;
static const int N16_L      = 2;
static const int N16_CROW   = 512;
static const int N16_NCHUNK = 2;
static const int N16_NTAIL  = 64;
static const int N16_CAP    = 256;
static const int N16_NRES   = 96;

// double-precision attention over the decoded rows, as the op sees them
template <int D>
static void reference_attn(const kvq_problem<D> & P, const std::vector<float> & kd, const std::vector<float> & vd,
        std::vector<float> & attn) {
    const int H = P.n_head();
    attn.assign((size_t) P.L*H*D, 0.0f);

    std::vector<float> kt((size_t) P.G*P.n_tail*D), vt((size_t) P.G*P.n_tail*D);
    for (int r = 0; r < P.n_tail; ++r) {
        for (int g = 0; g < P.G; ++g) {
            kvq_dequantize_row<D>(P.type_tail, P.k.data() + ((size_t) r*P.G + g)*kvq_row_size<D>(P.type_tail), kt.data() + ((size_t) g*P.n_tail + r)*D);
            kvq_dequantize_row<D>(P.type_tail, P.v.data() + ((size_t) r*P.G + g)*kvq_row_size<D>(P.type_tail), vt.data() + ((size_t) g*P.n_tail + r)*D);
        }
    }

    auto mask_at = [&](int row, int l) -> double {
        return P.has_mask ? ggml_fp16_to_fp32(P.mask[(size_t) l*P.n_kv() + row]) : 0.0;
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

            // keys in order: coarse rows (minus resident), resident slots, tail rows
            std::vector<double> lg;
            std::vector<std::vector<float>> vals;
            std::vector<char> res(P.n_coarse, 0);
            for (int s = 0; s < P.cap; ++s) {
                const int32_t r = P.ridx[(size_t) g*P.cap + s];
                if (r >= 0 && r < P.n_coarse) {
                    res[r] = 1;
                }
            }
            for (int j = 0; j < P.n_coarse; ++j) {
                if (res[j]) {
                    continue;
                }
                lg.push_back(P.scale*dot(qv, kd.data() + ((size_t) g*P.n_coarse + j)*D) + mask_at(j, l));
                vals.emplace_back(vd.begin() + ((size_t) g*P.n_coarse + j)*D, vd.begin() + ((size_t) g*P.n_coarse + j + 1)*D);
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
            for (int r = 0; r < P.n_tail; ++r) {
                lg.push_back(P.scale*dot(qv, kt.data() + ((size_t) g*P.n_tail + r)*D) + mask_at(P.n_coarse + r, l));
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
                    attn[((size_t) l*H + h)*D + d] = (float) (acc[d]/z);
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

// deterministic rows with a wide component scale spread, so the fit allocates 0-bit and 8-bit parts
static void rows_at(float * x, int n, int D, uint32_t seed, bool gain) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd;
    for (int r = 0; r < n; ++r) {
        const float gr = gain ? std::exp(0.3f*nd(rng)) : 1.0f;
        for (int c = 0; c < D; ++c) {
            const float s = 10.0f*std::pow(1e-4f, (float) c/(D - 1));
            x[(size_t) r*D + c] = gr*(0.3f*nd(rng) + s*nd(rng));
        }
    }
}

// one problem: coarse tables per chunk, resident slots, tail rows, causal tail mask
template <int D>
static void build_n16(kvq_problem<D> & P, std::vector<float> & kd, std::vector<float> & vd) {
    P = kvq_problem<D>();
    P.G        = N16_G;
    P.n_rep    = N16_NHEAD / N16_G;
    P.L        = N16_L;
    P.n_crow   = N16_CROW;
    P.n_chunk  = N16_NCHUNK;
    P.n_coarse = N16_NCHUNK*N16_CROW;
    P.n_tail   = N16_NTAIL;
    P.cap      = N16_CAP;
    P.nwk      = 16; // D=256: ceil(2*D/32)
    P.nwv      = 8;  // D=256: ceil(1*D/32)

    std::mt19937 rng(65065);
    std::normal_distribution<float> nd;

    const int H = P.n_head();
    P.q.resize((size_t) P.L*H*D);
    for (auto & x : P.q) {
        x = 1.5f*nd(rng);
    }

    std::vector<float> kx((size_t) P.G*P.n_coarse*D), vx((size_t) P.G*P.n_coarse*D);
    kd.assign(kx.size(), 0.0f);
    vd.assign(vx.size(), 0.0f);
    P.kc.assign((size_t) P.G*P.n_coarse*P.nwk, 0);
    P.vc.assign((size_t) P.G*P.n_coarse*(P.nwv + 1), 0);
    P.tinv.assign((size_t) P.n_chunk*2*P.G*D*D, 0);
    P.taux.assign((size_t) P.n_chunk*2*P.G*3*D, 0.0f);

    std::vector<double> metric((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) {
        metric[(size_t) i*D + i] = 1.0;
    }

    for (int t = 0; t < P.n_chunk; ++t) {
        for (int g = 0; g < P.G; ++g) {
            for (int kv = 0; kv < 2; ++kv) {
                float * x = (kv ? vx.data() : kx.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D;
                rows_at(x, P.n_crow, D, 700 + 31*t + 2*g + kv, kv == 1);

                llama_kvq_table tab;
                GGML_ASSERT(kvq_ref_fit(tab, x, P.n_crow, D, metric.data(), kv ? 1.0f : 2.0f, kv == 1, 8));

                std::vector<int8_t> codes((size_t) P.n_crow*D);
                std::vector<float>  gain((size_t) P.n_crow, 1.0f);
                kvq_ref_encode(tab, x, P.n_crow, codes.data(), kv ? gain.data() : nullptr, 8);

                const int nw = kv ? P.nwv : P.nwk;
                std::vector<int32_t> rows((size_t) P.n_crow*(nw + (kv ? 1 : 0)));
                kvq_ref_pack_rows(tab, nw, codes.data(), kv ? gain.data() : nullptr, P.n_crow, rows.data());
                int32_t * dstc = kv ? P.vc.data() + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*(P.nwv + 1)
                                    : P.kc.data() + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*P.nwk;
                std::copy(rows.begin(), rows.end(), dstc);

                const int m = 2*g + kv;
                llama_kvq_pack_table(tab, P.tinv.data() + ((size_t) t*2*P.G + m)*D*D, P.taux.data() + ((size_t) t*2*P.G + m)*3*D);

                // the op reads the gain as f16 and inv[c][:] as int8 with one scale per component
                for (auto & gv : gain) {
                    gv = ggml_fp16_to_fp32(ggml_fp32_to_fp16(gv));
                }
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
                kvq_ref_decode(tab, codes.data(), kv ? gain.data() : nullptr, P.n_crow,
                        (kv ? vd.data() : kd.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D, 8);
            }
        }
    }

    // resident slots: N16_NRES distinct coarse rows per group, the other slots stay empty
    P.ridx.assign((size_t) P.G*P.cap, -1);
    const size_t rs_res = kvq_row_size<D>(P.type_res);
    P.rkv.assign((size_t) 2*P.G*P.cap*rs_res, 0);
    for (int g = 0; g < P.G; ++g) {
        std::vector<int32_t> rows(P.n_coarse);
        std::iota(rows.begin(), rows.end(), 0);
        std::shuffle(rows.begin(), rows.end(), rng);
        std::vector<int32_t> slots(P.cap);
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), rng);
        for (int i = 0; i < N16_NRES; ++i) {
            const int s = slots[i], r = rows[i];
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
            rows_at(xr.data(), P.n_tail, D, 800 + 2*g + kv, kv == 1);
            for (int r = 0; r < P.n_tail; ++r) {
                kvq_quantize_row<D>(P.type_tail, xr.data() + (size_t) r*D, (kv ? P.v : P.k).data() + ((size_t) r*P.G + g)*rs_tail);
            }
        }
    }

    P.mask.assign((size_t) P.L*P.n_kv(), ggml_fp32_to_fp16(0.0f));
    for (int l = 0; l < P.L; ++l) {
        for (int r = 0; r < P.n_tail; ++r) {
            if (r > P.n_tail - P.L + l) {
                P.mask[(size_t) l*P.n_kv() + P.n_coarse + r] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
    }
}

// HIP LDS selector mirror. kvq_precise_simt_smem / kvq_precise_simt_tile sit in a .cu TU
// (ggml/src/ggml-cuda/kvq-coarse-sm70.cu) and are not visible here, so the arithmetic is copied:
// D=256 N=16 must not pick the 64-row tile under the 63 KiB HIP cap (gh #65).
static constexpr size_t n16_lds_bytes(int D, int N, int TILE) {
    const size_t ldt_p  = (size_t) D + 2;                            // half, D+2 padded LDS row
    const size_t q8_row = (size_t) (D/32)*(sizeof(ggml_fp16_t) + 32); // block_q8_0: d + 32 qs
    return (size_t) N*ldt_p*sizeof(ggml_fp16_t) + (size_t) TILE*ldt_p*sizeof(ggml_fp16_t)
        + (size_t) N*(TILE + 8)*sizeof(ggml_fp16_t) + (size_t) TILE*N*sizeof(float)
        + (size_t) N*sizeof(float) + (size_t) TILE*sizeof(int) + 8 + (size_t) TILE*q8_row;
}

static constexpr size_t N16_HIP_LDS_CAP = 64*1024 - 1024; // 1 KiB margin for the static shared

static constexpr int n16_hip_tile(int D, int N) {
    return n16_lds_bytes(D, N, 64) <= N16_HIP_LDS_CAP ? 64
         : (n16_lds_bytes(D, N, 32) <= N16_HIP_LDS_CAP ? 32 : 16);
}

static_assert(n16_hip_tile(256, 16) <= 32, "gh #65: D=256 N=16 must not ask for a 64-row LDS tile");
static_assert(n16_lds_bytes(256, 16, 32) + 256 <= 64*1024, "gh #65: the selected tile must fit 64 KiB with the 256 B static");

static void test_lds_tile() {
    const int cols = N16_NHEAD / N16_G*N16_L;
    const int N    = (cols + 7)/8*8;
    printf("lds tile cell: D=256 n_rep=%d L=%d cols=%d N=%d\n", N16_NHEAD/N16_G, N16_L, cols, N);
    printf("  footprint TILE=64 %zu B (+256 static), TILE=32 %zu B, HIP cap %zu B\n",
            n16_lds_bytes(256, N, 64), n16_lds_bytes(256, N, 32), N16_HIP_LDS_CAP);
    CHECK(cols == 12 && N == 16, "the ship shape must give cols 12 / N 16, got %d/%d", cols, N);
    printf("  selected HIP tile %d (CUDA keeps 64)\n", n16_hip_tile(256, N));
    CHECK(n16_hip_tile(256, N) <= 32, "HIP tile selector picked %d rows for D=256 N=16", n16_hip_tile(256, N));
    CHECK(n16_lds_bytes(256, N, 32) + 256 <= 64*1024, "the selected tile request exceeds 64 KiB");
}

int main() {
    printf("gh #65 regression: ship shape D=256 n_rep=6 L=2 (N=16)\n");
    test_lds_tile();

    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) {
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    }
    printf("backends: %s%s%s\n", ggml_backend_name(cpu), gpu ? ", " : "", gpu ? ggml_backend_name(gpu) : "");
    if (gpu) {
        printf("device %s (%s): kvq %s\n", ggml_backend_dev_name(ggml_backend_get_device(gpu)),
                ggml_backend_dev_description(ggml_backend_get_device(gpu)),
                ggml_backend_dev_supports_kvq_attn(ggml_backend_get_device(gpu)) ? "supported" : "declined");
    }

    kvq_problem<256> P;
    std::vector<float> kd, vd;
    build_n16(P, kd, vd);
    std::vector<float> ref;
    reference_attn(P, kd, vd, ref);
    printf("  problem: G=%d H=%d L=%d n_coarse=%d n_tail=%d cap=%d n_res=%d\n",
            P.G, P.n_head(), P.L, P.n_coarse, P.n_tail, P.cap, N16_NRES);

    const int mode = GGML_KVQ_ATTN;
    const std::vector<float> a_cpu = kvq_run<256>(cpu, P, mode);
    if (a_cpu.empty()) {
        printf("    cpu declined\n");
    } else {
        CHECK(a_cpu.size() == ref.size(), "cpu output size %zu, expected %zu", a_cpu.size(), ref.size());
        const double e = nmse(a_cpu.data(), ref.data(), ref.size());
        printf("    cpu attn nmse %.2e\n", e);
        CHECK(e < 1e-9, "cpu attn nmse %e", e);
    }

    if (!gpu) {
        printf("    gpu skipped (build has no GPU backend: CPU-only tree, the HIP tile path is not compiled in)\n");
    } else if (!ggml_backend_dev_supports_kvq_attn(ggml_backend_get_device(gpu))) {
        printf("    gpu declined by the kvq capability gate (no cell executed on this device)\n");
    } else {
        // the launch itself is the regression: pre-fix this shape aborted in the dispatch
        const std::vector<float> a = kvq_run<256>(gpu, P, mode);
        if (a.empty()) {
            printf("    gpu run failed (dispatch abort or build failure): this is the gh #65 defect\n");
            CHECK(false, "gpu run of D=256 N=16 returned no result");
        } else {
            CHECK(a.size() == ref.size(), "gpu output size %zu, expected %zu", a.size(), ref.size());
            const double e = nmse(a.data(), ref.data(), ref.size());
            printf("    gpu attn nmse %.2e\n", e);
            CHECK(e < 2e-5, "gpu attn nmse %e", e);

            const std::vector<float> b = kvq_run<256>(gpu, P, mode);
            const int n_diff = b.size() != a.size() || memcmp(a.data(), b.data(), a.size()*sizeof(float)) != 0;
            printf("    gpu repeat differs %d\n", n_diff);
            CHECK(n_diff == 0, "a repeated call gives other bits");
        }
    }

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
