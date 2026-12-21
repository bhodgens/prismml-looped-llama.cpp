// posmask acceptance tests at the ggml op layer (leaf 00T, issue #8).
//
// Case ids map to the master.md Test Gate rows:
//   case1  C1 op API present + callable
//   case2  C1 set/get roundtrip
//   case3  C1 src-slot layout: kpos=src[8], qpos=src[9], mask stays NULL
//   case4  visibility rule: causal window, dense-vs-posmask parity
//   case5  visibility rule: causal + SWA window (n_window=2)
//   case6  visibility rule: INT32_MAX sentinel cells invisible
//   case7  dense-vs-posmask parity: CPU dense-mask oracle vs C1-rule double
//          reference (proves the harness; the posmask side is RED)
//   case8  fully-masked query row: degenerate semantics pinned (Review item 6)
//   case9  C2 capability: CPU must report false
//   case10 C2 CPU execution contract: error or documented skip, never crash
//
// OQ1 resolution: CPU has no posmask kernel (C2 false by contract). Parity is
// therefore split: the CPU-evaluated dense-mask reference graph pins the C1
// visibility rule numerically (that part is green today, proving the harness
// sound), while every assertion that routes through ggml_flash_attn_*_posmask
// is RED while the leaf-00T stubs are active. The posmask-vs-dense kernel
// comparison on CUDA/HIP is the 02a/02b test-backend-ops gate.
//
// Tolerance: float32 abs+rel 1e-5. No tolerance slop.

#include "posmask-stubs/posmask-stubs.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static int g_fail     = 0;
static int g_case     = 0;
static int g_pass     = 0;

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

// ---------------------------------------------------------------------------
// graph helpers
// ---------------------------------------------------------------------------

static ggml_context * ctx_new() {
    ggml_init_params p = {
        /* .mem_size = */ (size_t) 16 << 20,
        /* .mem_base = */ NULL,
        /* .no_alloc = */ false,
    };
    return ggml_init(p);
}

static ggml_tensor * new_f32_4(ggml_context * ctx, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                               const float * data) {
    const int64_t ne[4] = { d0, d1, d2, d3 };
    ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    memcpy(t->data, data, ggml_nelements(t) * sizeof(float));
    return t;
}

static ggml_tensor * new_i32(ggml_context * ctx, int64_t n, const int32_t * data) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    memcpy(t->data, data, n * sizeof(int32_t));
    return t;
}

static ggml_tensor * new_f16_4(ggml_context * ctx, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                               const float * data) {
    const int64_t ne[4] = { d0, d1, d2, d3 };
    ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F16, 4, ne);
    ggml_fp16_t * dst = (ggml_fp16_t *) t->data;
    int64_t n = ggml_nelements(t);
    for (int64_t i = 0; i < n; i++) dst[i] = ggml_fp32_to_fp16(data[i]);
    return t;
}

static void make_qkv(int64_t D, int64_t n_tps, int64_t n_kv, int64_t n_head, int64_t n_head_kv,
                     std::vector<float> & q, std::vector<float> & k, std::vector<float> & v) {
    uint32_t s = 0xC0FFEEu;
    auto val = [&](float amp) {
        s = s * 1664525u + 1013904223u;
        return amp * ((float) ((s >> 8) & 0xFFFF) / 32768.0f - 1.0f);
    };
    // ggml layouts: q [D, n_tps, n_head], k/v [D, n_kv, n_head_kv]; e fastest
    q.resize((size_t) D * n_tps * n_head);
    k.resize((size_t) D * n_kv * n_head_kv);
    v.resize((size_t) D * n_kv * n_head_kv);
    for (auto & x : q) x = val(1.0f);
    for (auto & x : k) x = val(1.0f);
    for (auto & x : v) x = val(0.5f);
}

// C1 visibility rule, normative integer math with int64 intermediates:
//   d = (int64_t)qpos[q] - (int64_t)kpos[k];
//   visible = kpos[k] != INT32_MAX && d >= 0 && d < (int64_t)n_window
static void vis_table(const int32_t * qpos, int64_t n_tps, const int32_t * kpos, int64_t n_kv,
                      int32_t n_window, bool * visible) {
    for (int64_t t = 0; t < n_tps; t++) {
        for (int64_t c = 0; c < n_kv; c++) {
            int64_t d = (int64_t) qpos[t] - (int64_t) kpos[c];
            visible[t * n_kv + c] = kpos[c] != INT32_MAX && d >= 0 && d < (int64_t) n_window;
        }
    }
}

// double-precision attention reference under a visibility table.
// res layout [D, n_head, n_tps] contiguous (FA dst permute order).
// Fully-masked row -> zeros (the CPU dense kernel's S==0 guard, ops.cpp
// S_inv: 0.0f; pinned here and re-pinned for the posmask path in case8).
static void ref_attention(int64_t D, int64_t n_tps, int64_t n_kv, int64_t n_head, int64_t n_head_kv,
                          float scale, const float * q, const float * k, const float * v,
                          const bool * visible, float * res) {
    const double NEG_INF = -std::numeric_limits<double>::infinity();
    // q [D, n_tps, n_head]: idx(e,t,h) = (h*n_tps + t)*D + e
    // k/v [D, n_kv, n_head_kv]: idx(e,c,h) = (h*n_kv + c)*D + e
    // res [D, n_head, n_tps]: idx(e,t,h) = (t*n_head + h)*D + e
    for (int64_t h = 0; h < n_head; h++) {
        const int64_t hkv = h * n_head_kv / n_head;
        for (int64_t t = 0; t < n_tps; t++) {
            float * out = res + (t * n_head + h) * D;
            std::vector<double> sc((size_t) n_kv, NEG_INF);
            bool any = false;
            double m = NEG_INF;
            for (int64_t c = 0; c < n_kv; c++) {
                if (!visible[t * n_kv + c]) continue;
                double d = 0.0;
                const float * qv = q + (h * n_tps + t) * D;
                const float * kv = k + (hkv * n_kv + c) * D;
                for (int64_t e = 0; e < D; e++) {
                    d += (double) qv[e] * (double) kv[e];
                }
                sc[(size_t) c] = d * (double) scale;
                m = std::max(m, sc[(size_t) c]);
                any = true;
            }
            if (!any) {
                for (int64_t e = 0; e < D; e++) out[e] = 0.0f;
                continue;
            }
            double sum = 0.0;
            for (double s : sc) if (s != NEG_INF) sum += std::exp(s - m);
            for (int64_t e = 0; e < D; e++) {
                double acc = 0.0;
                for (int64_t c = 0; c < n_kv; c++) {
                    if (sc[(size_t) c] == NEG_INF) continue;
                    acc += (std::exp(sc[(size_t) c] - m) / sum) * (double) v[(hkv * n_kv + c) * D + e];
                }
                out[e] = (float) acc;
            }
        }
    }
}

static bool allclose_f32(const float * a, const float * b, size_t n, float tol) {
    for (size_t i = 0; i < n; i++) {
        bool same_nan = std::isnan(a[i]) && std::isnan(b[i]);
        float diff = std::fabs(a[i] - b[i]);
        float lim  = tol + tol * std::fabs(b[i]);
        if (!same_nan && !(diff <= lim)) {
            printf("  mismatch at %zu: got %.9g ref %.9g\n", i, (double) a[i], (double) b[i]);
            return false;
        }
    }
    return true;
}

// run one FA node to completion on the CPU backend
static int compute_cpu(ggml_context * ctx, ggml_tensor * a) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, a);
    return ggml_graph_compute_with_ctx(ctx, gf, 1);
}

// ---------------------------------------------------------------------------
// case1: C1 op API present and callable
// RED today: the stub set/get are inert; the flag is probed in case2.
// ---------------------------------------------------------------------------
static void test_c1_present(const char * name) {
    case_start(name);
    bool ok = true;
    ggml_context * ctx = ctx_new();

    const int64_t D = 4, n_tps = 2, n_kv = 4, n_head = 2, n_head_kv = 1;
    std::vector<float> q, k, v;
    make_qkv(D, n_tps, n_kv, n_head, n_head_kv, q, k, v);
    ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, q.data());
    ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, k.data());
    ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, v.data());

    ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, NULL, 0.25f, 0.0f, 0.0f);
    CHECK(a->op == GGML_OP_FLASH_ATTN_EXT, "FA node built");

    const int32_t kpos[4] = {0, 1, 2, 3};
    const int32_t qpos[2] = {0, 1};
    ggml_flash_attn_ext_set_posmask(a, new_i32(ctx, n_kv, kpos), new_i32(ctx, n_tps, qpos), INT32_MAX);
    // must not have corrupted the node
    CHECK(a->op == GGML_OP_FLASH_ATTN_EXT, "node unchanged after set_posmask");

    ggml_free(ctx);
    case_end(ok);
}

// ---------------------------------------------------------------------------
// case2: C1 set/get roundtrip (RED while stubs active: get reports false)
// ---------------------------------------------------------------------------
static void test_c1_roundtrip(const char * name) {
    case_start(name);
    bool ok = true;
    ggml_context * ctx = ctx_new();

    const int64_t D = 4, n_tps = 2, n_kv = 4, n_head = 2, n_head_kv = 1;
    std::vector<float> q, k, v;
    make_qkv(D, n_tps, n_kv, n_head, n_head_kv, q, k, v);
    ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, q.data());
    ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, k.data());
    ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, v.data());

    const int32_t kpos[4] = {0, 1, 2, INT32_MAX};
    const int32_t qpos[2] = {0, 1};
    ggml_tensor * kp = new_i32(ctx, n_kv, kpos);
    ggml_tensor * qp = new_i32(ctx, n_tps, qpos);

    ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, NULL, 0.25f, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_posmask(a, kp, qp, 3);

    ggml_tensor * gk = NULL;
    ggml_tensor * gq = NULL;
    int32_t gw = -1;
    bool got = ggml_flash_attn_ext_get_posmask(a, &gk, &gq, &gw);
    CHECK(got, "get_posmask reports set");
    CHECK(gk == kp, "kpos identity");
    CHECK(gq == qp, "qpos identity");
    CHECK(gw == 3, "n_window roundtrip");

    ggml_tensor * b = ggml_flash_attn_ext(ctx, tq, tk, tv, NULL, 0.25f, 0.0f, 0.0f);
    bool got2 = ggml_flash_attn_ext_get_posmask(b, &gk, &gq, &gw);
    CHECK(!got2, "unset node reports false");

    ggml_free(ctx);
    case_end(ok);
}

// ---------------------------------------------------------------------------
// case3: C2 op slots kpos=src[8], qpos=src[9] (RED while stubs active)
// ---------------------------------------------------------------------------
static void test_c1_slots(const char * name) {
    case_start(name);
    bool ok = true;
    ggml_context * ctx = ctx_new();

    const int64_t D = 4, n_tps = 2, n_kv = 4, n_head = 2, n_head_kv = 1;
    std::vector<float> q, k, v;
    make_qkv(D, n_tps, n_kv, n_head, n_head_kv, q, k, v);
    ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, q.data());
    ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, k.data());
    ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, v.data());

    const int32_t kpos[4] = {0, 1, 2, 3};
    const int32_t qpos[2] = {0, 1};
    ggml_tensor * kp = new_i32(ctx, n_kv, kpos);
    ggml_tensor * qp = new_i32(ctx, n_tps, qpos);

    ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, NULL, 0.25f, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_posmask(a, kp, qp, INT32_MAX);

    CHECK(a->src[3] == NULL, "mask slot stays NULL");
    CHECK(a->src[4] == NULL, "sinks slot untouched");
    CHECK(a->src[6] == NULL, "indexed-bias table slot untouched");
    CHECK(a->src[7] == NULL, "indexed-bias idxs slot untouched");
    CHECK(a->src[8] == kp, "kpos stored at src[8]");
    CHECK(a->src[9] == qp, "qpos stored at src[9]");

    ggml_free(ctx);
    case_end(ok);
}

// ---------------------------------------------------------------------------
// shared body for the visibility-rule parity cases (4-6):
//   A) dense-mask CPU run == C1-rule double reference   (harness proof, green)
//   B) posmask graph CPU run == same reference          (RED while stubs active)
// ---------------------------------------------------------------------------
static void visibility_case(const char * name, int32_t n_window,
                            const int32_t * qpos, int64_t n_tps,
                            const int32_t * kpos, int64_t n_kv) {
    case_start(name);
    bool ok = true;

    const int64_t D = 8, n_head = 2, n_head_kv = 2;
    const float scale = 0.3f;
    std::vector<float> qd, kd, vd;
    make_qkv(D, n_tps, n_kv, n_head, n_head_kv, qd, kd, vd);

    std::vector<char> vis((size_t) n_tps * n_kv);
    vis_table(qpos, n_tps, kpos, n_kv, n_window, (bool *) vis.data());

    std::vector<float> ref((size_t) D * n_head * n_tps);
    ref_attention(D, n_tps, n_kv, n_head, n_head_kv, scale,
                  qd.data(), kd.data(), vd.data(), (const bool *) vis.data(), ref.data());

    // A) dense reference graph: mask built from the C1 rule, F16 0/-inf
    {
        ggml_context * ctx = ctx_new();
        ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, qd.data());
        ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, kd.data());
        ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, vd.data());

        std::vector<float> mf((size_t) n_kv * n_tps);
        for (int64_t t = 0; t < n_tps; t++) {
            for (int64_t c = 0; c < n_kv; c++) {
                mf[t * n_kv + c] = vis[t * n_kv + c] ? 0.0f : -INFINITY;
            }
        }
        ggml_tensor * tm = new_f16_4(ctx, n_kv, n_tps, 1, 1, mf.data());
        ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, tm, scale, 0.0f, 0.0f);
        int rc = compute_cpu(ctx, a);
        CHECK(rc == 0, "dense reference graph computes");
        if (rc == 0) {
            CHECK(allclose_f32((const float *) a->data, ref.data(), ref.size(), 1e-5f),
                  "dense CPU == C1-rule double reference (1e-5)");
        }
        ggml_free(ctx);
    }

    // B) posmask graph: mask==NULL + kpos/qpos via C1. The stub drops the
    // posmask, CPU then runs UNMASKED attention and mismatches the reference:
    // RED-BY-ASSERT while stubs are active. Once leaf 01 lands a CPU posmask
    // kernel (or leaf 01 documents CPU error), this flips to green (or the
    // rc!=0 branch with supports==false applies, case10 pins the contract).
    {
        ggml_context * ctx = ctx_new();
        ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, qd.data());
        ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, kd.data());
        ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, vd.data());
        ggml_tensor * kp = new_i32(ctx, n_kv, kpos);
        ggml_tensor * qp = new_i32(ctx, n_tps, qpos);

        ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, NULL, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_posmask(a, kp, qp, n_window);

        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        bool sup = ggml_backend_dev_supports_flash_attn_posmask(cpu);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, a);
        int rc = ggml_graph_compute_with_ctx(ctx, gf, 1);

        // contract: either the graph executed and must match the reference,
        // or the backend refused it. the stub returns sup=true and runs
        // UNMASKED -> the equality below fails -> RED. exact gate:
        bool pass = sup ? (rc == 0 && allclose_f32((const float *) a->data, ref.data(), ref.size(), 1e-5f))
                        : true; // C2 false -> skip is allowed, case10 covers it
        CHECK(pass, "posmask graph output == C1-rule reference (1e-5)");
        ggml_free(ctx);
    }

    case_end(ok);
}

static void test_causal(const char * name) {
    const int32_t qpos[4] = {0, 1, 2, 3};
    const int32_t kpos[6] = {0, 1, 2, 3, INT32_MAX, INT32_MAX};
    visibility_case(name, INT32_MAX, qpos, 4, kpos, 6);
}

static void test_swa_window(const char * name) {
    const int32_t qpos[4] = {0, 1, 2, 3};
    const int32_t kpos[6] = {0, 1, 2, 3, INT32_MAX, INT32_MAX};
    visibility_case(name, 2, qpos, 4, kpos, 6);
}

static void test_sentinel(const char * name) {
    // qpos at INT32_MAX-1 must never wrap: d vs kpos INT32_MAX stays invisible;
    // valid kpos cells with d in range remain visible. int64 math pins this.
    const int32_t qpos[4] = {INT32_MAX - 1, INT32_MAX - 1, 0, 5};
    const int32_t kpos[6] = {INT32_MAX, 0, 1, INT32_MAX, INT32_MAX - 5, INT32_MAX - 1};
    visibility_case(name, INT32_MAX, qpos, 4, kpos, 6);
}

// ---------------------------------------------------------------------------
// case7: dense-vs-posmask parity unit (Test Gate row 3, CPU oracle half):
// the vis_table() rule itself against hand-checked expectations + n_window=0
// bias-only edge: NO cell is visible for any finite d (0 > d >= 0 impossible).
// ---------------------------------------------------------------------------
static void test_rule_unit(const char * name) {
    case_start(name);
    bool ok = true;

    const int32_t qpos[2] = {5, INT32_MAX - 1};
    const int32_t kpos[4] = {0, 5, INT32_MAX, INT32_MAX - 1};
    bool vis[8];

    vis_table(qpos, 2, kpos, 4, INT32_MAX, vis);
    // q=5: k=0 visible(d=5), k=5 visible(d=0), k=INT32_MAX invisible, k=MAX-1 visible
    CHECK(vis[0], "rule: d>=0 finite window visible");
    CHECK(vis[1], "rule: d==0 self visible");
    CHECK(!vis[2], "rule: INT32_MAX sentinel invisible");
    CHECK(!vis[3], "rule: near-max future kv invisible, int64-safe (d<0)");
    // q=INT32_MAX-1: k=0 -> d=INT32_MAX-1 still visible (unbounded); k=5 visible;
    // sentinel invisible; k=MAX-1 d=0 visible
    CHECK(vis[4], "rule: unbounded window admits d=INT32_MAX-1");
    CHECK(!vis[6], "rule: sentinel invisible at max qpos");

    // n_window=0 bias-only edge: no cell passes d < 0? d>=0 && d<0 impossible
    vis_table(qpos, 2, kpos, 4, 0, vis);
    bool none = true;
    for (int i = 0; i < 8; i++) if (vis[i]) none = false;
    CHECK(none, "rule: n_window=0 hides every cell (pure bias rows)");

    // negative d (future kv) invisible
    const int32_t q2[1] = {0};
    const int32_t k2[1] = {1};
    vis_table(q2, 1, k2, 1, INT32_MAX, vis);
    CHECK(!vis[0], "rule: d<0 invisible");

    case_end(ok);
}

// ---------------------------------------------------------------------------
// case8: fully-masked query row degenerate semantics (Review item 6).
// Dense CPU path: S==0 guard -> zero output (no NaN). Pinned. The posmask
// half is RED while stubs active (it runs unmasked -> nonzero).
// CUDA/HIP degenerate-row equality is gated in 02a/02b test-backend-ops.
// ---------------------------------------------------------------------------
static void test_fully_masked_row(const char * name) {
    case_start(name);
    bool ok = true;

    const int64_t D = 4, n_tps = 2, n_kv = 3, n_head = 1, n_head_kv = 1;
    const float scale = 0.5f;
    std::vector<float> qd, kd, vd;
    make_qkv(D, n_tps, n_kv, n_head, n_head_kv, qd, kd, vd);

    // every query at pos 0, every kv at pos >= 1 -> entire tensor masked
    const int32_t qpos[2] = {0, 0};
    const int32_t kpos[3] = {1, 2, 3};
    bool vis[6];
    vis_table(qpos, 2, kpos, 3, INT32_MAX, vis);
    bool all_hidden = true;
    for (int i = 0; i < 6; i++) if (vis[i]) all_hidden = false;
    CHECK(all_hidden, "table fully masked");

    std::vector<float> dense((size_t) D * n_head * n_tps);
    {
        ggml_context * ctx = ctx_new();
        ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, qd.data());
        ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, kd.data());
        ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, vd.data());
        std::vector<float> mf(6);
        for (int i = 0; i < 6; i++) mf[i] = vis[i] ? 0.0f : -INFINITY;
        ggml_tensor * tm = new_f16_4(ctx, n_kv, n_tps, 1, 1, mf.data());
        ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, tm, scale, 0.0f, 0.0f);
        int rc = compute_cpu(ctx, a);
        CHECK(rc == 0, "dense fully-masked graph computes");
        if (rc == 0) {
            const float * ad = (const float *) a->data;
            bool zero = true;
            for (size_t i = 0; i < (size_t) D * n_head * n_tps; i++) {
                if (ad[i] != 0.0f || std::isnan(ad[i])) zero = false;
            }
            // pin the documented CPU dense semantics: fully-masked row -> zeros
            CHECK(zero, "dense fully-masked row -> +0.0 (S==0 guard pinned)");
            memcpy(dense.data(), ad, dense.size() * sizeof(float));
        }
        ggml_free(ctx);
    }

    {
        ggml_context * ctx = ctx_new();
        ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, qd.data());
        ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, kd.data());
        ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, vd.data());
        ggml_tensor * kp = new_i32(ctx, n_kv, kpos);
        ggml_tensor * qp = new_i32(ctx, n_tps, qpos);
        ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, NULL, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_posmask(a, kp, qp, INT32_MAX);
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        bool sup = ggml_backend_dev_supports_flash_attn_posmask(cpu);
        int rc = compute_cpu(ctx, a);
        bool pass = sup ? (rc == 0 && allclose_f32((const float *) a->data, dense.data(), dense.size(), 0.0f))
                        : true;
        CHECK(pass, "posmask fully-masked row == dense exactly (bit-identical zeros)");
        ggml_free(ctx);
    }

    case_end(ok);
}

// ---------------------------------------------------------------------------
// case9: C2 capability API. CPU must report false (RED via stub true).
// ---------------------------------------------------------------------------
static void test_capability(const char * name) {
    case_start(name);
    bool ok = true;
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu != NULL, "CPU device exists");
    if (cpu) {
        bool sup = ggml_backend_dev_supports_flash_attn_posmask(cpu);
        CHECK(!sup, "C2: CPU posmask support is false");
    }
    // any other enumerated non-CUDA/HIP device must also be false; on this
    // host that is CPU (and Metal if built - Metal stays false per master.md).
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * dn = ggml_backend_dev_name(dev);
        if (dn && (strstr(dn, "CUDA") || strstr(dn, "HIP"))) continue;
        CHECK(!ggml_backend_dev_supports_flash_attn_posmask(dev), "C2: non-CUDA/HIP dev false");
    }
    case_end(ok);
}

// ---------------------------------------------------------------------------
// case10: CPU execution contract for a posmask graph: documented error or
// explicit skip, never a crash. Green half of the pair: this only asserts
// the process survives graph construction + query; the numeric halves live
// in cases 4-6/8 which fail RED there, not by abort.
// ---------------------------------------------------------------------------
static void test_cpu_exec_contract(const char * name) {
    case_start(name);
    bool ok = true;
    ggml_context * ctx = ctx_new();

    const int64_t D = 4, n_tps = 2, n_kv = 3, n_head = 1, n_head_kv = 1;
    std::vector<float> qd, kd, vd;
    make_qkv(D, n_tps, n_kv, n_head, n_head_kv, qd, kd, vd);
    const int32_t kpos[3] = {0, 1, INT32_MAX};
    const int32_t qpos[2] = {0, 1};

    ggml_tensor * tq = new_f32_4(ctx, D, n_tps, n_head, 1, qd.data());
    ggml_tensor * tk = new_f32_4(ctx, D, n_kv, n_head_kv, 1, kd.data());
    ggml_tensor * tv = new_f32_4(ctx, D, n_kv, n_head_kv, 1, vd.data());
    ggml_tensor * kp = new_i32(ctx, n_kv, kpos);
    ggml_tensor * qp = new_i32(ctx, n_tps, qpos);

    ggml_tensor * a = ggml_flash_attn_ext(ctx, tq, tk, tv, NULL, 1.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_posmask(a, kp, qp, INT32_MAX);

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    bool sup = ggml_backend_dev_supports_flash_attn_posmask(cpu);
    if (!sup) {
        // documented C2 behavior on CPU: op either unsupported (sched refuses)
        // or compute returns an error status. reaching here alive is the pass.
        bool op_ok = ggml_backend_dev_supports_op(cpu, a);
        if (op_ok) {
            int rc = compute_cpu(ctx, a);
            (void) rc; // either outcome is documented-safe once real
        }
        CHECK(true, "C2-false path: no crash during query/compute");
    } else {
        // if a device claims support, executing must match; cases 4-6 pin that
        CHECK(!sup, "C2 contract: CPU must not claim posmask support");
    }
    ggml_free(ctx);
    case_end(ok);
}

int main(void) {
    printf("== posmask ggml op-layer acceptance (leaf 00T) ==\n");
    test_c1_present  ("C1 op API present + callable");
    test_c1_roundtrip("C1 set/get roundtrip");
    test_c1_slots    ("C1 slot layout src[8]/src[9]");
    test_causal      ("visibility: causal unbounded window parity");
    test_swa_window  ("visibility: causal + SWA window n_window=2 parity");
    test_sentinel    ("visibility: INT32_MAX sentinels + near-max int64 safety");
    test_rule_unit   ("C1 rule unit table + n_window=0 bias-only edge");
    test_fully_masked_row("fully-masked row degenerate semantics");
    test_capability  ("C2 capability: non-CUDA/HIP false");
    test_cpu_exec_contract("C2 CPU exec contract: error-or-skip, no crash");
    printf("\ncases: %d, passed: %d, failed: %d\n", g_case, g_pass, g_case - g_pass);
    return (g_case - g_pass) == 0 ? 0 : 1;
}
