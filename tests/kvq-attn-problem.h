#pragma once

// kvq problem builder for the ggml_kvq_attn op (plans/kvq leaf 02a; adapted from the
// vendor snapshot kvq-attn-problem.h + test-kvq-attn.cpp graph hookup).
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
//
// Fork adaptations vs the vendor file:
//  - D is a template parameter (the vendor hard-coded 256); the kernels support {128, 256}
//  - frozen C1b slot map 0=q 1=kc 2=vc 3=tab 4=pt 5=k 6=v 7=rkv 8=ridx 9=mask; the vendor
//    launcher read pt/k/v/rkv/ridx/mask from other slots
//  - leaf 01's ggml_kvq_attn ctor is ATTN/LSE-only (SCORE/TOPK ctors land with leaf 03),
//    so the score modes build the node directly, mirroring the ctor's op_params
//  - the k tensor's cache layout is [D, n_tail, G, S] with row stride 32*(D/32) bytes
//    (the vendor test used a permuted cache view; the CPU reference forward and the
//    kernel launcher both read nb1 as the row stride, so a plain tensor is equivalent)
//  - device capability probe via ggml_backend_dev_supports_kvq_attn + the op-level
//    ggml_backend_supports_op (posmask C3b doctrine: probe the final node)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static const int KVQ_PROBLEM_MAX_D = 256;

// host copy of all inputs of one call, in the layouts of ggml_kvq_attn
template <int D>
struct kvq_problem {
    int G = 4, n_rep = 6, L = 1;
    int n_crow = 8192, n_chunk = 0, n_coarse = 0, n_tail = 1, cap = 0;
    int nwk = 16, nwv = 8;
    bool no_vgain = false; // GGML_KVQ_NO_VGAIN: vc rows are nwv words, no gain word
    ggml_type type_tail = GGML_TYPE_Q8_0;
    ggml_type type_res  = GGML_TYPE_Q8_0;
    float scale = 1.0f/16.0f;
    bool  has_mask = true;

    // the codes and tables are given by logical chunk and uploaded into pages: chunk t goes to page pt[t]
    // of a pool of n_pages pages (the other pages are zero); empty pt: the identity, n_pages = 0: n_chunk
    int                      n_pages = 0;
    std::vector<int32_t>     pt;

    std::vector<float>       q;    // [L][H][D]
    std::vector<int32_t>     kc;   // [G][n_coarse][nwk]
    std::vector<int32_t>     vc;   // [G][n_coarse][nwv + 1]
    std::vector<int8_t>      tinv; // [n_chunk][2G][D*D]
    std::vector<float>       taux; // [n_chunk][2G][3*D]
    std::vector<uint8_t>     k, v; // [n_tail][G][row]
    std::vector<uint8_t>     rkv;  // [2][G][cap][row]
    std::vector<int32_t>     ridx; // [G][cap]
    std::vector<ggml_fp16_t> mask; // [L][n_kv]

    // issue #67 round 3: the pre-decoded f16 resident tiles, empty = absent.
    // tk16 [G][cap16][D] (cap16 = cap + 1, row cap = the V gains), tv16 [G][D][cap16]
    std::vector<ggml_fp16_t> tk16;
    std::vector<ggml_fp16_t> tv16;

    int n_head() const { return G*n_rep; }
    int n_kv()   const { return n_coarse + n_tail; }
    int pages()  const { return n_pages > 0 ? n_pages : n_chunk; }
    int page(int t) const { return pt.empty() ? t : pt[t]; }
};

template <int D>
static size_t kvq_row_size(ggml_type type) {
    return ggml_row_size(type, D);
}

template <int D>
static void kvq_quantize_row(ggml_type type, const float * x, uint8_t * dst) {
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(x, (ggml_fp16_t *) dst, D);
    } else {
        ggml_get_type_traits(type)->from_float_ref(x, dst, D);
    }
}

template <int D>
static void kvq_dequantize_row(ggml_type type, const uint8_t * src, float * y) {
    ggml_get_type_traits(type)->to_float(src, y, D);
}

// out [n_coarse_max][G][L] f32 layout for the score modes (single stream)
template <int D>
static std::vector<int64_t> kvq_out_ne(int mode, const kvq_problem<D> & P) {
    mode &= ~GGML_KVQ_NO_VGAIN;
    if (mode == GGML_KVQ_ATTN || mode == GGML_KVQ_ATTN_LSE) {
        const int64_t ne2 = mode == GGML_KVQ_ATTN_LSE ? P.L + 1 : P.L; // the fork ctor's LSE plane rule (leaf 03)
        return { D, P.n_head(), ne2, 1 };
    }
    GGML_UNUSED(0);
    if (mode == GGML_KVQ_SCORE) {
        return { P.n_coarse, P.G, P.L, 1 };
    }
    return {}; // TOPK builds its own [n_top, G*L, 2] node
}

template <int D>
static std::string kvq_graph_key(int mode, int rep) {
    char buf[64];
    snprintf(buf, sizeof(buf), "kvq_%d_%d", mode, rep);
    return std::string(buf);
}

// build one op node on the given backend buffer; the caller owns the ggml_context
// reps = number of chained independent copies of the node (the last one is returned)
template <int D>
struct kvq_graph {
    ggml_context          * ctx = nullptr;
    ggml_backend_buffer_t   buf = nullptr;
    ggml_cgraph           * gf  = nullptr;
    ggml_tensor           * out = nullptr;
    ggml_tensor           * node = nullptr; // the kvq node itself (out may be a downstream top_k)
    int                     n_top = 0;

    ~kvq_graph() {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

// direct node build for the modes leaf 01's ctor refuses (SCORE / SCORE_TOPK): same
// op_params layout as ggml_kvq_attn (C1b), out shapes per C1
// tk16/tv16: the optional f16 resident tiles (issue #67 round 3; both null or both set)
template <int D>
static ggml_tensor * kvq_build_node(
        ggml_context * ctx, const kvq_problem<D> & P, int mode, int n_top, int n_sink,
        ggml_tensor * q, ggml_tensor * kc, ggml_tensor * vc, ggml_tensor * tab, ggml_tensor * pt,
        ggml_tensor * k, ggml_tensor * v, ggml_tensor * rkv, ggml_tensor * ridx, ggml_tensor * mask,
        ggml_tensor * tk16 = nullptr, ggml_tensor * tv16 = nullptr) {
    const int base = mode & ~GGML_KVQ_NO_VGAIN; // the flag rides the mode slot
    const int S = (int) q->ne[3];
    int64_t ne[4];
    if (base == GGML_KVQ_ATTN || base == GGML_KVQ_ATTN_LSE) {
        const std::vector<int64_t> n = kvq_out_ne<D>(base, P);
        ne[0] = n[0]; ne[1] = n[1]; ne[2] = n[2]; ne[3] = S;
    } else if (base == GGML_KVQ_SCORE) {
        ne[0] = P.n_coarse; ne[1] = P.G; ne[2] = P.L; ne[3] = S;
    } else { // GGML_KVQ_SCORE_TOPK: res [n_top, G*L, 2] f32 (plane 0 int32 ids reinterpreted, plane 1 scores)
        ne[0] = n_top; ne[1] = P.G*P.L; ne[2] = 2; ne[3] = S;
    }

    GGML_UNUSED(n_top);
    GGML_UNUSED(n_sink); // set post-build by the caller (see the topk cells)
    ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t * pp = result->op_params; // the set_op_params helpers are ggml.c internals
    GGML_ASSERT(GGML_MAX_OP_PARAMS/4 >= 16);
    memset(pp, 0, GGML_MAX_OP_PARAMS);
    memcpy(pp + 0, &P.scale, sizeof(float));
    pp[1] = P.n_coarse;
    pp[2] = tk16 ? (mode | GGML_KVQ_F16_TILES) : mode;
    pp[3] = kc ? (int32_t) (kc->ne[1]*kc->ne[3]) : 0;
    pp[4] = P.n_crow;
    // [5..12] per-stream: single-stream calls leave 0 (the launcher falls back to [1]).
    // [13..15] must stay 0 for the graph validator (leaf 01); the topk scalars are set
    // by the caller AFTER ggml_build_forward_expand (see test-kvq-attn topk cells).

    result->op     = GGML_OP_KVQ_ATTN;
    result->src[0] = q;
    result->src[1] = kc;
    result->src[2] = vc;
    result->src[3] = tab;
    result->src[4] = pt;
    result->src[5] = k;
    result->src[6] = v;
    result->src[7] = rkv;
    result->src[8] = ridx;
    result->src[9] = mask;
    result->src[10] = tk16;
    result->src[11] = tv16;
    return result;
}

template <int D>
static kvq_graph<D> * kvq_build(ggml_backend_t backend, const kvq_problem<D> & P, int mode, int n_top, int n_sink) {
    kvq_graph<D> * g = new kvq_graph<D>;
    const int n_tensors = 20;
    ggml_init_params ip = { ggml_tensor_overhead()*n_tensors + ggml_graph_overhead_custom(32, false), nullptr, true };
    g->ctx = ggml_init(ip);
    ggml_context * ctx = g->ctx;

    const int base = mode & ~GGML_KVQ_NO_VGAIN;
    const bool attn = base == GGML_KVQ_ATTN || base == GGML_KVQ_ATTN_LSE;
    GGML_UNUSED(attn);

    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, P.n_head(), P.L);
    ggml_set_name(q, "q");

    // leaf 01's graph validator asserts every non-mask src tensor unconditionally, so all
    // 10 slots get tensors even for modes that ignore them (score: vc/v/rkv/ridx; no-coarse:
    // kc/vc/tab/pt as 1-page dummies). The launchers skip the unused paths by shape/params.
    ggml_tensor * kc = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, P.nwk, P.n_crow, P.G, std::max(1, P.pages()));
    ggml_set_name(kc, "kc");
    ggml_tensor * vc = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, P.nwv + (P.no_vgain ? 0 : 1), P.n_crow, P.G, std::max(1, P.pages()));
    ggml_set_name(vc, "vc");
    ggml_tensor * tab = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, D*D + 3*D*(int) sizeof(float), 2*P.G, std::max(1, P.pages()));
    ggml_set_name(tab, "tab");
    ggml_tensor * pt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, std::max(1, P.n_chunk));
    ggml_set_name(pt, "pt");
    ggml_tensor * k = ggml_new_tensor_3d(ctx, P.type_tail, D, P.n_tail, P.G);
    ggml_set_name(k, "k");
    ggml_tensor * v = ggml_new_tensor_3d(ctx, P.type_tail, D, P.n_tail, P.G);
    ggml_set_name(v, "v");
    const int cap_eff = std::max(1, P.cap);
    ggml_tensor * rkv = ggml_new_tensor_4d(ctx, P.type_res, D, cap_eff, P.G, 2);
    ggml_set_name(rkv, "rkv");
    ggml_tensor * ridx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cap_eff, P.G);
    ggml_set_name(ridx, "ridx");
    ggml_tensor * mask = nullptr;
    if (P.has_mask) {
        mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, P.n_kv(), P.L);
        ggml_set_name(mask, "mask");
    }

    g->node = kvq_build_node<D>(ctx, P, mode, n_top, n_sink, q, kc, vc, tab, pt, k, v, rkv, ridx, mask);
    g->out  = g->node;
    if (mode == GGML_KVQ_SCORE_TOPK) {
        // the top-k ids/scores live in the node itself per C1; the test reads them
        // directly (no downstream op: the vendor graph chained ggml_top_k, whose
        // tie-breaking differs from the fused kernel - see the test note)
        g->n_top = n_top;
    }

    // issue #67 round 3: the f16 resident tiles when the problem carries them
    // (cap16 = cap + 1: the V gain words at tile row cap)
    if (P.tk16.size() > 0) {
        const int cap16 = std::max(1, P.cap + 1);
        ggml_tensor * tk16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, cap16, P.G, 1);
        ggml_set_name(tk16, "tk16");
        ggml_tensor * tv16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cap16, D, P.G, 1);
        ggml_set_name(tv16, "tv16");
        g->node = kvq_build_node<D>(ctx, P, mode, n_top, n_sink, q, kc, vc, tab, pt, k, v, rkv, ridx, mask, tk16, tv16);
        g->out = g->node;
    }

    g->gf = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(g->gf, g->out);

    g->buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!g->buf) {
        delete g;
        return nullptr;
    }

    auto set_named = [&](const char * name, const void * data, size_t size) {
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (t && size > 0) {
            GGML_ASSERT(ggml_nbytes(t) == size);
            ggml_backend_tensor_set(t, data, 0, size);
        }
    };
    set_named("q", P.q.data(), P.q.size()*sizeof(float));
    {
        std::vector<int32_t> rneg((size_t) cap_eff*P.G, -1);
        ggml_tensor * t = ggml_get_tensor(ctx, "ridx");
        ggml_backend_tensor_set(t, rneg.data(), 0, rneg.size()*sizeof(int32_t));
    }

    // the codes of logical chunk t into page pt[t] ([G][n_crow][nw] per page), the tables of chunk t into slot pt[t]
    auto set_pages = [&](const char * name, const void * data, size_t row_bytes) {
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (!t) {
            return;
        }
        const size_t page_bytes = t->nb[3];
        std::vector<uint8_t> pages_data(ggml_nbytes(t), 0);
        for (int c = 0; c < P.n_chunk; ++c) {
            uint8_t * dst = pages_data.data() + (size_t) P.page(c)*page_bytes;
            const int rows = std::min(P.n_crow, P.n_coarse - c*P.n_crow);
            for (int gi = 0; gi < P.G; ++gi) {
                memcpy(dst + (size_t) gi*P.n_crow*row_bytes,
                        (const uint8_t *) data + ((size_t) gi*P.n_coarse + (size_t) c*P.n_crow)*row_bytes, (size_t) rows*row_bytes);
            }
        }
        ggml_backend_tensor_set(t, pages_data.data(), 0, pages_data.size());
    };
    if (P.n_coarse > 0) {
        set_pages("kc", P.kc.data(), P.nwk*sizeof(int32_t));
        ggml_tensor * vt = ggml_get_tensor(ctx, "vc");
        set_pages("vc", P.vc.data(), (size_t) vt->ne[0]*sizeof(int32_t));
        if (ggml_tensor * t = ggml_get_tensor(ctx, "tab")) {
            const size_t slot = D*D + 3*D*sizeof(float);
            std::vector<uint8_t> tab_data(ggml_nbytes(t), 0);
            for (int c = 0; c < P.n_chunk; ++c) {
                for (int m = 0; m < 2*P.G; ++m) {
                    uint8_t * dst = tab_data.data() + (size_t) P.page(c)*t->nb[2] + (size_t) m*slot;
                    memcpy(dst, P.tinv.data() + ((size_t) c*2*P.G + m)*D*D, (size_t) D*D);
                    memcpy(dst + D*D, P.taux.data() + ((size_t) c*2*P.G + m)*3*D, 3*D*sizeof(float));
                }
            }
            ggml_backend_tensor_set(t, tab_data.data(), 0, tab_data.size());
        }
        std::vector<int32_t> pt_data(P.n_chunk);
        for (int c = 0; c < P.n_chunk; ++c) {
            pt_data[c] = P.page(c);
        }
        set_named("pt", pt_data.data(), pt_data.size()*sizeof(int32_t));
    }
    // P.k / P.v host layout [n_tail][G][row] -> tensor (D, n_tail, G): flat row (r, g) at g*n_tail + r
    {
        const size_t rs = kvq_row_size<D>(P.type_tail);
        std::vector<uint8_t> kt(P.k.size()), vt(P.v.size());
        for (int r = 0; r < P.n_tail; ++r) {
            for (int g = 0; g < P.G; ++g) {
                memcpy(kt.data() + ((size_t) g*P.n_tail + r)*rs, P.k.data() + ((size_t) r*P.G + g)*rs, rs);
                memcpy(vt.data() + ((size_t) g*P.n_tail + r)*rs, P.v.data() + ((size_t) r*P.G + g)*rs, rs);
            }
        }
        set_named("k", kt.data(), kt.size());
        set_named("v", vt.data(), vt.size());
    }
    set_named("rkv", P.rkv.data(), P.rkv.size());
    set_named("ridx", P.ridx.data(), P.ridx.size()*sizeof(int32_t));
    set_named("mask", P.mask.data(), P.mask.size()*sizeof(ggml_fp16_t));
    if (ggml_get_tensor(ctx, "tk16") != nullptr) {
        set_named("tk16", P.tk16.data(), P.tk16.size()*sizeof(ggml_fp16_t));
        set_named("tv16", P.tv16.data(), P.tv16.size()*sizeof(ggml_fp16_t));
    }

    return g;
}

// the node is executable on the backend: device marker + op-level probe on the final node (C6)
template <int D>
static bool kvq_backend_supports(ggml_backend_t backend, const kvq_graph<D> * g) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!ggml_backend_dev_supports_kvq_attn(dev)) {
        return false;
    }
    return ggml_backend_supports_op(backend, g->node);
}

// run and read back; empty vector = the backend declines the node
template <int D>
static std::vector<float> kvq_run(ggml_backend_t backend, const kvq_problem<D> & P, int mode, int n_top = 0, int n_sink = 0) {
    kvq_graph<D> * g = kvq_build<D>(backend, P, mode, n_top, n_sink);
    if (!g) {
        return {};
    }
    if (!kvq_backend_supports<D>(backend, g)) {
        delete g;
        return {};
    }
    if (ggml_backend_graph_compute(backend, g->gf) != GGML_STATUS_SUCCESS) {
        delete g;
        return {};
    }
    std::vector<float> res(ggml_nelements(g->out));
    ggml_backend_tensor_get(g->out, res.data(), 0, res.size()*sizeof(float));
    delete g;
    return res;
}

// repeat-count and bitwise-identity runs share one graph (the vendor test rebuilt per run;
// the pool scratch of the CUDA op makes back-to-back calls exercise the reuse path too)
template <int D>
struct kvq_repeater {
    ggml_backend_t be;
    kvq_graph<D> * g;
    bool ok;
    int mode;

    kvq_repeater(ggml_backend_t backend, const kvq_problem<D> & P, int mode_, int n_top = 0, int n_sink = 0)
        : be(backend), mode(mode_) {
        g = kvq_build<D>(backend, P, mode_, n_top, n_sink);
        ok = g && kvq_backend_supports<D>(backend, g);
    }
    ~kvq_repeater() {
        delete g;
    }
    std::vector<float> run() {
        std::vector<float> res;
        if (!ok) {
            return res;
        }
        if (ggml_backend_graph_compute(be, g->gf) != GGML_STATUS_SUCCESS) {
            return res;
        }
        res.resize(ggml_nelements(g->out));
        ggml_backend_tensor_get(g->out, res.data(), 0, res.size()*sizeof(float));
        return res;
    }
};
