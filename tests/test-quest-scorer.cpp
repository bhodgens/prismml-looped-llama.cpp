// Quest page scorer gate tests (plans/sparse-prefill/01-quest-page-scorer.md).
//
// case1  the bound factorization vs brute force per page (exact max(qk) form)
// case2  the selected pages contain the true top-10% by max attention score
//        (16 pages x 64 cells x 1 KV head x 128 head_dim synthetic keys)
// case3  boundary: the first page is always selected
// case4  boundary: the neighbor window (last 512 cells) is always selected
// case5  edge: fewer pages than the selection budget (all pages selected)
// case6  per-query-row normalization + block max reduce match the reference math
// case7  GQA: 8 query heads over 2 KV heads group like the FA h/gqa mapping
//
// CPU-only, runs everywhere. ASCII only.

#include "../src/llama-quest-scorer.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static void case_report(const char * name, bool ok) {
    printf("%-72s %s\n", name, ok ? "ok" : "FAIL");
    if (ok) {
        ++g_pass;
    }
}

// run the score graph of q/k on backend, return the host f32 copy
static std::vector<float> run_scores(ggml_backend_t backend,
        ggml_tensor * q, ggml_tensor * k, const llama_quest_params & p,
        int64_t * n_pages, int64_t * n_kv_h) {
    ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * scores = llama_quest_page_scores(ctx, q, k, p);
    if (n_pages) {
        *n_pages = scores->ne[0];
    }
    if (n_kv_h) {
        *n_kv_h = scores->ne[1];
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, scores);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> out((size_t) ggml_nelements(scores));
    ggml_backend_tensor_get(scores, out.data(), 0, out.size()*sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

// run the page selection of a host score tensor on backend, return the host I32 copy
static std::vector<int32_t> run_select(ggml_backend_t backend,
        const std::vector<float> & scores_h, int64_t n_pages, int64_t n_kv_h,
        const llama_quest_params & p, int64_t * n_sel) {
    ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pages, n_kv_h);
    ggml_tensor * sel = llama_quest_select_pages(ctx, scores, p);
    if (n_sel) {
        *n_sel = sel->ne[0];
    }
    GGML_ASSERT(sel->ne[1] == n_kv_h);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sel);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(scores, scores_h.data(), 0, scores_h.size()*sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<int32_t> out((size_t) ggml_nelements(sel));
    ggml_backend_tensor_get(sel, out.data(), 0, out.size()*sizeof(int32_t));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(backend != nullptr, "cpu backend");

    const int64_t D = 128;
    const int64_t PAGE = 64, N_PAGES = 16;
    const int64_t N_CELLS = PAGE*N_PAGES;
    const int64_t N_TOK = 32;

    llama_quest_params p;

    // ---- case1: the bound factorization vs brute force per page ----
    {
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd;

        std::vector<float> qd((size_t) D*N_TOK), kd((size_t) D*N_CELLS);
        for (auto & x : qd) x = nd(rng);
        for (auto & x : kd) x = nd(rng);

        ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_TOK, 1);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_CELLS, 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(q, qd.data(), 0, qd.size()*sizeof(float));
        ggml_backend_tensor_set(k, kd.data(), 0, kd.size()*sizeof(float));

        int64_t n_pages = 0, n_kv_h = 0;
        std::vector<float> out = run_scores(backend, q, k, p, &n_pages, &n_kv_h);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        bool shape_ok = n_pages == N_PAGES && n_kv_h == 1 && out.size() == (size_t) N_PAGES;
        CHECK(shape_ok, "score shape [16, 1], got [%lld, %lld]", (long long) n_pages, (long long) n_kv_h);

        bool ok = shape_ok;
        for (int64_t pg = 0; pg < N_PAGES && ok; ++pg) {
            // reference: per query row sum_d max(q_d*kmin_d, q_d*kmax_d)/D over the
            // page min/max, then max over the rows (single head: no head sum)
            double ref = -INFINITY;
            for (int64_t t = 0; t < N_TOK; ++t) {
                double bnd = 0.0;
                for (int64_t d = 0; d < D; ++d) {
                    double mn = INFINITY, mx = -INFINITY;
                    for (int64_t c = 0; c < PAGE; ++c) {
                        const float kv = kd[(size_t) (pg*PAGE + c)*D + d];
                        mn = std::min((double) kv, mn);
                        mx = std::max((double) kv, mx);
                    }
                    const float qv = qd[(size_t) t*D + d];
                    bnd += std::max(qv*mn, qv*mx)/D;
                }
                ref = std::max(ref, bnd);
            }
            const double got = out[(size_t) pg];
            if (fabs(got - ref) > 1e-4*(1.0 + fabs(ref))) {
                fprintf(stderr, "  page %lld: got %.6f ref %.6f\n", (long long) pg, got, ref);
                ok = false;
            }
        }
        case_report("case1: bound factorization vs brute force", ok);
    }

    // ---- case2: the selection contains the true top-10% by max attention score ----
    {
        // one shared key direction scaled by a per-page gain ladder plus tiny
        // jitter: both the Quest bound and the true attention are then exactly
        // monotone in the gain, so the scored picks must be the 2 highest-gain
        // pages
        std::mt19937 rng(5678);
        std::normal_distribution<float> nd;
        std::uniform_real_distribution<float> ud(-0.001f, 0.001f);

        // per page attention strength, well separated
        std::vector<float> page_gain((size_t) N_PAGES);
        for (int64_t pg = 0; pg < N_PAGES; ++pg) {
            page_gain[(size_t) pg] = 0.5f + 0.5f*pg;
        }
        // shuffle so the strongest page is not a window page
        std::shuffle(page_gain.begin(), page_gain.end(), rng);

        std::vector<float> base((size_t) D);
        for (auto & x : base) x = nd(rng);

        std::vector<float> qd((size_t) D*N_TOK), kd((size_t) D*N_CELLS);
        for (auto & x : qd) x = nd(rng);
        for (int64_t pg = 0; pg < N_PAGES; ++pg) {
            for (int64_t d = 0; d < D; ++d) {
                for (int64_t c = 0; c < PAGE; ++c) {
                    kd[(size_t) (pg*PAGE + c)*D + d] =
                        page_gain[(size_t) pg]*(base[(size_t) d] + ud(rng));
                }
            }
        }

        ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_TOK, 1);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_CELLS, 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(q, qd.data(), 0, qd.size()*sizeof(float));
        ggml_backend_tensor_set(k, kd.data(), 0, kd.size()*sizeof(float));

        std::vector<float> scores = run_scores(backend, q, k, p, nullptr, nullptr);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        int64_t n_sel = 0;
        std::vector<int32_t> sel = run_select(backend, scores, N_PAGES, 1, p, &n_sel);
        CHECK(n_sel == 1 + 8 + 2, "n_sel = first page + window(8) + top10%%(2), got %lld", (long long) n_sel);

        // the true page ranking by the max actual attention score over the block
        std::vector<double> page_max((size_t) N_PAGES, -INFINITY);
        for (int64_t pg = 0; pg < N_PAGES; ++pg) {
            for (int64_t t = 0; t < N_TOK; ++t) {
                for (int64_t c = 0; c < PAGE; ++c) {
                    double dot = 0.0;
                    const int64_t cell = pg*PAGE + c;
                    for (int64_t d = 0; d < D; ++d) {
                        dot += (double) qd[(size_t) t*D + d]*kd[(size_t) cell*D + d];
                    }
                    page_max[(size_t) pg] = std::max(page_max[(size_t) pg], dot);
                }
            }
        }
        std::vector<int64_t> rank((size_t) N_PAGES);
        for (int64_t i = 0; i < N_PAGES; ++i) {
            rank[(size_t) i] = i;
        }
        std::sort(rank.begin(), rank.end(), [&](int64_t a, int64_t b) {
            return page_max[(size_t) a] > page_max[(size_t) b];
        });

        bool ok = true;
        // the 2 scored picks (n_top = ceil(16*0.10) = 2) must be the 2
        // strongest pages by true attention
        std::vector<int32_t> scored_picks(sel.begin() + 9, sel.end());
        std::sort(scored_picks.begin(), scored_picks.end());
        std::vector<int32_t> want;
        for (int64_t i = 0; i < N_PAGES && (int64_t) want.size() < 2; ++i) {
            want.push_back((int32_t) rank[(size_t) i]);
        }
        std::sort(want.begin(), want.end());
        if (scored_picks != want) {
            fprintf(stderr, "  scored picks %d %d, true best %d %d (rank:",
                    scored_picks[0], scored_picks[1], want[0], want[1]);
            for (int64_t i = 0; i < 4; ++i) {
                fprintf(stderr, " %lld", (long long) rank[(size_t) i]);
            }
            fprintf(stderr, ")\n");
            ok = false;
        }
        // the first page and the window must be present
        std::vector<bool> have(N_PAGES, false);
        for (int32_t pg : sel) {
            CHECK(pg >= 0 && pg < N_PAGES, "page id %d in range", pg);
            if (pg >= 0 && pg < N_PAGES) {
                have[(size_t) pg] = true;
            }
        }
        for (int64_t pg = 0; pg < 9; ++pg) {
            if (!have[(size_t) pg]) {
                ok = false;
            }
        }
        case_report("case2: selection covers the true top by attention score", ok);
    }

    // ---- case3: the first page is always selected ----
    {
        // scores engineered so every scored pick is the last page
        std::vector<float> scores((size_t) N_PAGES, 0.0f);
        scores[(size_t) N_PAGES - 1] = 100.0f;

        int64_t n_sel = 0;
        std::vector<int32_t> sel = run_select(backend, scores, N_PAGES, 1, p, &n_sel);

        bool ok = n_sel == 11;
        for (int32_t pg : sel) {
            ok = ok && pg >= 0 && pg < N_PAGES;
        }
        ok = ok && std::find(sel.begin(), sel.end(), 0) != sel.end();
        case_report("case3: first page always selected", ok);
    }

    // ---- case4: the neighbor window is always selected ----
    {
        // 40 pages: the window is 8 pages (512 cells), picks land on page 39
        const int64_t np = 40;
        std::vector<float> scores((size_t) np, 0.0f);
        scores[(size_t) np - 1] = 100.0f;

        int64_t n_sel = 0;
        std::vector<int32_t> sel = run_select(backend, scores, np, 1, p, &n_sel);
        CHECK(n_sel == 9 + 4, "n_sel = 1 + 8 + ceil(40*0.10)=4, got %lld", (long long) n_sel);

        bool ok = true;
        for (int64_t pg = 0; pg < 9; ++pg) {
            ok = ok && std::find(sel.begin(), sel.end(), (int32_t) pg) != sel.end();
        }
        case_report("case4: neighbor window (8 pages after the first) selected", ok);
    }

    // ---- case5: fewer pages than the budget selects all pages ----
    {
        const int64_t np = 6; // budget: 1 + 8 fixed + ceil(0.6) > 6 pages
        std::vector<float> scores((size_t) np, 1.0f);

        int64_t n_sel = 0;
        std::vector<int32_t> sel = run_select(backend, scores, np, 1, p, &n_sel);
        CHECK(n_sel == np, "all %lld pages selected, got %lld", (long long) np, (long long) n_sel);

        bool ok = true;
        std::vector<bool> have((size_t) np, false);
        for (int32_t pg : sel) {
            CHECK(pg >= 0 && pg < np, "page id %d in range", pg);
            if (pg >= 0 && pg < np) {
                have[(size_t) pg] = true;
            }
        }
        for (int64_t pg = 0; pg < np; ++pg) {
            ok = ok && have[(size_t) pg];
        }
        case_report("case5: fewer pages than the budget selects all", ok);
    }

    // ---- case6: per-query-row normalization + block max reduce ----
    {
        // two heads: scores must equal max over rows of sum_h bound_h/1 where each
        // head bound carries its own 1/D - check against a direct two-head reference
        const int64_t H = 2;
        std::mt19937 rng(9123);
        std::normal_distribution<float> nd;

        std::vector<float> qd((size_t) D*N_TOK*H), kd((size_t) D*N_CELLS);
        for (auto & x : qd) x = nd(rng);
        for (auto & x : kd) x = nd(rng);

        ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_TOK, H);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_CELLS, 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(q, qd.data(), 0, qd.size()*sizeof(float));
        ggml_backend_tensor_set(k, kd.data(), 0, kd.size()*sizeof(float));

        std::vector<float> out = run_scores(backend, q, k, p, nullptr, nullptr);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        bool ok = true;
        for (int64_t pg = 0; pg < N_PAGES && ok; ++pg) {
            double ref = -INFINITY;
            for (int64_t t = 0; t < N_TOK; ++t) {
                double bnd = 0.0;
                for (int64_t h = 0; h < H; ++h) { // 1 kv head: every q head sums in
                    for (int64_t d = 0; d < D; ++d) {
                        double mn = INFINITY, mx = -INFINITY;
                        for (int64_t c = 0; c < PAGE; ++c) {
                            const float kv = kd[(size_t) (pg*PAGE + c)*D + d];
                            mn = std::min((double) kv, mn);
                            mx = std::max((double) kv, mx);
                        }
                        const float qv = qd[(size_t) (h*N_TOK + t)*D + d];
                        bnd += std::max(qv*mn, qv*mx)/D;
                    }
                }
                ref = std::max(ref, bnd);
            }
            const double got = out[(size_t) pg];
            if (fabs(got - ref) > 1e-4*(1.0 + fabs(ref))) {
                fprintf(stderr, "  page %lld: got %.6f ref %.6f\n", (long long) pg, got, ref);
                ok = false;
            }
        }
        case_report("case6: head sum + row normalization + block max", ok);
    }

    // ---- case7: GQA grouping like FA h/gqa ----
    {
        const int64_t H = 8, G = 2;
        std::mt19937 rng(777);
        std::normal_distribution<float> nd;

        std::vector<float> qd((size_t) D*N_TOK*H), kd((size_t) D*N_CELLS*G);
        for (auto & x : qd) x = nd(rng);
        for (auto & x : kd) x = nd(rng);

        ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_TOK, H);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, N_CELLS, G);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(q, qd.data(), 0, qd.size()*sizeof(float));
        ggml_backend_tensor_set(k, kd.data(), 0, kd.size()*sizeof(float));

        std::vector<float> out = run_scores(backend, q, k, p, nullptr, nullptr);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        bool ok = true;
        for (int64_t g = 0; g < G; ++g) {
            for (int64_t pg = 0; pg < N_PAGES; ++pg) {
                // reference: q heads h = g*4 .. g*4+3 sum their bounds (h/gqa = g)
                double ref = -INFINITY;
                for (int64_t t = 0; t < N_TOK; ++t) {
                    double bnd = 0.0;
                    for (int64_t h = g*(H/G); h < (g + 1)*(H/G); ++h) {
                        for (int64_t d = 0; d < D; ++d) {
                            double mn = INFINITY, mx = -INFINITY;
                            for (int64_t c = 0; c < PAGE; ++c) {
                                const float kv = kd[(size_t) ((g*N_CELLS + pg*PAGE + c)*D + d)];
                                mn = std::min((double) kv, mn);
                                mx = std::max((double) kv, mx);
                            }
                            const float qv = qd[(size_t) (h*N_TOK + t)*D + d];
                            bnd += std::max(qv*mn, qv*mx)/D;
                        }
                    }
                    ref = std::max(ref, bnd);
                }
                const double got = out[(size_t) g*N_PAGES + pg];
                // the graph accumulates f32 over 4 heads x 128 dims, the
                // reference doubles: rel 1e-3
                if (fabs(got - ref) > 1e-3*(1.0 + fabs(ref))) {
                    fprintf(stderr, "  kv head %lld page %lld: got %.6f ref %.6f\n",
                            (long long) g, (long long) pg, got, ref);
                    ok = false;
                }
            }
        }
        case_report("case7: GQA grouping h/gqa matches the reference", ok);
    }

    // ---- case8: page arithmetic helpers ----
    {
        bool ok = true;
        // n_pages: full, partial, exact
        ok = ok && llama_quest_n_pages(1024, p) == 16;
        ok = ok && llama_quest_n_pages(1000, p) == 16;
        ok = ok && llama_quest_n_pages(960, p) == 15;

        // n_selected: first page + 8 window pages + top10%, capped at n_pages
        ok = ok && llama_quest_n_selected(1024, p) == 11;   // 1 + 8 + ceil(1.6)
        ok = ok && llama_quest_n_selected(640, p) == 10;    // 1 + 8 + ceil(1.0)
        ok = ok && llama_quest_n_selected(512, p) == 8;     // capped: all 8 pages are window
        ok = ok && llama_quest_n_selected(128, p) == 2;     // 2 pages: 1 + 1
        ok = ok && llama_quest_n_selected(64, p) == 1;      // 1 page: capped

        case_report("case8: n_pages/n_selected arithmetic", ok);
    }

    printf("%d/%d cases pass, %d failures\n", g_pass, g_pass + g_fail, g_fail);
    ggml_backend_free(backend);
    return g_fail == 0 ? 0 : 1;
}
