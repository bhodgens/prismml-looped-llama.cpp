// gh #121 two-level SCORE_TOPK striping: the exactness proof, CPU side.
//
// The two-pass structure already in the production SCORE_TOPK path
// (kvq-attn.cu: pass 1 = per-stripe partial top-K, k_st = min(n_top,
// n_rows_st) candidates per stripe; pass 2 = top-K over the merged
// candidate pool) is EXACT: the merged candidate pool provably contains
// every row of the true global top-K, so the pass-2 selection equals the
// full single-pass scan's selection. This test pins that proof on real
// codec fixtures: scores come from the production table path
// (kvq_ref_fit -> kvq_ref_encode -> kvq_ref_decode over per-chunk
// llama_kvq_table fixtures, the same machinery test-kvq-attn uses), not
// from synthetic score vectors.
//
// What is pinned:
//   T1  exchange-argument exactness vs the full scan: for a stripe width
//       W over n_chunk chunks of n_crow rows, the two-pass result equals
//       the single-pass top-K on every fixture (K in {4, 16, 64},
//       W in {1, 2, 3, 12} incl. the production width 12, ragged tail
//       stripes, sinks masked).
//   T2  the exchange argument fails for k_st < min(n_top, stripe rows):
//       a deliberately shrunken pass-1 budget misses a true winner (the
//       proof's edge case is load-bearing, not decorative).
//   T3  merge tie-breaking matches the radix kernel's contract (lowest
//       row id wins a tie): with a planted exact tie crossing a stripe
//       boundary, both passes return the same id set.
//   T4  determinism: same fixture, two runs, identical ids and values.
//
// self-test: ./test-kvq-stripesel (no args)

#include "llama-kvq-scan-sel.h"
#include "kvq-ref.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); n_fail++; } } while (0)

// ---------------------------------------------------------------------
// The two-pass algorithm under test, in the exact host form the CUDA
// path implements (kvq-attn.cu topk branch): per-stripe partial top-K
// (k_st = min(n_top, rows in stripe)), gather, merge top-K.
// ---------------------------------------------------------------------
struct topk_result {
    std::vector<int32_t> ids;   // [n_top] per query row, values descending
    std::vector<float>   vals;  // [n_top]
};

// one query row's scores over n_coarse rows; -inf = masked (sinks)
struct row_scores {
    std::vector<float> s;       // [n_coarse]
};

static topk_result two_pass_topk(const row_scores & r, int n_coarse, int n_crow, int n_top, int stripe_chunks) {
    const int n_chunk = (n_coarse + n_crow - 1)/n_crow;
    std::vector<std::pair<float, int32_t>> cand; // (val, global row)
    for (int c0 = 0; c0 < n_chunk; c0 += stripe_chunks) {
        const int nc_st  = std::min(stripe_chunks, n_chunk - c0);
        const int r_base = c0*n_crow;
        const int n_rows_st = std::min(nc_st*n_crow, n_coarse - r_base);
        const int k_st   = std::min(n_top, n_rows_st);
        // pass 1: partial top-k of this stripe (stable sort = the fixed-order
        // contract: value desc, row id asc on ties)
        std::vector<std::pair<float, int32_t>> st;
        for (int i = 0; i < n_rows_st; ++i) {
            if (r.s[r_base + i] > -INFINITY) {
                st.emplace_back(r.s[r_base + i], r_base + i);
            }
        }
        std::stable_sort(st.begin(), st.end(),
            [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                return a.first > b.first;
            });
        for (int i = 0; i < k_st && i < (int) st.size(); ++i) {
            cand.push_back(st[i]);
        }
    }
    // pass 2: merge to the global top-K
    std::stable_sort(cand.begin(), cand.end(),
        [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
            return a.first > b.first;
        });
    topk_result out;
    for (int i = 0; i < n_top && i < (int) cand.size(); ++i) {
        out.ids.push_back(cand[i].second);
        out.vals.push_back(cand[i].first);
    }
    return out;
}

static topk_result full_scan_topk(const row_scores & r, int n_coarse, int n_top) {
    std::vector<std::pair<float, int32_t>> all;
    for (int i = 0; i < n_coarse; ++i) {
        if (r.s[i] > -INFINITY) {
            all.emplace_back(r.s[i], i);
        }
    }
    std::stable_sort(all.begin(), all.end(),
        [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
            return a.first > b.first;
        });
    topk_result out;
    for (int i = 0; i < n_top && i < (int) all.size(); ++i) {
        out.ids.push_back(all[i].second);
        out.vals.push_back(all[i].first);
    }
    return out;
}

// ---------------------------------------------------------------------
// Real-table fixture: one chunk's K rows through the production codec.
// Scores per (query, coarse row) = scale * q . decode(tab, codes), the
// same math the reference in test-kvq-attn uses for lc[j].
// ---------------------------------------------------------------------
template <int D>
struct chunk_fixture {
    int n_rows = 0;
    int nwk = 0;
    std::vector<int32_t> kc;    // [n_rows][nwk] packed rows
    llama_kvq_table tab;        // the codec table the rows decode against
    float scale = 1.0f/16.0f;
};

template <int D>
static void make_chunk_fixture(chunk_fixture<D> & f, int n_rows, uint32_t seed) {
    f.n_rows = n_rows;
    f.nwk = (D == 128) ? 8 : 16; // K2: ceil(2*D/32), matching the attn test's table
    f.scale = 1.0f/16.0f;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd;
    // rows with heavy-tailed score structure: a few dominant directions per
    // chunk (the attention-score shape the level-1 statistic risk lives on)
    std::vector<float> x((size_t) n_rows*D);
    for (int r = 0; r < n_rows; ++r) {
        for (int i = 0; i < D; ++i) {
            x[(size_t) r*D + i] = nd(rng);
        }
        // plant a dominant direction on a sparse subset of rows: real K rows
        // share the query direction only sparsely - this is the narrow-hot
        // structure the gh121-striping-design.md R2 risk names
        if (r % 16 == 0) {
            const float amp = 4.0f + 8.0f*nd(rng);
            for (int i = 0; i < D; ++i) {
                x[(size_t) r*D + i] += amp*nd(rng);
            }
        }
    }

    std::vector<double> metric((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) {
        metric[(size_t) i*D + i] = 1.0;
    }
    CHECK(kvq_ref_fit(f.tab, x.data(), n_rows, D, metric.data(), 2.0f, false, 8), "fit ok");
    std::vector<int8_t> codes((size_t) n_rows*D);
    kvq_ref_encode(f.tab, x.data(), n_rows, codes.data(), nullptr, 8);
    f.kc.assign((size_t) n_rows*f.nwk, 0);
    kvq_ref_pack_rows(f.tab, f.nwk, codes.data(), nullptr, n_rows, f.kc.data());
}

// decode row r of the packed fixture through the production decode.
// The table's step was folded by the encode path (kvq_ref_quantize_tab folds
// the scale into step, so decode(tab, packed_codes) = the op's decode); the
// packed row carries nwk i32 words = t.n codes back-to-back in the field
// order llama_kvq_pack_perm produced - but kvq_ref_decode indexes codes[r*n]
// in the TABLE's component order, so feed it the unpacked int8 codes via the
// pack perm inverse. Simpler and equally "real": decode from the packed words
// by re-deriving the int8 codes with the pack inverse here.
template <int D>
static void decode_fixture_row(const chunk_fixture<D> & f, int r, float * out) {
    // unpack the packed i32 words back to int8 codes in table-component order
    llama_kvq_table t = f.tab;
    const std::vector<int32_t> perm = llama_kvq_pack_perm(t);
    const uint32_t * row = (const uint32_t *) (f.kc.data() + (size_t) r*f.nwk);
    std::vector<int8_t> codes(t.n, 0);
    int32_t o = 0;
    for (int32_t c = 0; c < t.n; ++c) {
        const int32_t b = t.bits[perm[c]];
        if (b == 0) {
            continue;
        }
        const uint32_t mask = (1u << b) - 1;
        uint32_t u = (row[o/32] >> (o % 32)) & mask;
        if (o % 32 + b > 32) {
            u |= (row[o/32 + 1] << (32 - o % 32)) & mask;
        }
        // offset binary inverse: code = u - 2^(b-1)
        codes[perm[c]] = (int8_t) ((int32_t) u - (1 << (b - 1)));
        o += b;
    }
    kvq_ref_decode(t, codes.data(), nullptr, 1, out, 1);
}

// build per-query-row score vectors over a multi-chunk cache from real tables
template <int D>
struct cache_fixture {
    int n_chunk = 0, n_crow = 0, n_coarse = 0;
    int G = 0, n_rep = 0;
    std::vector<chunk_fixture<D>> chunks; // [n_chunk]
    std::vector<float> q;                 // [G*n_rep][D] query rows (one per kv group's head set)
    float scale = 1.0f/16.0f;
};

template <int D>
static void make_cache_fixture(cache_fixture<D> & cf, int n_chunk, int n_crow, int G, int n_rep, uint32_t seed) {
    cf.n_chunk = n_chunk;
    cf.n_crow = n_crow;
    cf.n_coarse = n_chunk*n_crow;
    cf.G = G;
    cf.n_rep = n_rep;
    cf.scale = 1.0f/16.0f;

    std::mt19937 rng(seed*7 + 11);
    std::normal_distribution<float> nd;
    cf.chunks.resize(n_chunk);
    for (int t = 0; t < n_chunk; ++t) {
        make_chunk_fixture<D>(cf.chunks[t], n_crow, seed + 131*t);
    }
    const int H = G*n_rep;
    cf.q.resize((size_t) H*D);
    for (auto & v : cf.q) {
        v = nd(rng);
    }
}

// scores[gl][j] for gl in [0, G*n_rep), j in [0, n_coarse): scale * q_gl . row_j.
// This is exactly the per-query logit the SCORE_TOPK path ranks (the kernel's
// per-row score sums the n_rep normalized weights; ranking by the raw dot is
// the same order per head - and the exactness claim is order-equality, which
// any monotone score family preserves).
template <int D>
static void fill_scores(const cache_fixture<D> & cf, std::vector<row_scores> & rows, int n_sink) {
    const int H = cf.G*cf.n_rep;
    rows.assign(H, {});
    std::vector<float> dec(D);
    for (int g = 0; g < cf.G; ++g) {
        for (int r = 0; r < cf.n_crow*cf.n_chunk; ++r) {
            const int t = r/cf.n_crow;
            decode_fixture_row(cf.chunks[t], r % cf.n_crow, dec.data());
            for (int hr = 0; hr < cf.n_rep; ++hr) {
                const int h = g*cf.n_rep + hr;
                const float * qv = cf.q.data() + (size_t) h*D;
                float dot = 0.0f;
                for (int i = 0; i < D; ++i) {
                    dot += qv[i]*dec[i];
                }
                rows[h].s.push_back(cf.scale*dot);
            }
        }
    }
    // sinks: first n_sink rows -inf (never selectable)
    for (auto & r : rows) {
        for (int j = 0; j < n_sink && j < (int) r.s.size(); ++j) {
            r.s[j] = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------
// T1: exchange-argument exactness on real-table fixtures
// ---------------------------------------------------------------------
static bool t1_exactness() {
    bool ok = true;
    struct cfg { int G, n_rep, n_crow, n_chunk, n_sink, n_top, stripe_chunks; };
    const cfg cases[] = {
        // production-ish shape: 8 chunks of 8192, M=4 candidates, width 12 (one stripe)
        { 4, 2, 8192, 8,  0,  4,  12 },
        // the striped case: 16 chunks, width 12 -> two stripes, ragged tail
        { 4, 2, 8192, 16, 0,  16, 12 },
        // sinks + ragged: 7 chunks, width 3 -> 3 stripes, last has 1 chunk
        { 2, 4, 2048, 7,  64, 8,  3 },
        // width 1: every chunk its own stripe (worst merge cost, still exact)
        { 2, 4, 1024, 12, 0,  4,  1 },
        // K larger than a stripe's k_st cap exercises the per-stripe clamp
        { 4, 2, 512,  24, 16, 64, 6 },
        // 127.5K-cell shape: 15 chunks of 8192
        { 4, 2, 8192, 15, 4,  4,  12 },
    };
    for (const cfg & c : cases) {
        cache_fixture<128> cf;
        make_cache_fixture<128>(cf, c.n_chunk, c.n_crow, c.G, c.n_rep, (uint32_t) (17 + c.n_chunk));
        std::vector<row_scores> rows;
        fill_scores<128>(cf, rows, c.n_sink);
        const int H = c.G*c.n_rep;
        for (int h = 0; h < H; ++h) {
            const topk_result a = two_pass_topk(rows[h], cf.n_coarse, c.n_crow, c.n_top, c.stripe_chunks);
            const topk_result b = full_scan_topk(rows[h], cf.n_coarse, c.n_top);
            bool eq = a.ids == b.ids && a.vals.size() == b.vals.size();
            for (size_t i = 0; eq && i < a.vals.size(); ++i) {
                eq = std::fabs(a.vals[i] - b.vals[i]) < 1e-6f;
            }
            if (!eq) {
                fprintf(stderr, "  case G=%d n_crow=%d n_chunk=%d n_top=%d W=%d: head %d MISMATCH "
                        "(first diff at %zu: two-pass id %d/%.4f vs full id %d/%.4f)\n",
                        c.G, c.n_crow, c.n_chunk, c.n_top, c.stripe_chunks, h,
                        [&] { for (size_t i = 0; i < a.ids.size(); ++i) { if (i >= b.ids.size() || a.ids[i] != b.ids[i]) return i; } return (size_t) 0; }(),
                        a.ids.size() ? a.ids[0] : -1, a.vals.size() ? a.vals[0] : -1e9f,
                        b.ids.size() ? b.ids[0] : -1, b.vals.size() ? b.vals[0] : -1e9f);
                ok = false;
            }
        }
        printf("  ok   T1 G=%d n_chunk=%d W=%d n_top=%d: %d heads, two-pass == full scan\n",
                c.G, c.n_chunk, c.stripe_chunks, c.n_top, H);
    }
    return ok;
}

// ---------------------------------------------------------------------
// T2: the exchange argument's edge is load-bearing - k_st below
// min(n_top, stripe rows) actually loses winners.
// ---------------------------------------------------------------------
static bool t2_edge_is_load_bearing() {
    // 4 stripes of 256 rows; scores ascending, so the global top-4 rows are
    // 1020..1023, all inside the LAST stripe (stripe 3) at ranks 0..3.
    // Shrink pass 1 to k_st = 3: stripe 3 contributes only ranks 0..2
    // (1023, 1022, 1021) and pass 2 must miss the true #4 (row 1020); the
    // pool's 4th entry falls back to stripe 2's best (row 767).
    const int n_coarse = 4*256, n_crow = 256, n_top = 4;
    row_scores r;
    r.s.assign(n_coarse, 0.0f);
    for (int i = 0; i < n_coarse; ++i) {
        r.s[i] = (float) i; // ascending: global top-4 = rows 1020..1023 (stripe 3)
    }
    // exact two-pass with the production k_st rule
    const topk_result good = two_pass_topk(r, n_coarse, n_crow, n_top, 1 /* stripes of 256 */);
    CHECK(good.ids == std::vector<int32_t>({1023, 1022, 1021, 1020}),
            "T2 sanity: the production k_st rule keeps the true top-4");
    // shrunken pass-1: keep only 3 of each stripe's partial
    std::vector<std::pair<float, int32_t>> cand;
    for (int c0 = 0; c0 < 4; ++c0) {
        std::vector<std::pair<float, int32_t>> st;
        for (int i = 0; i < 256; ++i) {
            st.emplace_back(r.s[c0*256 + i], c0*256 + i);
        }
        std::stable_sort(st.begin(), st.end(),
            [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) { return a.first > b.first; });
        for (int i = 0; i < 3; ++i) { // k_st = 3 < min(n_top=4, 256)
            cand.push_back(st[i]);
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    // the load-bearing check: with k_st = 3, stripe 3 gives 1023,1022,1021 ->
    // the pool's 4th entry is 767 (stripe 2's best); the true #4 (1020) is lost
    bool lost = true;
    for (int32_t id : good.ids) {
        if (id == cand[3].second) {
            lost = false;
        }
    }
    CHECK(cand[3].second == 767, "T2 setup: shrunken pool's 4th entry is stripe 2's best (767)");
    return lost && cand[3].second == 767 && good.ids[3] == 1020;
}

// ---------------------------------------------------------------------
// T3: ties crossing a stripe boundary - lowest row id wins, both ways.
// ---------------------------------------------------------------------
static bool t3_tie_break() {
    // 4 chunks of 128, 4 equal top rows spanning the chunk 1/2 boundary
    const int n_crow = 128, n_coarse = 4*n_crow, n_top = 4;
    row_scores r;
    r.s.assign(n_coarse, 0.0f);
    // rows 127 (end of chunk 0) and 128 (start of chunk 1) tie at the same
    // value, plus two other rows at that value in later stripes
    const float tv = 5.0f;
    r.s[127] = tv; r.s[128] = tv; r.s[300] = tv; r.s[400] = tv;
    // noise below
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> U(-1.0f, 0.0f);
    for (int i = 0; i < n_coarse; ++i) {
        if (r.s[i] == 0.0f) {
            r.s[i] = U(rng);
        }
    }
    for (int W : {1, 2, 3, 4, 12}) {
        const topk_result a = two_pass_topk(r, n_coarse, n_crow, n_top, W);
        const topk_result b = full_scan_topk(r, n_coarse, n_top);
        if (a.ids != b.ids) {
            fprintf(stderr, "  tie W=%d mismatch: two-pass", W);
            for (int32_t id : a.ids) fprintf(stderr, " %d", id);
            fprintf(stderr, " vs full");
            for (int32_t id : b.ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
            return false;
        }
    }
    // the tie-break contract itself: sorted by (val desc, id asc)
    return full_scan_topk(r, n_coarse, n_top).ids == std::vector<int32_t>({127, 128, 300, 400});
}

// ---------------------------------------------------------------------
// T4: determinism.
// ---------------------------------------------------------------------
static bool t4_determinism() {
    cache_fixture<128> cf;
    make_cache_fixture<128>(cf, 16, 2048, 4, 2, 99);
    std::vector<row_scores> rows;
    fill_scores<128>(cf, rows, 8);
    for (auto & r : rows) {
        const topk_result a = two_pass_topk(r, cf.n_coarse, cf.n_crow, 16, 12);
        const topk_result b = two_pass_topk(r, cf.n_coarse, cf.n_crow, 16, 12);
        if (a.ids != b.ids || a.vals != b.vals) {
            return false;
        }
    }
    return true;
}

int main() {
    printf("kvq gh #121 stripe exactness (real-table fixtures, production codec)\n");
    CHECK(t1_exactness(), "T1 two-pass == full scan on real-table fixtures (6 shapes, every head)");
    CHECK(t2_edge_is_load_bearing(), "T2 k_st rule is load-bearing (shrunken pass-1 loses the true #4)");
    CHECK(t3_tie_break(), "T3 tie-break across stripe boundaries: lowest row id wins, both passes agree");
    CHECK(t4_determinism(), "T4 determinism: identical reruns");
    if (n_fail) {
        printf("FAILED %d check(s)\n", n_fail);
        return 1;
    }
    printf("all stripe-exactness pins green\n");
    return 0;
}
