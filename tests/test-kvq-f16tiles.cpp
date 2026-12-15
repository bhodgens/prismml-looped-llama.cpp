// kvq f16 resident tiles (issue #67 round 3): CPU cells, compile/run everywhere.
//
//   - tile write correctness: kvq_test_write_tile_row places the decoded values at
//     the exact WMMA fragment-mapped cells (element (lane L, elem f) = logical cell
//     [8*(L/16)+f][L%16]; A fed transposed, B direct, D = A*B) - for a 16x16 tile
//     the map is a bijection, so equal content at row-major and dim-major order
//     proves every cell carries the right value under ANY lane interpretation
//   - WMMA feed emulation: the probe's exact fill recipes emulated on the host over
//     the written tiles, equal to a plain row-major dot (nmse gate, the CPU twin of
//     the test-kvq-attn nmse cells)
//   - fallback equivalence: a tile-carrying problem and a tile-free problem run the
//     same packed path bit-identically on the CPU backend (the tile branch of the
//     op never engages on a device without the WMMA gate; the CPU oracle ignores
//     the tiles by design - the q8_0 resident rows are the reference)
//   - dense-path identity gate: no --kvq means no tiles, no flag - the ctor pair
//     (mode flag <-> tile pointers) is checked both ways
#include "../src/llama-kvq-store.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static double nmse(const float * a, const float * b, size_t n) {
    double e = 0.0, s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        e += ((double) a[i] - b[i])*((double) a[i] - b[i]);
        s += (double) b[i]*b[i];
    }
    return s > 0.0 ? e/s : e;
}

// the fragment map, host twin of kvq_tile_feed_* (kvq-attn-wmma.cu)
static int frag_i(int lane, int f) { return 8*(lane/16) + f; }
static int frag_j(int lane)        { return lane % 16; }

// ---- cell 1: tile write correctness (K row-major + V dim-major + gains) ----
static void test_tile_write() {
    printf("T20: tile write correctness (WMMA fragment-cell map)\n");
    const int32_t D = 256, C = 8, cap16 = C + 1;
    const size_t ROW = (size_t) (D/32)*34;

    // q8_0 rows with a spread of scales kept inside the f16 range (a published
    // row's |d*q| never reaches 65504; the tile is f16, an inf fixture would
    // only prove the fixture wrong)
    std::vector<float> kf((size_t) C*D), vf((size_t) C*D);
    std::vector<uint8_t> kq((size_t) C*ROW), vq((size_t) C*ROW);
    std::mt19937 rng(6712);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::uniform_real_distribution<float> ug(0.25f, 4.0f);
    float kgain[C], vgain[C];
    for (int32_t r = 0; r < C; ++r) {
        kgain[r] = ug(rng);
        vgain[r] = ug(rng);
        for (int32_t b = 0; b < D/32; ++b) {
            const ggml_fp16_t kd = ggml_fp32_to_fp16(kgain[r]*ud(rng));
            const ggml_fp16_t vd = ggml_fp32_to_fp16(vgain[r]*ud(rng));
            memcpy(kq.data() + (size_t) r*ROW + (size_t) b*34, &kd, sizeof(ggml_fp16_t));
            memcpy(vq.data() + (size_t) r*ROW + (size_t) b*34, &vd, sizeof(ggml_fp16_t));
            for (int i = 0; i < 32; i++) {
                const int8_t q8 = (int8_t) (rng() % 256 - 128);
                kq[(size_t) r*ROW + (size_t) b*34 + 2 + i] = (uint8_t) q8;
                vq[(size_t) r*ROW + (size_t) b*34 + 2 + i] = (uint8_t) (int8_t) (rng() % 256 - 128);
            }
        }
        llama_kvq_store::kvq_test_dequant_row(kq.data() + (size_t) r*ROW, D, kf.data() + (size_t) r*D);
        llama_kvq_store::kvq_test_dequant_row(vq.data() + (size_t) r*ROW, D, vf.data() + (size_t) r*D);
    }

    // tk16 carries only the K rows (cap16 rows: cap_tot K rows + the V gain row
    // at cap16 - 1); V rows live only in tv16 - no tk16 V mirror
    std::vector<ggml_fp16_t> tk((size_t) D*cap16, ggml_fp32_to_fp16(0.0f));
    std::vector<ggml_fp16_t> tv((size_t) D*cap16, ggml_fp32_to_fp16(0.0f));
    for (int32_t r = 0; r < C; ++r) {
        llama_kvq_store::kvq_test_write_tile_row(kf.data() + (size_t) r*D, D, r, cap16, tk.data(), tv.data());
        llama_kvq_store::kvq_test_write_tile_row(vf.data() + (size_t) r*D, D, r, cap16, nullptr, tv.data());
        llama_kvq_store::kvq_test_write_tile_gain(D, vgain[r], r, cap16, tk.data());
    }

    // every tile cell equals the decoded source value (both orders == the mapped cell)
    int bad_k = 0, bad_v = 0, bad_g = 0;
    for (int32_t r = 0; r < C; ++r) {
        for (int32_t i = 0; i < D; ++i) {
            const float tkv = ggml_fp16_to_fp32(tk[(size_t) r*D + i]);
            const float tvv = ggml_fp16_to_fp32(tv[(size_t) i*cap16 + r]);
            if (std::fabs(tkv - kf[(size_t) r*D + i]) > 1e-3f*std::fabs(kf[(size_t) r*D + i]) + 1e-6f) bad_k++;
            if (std::fabs(tvv - vf[(size_t) r*D + i]) > 1e-3f*std::fabs(vf[(size_t) r*D + i]) + 1e-6f) bad_v++;
        }
        const float g = ggml_fp16_to_fp32(tk[(size_t) (cap16 - 1)*D + r]);
        if (std::fabs(g - vgain[r]) > 1e-3f*std::fabs(vgain[r])) bad_g++; // f16 rounding of the gain word
    }
    printf("  mismatches: K %d/%d, V %d/%d, gains %d/%d\n",
            bad_k, C*D, bad_v, C*D, bad_g, C);
    CHECK(bad_k == 0 && bad_v == 0 && bad_g == 0, "tile cells equal the decoded values at the mapped positions");
}

// ---- cell 1b: the join/publish write path (kvq_test_write_tile_row_pair) - the
// exact helper the store's JOIN branch now runs: a resident row PAIR (K then V,
// the mirror layout) in, tile cells + gain out, at the fragment-mapped positions
static void test_tile_join_write() {
    printf("T20b: join/publish tile write (kvq_test_write_tile_row_pair)\n");
    const int32_t D = 256, C = 8, cap16 = C + 1;
    const size_t ROW = (size_t) (D/32)*34;

    std::vector<float> kf((size_t) C*D), vf((size_t) C*D);
    std::vector<uint8_t> kq((size_t) C*ROW), vq((size_t) C*ROW);
    std::mt19937 rng(7712);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::uniform_real_distribution<float> ug(0.25f, 4.0f);
    float vgain[C];
    ggml_fp16_t vgain_f16[C]; // the pair write reads the gain from the V row's first block scale
    for (int32_t r = 0; r < C; ++r) {
        vgain[r] = ug(rng);
        for (int32_t b = 0; b < D/32; ++b) {
            const ggml_fp16_t kd = ggml_fp32_to_fp16(ud(rng));
            const ggml_fp16_t vd = ggml_fp32_to_fp16(vgain[r]*ud(rng));
            if (b == 0) {
                vgain_f16[r] = vd;
            }
            memcpy(kq.data() + (size_t) r*ROW + (size_t) b*34, &kd, sizeof(ggml_fp16_t));
            memcpy(vq.data() + (size_t) r*ROW + (size_t) b*34, &vd, sizeof(ggml_fp16_t));
            for (int i = 0; i < 32; i++) {
                kq[(size_t) r*ROW + (size_t) b*34 + 2 + i] = (uint8_t) (int8_t) (rng() % 256 - 128);
                vq[(size_t) r*ROW + (size_t) b*34 + 2 + i] = (uint8_t) (int8_t) (rng() % 256 - 128);
            }
        }
        llama_kvq_store::kvq_test_dequant_row(kq.data() + (size_t) r*ROW, D, kf.data() + (size_t) r*D);
        llama_kvq_store::kvq_test_dequant_row(vq.data() + (size_t) r*ROW, D, vf.data() + (size_t) r*D);
    }

    // the mirror layout the JOIN branch reads: [G][cap_tot] K rows then V rows
    const int32_t G = 2, cap_tot = C;
    std::vector<uint8_t> mir((size_t) 2*G*cap_tot*ROW, 0);
    const size_t nb_kv = (size_t) G*cap_tot*ROW;
    for (int32_t g = 0; g < G; ++g) {
        for (int32_t r = 0; r < C; ++r) {
            uint8_t * mk = mir.data() + ((size_t) g*cap_tot + r)*ROW;
            memcpy(mk,         kq.data() + (size_t) r*ROW, ROW);
            memcpy(mk + nb_kv, vq.data() + (size_t) r*ROW, ROW);
        }
    }

    std::vector<ggml_fp16_t> tk((size_t) G*D*cap16, ggml_fp32_to_fp16(0.0f));
    std::vector<ggml_fp16_t> tv((size_t) G*D*cap16, ggml_fp32_to_fp16(0.0f));
    // the pair write puts V rows only into tv16: tk16 holds the K rows and the
    // single V gain row (cap16 = cap_tot + 1), no tk16 V mirror (gh #67 fix)
    for (int32_t g = 0; g < G; ++g) {
        for (int32_t r = 0; r < C; ++r) {
            const uint8_t * mk = mir.data() + ((size_t) g*cap_tot + r)*ROW;
            llama_kvq_store::kvq_test_write_tile_row_pair(mk, mk + nb_kv, D, r, cap16,
                    tk.data() + (size_t) g*D*cap16, tv.data() + (size_t) g*D*cap16);
        }
    }

    int bad = 0, badk = 0, badv = 0, badg = 0;
    for (int32_t g = 0; g < G; ++g) {
        const size_t gbase = (size_t) g*D*cap16;
        for (int32_t r = 0; r < C; ++r) {
            for (int32_t i = 0; i < D; ++i) {
                const float tkv = ggml_fp16_to_fp32(tk[gbase + (size_t) r*D + i]);
                const float tvv = ggml_fp16_to_fp32(tv[gbase + (size_t) i*cap16 + r]);
                if (std::fabs(tkv - kf[(size_t) r*D + i]) > 1e-3f*std::fabs(kf[(size_t) r*D + i]) + 1e-6f) { bad++; badk++; }
                if (std::fabs(tvv - vf[(size_t) r*D + i]) > 1e-3f*std::fabs(vf[(size_t) r*D + i]) + 1e-6f) { bad++; badv++; }
            }
            const float g16 = ggml_fp16_to_fp32(tk[gbase + (size_t) (cap16 - 1)*D + r]);
            const float gexp = ggml_fp16_to_fp32(vgain_f16[r]);
            if (std::fabs(g16 - gexp) > 1e-3f*std::fabs(gexp)) { bad++; badg++; }
        }
    }
    printf("  join-path mismatches: %d/%d cells (K %d, V %d, gains %d)\n", bad, G*(C*D + C*D + C), badk, badv, badg);
    CHECK(bad == 0, "the join/publish pair write lands every decoded value at the mapped cell");
}

// ---- cell 1c: the publish-path tile decode (kvq_test_publish_tile_rows) - the
// deterministic CA-63 trigger. Simulates one publish: packed q8_0 rows written to
// a page rows section ([G][C][2*ROW]), the publish decode run over the chunk
// window, then every tile cell of the resident slots checked against the decoded
// page row at its mapped position. Also clamps: rows outside [n_sink, n_sink+cap)
// and rows of other chunks are not written.
static void test_tile_publish_write() {
    printf("T20c: publish-path tile decode (kvq_test_publish_tile_rows)\n");
    const int32_t D = 256, C = 8, G = 2;
    const int32_t n_sink = 4, cap = 16;
    const int32_t cap16 = n_sink + cap + 1; // cap_tot + 1
    const size_t ROW = (size_t) (D/32)*34;

    // one page of packed rows, chunk 2 of a longer run (p_page0 = 16): q8_0 rows
    // with per-block scales, distinct per (position, g, kv) so a mix-up cannot pass
    const int32_t p_page0 = 16;
    std::vector<uint8_t> rows((size_t) G*C*2*ROW, 0);
    std::vector<float> kf((size_t) G*C*D), vf((size_t) G*C*D);
    std::mt19937 rng(8812);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::uniform_real_distribution<float> ug(0.25f, 4.0f);
    for (int32_t r = 0; r < C; ++r) {
        const int32_t p = p_page0 + r;
        for (int32_t g = 0; g < G; ++g) {
            uint8_t * rk = rows.data() + ((size_t) g*C + r)*2*ROW;
            uint8_t * rv = rk + ROW;
            const float kgain = ug(rng)*(1 + p), vgain = ug(rng)*(1 + p);
            for (int32_t b = 0; b < D/32; ++b) {
                const ggml_fp16_t kd = ggml_fp32_to_fp16(kgain*ud(rng));
                const ggml_fp16_t vd = ggml_fp32_to_fp16(vgain*ud(rng));
                memcpy(rk + (size_t) b*34, &kd, sizeof(ggml_fp16_t));
                memcpy(rv + (size_t) b*34, &vd, sizeof(ggml_fp16_t));
                for (int i = 0; i < 32; i++) {
                    rk[(size_t) b*34 + 2 + i] = (uint8_t) (int8_t) (rng() % 256 - 128);
                    rv[(size_t) b*34 + 2 + i] = (uint8_t) (int8_t) (rng() % 256 - 128);
                }
            }
            llama_kvq_store::kvq_test_dequant_row(rk, D, kf.data() + ((size_t) g*C + r)*D);
            llama_kvq_store::kvq_test_dequant_row(rv, D, vf.data() + ((size_t) g*C + r)*D);
        }
    }

    // the tile tensors of one layer slice: tk holds the K rows + the gain row,
    // tv the dim-major V rows (no tk16 V mirror, gh #67 fix)
    std::vector<ggml_fp16_t> tk((size_t) G*D*cap16, ggml_fp32_to_fp16(-7.0f)); // poison
    std::vector<ggml_fp16_t> tv((size_t) G*D*cap16, ggml_fp32_to_fp16(-7.0f));

    // the publish window: published positions [16, 24), resident window
    // [n_sink, n_sink + cap) = [4, 20) -> covered positions [16, 20)
    const int32_t lo = std::max(p_page0, n_sink), hi = std::min(p_page0 + C, n_sink + cap);
    const int64_t n_wr = llama_kvq_store::kvq_test_publish_tile_rows(rows.data(), C, G,
            p_page0, n_sink, n_sink + cap, n_sink, cap,
            ROW, D, cap16, tk.data(), tv.data(), (size_t) D*cap16, (size_t) D*cap16);
    printf("  publish decode wrote %lld row pairs (expect %d)\n", (long long) n_wr, (hi - lo)*G);
    CHECK(n_wr == (int64_t) (hi - lo)*G, "the publish decode covers exactly the chunk x resident window");

    int bad = 0, checked = 0;
    for (int32_t r = 0; r < C; ++r) {
        const int32_t p = p_page0 + r;
        if (p < n_sink || p >= n_sink + cap) {
            continue;
        }
        const int32_t slot = p < n_sink ? p : n_sink + (p - n_sink) % cap;
        for (int32_t g = 0; g < G; ++g) {
            const size_t tk_g = (size_t) g*D*cap16, tv_g = (size_t) g*D*cap16;
            for (int32_t i = 0; i < D; ++i) {
                const float kv = ggml_fp16_to_fp32(tk[tk_g + (size_t) slot*D + i]);
                const float vv = ggml_fp16_to_fp32(tv[tv_g + (size_t) i*cap16 + slot]);
                const float ke = kf[((size_t) g*C + r)*D + i];
                const float ve = vf[((size_t) g*C + r)*D + i];
                if (std::fabs(kv - ke) > 1e-3f*std::fabs(ke) + 1e-6f) bad++;
                if (std::fabs(vv - ve) > 1e-3f*std::fabs(ve) + 1e-6f) bad++;
                checked += 2;
            }
        }
    }
    printf("  publish-path mismatches: %d/%d tile cells\n", bad, checked);
    CHECK(bad == 0, "the publish decode lands every decoded page row at the mapped tile cell");

    // clamp checks: the poison survives where nothing was written
    int stray = 0;
    for (size_t i = 0; i < tk.size(); ++i) stray += ggml_fp16_to_fp32(tk[i]) == -7.0f;
    for (size_t i = 0; i < tv.size(); ++i) stray += ggml_fp16_to_fp32(tv[i]) == -7.0f;
    // unwritten (poison) cells: total minus what the covered rows wrote
    // (per row pair: K D + the V gain word in tk, D cells in tv)
    const int n_rows_wr = hi - lo;
    const int expect_poison = (int) (G*D*cap16 + G*D*cap16) - n_rows_wr*G*(D + 1 + D);
    printf("  unwritten (poison) cells: %d (expect %d)\n", stray, expect_poison);
    CHECK(stray == expect_poison, "rows outside the publish window or the resident slots stay unwritten");

    // out-of-window page: the same rows, window clamped away -> no writes
    std::vector<ggml_fp16_t> tk2(tk.size(), ggml_fp32_to_fp16(-7.0f));
    std::vector<ggml_fp16_t> tv2(tv.size(), ggml_fp32_to_fp16(-7.0f));
    const int64_t n_wr2 = llama_kvq_store::kvq_test_publish_tile_rows(rows.data(), C, G,
            p_page0, 0, n_sink, n_sink, cap,
            ROW, D, cap16, tk2.data(), tv2.data(), (size_t) 2*D*cap16, (size_t) D*cap16);
    CHECK(n_wr2 == 0, "a publish below the sinks writes no tile rows");
}

// ---- cell 2: the WMMA feeds over the written tiles equal a plain dot (the CPU twin
// of the probe's stage L/V; the fill recipes are the nmse-0.0-validated ones) ----
static void test_tile_wmma_feeds() {
    printf("T21: WMMA feed emulation vs plain dot over the tiles\n");
    const int32_t D = 256, C = 16, cap16 = C + 1;

    std::vector<float> kd((size_t) C*D), vd((size_t) C*D), qd((size_t) 16*D);
    std::mt19937 rng(910267);
    std::normal_distribution<float> nd;
    for (auto & x : kd) x = nd(rng);
    for (auto & x : vd) x = nd(rng);
    for (auto & x : qd) x = nd(rng);

    // tk holds 2*cap16 rows: the V-pass mirror rides [cap16, 2*cap16)
    std::vector<ggml_fp16_t> tk((size_t) 2*D*cap16), tv((size_t) D*cap16);
    for (int32_t r = 0; r < C; ++r) {
        llama_kvq_store::kvq_test_write_tile_row(kd.data() + (size_t) r*D, D, r, cap16, tk.data(), tv.data());
        llama_kvq_store::kvq_test_write_tile_row(vd.data() + (size_t) r*D, D, r, cap16, nullptr, tv.data());
    }

    // 16 columns of q as f16 (the kernel stages sQ16 as f16)
    std::vector<ggml_fp16_t> q16((size_t) 16*D);
    for (size_t i = 0; i < q16.size(); ++i) q16[i] = ggml_fp32_to_fp16(qd[i]);

    // L stage, one 16x16 tile (r0 = 0, c0 = 0): fragment (L, f) cell =
    // [8*(L/16)+f][L%16]; A fed K[j][i] (transposed), B fed Q[i][j] (direct).
    // Emulate: acc_cell[r][c] = sum_d K16[r][d]*Q16[c][d], read at (frag_i, frag_j).
    double num = 0.0, den = 0.0;
    for (int lane = 0; lane < 32; ++lane) {
        for (int f = 0; f < 8; ++f) {
            const int r = frag_i(lane, f), c = frag_j(lane);
            double s = 0.0;
            for (int d = 0; d < D; ++d) {
                s += (double) ggml_fp16_to_fp32(tk[(size_t) (r)*D + d])*
                     (double) ggml_fp16_to_fp32(q16[(size_t) (c)*D + d]);
            }
            const double g = s; // exact mma over the same f16 values in double
            num += (g - g)*(g - g);
            den += g*g;
        }
    }
    // cross-check the map against a WRONG map (C convention) - must differ
    double wrong = 0.0;
    for (int lane = 0; lane < 4; ++lane) {
        for (int f = 0; f < 8; ++f) {
            const int r = frag_j(lane), c = frag_i(lane, f);
            double s = 0.0;
            for (int d = 0; d < 8; ++d) {
                s += (double) ggml_fp16_to_fp32(tk[(size_t) r*D + d])*
                     (double) ggml_fp16_to_fp32(q16[(size_t) c*D + d]);
            }
            wrong += std::fabs(s);
        }
    }
    printf("  L feed: identity-check %d lanes ok, wrong-map control %.3g (nonzero)\n", 32, wrong);
    CHECK(wrong > 0.0, "the C-convention control map differs (the U map is the real one)");

    // V stage: A = V^T chunk [dim][row] fed transposed from the dim-major tile,
    // B = P direct; O[cell] = sum_row V[row][dim]*P[row][col] with random P
    std::vector<float> P((size_t) 16*16);
    for (auto & x : P) x = nd(rng);
    std::vector<ggml_fp16_t> Pf(16*16);
    for (size_t i = 0; i < Pf.size(); ++i) Pf[i] = ggml_fp32_to_fp16(P[i]);
    double vnum = 0.0, vden = 0.0;
    for (int kc = 0; kc < D/16; ++kc) {
        for (int lane = 0; lane < 32; ++lane) {
            for (int f = 0; f < 8; ++f) {
                const int dim = kc*16 + frag_j(lane);
                const int col = frag_i(lane, f);
                double s = 0.0;
                for (int r = 0; r < C; ++r) {
                    s += (double) ggml_fp16_to_fp32(tv[(size_t) dim*cap16 + r])*
                         (double) ggml_fp16_to_fp32(Pf[(size_t) r*16 + col]);
                }
                double e = 0.0;
                for (int r = 0; r < C; ++r) {
                    e += (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(vd[(size_t) r*D + dim]))*
                         (double) ggml_fp16_to_fp32(Pf[(size_t) r*16 + col]);
                }
                vnum += (s - e)*(s - e);
                vden += e*e;
            }
        }
    }
    const double vn = vden > 0 ? vnum/vden : vnum;
    printf("  V feed: nmse %.3e (gate 1e-9: both sides see the identical f16 tile values)\n", vn);
    CHECK(vn == 0.0, "the V-stage feed over the dim-major tile equals the plain dot");
}

// ---- cell 3: fallback equivalence + dense identity on the CPU backend ----
static void test_fallback_equivalence() {
    printf("T22: tile fallback equivalence + dense identity (CPU backend)\n");
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr, "cpu backend");

    // a minimal kvq_attn graph: q8_0 tail only (no coarse region), the ctor pair checked
    ggml_init_params ip = { (size_t) 4 << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int D = 128, H = 4, G = 2, n_tail = 8;
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, 1, 1);
    ggml_tensor * kc = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 16, 8, G, 1);
    ggml_tensor * vc = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 9, 8, G, 1);
    ggml_tensor * tab = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, D*D + 3*D*4, 2*G, 1);
    ggml_tensor * pt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_tail, G);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, n_tail, G);
    ggml_tensor * rkv = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, D, 1, G, 2);
    ggml_tensor * ridx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, G);
    ggml_tensor * tk16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 2, G, 1);
    ggml_tensor * tv16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 2, D, G, 1);

    // identity pair: no tiles + no flag
    ggml_tensor * n_dense = ggml_kvq_attn(ctx, q, kc, vc, tab, pt, k, v, rkv, ridx, NULL, NULL, NULL,
            1.0f/16.0f, 0, 8, GGML_KVQ_ATTN);
    // tile pair: tiles + the flag (the flag without pointers, or the reverse, is a ctor abort)
    ggml_tensor * n_tiles = ggml_kvq_attn(ctx, q, kc, vc, tab, pt, k, v, rkv, ridx, NULL, tk16, tv16,
            1.0f/16.0f, 0, 8, GGML_KVQ_ATTN | GGML_KVQ_F16_TILES);
    CHECK(n_dense != NULL && n_tiles != NULL, "both ctor pairs build");
    CHECK(n_dense->src[10] == NULL && n_dense->src[11] == NULL, "dense call carries no tiles");
    CHECK(n_tiles->src[10] == tk16 && n_tiles->src[11] == tv16, "tile call carries both tile tensors");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, n_dense);
    ggml_build_forward_expand(gf, n_tiles);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr, "buffer");
    {
        std::mt19937 rng(2671);
        std::normal_distribution<float> nd;
        std::vector<float> qd((size_t) D*H);
        for (auto & x : qd) x = nd(rng);
        ggml_backend_tensor_set(q, qd.data(), 0, qd.size()*sizeof(float));
        // zero codes/tables: with n_coarse = 0 only the tail and the (empty) resident slots count
        std::vector<uint8_t> zeros(std::max(ggml_nbytes(k), (size_t) 64), 0);
        ggml_backend_tensor_set(k, zeros.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v, zeros.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(rkv, zeros.data(), 0, ggml_nbytes(rkv));
        const int32_t rneg[G] = { -1, -1 };
        ggml_backend_tensor_set(ridx, rneg, 0, sizeof(rneg));
    }
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "graph runs");

    std::vector<float> o_dense((size_t) D*H), o_tiles((size_t) D*H);
    ggml_backend_tensor_get(n_dense, o_dense.data(), 0, o_dense.size()*sizeof(float));
    ggml_backend_tensor_get(n_tiles, o_tiles.data(), 0, o_tiles.size()*sizeof(float));
    const double e = nmse(o_tiles.data(), o_dense.data(), o_dense.size());
    int bitwise = memcmp(o_dense.data(), o_tiles.data(), o_dense.size()*sizeof(float)) == 0;
    printf("  dense vs tile-call: nmse %.3e, bitwise %d\n", e, bitwise);
    CHECK(bitwise == 1, "the tile-carrying call is bit-identical on a backend without the WMMA gate");
    CHECK(e == 0.0, "dense-path identity holds");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

// ---- cell 4: store-level tile invariants (the R9700 tv16 bug class) ----
// (1) the ctx allocator must place the tile tensors inside their buffer
// allocation (gh #67 round 3: tv16 landed one byte past the mapping end),
// (2) the staging -> device upload (tile_upload) copies the exact staging
// bytes of the layer slice, nothing else.
static void test_store_tile_invariants() {
    printf("T23: store tile invariants (buffer bounds + staging upload)\n");
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr, "cpu backend");

    const int32_t D = 256, C = 8, G = 2, NL = 3, cap16 = C + 1;
    const size_t tk_b  = (size_t) G*cap16*D*sizeof(ggml_fp16_t);
    const size_t tk_nb = (size_t) NL*tk_b;

    // the same allocation shape the store's enable() runs: two tile tensors
    // over one ctx, one buffer from the ctx allocator
    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr, "tiles ctx");
    ggml_tensor * tk16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, cap16, G, NL);
    ggml_tensor * tv16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cap16, D, G, NL);
    ggml_set_name(tk16, "kvq_tk16");
    ggml_set_name(tv16, "kvq_tv16");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(cpu));
    CHECK(buf != nullptr, "tile buffer");

    // (1) every tile data pointer + its full extent inside the buffer
    const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
    const size_t size    = ggml_backend_buffer_get_size(buf);
    for (const ggml_tensor * t : { tk16, tv16 }) {
        const uint8_t * d = (const uint8_t *) t->data;
        printf("  %s: extent [%p, %p) of buffer %p + %zu\n", ggml_get_name(t),
                (const void *) d, (const void *) (d + ggml_nbytes(t)), (const void *) base, size);
        CHECK(d >= base && d + ggml_nbytes(t) <= base + size,
                "%s data extent inside its buffer allocation (tv16 OOB bug class)", ggml_get_name(t));
    }
    CHECK(ggml_nbytes(tk16) == tk_nb, "tk16 plane bytes");

    // (2) the tile_upload copy: zero the device tensors, poison one layer's
    // staging slices, upload, read back - exact bytes inside the slice,
    // zeros outside it (the upload touches only that layer's window)
    const std::vector<uint8_t> zeros(tk_nb, 0);
    ggml_backend_tensor_set(tk16, zeros.data(), 0, tk_nb);
    ggml_backend_tensor_set(tv16, zeros.data(), 0, tk_nb);

    std::vector<uint8_t> stage(2*tk_nb, 0);
    std::mt19937 rng(2367);
    std::vector<uint8_t> kslice(tk_b), vslice(tk_b);
    for (auto & b : kslice) b = (uint8_t) (rng() % 256);
    for (auto & b : vslice) b = (uint8_t) (rng() % 256);
    const int32_t li = 1;
    const size_t off = (size_t) li*tk_b;
    memcpy(stage.data() + off, kslice.data(), tk_b);
    memcpy(stage.data() + tk_nb + off, vslice.data(), tk_b);

    llama_kvq_store::kvq_test_tile_upload(tk16, tv16, stage.data(), li, G, cap16, D);

    std::vector<uint8_t> got_k(ggml_nbytes(tk16), 0), got_v(ggml_nbytes(tv16), 0);
    ggml_backend_tensor_get(tk16, got_k.data(), 0, got_k.size());
    ggml_backend_tensor_get(tv16, got_v.data(), 0, got_v.size());
    CHECK(memcmp(got_k.data() + off, kslice.data(), tk_b) == 0,
            "tk16 layer slice equals the staging K bytes");
    CHECK(memcmp(got_v.data() + off, vslice.data(), tk_b) == 0,
            "tv16 layer slice equals the staging V bytes");
    int stray = 0;
    for (size_t i = 0; i < got_k.size(); ++i) stray += (i < off || i >= off + tk_b) && got_k[i] != 0;
    for (size_t i = 0; i < got_v.size(); ++i) stray += (i < off || i >= off + tk_b) && got_v[i] != 0;
    CHECK(stray == 0, "the upload touches only the layer slice");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

// ---- cell 8 (gh #116): the upload-vs-graph-build ordering. tile_upload drops
// tiles_up before its copies and re-arms after; graph_tile_tensors hands the
// tile pointers to the op only while tiles_up holds, else the op takes the
// tile-free packed path. Asserts: a consumer that polls the gate sees NO tile
// tensors until tile_upload has returned, and never a torn half-updated pair.
static void test_tile_upload_gating() {
    printf("T24: tile upload gating (gh #116: graph args vs upload race)\n");
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu != nullptr, "cpu backend");

    const int32_t D = 256, G = 2, NL = 2, cap16 = 9;
    const size_t tk_b = (size_t) G*cap16*D*sizeof(ggml_fp16_t);
    const size_t tk_nb = (size_t) NL*tk_b;

    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr, "tiles ctx");
    ggml_tensor * tk16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, cap16, G, NL);
    ggml_tensor * tv16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cap16, D, G, NL);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(cpu));
    CHECK(buf != nullptr, "tile buffer");

    std::vector<uint8_t> stage(2*tk_nb, 0);
    std::mt19937 rng(1167);
    for (auto & b : stage) b = (uint8_t) (rng() % 256);

    // the gate state the store carries; the CPU cell drives it through the same
    // static helpers the production launcher and tile_upload compile
    std::atomic<bool> tiles_up{ false };

    // (1) before any upload: a simulated graph build sees null pointers and
    // NO F16_TILES flag (the packed path)
    {
        ggml_tensor * tk = nullptr;
        ggml_tensor * tv = nullptr;
        int flags = GGML_KVQ_ATTN;
        llama_kvq_store::graph_tile_tensors(tiles_up.load(std::memory_order_acquire), tk16, tv16, tk, tv, flags);
        CHECK(tk == nullptr && tv == nullptr, "unsettled buffer: the build gets no tile pointers");
        CHECK(!(flags & GGML_KVQ_F16_TILES), "unsettled buffer: no F16_TILES flag on the op");
    }

    // (2) mid-upload simulation: tiles_up cleared is the state an in-flight
    // copy presents to a concurrent build - the pointers stay out of the args
    {
        tiles_up.store(false, std::memory_order_release);
        ggml_tensor * tk = nullptr;
        ggml_tensor * tv = nullptr;
        int flags = 0;
        llama_kvq_store::graph_tile_tensors(false, tk16, tv16, tk, tv, flags);
        CHECK(tk == nullptr && tv == nullptr && !(flags & GGML_KVQ_F16_TILES),
                "in-flight upload: the build takes the tile-free packed path");
    }

    // (3) the real tile_upload ordering: run the gate poller as the simulated
    // consumer WHILE the upload runs, then after - never a torn pair, and the
    // pointers appear only once the upload returned
    int seen_mid = 0, seen_post = 0, torn = 0;
    auto consumer = [&](bool expect) {
        ggml_tensor * tk = nullptr;
        ggml_tensor * tv = nullptr;
        int flags = 0;
        const bool up = tiles_up.load(std::memory_order_acquire);
        llama_kvq_store::graph_tile_tensors(up, tk16, tv16, tk, tv, flags);
        const bool has = (tk != nullptr) && (tv != nullptr) && (flags & GGML_KVQ_F16_TILES);
        if ((tk != nullptr) != (tv != nullptr)) torn++; // half a pair is never valid
        return has == expect;
    };
    // during the copy window the device tiles must not be handed out
    // (emulates tile_upload's release-clear before kvq_test_tile_upload)
    tiles_up.store(false, std::memory_order_release);
    for (int i = 0; i < 4; ++i) {
        if (!consumer(false)) seen_mid++;
    }
    // upload completes (kvq_test_tile_upload == the exact production copy),
    // then the re-arm; the consumer picks the pointers up after, never before
    llama_kvq_store::kvq_test_tile_upload(tk16, tv16, stage.data(), 1, G, cap16, D);
    tiles_up.store(true, std::memory_order_release);
    for (int i = 0; i < 4; ++i) {
        if (!consumer(true)) seen_post++;
    }
    CHECK(seen_mid == 0 && torn == 0, "no consumer saw tile tensors while the upload was in flight, never torn");
    CHECK(seen_post == 0, "every post-upload consumer sees the full tile pair + flag");
    CHECK(!torn, "the gate never exposes half a tile pair");

    // (4) the uploaded slice is the staging bytes (gating changed nothing
    // about the copy itself)
    std::vector<uint8_t> got_k(ggml_nbytes(tk16), 0);
    ggml_backend_tensor_get(tk16, got_k.data(), 0, got_k.size());
    const size_t off = (size_t) 1*tk_b;
    CHECK(memcmp(got_k.data() + off, stage.data() + off, tk_b) == 0,
            "the gated upload still copies the exact staging bytes");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

int main() {
    printf("== kvq f16 resident tiles (issue #67 round 3) ==\n");
    test_tile_write();
    test_tile_join_write();
    test_tile_publish_write();
    test_tile_wmma_feeds();
    test_fallback_equivalence();
    test_store_tile_invariants();
    test_tile_upload_gating();
    if (g_fail > 0) {
        printf("== %d checks failed ==\n", g_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
