#pragma once

// kvq (plans/kvq C7, leaf 04): packed two-tier state of the attention layers,
// host tier.
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
// Ported from the vendor snapshot (llama-kvq-store.{h,cpp}) onto our cache
// classes, trimmed to the minimal surface the leaf-04 gates exercise (CPU
// tests T1-T8). The device-side streams/events of the full vendor pipeline
// (KIND_* copy-callback machinery, scratch prefill path, fitter scheduling)
// are declared here with their vendor semantics; the CPU build exercises the
// host logic (LRU placement, dedup, enable constraints, pool lifecycle,
// shutdown order), the GPU build (02a) activates the rest.
//
//   device: packed coarse rows and tables of the coarse region, resident
//           precise rows (rkv, ridx) of the layers, top-k bias
//   host:   precise store (the q8_0 K/V rows of the coarse region), mirrors of
//           the resident rows, slot state and row bitmaps of the resident slots
//
// resident slots of a (layer, kv head): [0, n_sink) hold the sinks (pinned),
// then cap evictable slots, then one trash slot. The unit of residency is one
// position's q8_0 K/V row per (layer, kv head) - ROWS, not chunks (CA-16);
// a chunk is never resident as a unit. A slot is free iff its row is not in
// the current request; the missing rows take the oldest free slots first
// (ties by slot order), so placement does not depend on the top-k order.

#include "llama-kvq-codec.h"
#include "llama-kvq-autobits.h"
#include "llama-kvq-params.h"
#include "llama-kvq-pool.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

struct llama_ubatch;
struct llama_batch;
class llama_kv_cache;
class llama_io_write_i;
class llama_io_read_i;
class llama_kvq_store;

// The smallest coarse region is one chunk; the prefetch selects prefetch_n rows
// that are not sinks.
inline int32_t llama_kvq_resident_slots(const llama_kvq_params & p) {
    return p.resident_cap;
}

class llama_kvq_store {
public:
    int64_t head_dim()  const { return D; }
    size_t  row_bytes() const { return ROW; }
    size_t  tab_slot()  const { return TAB_SLOT; }

    enum kind {
        KIND_PREFETCH = 0,
        KIND_JOIN     = 1,
        KIND_SCR_UP   = 2,
        KIND_SCR_JOIN = 3,
        KIND_SCR_RB   = 4,
        KIND_COUNT    = 5,
    };

    // kc, vc, tab: packed codes + tables of the coarse region; rkv/ridx: the
    // resident rows and their slot table; trig[KIND_COUNT]: host f32[1]
    // trigger tensors (CPU-buffer weights, so their reader starts a split and
    // the copy callback fires).
    struct layer_tensors {
        ggml_tensor * kc    = nullptr; // i32 [nwk, C, G, n_pages]
        ggml_tensor * vc    = nullptr; // i32 [nwv + 1, C, G, n_pages]
        ggml_tensor * tab   = nullptr; // i8 [TAB_SLOT, 2*G, n_pages]
        ggml_tensor * rkv   = nullptr; // q8_0 [D, cap_tot, G, 2], alias of the start of rkv_h
        ggml_tensor * rkv_h = nullptr; // f32 [ROW/4, 2*G*cap_tot + N_TRASH]
        ggml_tensor * ridx  = nullptr; // i32 [cap_tot, G]
        ggml_tensor * stage = nullptr; // f32 [ROW/4, n_stage], rows to scatter
        ggml_tensor * slots = nullptr; // i32 [n_stage], their rows of rkv_h
        ggml_tensor * pf_ids = nullptr; // f32 [n_top, G*L*S, 2], the fused score/topk
                                        // result of this layer (gh #40; emitted by
                                        // the leaf-03 score-topk ctor, null until then)
        // issue #67 round 3: pre-decoded f16 resident tiles of this layer, shared
        // device buffer across layers (tk16 row-major [D, cap16, G, S] with the
        // V gain words at tile row cap16; tv16 dim-major [cap16, D, G, S]). Null on a
        // failed/declined tile allocation (the op falls back to the packed path).
        // gh #116: the pointers enter the graph args only while tiles_up holds -
        // the upload copies are stream-ordered against the graph, not event-ordered,
        // so a tile H2D in flight while the graph reads the buffer is the fault
        // window; the launcher reads the flag at graph build, never mid-graph.
        ggml_tensor * tk16  = nullptr; // f16
        ggml_tensor * tv16  = nullptr; // f16
        ggml_tensor * trig[KIND_COUNT] = {};
        std::vector<ggml_tensor *> dkc;  // p: i32 [nwdk, C, G, n_pages]
        std::vector<ggml_tensor *> dvc;  // p: i32 [nwvd + 1, C, G, n_pages]
        ggml_tensor * dtab  = nullptr;   // i8 [refit_slot, 2*G*n_delta, n_pages] (raw, host-format rows)
        ggml_tensor * dtabk = nullptr;   // i8 [refit_slot, 2*G*n_delta, n_pages] (kernel-layout rows)
    };

    // resident slot state of a layer for the fetch path (unit-test hook):
    // 0 = off (no coarse rows yet), 1 = armed (chunks published, prefetch
    // triggers built), 2 = active (a fetch has uploaded rows + ridx)
    int32_t fetch_state(int32_t il) const;

    // T=1 fetch counters (stats log + report)
    int64_t n_pf_fires()   const { return stat_pf; }
    int64_t n_pf_rows()    const { return stat_rows; }
    int64_t n_chunks_fit() const { return stat_fit; }

    // gh #40: KIND_PREFETCH anchors placed by build_decode_graph (graph-build proof;
    // a placement only fires the callback where the device runs the score/topk node)
    int64_t n_pf_placed() const { return stat_pf_placed; }

    // kvq auto bits (issue #83): the quality-at-budget controller. The fit
    // bits move only at publish events; the context feeds the decode margin
    // proxy per decode and the store folds it at the next publish. auto_on is
    // false unless --kvq-bits auto: explicit bits never touch any of this.
    bool    auto_bits_on() const { return auto_on; }
    int32_t auto_fit_k()   const { return fit_k; }
    int32_t auto_fit_v()   const { return fit_v; }
    int64_t n_auto_obs()   const { return stat_auto_obs; }
    void observe_margin(double margin) {
        if (auto_on && std::isfinite(margin)) {
            auto_st.margin = auto_st.margin_seen ? (1 - auto_cfg.ewma_a)*auto_st.margin + auto_cfg.ewma_a*(float) margin
                                                 : (float) margin;
            auto_st.margin_seen = true;
        }
    }
    void observe_gap(double gap) {
        if (auto_on && std::isfinite(gap)) {
            auto_st.gap = auto_st.gap_seen ? (1 - auto_cfg.ewma_a)*auto_st.gap + auto_cfg.ewma_a*(float) gap
                                           : (float) gap;
            auto_st.gap_seen = true;
        }
    }

    // the pure state arithmetic behind fetch_state, shared with the unit cells
    static int32_t kvq_test_fetch_state(int32_t n_coarse, int32_t n_pub) {
        return n_coarse == 0 ? 0 : (n_pub == 0 ? 1 : 2);
    }

    // publish boundary (CA-16 rows-not-chunks): only whole chunks entirely below
    // the current ubatch go coarse - the rows this graph writes stay precise
    static int32_t kvq_test_publish_boundary(int32_t ub_lo, int32_t n_chunk_rows) {
        return ub_lo/n_chunk_rows*n_chunk_rows;
    }

    // decode one q8_0 row, the block formula the kernels use (block = {f16 d; int8 qs[32]})
    // memcpy loads: the row bytes live in a uint8_t buffer, direct punned reads
    // alias and miscompile at -O2/O3 (852/2048 wrong V cells in test-kvq-f16tiles)
    static void kvq_test_dequant_row(const uint8_t * r, int32_t D, float * out) {
        for (int32_t b = 0; b < D/32; b++) {
            ggml_fp16_t hd;
            memcpy(&hd, r + (size_t) b*34, sizeof(hd));
            const float d = ggml_fp16_to_fp32(hd);
            for (int i = 0; i < 32; i++) {
                int8_t q;
                memcpy(&q, r + (size_t) b*34 + 2 + i, 1);
                out[b*32 + i] = d*(float) q;
            }
        }
    }

    // issue #67 round 3, the tile write the CPU tests share with the publish pass:
    // one decoded row (x, f32, D values) into the K tile (row-major) and the V tile
    // (dim-major) of the same slot. The layouts are the WMMA feed layouts of
    // ggml/src/ggml-cuda/kvq-attn-wmma.cu. cap16 is the tile row count of tk16
    // (cap_tot + 1: cap_tot K rows + the V gain row at cap16 - 1). tk16 may be
    // null: V rows live only in the dim-major tile (the kernel reads V from tv16).
    static void kvq_test_write_tile_row(const float * x, int32_t D, int32_t slot,
            int32_t cap16, ggml_fp16_t * tk16, ggml_fp16_t * tv16) {
        if (tk16) {
            ggml_fp16_t * rk = tk16 + (size_t) slot*D;
            for (int32_t i = 0; i < D; i++) {
                rk[i] = ggml_fp32_to_fp16(x[i]);
            }
        }
        for (int32_t i = 0; i < D; i++) {
            tv16[(size_t) i*cap16 + slot] = ggml_fp32_to_fp16(x[i]); // dim-major
        }
    }

    // the V gain word of one slot (the publish writes it from the V row scale);
    // the gain row is the last tile row of the tk16 plane (index cap16 - 1)
    static void kvq_test_write_tile_gain(int32_t D, float gain, int32_t slot, int32_t cap16, ggml_fp16_t * tk16) {
        tk16[(size_t) (cap16 - 1)*D + slot] = ggml_fp32_to_fp16(gain);
    }

    // one resident row pair (K then V q8_0, the mirror layout) into the tiles of
    // one slot: the write the join/publish path and the CPU tests share (no drift)
    static void kvq_test_write_tile_row_pair(const uint8_t * mk, const uint8_t * mv, int32_t D,
            int32_t slot, int32_t cap16, ggml_fp16_t * tk16, ggml_fp16_t * tv16) {
        float x[256];
        GGML_ASSERT(D <= 256);
        kvq_test_dequant_row(mk, D, x);
        kvq_test_write_tile_row(x, D, slot, cap16, tk16, tv16);
        kvq_test_dequant_row(mv, D, x);
        // the V row lands only in the dim-major tv16 tile (tk16 holds the K rows
        // and the single gain row; a K-side V write here overruns the slice, gh #67)
        kvq_test_write_tile_row(x, D, slot, cap16, nullptr, tv16);
        // the V gain word: the f16 d of the first q8_0 block of the V row
        const float gain = ggml_fp16_to_fp32(*(const ggml_fp16_t *) mv);
        kvq_test_write_tile_gain(D, gain, slot, cap16, tk16);
    }

    // issue #67 round 3 (CA-63): the publish-path tile decode, the deterministic
    // trigger. Decodes the window rows [max(p0, p_page0), min(p1, p_page0 + C)) of
    // one page rows section ([G][C][2*ROW], q8_0 K then V per row) into the tile
    // slots the resident scan reads: slot = p below the sinks, ring order
    // (p - n_sink) % cap above. Returns the row pairs written. The JOIN refresh
    // stays as the per-ubatch tail complement.
    static int64_t kvq_test_publish_tile_rows(const uint8_t * rows, int32_t C, int32_t G,
            int32_t p_page0, int32_t p0, int32_t p1, int32_t n_sink, int32_t cap,
            size_t ROW, int32_t D, int32_t cap16,
            ggml_fp16_t * tk16, ggml_fp16_t * tv16, size_t tk_step, size_t tv_step) {
        const int32_t lo = std::max(p0, p_page0);
        const int32_t hi = std::min(p1, p_page0 + C);
        int64_t n = 0;
        for (int32_t p = lo; p < hi; ++p) {
            const int32_t slot = p < n_sink ? p : n_sink + (p - n_sink) % cap;
            const uint8_t * rk = rows + (size_t) ((p - p_page0)*2)*ROW;
            for (int32_t g = 0; g < G; ++g) {
                const uint8_t * mk = rk + (size_t) g*2*C*ROW;
                kvq_test_write_tile_row_pair(mk, mk + ROW, D, slot, cap16,
                        tk16 + g*tk_step, tv16 + g*tv_step);
            }
            n += G;
        }
        return n;
    }

    // one layer's staging tile slices -> the device tiles; the copy tile_upload
    // runs, static so the CPU test compiles the exact arithmetic (no drift)
    static void kvq_test_tile_upload(ggml_tensor * tk16, ggml_tensor * tv16,
            const uint8_t * stage, int32_t li, int32_t G, int32_t cap16, int64_t D) {
        const size_t slice = (size_t) G*cap16*D*sizeof(ggml_fp16_t);
        const size_t off   = (size_t) li*slice;
        GGML_ASSERT(off + slice <= ggml_nbytes(tk16));
        GGML_ASSERT(off + slice <= ggml_nbytes(tv16));
        ggml_backend_tensor_set(tk16, stage + off, off, slice);
        ggml_backend_tensor_set(tv16, stage + ggml_nbytes(tk16) + off, off, slice);
    }

    // gh #116: the graph-builder gate. Hands out tk16/tv16 + the F16_TILES flag
    // only while tiles_up holds; an upload racing the build yields nulls and the
    // op takes the tile-free packed path. Static so the CPU test compiles the
    // exact gate the launcher runs (no drift).
    static void graph_tile_tensors(bool tiles_up, ggml_tensor * tk16, ggml_tensor * tv16,
            ggml_tensor *& tk, ggml_tensor *& tv, int & mode_flags) {
        if (tk16 && tv16 && tiles_up) {
            tk = tk16;
            tv = tv16;
            mode_flags |= GGML_KVQ_F16_TILES;
        }
    }

    // T=1 residency unit-test hooks, static inline: the CPU test binary and the
    // publish pass compile the SAME code, no drift. encode_row is one f32 row
    // into C2 packed words (+ the f16 gain word for V); fit_encode is the whole
    // production codec chain (fit_cov -> fit_bits -> encode -> pack -> table).
    static void kvq_test_encode_row_prep(const llama_kvq_table & t, const float * x, int32_t * words, float * gain,
            const int32_t * perm, int32_t n_words, float * y, int8_t * codes) {
        for (int c = 0; c < t.n; c++) {
            double acc = 0.0;
            for (int i = 0; i < t.n; i++) {
                acc += (double) (x[i] - t.mu[i])*t.fwd[(size_t) i*t.n + c];
            }
            y[c] = (float) acc;
        }
        float g = 1.0f;
        if (t.is_v) {
            double ss = 0.0;
            for (int c = 0; c < t.n; c++) {
                ss += (double) y[c]*y[c];
            }
            g = (float) std::sqrt(ss/t.gain_den) + 1e-8f;
            for (int c = 0; c < t.n; c++) {
                y[c] /= g;
            }
            if (gain) {
                *gain = g;
            }
        } else if (gain) {
            *gain = 1.0f;
        }
        for (int c = 0; c < t.n; c++) {
            const int b = t.bits[c];
            if (b == 0) {
                codes[c] = 0;
                continue;
            }
            const float half = (float) (1 << (b - 1));
            const float q    = std::floor(y[c]/t.step[c]);
            codes[c] = (int8_t) std::clamp(q, -half, half - 1.0f);
        }
        // pack (llama_kvq_pack_perm order, offset binary), same as kvq_ref_pack_rows
        uint32_t * w = (uint32_t *) words;
        std::fill(w, w + n_words + (t.is_v ? 1 : 0), 0u);
        int32_t o = 0;
        for (int32_t c = 0; c < t.n; c++) {
            const int32_t b = t.bits[perm[c]];
            if (b == 0) {
                continue;
            }
            const uint32_t u = (uint32_t) (codes[perm[c]] + (1 << (b - 1))) & ((1u << b) - 1);
            w[o/32] |= u << (o % 32);
            if (o % 32 + b > 32) {
                w[o/32 + 1] |= u >> (32 - o % 32);
            }
            o += b;
        }
        if (t.is_v) {
            w[n_words] = (uint32_t) ggml_fp32_to_fp16(g);
        }
    }

    static void kvq_test_encode_row(const llama_kvq_table & t, const float * x, int32_t * words, float * gain) {
        std::vector<float> y(t.n);
        std::vector<int8_t> codes(t.n);
        const std::vector<int32_t> perm = llama_kvq_pack_perm(t);
        const int32_t n_words = llama_kvq_pack_words(t);
        kvq_test_encode_row_prep(t, x, words, gain, perm.data(), n_words, y.data(), codes.data());
    }

    // identity metric (the o_proj metric is leaf 07's numeric tier)
    static bool kvq_test_fit_encode(std::vector<llama_kvq_table> & ts, const float * x, int32_t n_rows, int32_t n,
            int32_t n_words, float avg_bits, bool is_v, int32_t * rows, float * gains) {
        const int32_t G = (int32_t) ts.size();
        std::vector<double> metric((size_t) n*n, 0.0);
        for (int32_t i = 0; i < n; i++) {
            metric[(size_t) i*n + i] = 1.0;
        }
        for (int32_t g = 0; g < G; g++) {
            llama_kvq_table & t = ts[g];
            t.n = n;
            std::vector<float> mu(n, 0.0f);
            std::vector<double> cov((size_t) n*n, 0.0);
            for (int32_t r = 0; r < n_rows; r++) {
                const float * xr = x + ((size_t) g*n_rows + r)*n;
                for (int i = 0; i < n; i++) {
                    mu[i] += xr[i];
                }
            }
            for (int i = 0; i < n; i++) {
                mu[i] /= (float) n_rows;
            }
            for (int32_t r = 0; r < n_rows; r++) {
                const float * xr = x + ((size_t) g*n_rows + r)*n;
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j <= i; j++) {
                        cov[(size_t) i*n + j] += (double) (xr[i] - mu[i])*(xr[j] - mu[j]);
                    }
                }
            }
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < i; j++) {
                    cov[(size_t) i*n + j] = cov[(size_t) j*n + i];
                }
            }
            if (!llama_kvq_fit_cov(t, mu.data(), cov.data(), n_rows, n, metric.data(), is_v)) {
                return false;
            }
            std::vector<float> y((size_t) n_rows*n);
            for (int32_t r = 0; r < n_rows; r++) {
                const float * xr = x + ((size_t) g*n_rows + r)*n;
                float * yr       = y.data() + (size_t) r*n;
                for (int c = 0; c < n; c++) {
                    yr[c] = 0.0f;
                }
                for (int i = 0; i < n; i++) {
                    const double xi = (double) xr[i] - mu[i];
                    for (int c = 0; c < n; c++) {
                        yr[c] += (float) (xi*t.fwd[(size_t) i*n + c]);
                    }
                }
            }
            if (is_v) {
                // the shape scale of y / g, same pass as kvq_fit_impl
                std::vector<double> sq(n, 0.0);
                for (int32_t r = 0; r < n_rows; r++) {
                    const float * yr = y.data() + (size_t) r*n;
                    double ss = 0.0;
                    for (int c = 0; c < n; c++) {
                        ss += (double) yr[c]*yr[c];
                    }
                    const float gsc = (float) std::sqrt(ss/t.gain_den) + 1e-8f;
                    for (int c = 0; c < n; c++) {
                        const float v = yr[c]/gsc;
                        sq[c] += (double) v*v;
                    }
                }
                for (int c = 0; c < n; c++) {
                    t.sigma[c] = (float) std::sqrt(sq[c]/n_rows);
                }
            }
            llama_kvq_fit_bits(t, avg_bits);
            for (int32_t r = 0; r < n_rows; r++) {
                float gain = 1.0f;
                const float * xr = x + ((size_t) g*n_rows + r)*n;
                int32_t * wr = rows + ((size_t) g*n_rows + r)*(n_words + (is_v ? 1 : 0));
                kvq_test_encode_row(t, xr, wr, is_v ? &gain : nullptr);
                if (is_v && gains) {
                    gains[(size_t) g*n_rows + r] = gain;
                }
            }
        }
        return true;
    }

    // gh #64: the publish fit of one (layer, kv head, K/V) unit, static inline so
    // the CPU unit cells compile the SAME code the parallel publish runs. The rows
    // section is [G][C][2*ROW], the unit writes only its disjoint tab slot + code
    // rows, so any fan-out across units is order-independent and bit-exact.
    // phases[6] = dequant, mu+cov, fit_cov, vshape, fit_bits, pack+encode (us, null = off)
    // adaptive bits (issues #81/#82, fit-loop only): rate <= 0 or >= 1 = the base
    // avg_bits (the default-off path is bit-identical); frob_out (optional) gets
    // the estimated roundtrip frob of the first fit (the value the re-fit decision
    // and the BMS gate compare against); when it exceeds the knob the
    // unit re-fits ONCE at the base bits, bounded by the word capacity.
    // kvq auto bits (issue #83): probe_out (optional) gets the MEASURED roundtrip
    // frob of the last encoded row - a different quantity from frob_out, so the
    // two features can read their own signal from one fit call.
    static bool kvq_test_fit_unit(const uint8_t * rows, int32_t head, int32_t is_v,
            int32_t C, int32_t D, size_t ROW,
            int32_t nwk, int32_t nwv_row, float avg_bits,
            uint8_t * tab_row, uint8_t * codes_head, double * phases,
            float sched_rate = 0.0f, float frob_thresh = 0.0f, double * frob_out = nullptr,
            double * probe_out = nullptr) {
        auto now = []() {
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        auto lap = [&](double & acc, double & t) { if (!phases) { return; } const double n = now(); acc += n - t; t = n; };
        double t = phases ? now() : 0.0;
        double pd = 0, pc = 0, pf = 0, pv = 0, pb = 0, pe = 0;

        llama_kvq_table t_;
        t_.head = head;
        t_.is_v = is_v != 0;
        thread_local std::vector<float> x;
        thread_local std::vector<float> mu;
        thread_local std::vector<double> cov;
        thread_local std::vector<double> metric;
        thread_local std::vector<double> sq;
        thread_local std::vector<float> y;
        x.resize((size_t) C*D);
        mu.assign((size_t) D, 0.0f);
        cov.assign((size_t) D*D, 0.0);
        for (int32_t r = 0; r < C; ++r) {
            // gh #62: the rows section is [G][C][2*ROW] (the writer above); the old
            // g*2*ROW stride read the wrong rows for G > 1 or C > 1
            const uint8_t * row = rows + (size_t) (head*C + r)*2*ROW + (is_v ? ROW : 0);
            kvq_test_dequant_row(row, (int32_t) D, x.data() + (size_t) r*D);
        }
        lap(pd, t);
        for (int32_t r = 0; r < C; ++r) {
            for (int i = 0; i < D; i++) {
                mu[i] += x[(size_t) r*D + i];
            }
        }
        for (int i = 0; i < D; i++) {
            mu[i] /= (float) C;
        }
        for (int32_t r = 0; r < C; ++r) {
            for (int i = 0; i < D; i++) {
                for (int j = 0; j <= i; j++) {
                    cov[(size_t) i*D + j] += (double) (x[(size_t) r*D + i] - mu[i])*(x[(size_t) r*D + j] - mu[j]);
                }
            }
        }
        for (int i = 0; i < D; i++) {
            for (int j = 0; j < i; j++) {
                cov[(size_t) i*D + j] = cov[(size_t) j*D + i];
            }
        }
        lap(pc, t);
        metric.assign((size_t) D*D, 0.0);
        for (int i = 0; i < D; i++) {
            metric[(size_t) i*D + i] = 1.0;
        }
        if (!llama_kvq_fit_cov(t_, mu.data(), cov.data(), C, (int32_t) D, metric.data(), t_.is_v)) {
            return false;
        }
        lap(pf, t);
        // V: the shape scale of y / g, same pass as the fit oracle
        if (t_.is_v) {
            sq.assign((size_t) D, 0.0);
            y.assign((size_t) D, 0.0f);
            for (int32_t r = 0; r < C; ++r) {
                const float * xr = x.data() + (size_t) r*D;
                float * yr = y.data();
                for (int c2 = 0; c2 < D; c2++) {
                    yr[c2] = 0.0f;
                }
                for (int i = 0; i < D; i++) {
                    const double xi = (double) xr[i] - mu[i];
                    for (int c2 = 0; c2 < D; c2++) {
                        yr[c2] += (float) (xi*t_.fwd[(size_t) i*D + c2]);
                    }
                }
                double ss = 0.0;
                for (int c2 = 0; c2 < D; c2++) {
                    ss += (double) yr[c2]*yr[c2];
                }
                const float gsc = (float) std::sqrt(ss/t_.gain_den) + 1e-8f;
                for (int c2 = 0; c2 < D; c2++) {
                    const float v2 = yr[c2]/gsc;
                    sq[c2] += (double) v2*v2;
                }
            }
            for (int c2 = 0; c2 < D; c2++) {
                t_.sigma[c2] = (float) std::sqrt(sq[c2]/C);
            }
        }
        lap(pv, t);
        // the schedule rate of the position class (issue #81); the default-off
        // values (0 or >= 1) land exactly on avg_bits, so the codes below are the
        // pre-change codes to the byte
        const float rate   = (sched_rate > 0.0f) ? sched_rate : 1.0f;
        float       frob   = 0.0f;
        bool        refit  = false;
        // above-average L1 allocation is bounded by the provisioned row words:
        // the page layout is fixed at store init (nwk/nwv_row), so a rate above
        // the base can only spend spare words, never exceed the row (D % 32 == 0
        // makes the cap exact; the assert below stays the hard backstop)
        const int32_t code_words = is_v ? nwv_row - 1 : nwk;
        const float   word_cap   = (float) (code_words*32)/(float) D;
        llama_kvq_fit_bits(t_, std::min(avg_bits*rate, word_cap));
        if (frob_thresh > 0.0f || frob_out != nullptr) {
            frob = llama_kvq_frob_est(t_);
            if (frob_out != nullptr) {
                *frob_out = frob;
            }
            // issue #82: one re-fit at the base bits when the scheduled fit is
            // too lossy; the capacity clamp below keeps the codes in bounds
            refit = frob_thresh > 0.0f && frob > frob_thresh && rate < 1.0f;
        }
        if (refit) {
            llama_kvq_fit_bits(t_, avg_bits);
            frob = llama_kvq_frob_est(t_);
            if (frob_out != nullptr) {
                *frob_out = frob;
            }
        }
        lap(pb, t);
        // table into the page tab section, same slot map as the op
        llama_kvq_pack_table(t_, (int8_t *) tab_row, (float *) (tab_row + (size_t) D*D));
        // codes per row: the pack perm is constant per unit, hoisted out of the
        // row loop (gh #64: the per-row rebuild dominated the old publish pass)
        const std::vector<int32_t> perm = llama_kvq_pack_perm(t_);
        const int32_t n_words = llama_kvq_pack_words(t_);
        GGML_ASSERT(n_words <= (is_v ? nwv_row : nwk) && "kvq: adaptive bits exceeded the word capacity");
        const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
        y.resize((size_t) D);
        std::vector<int8_t> codes_scratch((size_t) D);
        float gain = 1.0f;
        int32_t * words = (int32_t *) (codes_head + (size_t) (C - 1)*row_b);
        std::fill(words, words + (is_v ? nwv_row : nwk), 0);
        kvq_test_encode_row_prep(t_, x.data() + (size_t) (C - 1)*D, words, t_.is_v ? &gain : nullptr,
                perm.data(), n_words, y.data(), codes_scratch.data());
        // issue #83 frob probe (auto bits): roundtrip the last encoded row
        // through the full host table (fwd/inv/step alive here). The decode is
        // the kernel formula: x = mu + sum_c (u_c - 2^(b-1) + 0.5)*step*inv_c.
        // Writes probe_out, NOT frob_out: frob_out stays the fit est the
        // adaptive re-fit decision compared against.
        if (probe_out) {
            std::vector<float> dec((size_t) D);
            for (int32_t i = 0; i < D; i++) {
                dec[i] = t_.mu[i];
            }
            // decode straight from the packed words, perm order (the kernels)
            int32_t o = 0;
            for (int32_t j = 0; j < D; j++) {
                const int32_t c = perm[j];
                const int32_t b = t_.bits[c];
                if (b == 0) {
                    continue;
                }
                uint32_t u = (uint32_t) words[o/32] >> (o % 32);
                if (o % 32 + b > 32) {
                    u |= (uint32_t) words[o/32 + 1] << (32 - o % 32);
                }
                u &= (1u << b) - 1;
                const float val = ((float) u - (float) (1 << (b - 1)) + 0.5f)*t_.step[c]*(t_.is_v ? gain : 1.0f);
                const float * inv_c = t_.inv.data() + (size_t) c*D;
                for (int32_t i2 = 0; i2 < D; i2++) {
                    dec[i2] += val*inv_c[i2];
                }
                o += b;
            }
            double err = 0, mag = 0;
            for (int32_t i = 0; i < D; i++) {
                const double dd = (double) x[(size_t) (C - 1)*D + i] - dec[i];
                err += dd*dd;
                mag += (double) x[(size_t) (C - 1)*D + i]*x[(size_t) (C - 1)*D + i];
            }
            *probe_out = mag > 0 ? std::sqrt(err/mag) : 0.0;
        }
        lap(pe, t);
        if (phases) {
            phases[0] = pd; phases[1] = pc; phases[2] = pf;
            phases[3] = pv; phases[4] = pb; phases[5] = pe;
        }
        return true;
    }

    // gh #64: the fit units of one chunk, fanned over threads. Unit w is (w / 2 / G,
    // (w / 2) % G, w % 2): every unit reads its disjoint rows and writes its disjoint
    // tab slot + code rows, so the per-unit row-order-fixed sums make the page
    // contents identical for any thread count (the CA-40 bitwise contract).
    template <typename F>
    static inline void kvq_test_fan_units(int32_t n_work, int32_t n_threads, F && f) {
        const int32_t nth = std::max<int32_t>(1, std::min(n_threads, n_work));
        if (nth == 1) {
            for (int32_t w = 0; w < n_work; ++w) {
                f(w);
            }
            return;
        }
        std::vector<std::thread> th;
        th.reserve(nth);
        for (int32_t t = 0; t < nth; ++t) {
            th.emplace_back([&f, n_work, nth, t]() {
                for (int32_t w = t; w < n_work; w += nth) {
                    f(w);
                }
            });
        }
        for (auto & h : th) {
            h.join();
        }
    }

    // LLAMA_KVQ_FIT_THREADS: the fit fan width (0 = auto: one thread per unit up to
    // the hardware concurrency), 1 = the old serial path
    static inline int32_t kvq_test_fit_threads(int32_t n_work) {
        const char * env = getenv("LLAMA_KVQ_FIT_THREADS");
        int32_t n = env ? (int32_t) atoi(env) : 0;
        if (n <= 0) {
            n = (int32_t) std::thread::hardware_concurrency();
            if (n < 1) {
                n = 1;
            }
        }
        return std::min(n, n_work);
    }

    // KVQ_PREFILL_WINDOW: the prefill publish pacing window (default 1, 0 = the
    // fully synchronous path). Read once by the caller, not per poll.
    static inline int32_t kvq_test_prefill_window() {
        const char * env = getenv("KVQ_PREFILL_WINDOW");
        int32_t n = env ? (int32_t) atoi(env) : 1;
        return n < 0 ? 1 : n;
    }

    // LLAMA_KVQ_PF_REARM: getenv-presence knob (plans/kvq-pf-rearm), re-arms
    // the packed decode graphs on the first publish. Unset -> no behavior change.
    static inline bool kvq_test_pf_rearm() {
        return getenv("LLAMA_KVQ_PF_REARM") != nullptr;
    }

    // re-arm fires only on the 0 -> >0 edge of n_coarse, once per session
    static inline bool kvq_test_pf_rearm_transition(int32_t prev, int32_t now) {
        return prev == 0 && now > 0;
    }

    // ---- adaptive bits, fit-loop-only (issues #81 L1 + #82 L2; default OFF,
    // byte-identical codes when the knobs are unset) ----

    // static knobs from the env, read once per store; off = all zeros
    struct kvq_adaptive_cfg {
        bool on = false;
        // feature level: 0 = off, 1 = L1 position schedule only (#81),
        // 2 = L1 + L2 frob re-fit/BMS gate (#82). LLAMA_KVQ_ADAPTIVE_BITS,
        // with LLAMA_KVQ_ADAPTIVE as the kill switch: ADAPTIVE=0 forces off,
        // ADAPTIVE=<other> implies level 2 (the pre-level behavior).
        int32_t level = 0;
        // L1 (#81): per-chunk position class rates, fractions of the base bits.
        // (class of a chunk: 0 = sink chunk (chunk 0, holds the pinned rows),
        // 1 = sliding window (the newest chunks), 2 = aged). Sub-base rates
        // (< 1) are the expressible direction: alloc_bits water-fills on the
        // fractional TOTAL target round(rate*base*D), and the packing is
        // bit-contiguous (pack_words = ceil(sum/32)), so e.g. 0.75 at base 2
        // lands some components at 2 bits, the rest at 0 - no word
        // quantization per component, no layout change. Rates >= 1 clamp at
        // the provisioned row words, which equals the base at exact D%32==0
        // packing (#81 evidence comment: above-base is a structural no-op
        // without spare words); the re-fit (L2) is therefore the only path
        // back UP, from a scheduled sub-base rate to the base bits.
        float sink_rate   = 1.0f; // LLAMA_KVQ_BITS_SINK   (e.g. 1.0 = base)
        float window_rate = 1.0f; // LLAMA_KVQ_BITS_WINDOW (e.g. 1.0 = base)
        float aged_rate   = 1.0f; // LLAMA_KVQ_BITS_AGED   (e.g. 0.5 = fewer)
        int32_t window_chunks = 2; // LLAMA_KVQ_BITS_WINDOW_N (newest chunks = window)
        // L2 (#82): frob-triggered per-chunk re-fit, one at most, from the
        // scheduled sub-base rate back up to the base bits (the ceiling: the
        // word cap equals the base at exact packing, so there is no above-base
        // spend without spare words - see the L1 note below)
        float frob_thresh = 0.0f; // LLAMA_KVQ_FROB_RE-fit threshold (0 = off)
        int32_t refit_budget = 0; // LLAMA_KVQ_FROB_BUDGET: max re-fits per publish
        bool    bms_gate = false; // LLAMA_KVQ_BMS_GATE: BMS on K only when frob ok
        // counters
        int64_t n_refit  = 0;
        int64_t n_bms_on = 0;
        int64_t n_bms_off = 0;
    };

    static float kvq_env_float(const char * name, float dflt) {
        const char * env = getenv(name);
        return env && *env ? (float) atof(env) : dflt;
    }

    static int32_t kvq_env_int(const char * name, int32_t dflt) {
        const char * env = getenv(name);
        return env && *env ? (int32_t) atoi(env) : dflt;
    }

    // knob parse, shared by the fit path and the tests
    static kvq_adaptive_cfg kvq_adaptive_cfg_parse() {
        kvq_adaptive_cfg c;
        const char * lvl = getenv("LLAMA_KVQ_ADAPTIVE_BITS");
        if (getenv("LLAMA_KVQ_ADAPTIVE") != nullptr) {
            // kill switch: ADAPTIVE=0 forces off, any other value keeps the
            // pre-level behavior (full feature set)
            c.on = getenv("LLAMA_KVQ_ADAPTIVE")[0] != '0';
            c.level = c.on ? 2 : 0;
        } else if (lvl != nullptr && atoi(lvl) > 0) {
            c.on = true;
            c.level = std::min(2, atoi(lvl));
        }
        if (!c.on) {
            return c; // default OFF: identical rates, no re-fit
        }
        c.sink_rate     = kvq_env_float("LLAMA_KVQ_BITS_SINK", 1.0f);
        c.window_rate   = kvq_env_float("LLAMA_KVQ_BITS_WINDOW", 1.0f);
        c.aged_rate     = kvq_env_float("LLAMA_KVQ_BITS_AGED", 1.0f);
        c.window_chunks = kvq_env_int("LLAMA_KVQ_BITS_WINDOW_N", 2);
        // L2 knobs only at level 2: L1 is the pure position schedule
        if (c.level >= 2) {
            c.frob_thresh  = kvq_env_float("LLAMA_KVQ_FROB_THRESH", 0.0f);
            c.refit_budget = kvq_env_int("LLAMA_KVQ_FROB_BUDGET", 0);
            c.bms_gate     = getenv("LLAMA_KVQ_BMS_GATE") != nullptr;
        }
        return c;
    }

    // LLAMA_KVQ_FROB_THRESH: re-fit at base bits, one at most, budget-capped
    static bool kvq_adaptive_refit(float frob, const kvq_adaptive_cfg & cfg, int32_t n_refit_done) {
        return cfg.frob_thresh > 0.0f && frob > cfg.frob_thresh && n_refit_done < cfg.refit_budget;
    }

    // issue #82 BMS gate semantics (the #27 reconciliation): the gate DECIDES
    // per unit, it does not cost anything by itself. BMS-on-V is a measured
    // loss at 1 bit (sealkv: V 0.2733 -> 0.2765) for +0.254 b/v, so V never
    // gets BMS (the --bms-v 0 ruling, hard). K gets BMS only when the unit's
    // frob says the coder needs the mean (frob > thresh): the +0.254 b/v
    // block-mean overhead only pays on the units that will actually re-fit.
    // The runtime coder has no BMS storage yet (the block-mean path lives in
    // the sim harness), so the gate drives the bits spend + counters; the
    // counters are the wiring contract for when BMS lands in the runtime.
    static bool kvq_adaptive_bms(int32_t is_v, float frob, const kvq_adaptive_cfg & cfg, int32_t n_refit_done) {
        if (is_v != 0) {
            return false; // --bms-v 0 is structural: V never gets BMS
        }
        return cfg.bms_gate && cfg.frob_thresh > 0.0f && frob > cfg.frob_thresh
            && n_refit_done < cfg.refit_budget;
    }

    // position class of chunk ci in a publish of [c0, c1): 0 = sink chunk
    // (the chunk holding positions [0, n_sink)), 1 = window (the newest
    // window_chunks chunks of the publish), 2 = aged
    static int32_t kvq_adaptive_class(int32_t ci, int32_t c0, int32_t c1, const kvq_adaptive_cfg & cfg) {
        if (ci == 0) {
            return 0; // the sinks live in chunk 0
        }
        return ci >= c1 - std::max(1, cfg.window_chunks) ? 1 : 2;
    }

    static float kvq_adaptive_rate(int32_t cls, const kvq_adaptive_cfg & cfg) {
        return cls == 0 ? cfg.sink_rate : (cls == 1 ? cfg.window_rate : cfg.aged_rate);
    }

    // the LRU core of place(), one kv head, static inline so the CPU unit
    // cells compile the SAME code (no drift, no dylib symbol export needed).
    // Rows set in req but absent from res take free slots: never-used (age 255)
    // and oldest-stamp first, ties by slot order; out_slot/out_row list the
    // assignments. ridx/res/slot_stamp/req are single-head slices.
    static void kvq_test_place_rows(int32_t n_sink, int32_t cap, int64_t n_bmw,
            int32_t * ridx, const uint64_t * res, uint64_t * req, uint32_t * slot_stamp, uint32_t now,
            int32_t * free_s, uint8_t * free_age, int32_t * pick,
            std::vector<int32_t> & out_slot, std::vector<int32_t> & out_row) {
        auto bit = [](const uint64_t * b, int32_t row) { return (b[row >> 6] >> (row & 63)) & 1; };
        out_slot.clear();
        out_row.clear();
        int64_t nf = 0;
        for (int32_t s = n_sink; s < n_sink + cap; ++s) {
            const int32_t row = ridx[s];
            const bool in = (row >= 0) & bit(req, std::max(row, 0));
            if (!in) {
                free_s[nf] = s;
                free_age[nf] = row < 0 ? 255 : (uint8_t) std::min<uint32_t>(255, now - slot_stamp[s]);
                nf++;
            }
        }
        int64_t n_miss = 0;
        for (int64_t w = 0; w < n_bmw; ++w) {
            const uint64_t m = req[w] & ~res[w];
            n_miss += __builtin_popcountll((unsigned long long) m);
        }
        GGML_ASSERT(nf >= n_miss);
        // the age a of the youngest free slot that is taken
        int64_t hist[256] = { 0 };
        for (int64_t j = 0; j < nf; ++j) {
            hist[free_age[j]]++;
        }
        int a = 255;
        int64_t n_old = 0;
        while (n_old + hist[a] < n_miss) {
            n_old += hist[a--];
        }
        int64_t np = 0;
        for (int64_t j = 0; j < nf; ++j) {
            pick[np] = free_s[j];
            np += free_age[j] > a;
        }
        for (int64_t j = 0; j < nf; ++j) {
            pick[np] = free_s[j];
            np += (free_age[j] == a) & (np < n_miss);
        }
        GGML_ASSERT(np == n_miss);
        // walk the request-minus-res rows in ascending order (miss list), slot
        // picks in the order above: assignment does not depend on the top-k order
        std::vector<int32_t> miss;
        for (int64_t w = 0; w < n_bmw; ++w) {
            for (uint64_t m = req[w] & ~res[w]; m != 0; m &= m - 1) {
                miss.push_back((int32_t) (64*w + __builtin_ctzll((unsigned long long) m)));
            }
        }
        for (int64_t k = 0; k < np; ++k) {
            out_slot.push_back(pick[k]);
            out_row.push_back(miss[k]);
        }
    }

    // ---- arc v1 (plans/kvq-followups/04-arc-v1): graded placement policy ----

    // chunk-granular ghost/score state (design 4.1/4.2). Footprint (SC5):
    // 3 arrays x n_chunk x 2-4 B = 8 B per chunk, host only, allocated at
    // store init when the arc env is set
    struct kvq_arc_state {
        std::vector<uint16_t> ghost_hits; // [n_chunk], saturating
        std::vector<uint16_t> resid_hits; // [n_chunk], saturating
        std::vector<float>    score_ewma; // [n_chunk]
        void resize(int32_t n) {
            ghost_hits.assign((size_t) n, 0);
            resid_hits.assign((size_t) n, 0);
            score_ewma.assign((size_t) n, 0.0f);
        }
        void ghost_bump(int32_t c) {
            if (c < 0 || c >= (int32_t) ghost_hits.size()) {
                return;
            }
            ghost_hits[(size_t) c] = (uint16_t) std::min<int32_t>(ghost_hits[(size_t) c] + 1, 65535);
        }
        // fused signal update (design 4.2): one saturating counter bump per
        // surfaced row plus an EWMA fold of the row's max readback score
        // into the owning chunk. alpha = 3/4 via exact *0.25f, no wall clock.
        void update(int32_t c, float val, bool resident) {
            if (c < 0 || c >= (int32_t) score_ewma.size()) {
                return;
            }
            if (resident) {
                resid_hits[(size_t) c] = (uint16_t) std::min<int32_t>(resid_hits[(size_t) c] + 1, 65535);
            } else {
                ghost_bump(c);
            }
            score_ewma[(size_t) c] += (val - score_ewma[(size_t) c]) * 0.25f;
        }
    };

    // LLAMA_KVQ_ARC: getenv-presence, read once at store init. Unset ->
    // today's placement path bit-for-bit.
    // SC3 stats surface (plans/kvq-arc-sc3): per-store aggregate counters for
    // the hit-rate formula hit_rate = (req_rows - miss_rows) / req_rows.
    // Zero-init; reset at enable(); counters move only under arc_on.
    struct kvq_arc_stats {
        int64_t pf_fires;
        int64_t pf_rows;
        int64_t req_rows;
        int64_t miss_rows;
        int64_t admitted;
        int64_t denied;
        int64_t ghost_bumps;
    };

    bool arc_enabled() const { return arc_on; }

    const kvq_arc_stats & arc_stats() const { return arc_stats_m; }

    static kvq_arc_stats kvq_test_arc_stats_accum(const kvq_arc_stats & a, const kvq_arc_stats & b);

    // victim ranking (design 4.4): the lowest (score_ewma, now - stamp) slot
    // among the evictable slots; sinks, the trash slot and q.req rows are
    // never returned (I1/I2). -1 when no victim exists.
    int32_t arc_pick_victim(const int32_t * ridx, const uint64_t * req,
            const uint32_t * slot_stamp, const float * score_chunk,
            int32_t n_sink, int32_t cap, int32_t n_bmw, uint32_t now, int32_t n_miss) const;

    // admission filter (design 4.3): pass-through while the resident set has
    // room; on overflow a chunk is denied until its ghost_hits reach the
    // arc_ghost_bar hysteresis
    bool arc_admit(int32_t chunk_idx);

    // D6: the ghost-evidence bar rides the adaptive-bits position classes
    // (kvq_adaptive_class over the init-parsed cfg, no new env): the sink
    // chunk never re-admits on ghost evidence, the rest admit at >= 2
    int32_t arc_ghost_bar(int32_t chunk_idx) const;

    // the tensors hold n_rows coarse rows, table sets of n_chunk_rows rows.
    // layer_ids: the attention layers of the store (the expanded slot sequence,
    // n_slots, under the looped overlay - fork gap G5: the rotation chains are
    // built over this sequence, N_TBUF=4 documented unproven at T >= 3).
    // host_max_bytes: cap of the page host memory, 0: none.
    llama_kvq_store(const llama_kv_cache & kv, int64_t head_dim, int32_t n_rows,
            int32_t n_chunk_rows, int32_t bits_k, int32_t bits_v,
            int32_t resident_cap, int32_t n_sink, int32_t layer_bufs,
            size_t host_max_bytes = 0, size_t host_keep_bytes = 0,
            const std::vector<int32_t> & layer_order = {},
            int32_t loopres_planes = 0, int32_t loopres_bits_k = 1, int32_t loopres_bits_v = 2,
            const llama_kvq_loopres_geom & geom = {});
    ~llama_kvq_store();

    // checks the parameters against the allocation, performs the vendor
    // constraint checks and resets the resident slots and the counters.
    // false (one log line, nothing enabled) on any refused config: the caller
    // degrades to the VRAM tier or the dense path, never a crash (G9).
    bool enable(const llama_kvq_params & p, const llama_kv_cache & kv);

    void set_backend(const std::vector<ggml_backend_t> & backends);

    // waits for the main stream and the copy streams (decode thread)
    void synchronize();

    // per-layer wiring of the packed attention (C7 contract, CA-29): the join
    // trigger + scatter of il, then the ggml_kvq_attn node over the store
    // tensors; nothing is expanded - the caller probes the attn node (C6) and
    // expands trig, scatter, attn in that order only when the device accepts.
    struct attn_inputs {
        ggml_tensor * q;        // [D, n_head, L, S] f32, post-permute (build_attn_mha layout)
        ggml_tensor * k;        // [D, n_tail, G, S] q8_0, post-permute cache view
        ggml_tensor * v;        // [D, n_tail, G, S] q8_0, post-permute cache view
        ggml_tensor * kq_mask;  // f16 [n_kv, L, 1, S] or nullptr
        float         scale;
    };
    struct decode_nodes {
        ggml_tensor * trig    = nullptr; // KIND_JOIN trigger add
        ggml_tensor * pf      = nullptr; // KIND_PREFETCH anchor add for layer il + lead (gh #40)
        ggml_tensor * scatter = nullptr; // resident rows from the join upload
        ggml_tensor * attn    = nullptr; // the ggml_kvq_attn node
    };
    decode_nodes build_decode_graph(ggml_context * ctx, ggml_backend_sched_t sched, int il,
                                    const attn_inputs & in);

    // gh #40: the KIND_PREFETCH trigger placement. static inline: the graph path and
    // the CPU unit cell compile the SAME code (no drift), like kvq_test_place_rows.

    // gh #40: the fetch of the next kvq layer at or past il + lead places at il,
    // once armed. lead is a minimum distance: on hybrid models the next kvq
    // layer can sit farther ahead than il + lead.
    // RETIRED (2026-12-29, D-A ruling): measured -11..-12% decode at 8-32K,
    // -24% at 128K, pf_rows = 0 everywhere (zero reuse at every length).
    // The gate is hard-off; the machinery stays for the diagnostic counters.
    static bool kvq_test_pf_place(int32_t il, int32_t il_t, int32_t lead, int32_t state) {
        (void) il; (void) il_t; (void) lead; (void) state;
        return false;
    }

    // the prefetch target for layer il: the first kvq layer at or past il + lead.
    // Dense models register every layer, so this is exactly il + lead.
    static int32_t kvq_test_pf_target(const std::vector<int32_t> & il_sorted, int32_t il, int32_t lead) {
        const auto it = std::lower_bound(il_sorted.begin(), il_sorted.end(), il + lead);
        return it == il_sorted.end() ? -1 : *it;
    }

    // the readback bound of the callback's topk assert (store.cpp, KIND_PREFETCH)
    static bool kvq_test_pf_bounds(int64_t n_top, int64_t G, int64_t L, int64_t prefetch_n, int64_t max_batch) {
        return n_top*G*L <= prefetch_n*G*max_batch;
    }

    // one readback sel entry, filtered for the request bitmap: valid coarse rows
    // pass, stale or padded entries fail (issue #108, store.cpp plan_stream)
    static bool kvq_test_pf_sel_ok(int32_t sel, int32_t n_sink, int32_t n_coarse) {
        return sel >= n_sink && sel < n_coarse;
    }

    static bool kvq_test_prefill_publish(bool enabled, bool ring, bool fit_in_flight,
            int64_t ub_lo, int64_t ub_hi, int64_t n_cell, int32_t n_coarse,
            int32_t n_chunk_rows) {
        if (!enabled || !ring || fit_in_flight) {
            return false;
        }
        if (ub_hi > n_cell) {
            return false; // the window wraps: everything stays precise
        }
        const int32_t bound = kvq_test_publish_boundary((int32_t) ub_lo, n_chunk_rows);
        return bound > n_coarse;
    }
    static ggml_tensor * kvq_test_build_fetch(ggml_context * ctx, ggml_tensor * trig,
            ggml_tensor * ids, int64_t * placed) {
        GGML_ASSERT(ids->type == GGML_TYPE_F32 && ggml_is_contiguous(ids));
        GGML_ASSERT(ids->ne[0] >= 1 && trig->type == GGML_TYPE_F32 && trig->ne[0] == 1);
        ggml_tensor * v = ggml_view_1d(ctx, ids, ids->ne[0]*ids->ne[1], 0);
        ggml_tensor * a = ggml_add(ctx, v, trig);
        if (placed) {
            (*placed)++;
        }
        return a;
    }

    // the KIND_PREFETCH callback's anchor scan (store.cpp copy()), mirrored here
    // so the CPU cell proves the emitted node shape is the one it reads back
    static const ggml_tensor * kvq_test_find_anchor(const ggml_cgraph * gf, const ggml_tensor * trig_copy) {
        const int n = ggml_graph_n_nodes((ggml_cgraph *) gf);
        for (int i = 0; i < n; ++i) {
            const ggml_tensor * node = ggml_graph_node((ggml_cgraph *) gf, i);
            if (node->op == GGML_OP_ADD && node->src[1] == trig_copy) {
                return node;
            }
        }
        return nullptr;
    }

    // CA-29 host tier: after move_bufs(host_buft()), rebind the layer cache
    // views to the pinned ring; false when the layout contract is broken
    bool rebind_cache(const llama_kv_cache & kv);

    // CA-29: the store points at the ring cells (the cache buffer of the last
    // apply) when the tier is host
    bool ring_tier() const { return ring; }

    bool has_layer(int32_t il) const { return layer_of_il.count(il) != 0; }

    // poll() accepted the ubatch: the graph being built is a packed one
    bool packed() const { return is_packed; }

    // changes on every accepted poll: llm_graph_params::allow_reuse refuses
    // reusing a graph across two different packed ubatches (CA-29; the tail
    // views baked into the kvq nodes carry the positions of their ubatch)
    uint32_t packed_epoch() const { return is_packed ? epoch : 0; }

    ggml_backend_dev_t device()  const { return dev; }
    ggml_backend_t     backend() const { return backend_main; }

    // host-side bookkeeping before each packed graph (C7 contract, CA-29);
    // true when the graph being built is a packed one
    bool poll(const llama_ubatch & b, llama_kv_cache & kv);
    // gh #126: the prefill-side publish. poll() only accepts decode ubatches
    // (n <= 64), so during a long prefill nothing publishes and the whole
    // multi-chunk fit lands in the decode window. Called by the context for
    // every prefill ubatch: publishes the whole chunks below its positions.
    // Never arms the packed path - the prefill graph stays dense.
    void prefill_poll(int32_t seq, int32_t p0, int32_t p1);
    // gh #126: async prefill publish. Runs the same gate, then enqueues the
    // chunk range on the gh#64 worker (the publish_chunks async handoff) and
    // returns before the fit joins - the caller may run the next ubatch first.
    // Never blocks; while a publish is already fitting, the new rows stay in
    // the precise tail window (joined at the next poll). LLAMA_KVQ_PREFILL_SYNC
    // in the env routes to prefill_poll (the old blocking path). KVQ_PREFILL_WINDOW
    // paces the async path: 0 = the sync path, 1 = join the in-flight publish
    // before each enqueue, >= 2 = the single-flight bail (one publish slot).
    void prefill_poll_async(int32_t seq, int32_t p0, int32_t p1);

    // fit mode: the coarse region of the sequence becomes [0, n), n <= n_host
    void set_n_coarse(int32_t seq, int32_t n);
    void set_n_host(int32_t seq, int32_t n);

    // the resident slots of the sequence start empty (the sinks stay)
    void reset_resident(int32_t seq);

    // decode-thread progress marks: which side holds the rows [n_host, n)
    void sync_store(int32_t seq, int32_t n);
    void sync_ring(int32_t seq, int32_t n);

    // the K or V of the positions [p0, p1) of every layer between the host
    // store [g][row][K, V] and the host ring [cell][g][ROW] (K, V)
    void ring_copy(int32_t seq, bool to_store, int32_t p0, int32_t p1);

    // ggml_backend_sched copy callback (registered via
    // ggml_backend_sched_set_copy_callback_early, CA-3), false if src is not a
    // trigger (the normal weight-copy path runs).
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    const layer_tensors & get_layer(int32_t il) const;

    // the pages of the sequence: it holds one for each chunk [0, n_page_chunks(seq))
    bool    reserve(int32_t seq, int32_t n_pos);
    void    release_from(int32_t seq, int32_t c0);
    void    release_all();
    int32_t n_page_chunks(int32_t seq) const { return seqs[seq].n_page; }

    // the packed graph may run for this ubatch: enabled, one sequence, one
    // consecutive run of positions within the coarse region
    bool packable(const llama_ubatch & b) const;

    // host precise store: the K row then the V row (2*ROW bytes) of position
    // pos of kv head g of layer il, in the page of its chunk
    uint8_t * host_row(int32_t seq, int32_t il, int32_t g, int32_t pos) const { return row_ptr(seq, layer_of_il.at(il), g, pos); }

    // pinned host memory of the device, or the CPU buffer type
    ggml_backend_buffer_type_t host_buft() const { return buft_host; }

    // runs [p, p + n) of the range [p0, p1) that lie in one chunk: f(p, n)
    template <typename F>
    void chunk_runs(int32_t p0, int32_t p1, F && f) const {
        for (int32_t p = p0; p < p1; ) {
            const int32_t n = std::min(p1, (p/n_crow + 1)*n_crow) - p;
            f(p, n);
            p += n;
        }
    }

    int32_t n_seq()               const { return (int32_t) seqs.size(); }
    int32_t n_coarse(int32_t seq) const { return seqs[seq].n_coarse; }
    int32_t n_host  (int32_t seq) const { return seqs[seq].n_host; }
    int32_t n_chunks()     const { return n_chunk; }
    int32_t n_rows()       const { return n_rows_; }
    int32_t n_chunk_rows() const { return n_crow; }
    int32_t n_head_kv()    const { return G; }
    int32_t n_words(bool is_v) const { return is_v ? nwv : nwk; }
    int64_t n_ring()       const { return n_cell; } // cells of the ring cache

    std::vector<int32_t> layer_ids() const;

    // the pool of pages
    llama_kvq_pool & get_pool() const { return *pages; }

    bool pf_rearm_on  = false; // LLAMA_KVQ_PF_REARM, read once at init (never per publish)

    // the pinned budget print (review-checklist requirement) and the OOM
    // degrade query: false after a refused enable / failed reserve
    bool enabled() const { return is_enabled; }

private:
    struct layer;
    struct gather_pool;
    struct worker;

    // the resident set of one attention layer slot of one sequence
    struct layer_seq {
        std::vector<int32_t>  ridx;       // [G][cap_tot], mirror of the device ridx
        std::vector<uint64_t> res;        // [G][n_bmw], bitmap of the resident rows of the evictable slots
        std::vector<uint64_t> req;        // [G][n_bmw], bitmap of the rows of the request being planned
        std::vector<uint32_t> slot_stamp; // [G][cap_tot], stamp of the last request that listed the row
        uint32_t stamp    = 0;            // selection clock
        uint32_t pf_stamp = 0;            // stamp of the last prefetch
        uint8_t * mirror  = nullptr;      // pinned host mirror [2][G][cap_tot][ROW], in buf_mir of the sequence
        bool     tiles_ok = false;        // the f16 tiles of the live resident slots are on the device (JOIN refresh marker)
    };

    // the state of one sequence
    struct seq_state {
        int32_t n_coarse = 0;
        int32_t n_host   = 0;
        int32_t st_ok    = 0; // decode thread: the host store holds the rows of the positions [n_host, st_ok)
        int32_t rg_ok    = 0; // decode thread: the host ring holds the rows of the positions [n_host, rg_ok)
        int64_t tb_wm    = -1; // gh #66: the device tail buffer holds [n_coarse, tb_wm) of the ring
        int32_t hc_hi    = 0;
        std::vector<int32_t> page_tab; // chunk -> page, -1: none
        int32_t              n_page = 0;
        ggml_backend_buffer_ptr buf_mir; // pinned host mirrors of the resident rows
        ggml_tensor * pt = nullptr;      // device i32 [n_chunk] page table (the op's pt input)
        std::vector<layer_seq> lay;      // per layer slot
    };
    std::vector<seq_state> seqs;
    int32_t                cur = 0; // the sequence of the current ubatch

    int32_t n_rows_   = 0;
    int32_t n_crow    = 0;
    int32_t n_chunk   = 0;
    int32_t G         = 0;
    int32_t nwk       = 0;
    int32_t nwv       = 0;
    int32_t nwv_row   = 0;

    // #68 loopres: later-pass delta planes appended to the pages (0 = off,
    // anchor-only page layout, byte-identical to pre-loopres)
    int32_t n_delta   = 0;
    int32_t nwdk      = 0; // delta K code words per row (lrk*D, ceil /32)
    int32_t nwvd      = 0; // delta V code words per row (gain word appended on top)
    int32_t lrk       = 0; // delta K/V avg bits (1..4)
    int32_t lrv       = 0;
    // #68 loopres L1: the looped model's slot layout recorded at ctor (0 = off);
    // the virtual pass slot of anchor layer il at plane p is
    // loopres_nphys + p*loopres_span + (il - core_start), il in the core span
    int32_t loopres_span  = 0;
    int32_t loopres_nphys = 0;
    int32_t loopres_start = 0; // the looped core's first physical slot (geom.start)
    int32_t cap       = 0; // evictable slots
    int32_t n_sink    = 0;
    int32_t cap_tot   = 0;
    int64_t n_bmw     = 0; // 64-bit words of a row bitmap

    // arc v1: LLAMA_KVQ_ARC read once at init (never per poll)
    bool arc_on       = false;
    bool arc_overflow = false; // the placement wiring saw misses exceed the pool
    kvq_arc_state arc_state;
    kvq_arc_stats arc_stats_m = {}; // SC3 aggregate, reset at enable()
    kvq_adaptive_cfg arc_cfg; // D6: the class evidence, parsed once at init
    int32_t n_rot     = 0; // attention layers through the rotating buffers, 0: each layer its own buffer
    int32_t n_buf     = 0;
    int32_t up_rep    = 1; // LLAMA_KVQ_UP_REPEAT (test knob): every base upload k times
    bool    is_enabled = false;
    bool    is_packed  = false; // poll ran for the graph being built (CA-29 build gate)
    uint32_t epoch     = 0;     // bumps on every accepted poll (graph reuse gate)
    bool    ring       = false; // CA-29: rebind_cache() ran, the cells are the pinned host ring
    bool    cut_warn  = false;
    bool    residency  = false; // T=1: chunks fitted + published, the fetch path is live
    std::vector<int32_t> test_geom; // LLAMA_KVQ_TEST_GEOM overrides (crow, prefetch_n, cap)

    // T=1 residency stats (n_pf_fires/n_pf_rows/n_chunks_fit, report)
    int64_t stat_pf   = 0; // KIND_PREFETCH fires with a real selection readback
    int64_t stat_rows = 0; // rows fetched into the resident slots by prefetch
    int64_t stat_fit  = 0; // chunks whose codes/tables were fitted + published
    int64_t stat_pf_placed = 0; // gh #40: KIND_PREFETCH anchors built into graphs
    // adaptive bits counters (issues #81/#82, report)
    int64_t stat_refit   = 0; // frob-triggered per-chunk re-fits, at most 1 per unit
    int64_t stat_bms_on  = 0; // units the BMS gate would leave ON (K frob > thresh)
    int64_t stat_bms_off = 0; // units the BMS gate skips (the 0.254 b/v saving)

    // kvq auto bits (issue #83): the controller state and the allocation cap
    // it moves within; off unless --kvq-bits auto. bits_cap_k/v are the device
    // code widths (nwk/nwv were sized at them), fit bits move in [floor, cap].
    bool              auto_on = false;
    llama_kvq_auto_cfg    auto_cfg;
    llama_kvq_auto_state  auto_st;
    int32_t           bits_cap_k = 0, bits_cap_v = 0;
    int32_t           fit_k = 0, fit_v = 0; // the bits the next publish fits with
    int64_t           stat_auto_obs = 0;    // publish events the controller saw
    double            frob_acc = 0.0;       // frob mean accumulator of the event
    int64_t           frob_n = 0;

    llama_kvq_params params;

    ggml_backend_buffer_type_t buft      = nullptr;
    ggml_backend_dev_t      dev_kvq    = nullptr; // gh #97: the one physical device every layer must sit on
    ggml_backend_buffer_type_t buft_host = nullptr;
    ggml_backend_dev_t         dev       = nullptr;

    std::vector<layer>                   layers;
    std::unordered_map<int32_t, size_t> layer_of_il;
    std::vector<int32_t>                il_sorted; // registered kvq layers, ascending (pf target lookup)

    // issue #67 round 3: the shared f16 tile tensors (one tk16/tv16 pair per layer
    // view over one buffer per stream) + their context/buffer; null after a failed
    // or declined allocation (the tile path degrades to the packed path, G9)
    ggml_context_ptr        ctx_tiles;
    ggml_backend_buffer_ptr buf_tiles;
    ggml_backend_buffer_ptr buf_tiles_v; // gh #116 mitigation: split per-tensor
    // CPU-side staging copy of [tk16_all; tv16_all], uploaded with tensor_set after
    // each publish tile decode (direct pinned-host writes fault on the R9700)
    std::unique_ptr<uint8_t[]> tiles_stage;

    // staging slice bases (null while the tiles are off): the CPU tile writers
    // decode into these, then tile_upload layers the staging copy to the device
    ggml_fp16_t * stage_tk()  const { return tiles_stage ? (ggml_fp16_t *) tiles_stage.get() : nullptr; }
    ggml_fp16_t * stage_tv()  const { return tiles_stage ? (ggml_fp16_t *) (tiles_stage.get() + ggml_nbytes(tk16_all)) : nullptr; }
    const ggml_backend_buffer_t tiles_dev() const { return buf_tiles.get(); }
    ggml_tensor *           tk16_all = nullptr; // f16 [D, cap16, G, n_layers]
    ggml_tensor *           tv16_all = nullptr; // f16 [cap16, D, G, n_layers]
    int32_t                 cap16    = 0;       // tile rows of tk16 (cap_tot + 1: the V gain row)
    size_t                  tk16_nb2 = 0;       // head stride in bytes
    size_t                  tv16_nb2 = 0;
    // gh #116: true while the device tile buffer is settled - no tile H2D copy
    // in flight. The graph builder reads it (acquire) before it hands tk16/tv16
    // to the op; tile_upload clears it (release) before the copies and re-arms
    // after they return. Atomic because the async publish uploads from the
    // worker thread while the decode thread builds graphs (gh #64 wiring).
    std::atomic<bool>       tiles_up{ false }; // tile buffer settled (no upload in flight)
    int64_t                 stat_tile_rows   = 0;
    int64_t                 stat_tile_stale  = 0;

    std::unordered_map<const ggml_tensor *, std::pair<size_t, int>> trig_of; // trigger -> layer index, kind

    ggml_context_ptr        ctx_dev;
    ggml_context_ptr        ctx_codes; // kc, vc, tab
    ggml_backend_buffer_ptr buf_codes;
    std::unique_ptr<llama_kvq_pool> pages;
    ggml_context_ptr        ctx_alias;
    ggml_context_ptr        ctx_host;
    ggml_backend_buffer_ptr buf_dev;
    ggml_backend_buffer_ptr buf_host; // triggers
    ggml_backend_buffer_ptr buf_pin;  // pinned staging [h_ridx | h_slots | h_stage]
    ggml_context_ptr        ctx_stage;
    ggml_backend_buffer_ptr buf_stage;
    ggml_backend_ptr        backend_cp; // copy stream
    ggml_backend_ptr        backend_bu; // base upload stream
    ggml_backend_t          backend_main = nullptr;

    // the device buffers of the resident rows
    struct res_buf {
        ggml_tensor * rkv_h = nullptr;
        ggml_tensor * rkv   = nullptr;
    };
    std::vector<res_buf> bufs;

    // the rotating tail buffers, q8_0 [D*G, n_cell] K and V each (G5: built
    // over the n_slots sequence; N_TBUF=4 sufficiency at T >= 3 unproven)
    static constexpr int32_t N_TBUF = 4;
    struct tail_buf {
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
    };
    std::vector<tail_buf> tbufs;
    int64_t n_cell = 0; // cells of the ring (of one stream)

    int32_t n_str  = 1; // streams of a packed ubatch at most
    int32_t ub_n   = 1;
    int32_t ub_seq[8] = { 0 };
    int32_t ub_lo[8]  = { 0 }; // decode thread: positions [ub_lo[s], ub_hi[s]) of stream s
    int32_t ub_hi[8]  = { 0 };
    std::atomic<int32_t> tb_lo[8] = {}; // the worker uploads the cells of the positions [tb_lo[s], tb_hi[s])
    std::atomic<int32_t> tb_hi[8] = {};

    ggml_tensor * bias    = nullptr; // f32 [n_rows], -inf for the sinks
    int64_t       n_stage = 0;       // rows of the staging tensors
    ggml_tensor * jblk    = nullptr; // i8, the device block [ridx | slot list | staging rows]
    size_t      off_stage = 0;
    size_t      off_slots = 0;

    // pinned staging with the layout of jblk, shared by the layers (safe via
    // copy-stream ordering only)
    uint8_t * h_stage  = nullptr; // [n_stage][ROW], K and V row of each fetch
    int32_t * h_ridx   = nullptr; // [G][cap_tot]
    int32_t * h_slots  = nullptr; // [n_stage]
    int64_t   slots_hi = 0;       // entries of the device slot list that are not trash

    // positions of the current ubatch, for the token count
    int64_t  ub_tokens = 0;
    int64_t  n_ubatch  = 0;
    int64_t  n_tokens  = 0;

    std::unique_ptr<gather_pool> pool;
    std::unique_ptr<worker>      work;

    // host side of the rows of the chunk of a position, through its page
    uint8_t * row_ptr(int32_t s, size_t li, int32_t g, int32_t pos) const {
        const int32_t pg = seqs[s].page_tab[pos/n_crow];
        GGML_ASSERT(pg >= 0 && "kvq: a row of a chunk without a page");
        return pages->rows_ptr(pg, (int32_t) li) + ((size_t) g*pages->rows(pg) + pos%n_crow)*2*ROW;
    }
    uint8_t * hcode_ptr(int32_t s, size_t li, bool is_v, int32_t g, int32_t pos) const {
        const int32_t pg = seqs[s].page_tab[pos/n_crow];
        GGML_ASSERT(pg >= 0 && "kvq: a row of a chunk without a page");
        const size_t nb = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
        return (is_v ? pages->vc_ptr(pg, (int32_t) li) : pages->kc_ptr(pg, (int32_t) li)) + ((size_t) g*pages->rows(pg) + pos%n_crow)*nb;
    }
    const int64_t D;
    const size_t  ROW;      // q8_0 row of D values
    const size_t  TAB_SLOT; // inverse table (D*D bytes) + aux floats (3*D)
    uint8_t * htab_ptr(int32_t s, size_t li, int32_t c, int32_t m) const {
        GGML_ASSERT(seqs[s].page_tab[c] >= 0 && "kvq: the tables of a chunk without a page");
        return pages->tab_ptr(seqs[s].page_tab[c], (int32_t) li) + (size_t) m*TAB_SLOT;
    }

    layer_seq & ls(const layer & l);
    layer_seq & ls(int32_t s, const layer & l);

    void use_seq(int32_t s);
    void use_streams(const int32_t * ids, int32_t n);

    // T=1 residency: fit + upload the whole chunks below the current ubatch
    void publish_chunks(int32_t seq);

    // gh #64: the fit fan + uploads (decode or worker thread), the apply step,
    // and the decode-thread join of a worker publish
    void publish_fit_range(int32_t nth, double * ph_acc, bool prof, std::atomic<bool> & fit_ok);
    void finish_publish(int32_t bound, int32_t n_chunks, const double * ph_acc, bool prof, double t0, int32_t nth);
    void join_publish();

    // the in-flight async publish (LLAMA_KVQ_ASYNC_PUBLISH): 0 idle, 1 fitting on
    // the worker, 2 fit done (join applies), 3 fit failed (join warns); pub_m guards
    // the handoff, pub_state is the cross-thread flag (decode thread applies only)
    std::atomic<int32_t> pub_state{ 0 };
    std::mutex           pub_m;
    std::condition_variable pub_cv;
    std::vector<int32_t> pub_pages; // pages of the chunks of this publish
    std::atomic<bool>    pub_fit_ok{ true };
    int32_t              pub_seq   = 0;
    int32_t              pub_c0    = 0; // first chunk of this publish (page ci covers [ (pub_c0+ci)*n_crow ... ])
    int32_t              pub_bound = 0;
    int32_t              pub_n     = 0;
    bool                 pub_prof  = false;
    int32_t              pub_fit_n = 0; // the fan width the worker used
    double               pub_t0    = 0;
    std::vector<double>  pub_ph;

    bool acquire_pages(int32_t seq, int32_t n, int32_t * pg);

    // rows per kv head of one request
    int64_t n_req(int64_t n_top, int64_t L) const;

    // unrequested slot-list entries point at N_TRASH spread trash rows
    static constexpr int64_t N_TRASH = 1024;
    int32_t trash_row(int64_t j) const { return (int32_t) (2*G*cap_tot*n_str + j % N_TRASH); }

    // the prefetch of L positions needs the scores: the union can exceed the slots
    bool pf_scores(int64_t n_top, int64_t L) const { return n_top*L > cap; }

    void flush_ubatch();
    void cut_request(layer & l, layer_seq & q, int32_t st, int32_t g, int64_t n_u);
    void place(layer & l, layer_seq & q, int32_t g, uint32_t now);
    void plan_prefetch(layer & l);
    void plan_stream(layer & l, int32_t st);
    void fill_ridx(layer & l);
    void gather(layer & l, int64_t n_rows);
    void upload(ggml_backend_t backend, layer & l);
    void run_prefetch(layer & l);
    void wait(layer & l);
    void drop(layer & l);
    void drop_pending();
    void wait_mirrors();
    void reset_base();
    void write_mirror(layer & l);
    // issue #67 round 3: the f16 tiles of the resident rows (publish) and of the
    // freshly fetched rows (join); rows lists the slot/row pairs to write
    void write_tile_rows(layer & l, int32_t seq, const std::vector<std::array<int32_t, 3>> & rows, bool fresh);
    // upload one layer's staging tile slices to the device tiles (gh #67 round 3)
    // gh #116: drops tiles_up before the copies enqueue, re-arms after they return
    void tile_upload(layer & l);
    // ring-mode JOIN: decode the just-written ring rows [p0, p1) into the tiles
    // (their mirror cells are refreshed first, the dequant source of the tiles)
    void refresh_tiles_from_ring(int32_t seq, int32_t p0, int32_t p1);
    void issue_base(layer & l, ggml_backend_event_t ev, ggml_backend_t stream);
    void issue_tail(layer & l, ggml_backend_event_t ev, ggml_backend_t stream);
    void read_ring(layer & l);
    void pt_up(int32_t seq);
};
