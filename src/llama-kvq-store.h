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
#include "llama-kvq-params.h"
#include "llama-kvq-pool.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <atomic>
#include <algorithm>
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
        // #68 loopres: device mirror of the pages' delta sections (empty when the
        // mode is off; dtabk rows are the kernel-layout refit rows, sec 4.3)
        std::vector<ggml_tensor *> dkc;  // p: i32 [nwdk, C, G, n_pages]
        std::vector<ggml_tensor *> dvc;  // p: i32 [nwvd + 1, C, G, n_pages]
        ggml_tensor * dtab  = nullptr;   // i8 [refit_slot, 2*G*n_delta, n_pages] (raw, host-format rows)
        ggml_tensor * dtabk = nullptr;   // i8 [refit_slot, 2*G*n_delta, n_pages] (kernel-layout rows)
        ggml_tensor * rkv   = nullptr; // q8_0 [D, cap_tot, G, 2], alias of the start of rkv_h
        ggml_tensor * rkv_h = nullptr; // f32 [ROW/4, 2*G*cap_tot + N_TRASH]
        ggml_tensor * ridx  = nullptr; // i32 [cap_tot, G]
        ggml_tensor * stage = nullptr; // f32 [ROW/4, n_stage], rows to scatter
        ggml_tensor * slots = nullptr; // i32 [n_stage], their rows of rkv_h
        ggml_tensor * pf_ids = nullptr; // f32 [n_top, G*L*S, 2], the fused score/topk
                                        // result of this layer (gh #40; emitted by
                                        // the leaf-03 score-topk ctor, null until then)
        ggml_tensor * trig[KIND_COUNT] = {};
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

    // the pure state arithmetic behind fetch_state, shared with the unit cells
    static int32_t kvq_test_fetch_state(int32_t n_coarse, int32_t n_pub) {
        return n_coarse == 0 ? 0 : (n_pub == 0 ? 1 : 2);
    }

    // gh #126: what one prefill ubatch publishes. The decode poll never sees
    // prefill ubatches (packable() refuses n > 64), so at long prompts the
    // whole multi-chunk fit fell into the decode window: decode stayed dense
    // (n_coarse = 0) at ring-pull speed while the fit overran any -n budget.
    // The prefill path publishes the whole chunks below each prefill ubatch
    // instead, so residency is already armed when decode starts. 0 = skip.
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

    // publish boundary (CA-16 rows-not-chunks): only whole chunks entirely below
    // the current ubatch go coarse - the rows this graph writes stay precise
    static int32_t kvq_test_publish_boundary(int32_t ub_lo, int32_t n_chunk_rows) {
        return ub_lo/n_chunk_rows*n_chunk_rows;
    }

    // gh #64: what one poll does with the chunk publish. 0 = a fit is in flight
    // on the worker: the poll fits nothing, the boundary rows stay precise; 1 =
    // hand the fit off to the worker (the default); 2 = a finished fit waits:
    // join it first, extend on this or the next poll; 3 = the inline fit
    // (LLAMA_KVQ_SYNC_PUBLISH), the old decode-thread stall.
    static int32_t kvq_test_publish_gate(int32_t pub_state, bool asy) {
        if (pub_state == 1) {
            return 0;
        }
        if (pub_state != 0) {
            return 2;
        }
        return asy ? 1 : 3;
    }

    // decode one q8_0 row, the block formula the kernels use (block = {f16 d; int8 qs[32]})
    static void kvq_test_dequant_row(const uint8_t * r, int32_t D, float * out) {
        for (int32_t b = 0; b < D/32; b++) {
            const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *)(r + (size_t) b*34));
            for (int i = 0; i < 32; i++) {
                out[b*32 + i] = d*(float) ((const int8_t *)(r + (size_t) b*34 + 2))[i];
            }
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

    // #68 phase 4 loopres: the publish-side delta fit of one later-pass plane
    // (issue #68 aliasing design 4.1/4.3). x are the C rows (D f32 each) of the
    // later pass, anchor_hat the decoder-visible anchor rows (L3: f16-rounded
    // anchor decode), anchor_t the anchor table. The delta rows x - anchor_hat are
    // coded on the anchor basis refit at avg_bits (anchor-BASIS reuse, the refit
    // rows carry bits + step only). Words go to dst at row stride (nwd + is_v)
    // int32s (V: f16 gain in the last word, like vc), the refit row (step f32[D]
    // then bits byte[D]) to refit_row; L3 decode: row_hat = anchor_hat + dequant(dt).
    static bool kvq_test_fit_delta_plane(const llama_kvq_table & anchor_t, const float * x,
            const float * anchor_hat, int32_t C, int32_t D, bool is_v, float avg_bits,
            int32_t nwd, uint8_t * dst, uint8_t * refit_row, llama_kvq_table * dt_out) {
        std::vector<float> d((size_t) C*D);
        for (int32_t r = 0; r < C; r++) {
            for (int32_t c = 0; c < D; c++) {
                // L3: the anchor row is the f16-visible reconstruction on both sides
                const float a = ggml_fp16_to_fp32(ggml_fp32_to_fp16(anchor_hat[(size_t) r*D + c]));
                d[(size_t) r*D + c] = x[(size_t) r*D + c] - a;
            }
        }
        llama_kvq_table dt;
        if (!llama_kvq_fit_reuse(dt, anchor_t, d.data(), C, avg_bits, is_v)) {
            return false;
        }
        const int32_t nw = llama_kvq_pack_words(dt);
        if (nw > nwd) {
            return false; // the row budget must hold (max-bit clamp keeps nw <= nwd)
        }
        const std::vector<int32_t> perm = llama_kvq_pack_perm(dt);
        std::vector<float> y((size_t) D);
        std::vector<int8_t> codes((size_t) D);
        const int32_t stride = nwd + (is_v ? 1 : 0);
        std::vector<int32_t> scratch((size_t) stride);
        for (int32_t r = 0; r < C; r++) {
            std::fill(scratch.begin(), scratch.end(), 0);
            float gain = 1.0f;
            // prep packs nw words and writes the f16 gain word at [nw] (C2 contract)
            kvq_test_encode_row_prep(dt, d.data() + (size_t) r*D, scratch.data(),
                    is_v ? &gain : nullptr, perm.data(), nw, y.data(), codes.data());
            if (is_v && nw != nwd) {
                scratch[nwd] = scratch[nw]; // the row stride keeps the gain at the last word
                scratch[nw] = 0;
            }
            std::memcpy(dst + (size_t) r*stride*sizeof(int32_t), scratch.data(), (size_t) stride*sizeof(int32_t));
        }
        if (refit_row) {
            std::memcpy(refit_row, dt.step.data(), (size_t) D*sizeof(float)); // step f32[D]
            std::memcpy(refit_row + (size_t) D*sizeof(float), dt.bits.data(), (size_t) D);
        }
        if (dt_out) {
            *dt_out = dt;
        }
        return true;
    }

    // L3 decode of one packed row of table t: unpack the offset-binary codes from
    // words, yq = (code+0.5)*step*gain, x = yq*inv + mu, in the float accumulation
    // order of the tests/kvq-ref.h decoder, so an engine row decoded here equals
    // the oracle anchor_hat + delta_hat bit-for-bit (criterion 2). words: n_words
    // code words (+ the f16 gain word at [n_words] for V).
    static void kvq_test_decode_row(const llama_kvq_table & t, const int32_t * words, int32_t n_words, float * x) {
        const uint32_t * w = (const uint32_t *) words;
        const std::vector<int32_t> perm = llama_kvq_pack_perm(t);
        const float g = t.is_v ? ggml_fp16_to_fp32((ggml_fp16_t) w[n_words]) : 1.0f;
        std::vector<float> yq(t.n, 0.0f);
        int32_t o = 0;
        for (int32_t c = 0; c < t.n; c++) {
            const int32_t b = t.bits[perm[c]];
            if (b == 0) {
                continue;
            }
            uint32_t u = w[o/32] >> (o % 32);
            if (o % 32 + b > 32) {
                u |= w[o/32 + 1] << (32 - o % 32);
            }
            u &= (1u << b) - 1;
            const int8_t code = (int8_t) (u - (1u << (b - 1)));
            yq[perm[c]] = (code + 0.5f)*t.step[perm[c]]*g;
            o += b;
        }
        const int32_t n = t.n;
        for (int i = 0; i < n; i++) {
            x[i] = 0.0f;
        }
        for (int c = 0; c < n; c++) {
            for (int i = 0; i < n; i++) {
                x[i] += yq[c]*t.inv[(size_t) c*n + i];
            }
        }
        for (int i = 0; i < n; i++) {
            x[i] += t.mu[i];
        }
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
    static bool kvq_test_fit_unit(const uint8_t * rows, int32_t head, int32_t is_v,
            int32_t C, int32_t D, size_t ROW,
            int32_t nwk, int32_t nwv_row, float avg_bits,
            uint8_t * tab_row, uint8_t * codes_head, double * phases,
            llama_kvq_table * out_t = nullptr) {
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
        llama_kvq_fit_bits(t_, avg_bits);
        lap(pb, t);
        // table into the page tab section, same slot map as the op
        llama_kvq_pack_table(t_, (int8_t *) tab_row, (float *) (tab_row + (size_t) D*D));
        // codes per row: the pack perm is constant per unit, hoisted out of the
        // row loop (gh #64: the per-row rebuild dominated the old publish pass)
        const std::vector<int32_t> perm = llama_kvq_pack_perm(t_);
        const int32_t n_words = llama_kvq_pack_words(t_);
        const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
        y.resize((size_t) D);
        std::vector<int8_t> codes_scratch((size_t) D);
        for (int32_t r = 0; r < C; ++r) {
            float gain = 1.0f;
            int32_t * words = (int32_t *) (codes_head + (size_t) r*row_b);
            std::fill(words, words + (is_v ? nwv_row : nwk), 0);
            kvq_test_encode_row_prep(t_, x.data() + (size_t) r*D, words, t_.is_v ? &gain : nullptr,
                    perm.data(), n_words, y.data(), codes_scratch.data());
        }
        lap(pe, t);
        if (out_t) {
            *out_t = t_; // #68 loopres: the raw table for the delta refit + oracle decode
        }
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

    // the tensors hold n_rows coarse rows, table sets of n_chunk_rows rows.
    // layer_ids: the attention layers of the store (the expanded slot sequence,
    // n_slots, under the looped overlay - fork gap G5: the rotation chains are
    // built over this sequence, N_TBUF=4 documented unproven at T >= 3).
    // host_max_bytes: cap of the page host memory, 0: none.
    // loopres_planes/bits (#68 phase 4): 0 = off, pages keep the anchor-only layout.
    // loopres_geom (#68 leaf 02): the looped model's slot layout, only read with
    // planes > 0. n_phys = the physical block count (m_loop_n_phys), start/end =
    // the looped core span. With planes on, the store collapses to ONE layer per
    // physical attention slot: the virtual pass slots [n_phys, n_phys +
    // (planes)*(end-start)) become the in-page delta appendices of their anchor
    // (L1 aliasing, design 4.2); each anchor keeps the pass ring mirrors as its
    // delta sources. No new slot groups are allocated by the store.
    // (the struct itself is llama_kvq_loopres_geom at file scope in
    // llama-kvq-params.h: a nested type's default member initializers cannot
    // feed the ctor default argument, clang EMC1)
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

    // the fetch of target layer il_t is triggered at layer il_t - lead, once armed.
    // gh #126: ring mode arms none - the ring KIND_JOIN copy callback is
    // upload-only (CA-29, the device ridx stays -1) and never runs mark_joined,
    // so a submitted job wedges the worker at the mir_busy wait and the next
    // build blocks on the pending layer. Decode stays tail-window only, the
    // path the pages=1 runs already took (n_coarse 0 never armed an anchor).
    static bool kvq_test_pf_place(int32_t il, int32_t il_t, int32_t lead, int32_t state, bool ring) {
        return !ring && state >= 1 && il_t == il + lead;
    }

    // the readback bound of the callback's topk assert (store.cpp, KIND_PREFETCH)
    static bool kvq_test_pf_bounds(int64_t n_top, int64_t G, int64_t L, int64_t prefetch_n, int64_t max_batch) {
        return n_top*G*L <= prefetch_n*G*max_batch;
    }

    // gh #122: the ring tail view pads to the mask's padded extent so the graph
    // topology is stable across decode polls (the valid range rides the mask:
    // rows past the ubatch are -inf there). 256 matches the cache n_kv pad
    // bucket, so the view moves only when the mask input itself forces a move.
    // Never below the valid rows, never past the ring cells of the stream.
    static constexpr int64_t KVQ_TAIL_PAD = 256;
    static int64_t kvq_test_pad_tail(int64_t n_tail_raw, int64_t mask_room, int64_t tail_room) {
        const int64_t pad = ((n_tail_raw + KVQ_TAIL_PAD - 1)/KVQ_TAIL_PAD)*KVQ_TAIL_PAD;
        return std::max(n_tail_raw, std::min(std::min(pad, mask_room), tail_room));
    }

    // gh #114: the poll epoch is the llm_graph reuse gate, so it moves ONLY when
    // the state a packed build bakes moves: the sequence, the coarse bound
    // (publish boundary) or a tail window taller than the gh #122 padded bake.
    // The per-token n_kv ride stays on the shape gates (mask/kpos ne[0] == n_kv,
    // llm_graph_input::can_reuse). raw is a floor: build_decode_graph records the
    // exact padded height it baked into b_tail, so the freeze holds for the whole
    // bucket. Static inline like kvq_test_pf_place: the graph path and this CPU
    // cell compile the SAME code (no drift).
    static bool kvq_test_epoch_bump(int32_t seq, int32_t nc, int64_t raw,
            int32_t & b_seq, int32_t & b_nc, int64_t & b_tail) {
        if (seq != b_seq || nc != b_nc || raw > b_tail) {
            b_seq  = seq;
            b_nc   = nc;
            b_tail = raw; // floor until the build records the padded bake
            return true;
        }
        return false;
    }

    // one readback sel entry, filtered for the request bitmap: valid coarse rows
    // pass, stale or padded entries fail (issue #108, store.cpp plan_stream)
    static bool kvq_test_pf_sel_ok(int32_t sel, int32_t n_sink, int32_t n_coarse) {
        return sel >= n_sink && sel < n_coarse;
    }

    // the anchor add the KIND_PREFETCH callback scans for: { op == ADD, src[1] == trig },
    // src[0] a view whose view_src is the contiguous f32 ids plane [n_top, G*L*S]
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

    // gh #114: moves only when the geometry a build bakes moves (sequence,
    // coarse bound, bucketed tail height, store enable); a no-op decode poll
    // keeps the packed graph reusable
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

    // fit mode: the coarse region of the sequence becomes [0, n), n <= n_host
    void set_n_coarse(int32_t seq, int32_t n);
    void set_n_host(int32_t seq, int32_t n);

    // #68 loopres lifecycle (criterion 5): the sequence dropped positions above
    // n_pos (seq_rm / rs_rollback truncate / ctx-clear via n_pos = 0). One call
    // carries every sub-plane: the coarse + host bounds are the only counters
    // the delta appendices share with their anchor, whole chunks past the bound
    // go back to the pool, partial chunks keep their page (rows past the bound
    // are hidden by the bound). join-first, like set_n_coarse (gh #64 / R2).
    // true when any bound moved. bumps the epoch: reused graphs baked the old
    // n_coarse into their tail views.
    bool seq_bounds(int32_t seq, int32_t n_pos);

    // the pure bound arithmetic behind seq_bounds, shared with the unit cells
    struct seq_trim {
        int32_t n_coarse;  // the new coarse bound
        int32_t n_host;    // the new host bound
        int32_t c_release; // first chunk fully above n_pos (release_from arg)
    };
    static seq_trim kvq_test_seq_trim(int32_t n_coarse, int32_t n_host, int32_t n_page,
            int32_t n_crow, int32_t n_pos) {
        seq_trim t;
        t.n_coarse  = std::min(n_coarse, std::max(n_pos, 0));
        t.n_host    = std::max(std::min(n_host, std::max(n_pos, 0)), t.n_coarse);
        // the chunk of the last live row stays; chunks fully above n_pos go
        const int32_t c_live = (n_pos + n_crow - 1)/n_crow; // chunks holding live rows
        t.c_release = std::min(std::max(c_live, 0), n_page);
        return t;
    }

    // #68 loopres L1: the delta-source ring mirrors of one store layer
    // (pass p's cache tensors, null when the layer has no pass mirror), set at
    // ctor + rebind_cache. public for the cache-surface cells.
    int32_t n_loopres_planes() const { return n_delta; }

    // the layer ids of the collapsed L1 sequence: keep ids[i] when it is a
    // physical anchor (i < n_phys) or past the pass region (MTP block); static
    // inline: the ctor and the cache-surface cells compile the SAME filter.
    static std::vector<int32_t> kvq_test_l1_keep_ids(const std::vector<int32_t> & ids,
            int32_t n_phys, int32_t span, int32_t planes) {
        std::vector<int32_t> keep;
        for (const int32_t il : ids) {
            if (il < n_phys || il >= n_phys + span*planes) {
                keep.push_back(il);
            }
        }
        return keep;
    }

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

    // #68 loopres: build one full alias page section set from the anchor's raw
    // tables, the anchor's packed code rows (for the L3 anchor_hat rows) and the
    // [p][G][C][D] f32 later-pass planes. static inline: the CPU cells and the
    // publish path compile the SAME code. dk/dv/dtab receive the plane data at
    // the page row addressing (anchor row i + delta words at i, L2 co-residency);
    // nwdk/nwvd are the delta code-word budgets, refit basis = the anchor's
    // (anchor-BASIS reuse). Returns false if a fit refused.
    struct alias_page {
        std::vector<uint8_t> dk;    // [n_planes][G][C][nwdk*4]
        std::vector<uint8_t> dv;    // [n_planes][G][C][(nwvd+1)*4]
        std::vector<uint8_t> dtab;  // [2*G][n_planes][D*4 + D] (step f32 + bits byte)
    };
    static bool kvq_test_build_alias_page(const std::vector<llama_kvq_table> & anchor_ts, // [G][2]
            const uint8_t * kc, const uint8_t * vc, // anchor packed rows [G][C][nwk*4] / [G][C][(nwv+1)*4]
            const float * const * planes,           // [p][G][C*D] later-pass rows
            int32_t n_planes, int32_t C, int32_t G, int32_t D,
            int32_t nwk, int32_t nwv_row, int32_t nwdk, int32_t nwvd,
            float avg_bits_k, float avg_bits_v, alias_page & out) {
        const size_t dk_b    = (size_t) G*C*nwdk*sizeof(int32_t);
        const size_t dv_b    = (size_t) G*C*(nwvd + 1)*sizeof(int32_t);
        const size_t refit_b = (size_t) D*sizeof(float) + (size_t) D;
        out.dk.assign((size_t) n_planes*dk_b, 0);
        out.dv.assign((size_t) n_planes*dv_b, 0);
        out.dtab.assign((size_t) 2*G*n_planes*refit_b, 0);
        std::vector<float> hat((size_t) C*D);
        for (int32_t p = 0; p < n_planes; p++) {
            for (int32_t g = 0; g < G; g++) {
                for (int is_v = 0; is_v < 2; is_v++) {
                    const llama_kvq_table & at = anchor_ts[(size_t) g*2 + is_v];
                    const int32_t naw = is_v ? nwv_row - 1 : nwk;
                    const uint8_t * src = is_v ? vc : kc;
                    const size_t src_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
                    for (int32_t r = 0; r < C; r++) { // L3: anchor_hat = dequant(anchor row)
                        kvq_test_decode_row(at, (const int32_t *) (src + ((size_t) g*C + r)*src_b),
                                naw, hat.data() + (size_t) r*D);
                    }
                    uint8_t * dst = (is_v ? out.dv.data() + (size_t) p*dv_b : out.dk.data() + (size_t) p*dk_b)
                        + (size_t) g*C*(is_v ? nwvd + 1 : nwdk)*sizeof(int32_t);
                    uint8_t * refit = out.dtab.data() + ((size_t) (2*g + is_v)*n_planes + p)*refit_b;
                    if (!kvq_test_fit_delta_plane(at, planes[p] + (size_t) g*C*D, hat.data(),
                            C, D, is_v != 0, is_v ? avg_bits_v : avg_bits_k,
                            is_v ? nwvd : nwdk, dst, refit, nullptr)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // #68 loopres: fit + publish one later-pass plane (p = 0..n_delta-1) of one
    // (layer, kv head, K/V) unit into the page of chunk c (L2 co-residency: the
    // delta words live beside the anchor's codes, same row index = anchor-BASIS
    // reuse, L3: delta = x - f16(anchor_hat)). x: [C][D] f32 later-pass rows,
    // anchor_t: the unit's raw anchor table from the publish fit (out_t of
    // kvq_test_fit_unit). false if the fit refused.
    bool publish_loopres_plane(int32_t seq, int32_t il, int32_t g, bool is_v, int32_t p,
            int32_t c, const float * x, const llama_kvq_table & anchor_t);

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
    int32_t n_rot     = 0; // attention layers through the rotating buffers, 0: each layer its own buffer
    int32_t n_buf     = 0;
    int32_t up_rep    = 1; // LLAMA_KVQ_UP_REPEAT (test knob): every base upload k times
    bool    is_enabled = false;
    bool    is_packed  = false; // poll ran for the graph being built (CA-29 build gate)
    uint32_t epoch     = 0;     // bumps on baked-geometry change (graph reuse gate, gh #114)
    int32_t  baked_seq  = -1;   // gh #114: the sequence the last build baked
    int32_t  baked_nc   = -1;   // gh #114: the coarse bound the last build baked
    int64_t  baked_tail = -1;   // gh #114: the bucketed tail height the last build baked
    bool    ring       = false; // CA-29: rebind_cache() ran, the cells are the pinned host ring
    bool    cut_warn  = false;
    bool    residency  = false; // T=1: chunks fitted + published, the fetch path is live
    // gh #64: the chunk fit runs on the worker thread (default); a finished fit
    // is applied at the next poll's publish_chunks. LLAMA_KVQ_SYNC_PUBLISH
    // restores the old inline fit on the decode thread.
    bool    asy_publish = getenv("LLAMA_KVQ_SYNC_PUBLISH") == nullptr;
    std::vector<int32_t> test_geom; // LLAMA_KVQ_TEST_GEOM overrides (crow, prefetch_n, cap)

    // T=1 residency stats (n_pf_fires/n_pf_rows/n_chunks_fit, report)
    int64_t stat_pf   = 0; // KIND_PREFETCH fires with a real selection readback
    int64_t stat_rows = 0; // rows fetched into the resident slots by prefetch
    int64_t stat_fit  = 0; // chunks whose codes/tables were fitted + published
    int64_t stat_pf_placed = 0; // gh #40: KIND_PREFETCH anchors built into graphs

    llama_kvq_params params;

    ggml_backend_buffer_type_t buft      = nullptr;
    ggml_backend_buffer_type_t buft_host = nullptr;
    ggml_backend_dev_t         dev       = nullptr;

    std::vector<layer>                   layers;
    std::unordered_map<int32_t, size_t> layer_of_il;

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
    // #68 loopres L1 row addressing: pass p's row of position pos is the tuple
    // (anchor row pos%n_crow, delta words at the same row index of dkc/dvc[p]).
    // Deltas share the anchor's row index space, so a row-range removal or a
    // truncate carries every sub-plane with its anchor: a delta orphan is
    // structurally impossible.
    uint8_t * dcode_ptr(int32_t s, size_t li, bool is_v, int32_t p, int32_t g, int32_t pos) const {
        const int32_t pg = seqs[s].page_tab[pos/n_crow];
        GGML_ASSERT(pg >= 0 && n_delta > 0 && p < n_delta && "kvq loopres: a delta row of a chunk without a page");
        const size_t nb = (size_t) (is_v ? nwvd + 1 : nwdk)*sizeof(int32_t);
        return (is_v ? pages->dv_ptr(pg, (int32_t) li, p) : pages->dk_ptr(pg, (int32_t) li, p))
            + ((size_t) g*pages->rows(pg) + pos%n_crow)*nb;
    }
    uint8_t * dtab_ptr(int32_t s, size_t li, int32_t c, int32_t m, int32_t p) const { // m = 2*g + is_v
        GGML_ASSERT(n_delta > 0 && "kvq loopres: refit rows with the mode off");
        GGML_ASSERT(seqs[s].page_tab[c] >= 0 && "kvq loopres: the refit rows of a chunk without a page");
        return pages->dtab_ptr(seqs[s].page_tab[c], (int32_t) li)
            + ((size_t) m*n_delta + p)*pages->get_layout().refit_slot;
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
    int32_t              pub_c0    = 0; // first chunk index of pub_pages (#68 loopres delta addressing)
    std::vector<llama_kvq_table> pub_ts; // anchor tables captured per fit unit (#68 loopres delta refit)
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
    void issue_base(layer & l, ggml_backend_event_t ev, ggml_backend_t stream);
    void issue_tail(layer & l, ggml_backend_event_t ev, ggml_backend_t stream);
    void read_ring(layer & l);
    void pt_up(int32_t seq);
};
