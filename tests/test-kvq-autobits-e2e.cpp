// kvq auto bits (issue #83) CPU e2e cell: the real publish-fit code path
// (kvq_test_fit_unit, the SAME inline function publish_fit_range runs) with
// the frob probe live and the quality-at-budget controller stepping per
// publish event. The cell crosses 3 publish boundaries (events) with an
// injected frob storm, then prints every decision line - the activation
// proof of the auto policy. CPU-only: the GPU publish loop around these
// functions is exercised by the hardware cells, gated on band re-arm.
//
// The controller block is byte-identical to the store's finish_publish step:
// accumulate frob over the event's fit units, llama_kvq_auto_decide, log.

#include "../src/llama-kvq-autobits.h"
#include "../src/llama-kvq-pool.h"
// the fit unit lives in the store header (static inline, compiled here)
#include "../src/llama-kvq-store.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("  FAIL %s\n", msg); ++g_fail; } } while (0)

int main() {
    printf("== kvq auto-bits e2e cell (issue #83): real fit path, 3 publish events ==\n");

    const int32_t D = 256, C = 64, G = 2; // toy chunk: C rows, 2 kv heads
    const size_t ROW = (size_t) (D/32)*34;
    const size_t TAB_SLOT = (size_t) D*D + (size_t) 3*D*sizeof(float);

    // auto session geometry: floor K2/V1, cap K4/V2 (the codes are sized at the
    // cap like the store does in auto mode)
    llama_kvq_auto_cfg cfg;
    cfg.base_k = 2; cfg.base_v = 1;
    cfg.floor_k = 2; cfg.floor_v = 1;
    cfg.cap_k = 4; cfg.cap_v = 2;
    cfg.hold = 2;
    cfg.sustain = 2;
    cfg.ewma_a = 1.0f;
    const int32_t nwk = (cfg.cap_k*D + 31)/32;      // allocation at the cap
    const int32_t nwv = (cfg.cap_v*D + 31)/32;
    const int32_t nwv_row = nwv + 1;

    printf("kvq: AUTO BITS ON: base K%d/V%d cap K%d/V%d floor K%d/V%d\n",
            cfg.base_k, cfg.base_v, cfg.cap_k, cfg.cap_v, cfg.floor_k, cfg.floor_v);

    llama_kvq_pool::layout lay;
    lay.n_layers = 1;
    lay.G        = G;
    lay.C        = C;
    lay.n_rows   = C;
    lay.row_b    = 2*ROW;
    lay.kc_row   = (size_t) nwk*sizeof(int32_t);
    lay.vc_row   = (size_t) nwv_row*sizeof(int32_t);
    lay.tab_slot = TAB_SLOT;
    llama_kvq_pool pool(ggml_backend_cpu_buffer_type(), lay, 1, false, 0, 0);
    pool.queue(0);
    CHECK(pool.wait(0), "page allocated");

    // deterministic pseudo-cache rows (q8_0), like the T18 bench fixture
    std::mt19937 rng(20261213);
    std::normal_distribution<float> nd;
    std::vector<uint8_t> raw((size_t) G*C*2*ROW);
    for (size_t b = 0; b < raw.size(); ++b) {
        raw[b] = (uint8_t) (rng() & 0xff);
    }
    for (int32_t r = 0; r < C; ++r) {
        for (int32_t g = 0; g < G; ++g) {
            for (int32_t is_v = 0; is_v < 2; ++is_v) {
                uint8_t * dst = raw.data() + ((size_t) g*C + r)*2*ROW + (is_v ? ROW : 0);
                for (int32_t blk = 0; blk < D/32; ++blk) {
                    const float d = std::exp(nd(rng)*0.3f);
                    const ggml_fp16_t h = ggml_fp32_to_fp16(d);
                    memcpy(dst + (size_t) blk*34, &h, sizeof(h));
                }
            }
        }
    }

    llama_kvq_auto_state st;
    st.k = cfg.base_k;
    st.v = cfg.base_v;
    int32_t fit_k = st.k, fit_v = st.v;
    const int32_t n_work = G*2;

    // 3 publish events: the frob storm arrives at event 2 (rows re-encoded at a
    // hostile scale), the controller must react in the decision of that event
    char buf[256];
    for (int32_t ev = 0; ev < 3; ++ev) {
        if (ev == 1) {
            // the storm: rescale every block scale up so the fixed codebook
            // grid (steps from the fit sigma) misses - the fit at floor bits
            // cannot follow, the frob probe must see it
            for (size_t b = 0; b < raw.size(); b += ROW) {
                for (int32_t blk = 0; blk < D/32; ++blk) {
                    ggml_fp16_t h;
                    memcpy(&h, raw.data() + b + (size_t) blk*34, 2);
                    const float d = ggml_fp16_to_fp32(h)*8.0f;
                    memcpy(raw.data() + b + (size_t) blk*34, &(h = ggml_fp32_to_fp16(d)), 2);
                }
            }
        }
        double frob_acc = 0.0;
        int64_t frob_n = 0;
        llama_kvq_store::kvq_test_fan_units(n_work, 1, [&](int32_t w) {
            const int32_t g    = (w/2) % G;
            const int32_t is_v = w % 2;
            uint8_t * rows = raw.data();
            uint8_t * tab_row = pool.tab_ptr(0, 0) + (size_t) (2*g + is_v)*TAB_SLOT;
            const size_t row_b = (size_t) (is_v ? nwv_row : nwk)*sizeof(int32_t);
            uint8_t * dst = (is_v ? pool.vc_ptr(0, 0) : pool.kc_ptr(0, 0)) + (size_t) g*C*row_b;
            double frob_local = -1.0;
            if (!llama_kvq_store::kvq_test_fit_unit(rows, g, is_v, C, D, ROW,
                        nwk, nwv_row, is_v ? (float) fit_v : (float) fit_k,
                        tab_row, dst, nullptr, 0.0f, 0.0f, nullptr, &frob_local)) {
                CHECK(false, "fit unit failed");
            }
            if (frob_local >= 0.0) {
                frob_acc += frob_local;
                frob_n++;
            }
        });
        // the store's finish_publish step, verbatim
        const double frob = frob_n > 0 ? frob_acc/frob_n : -1.0;
        // decode margin proxy: live from event 2 (the storm drowns the margin)
        const double margin = ev >= 1 ? 2.0 : 20.0;
        st.margin = st.margin_seen ? st.margin : margin;
        st.margin_seen = true;
        const llama_kvq_auto_dec d = llama_kvq_auto_decide(cfg, st, frob, st.margin, st.gap, true, false);
        fit_k = d.k;
        fit_v = d.v;
        llama_kvq_auto_format(buf, sizeof(buf), d, st, frob, ev);
        printf("%s\n", buf);
    }

    CHECK(st.raises >= 1, "at least one raise decision logged (activation proof)");
    CHECK(fit_k > cfg.base_k || fit_v > cfg.base_v, "bits moved above the floor under the storm");
    CHECK(fit_k <= cfg.cap_k && fit_v <= cfg.cap_v, "budget cap respected");

    if (g_fail == 0) {
        printf("kvq-autobits-e2e: PASS (3 publish events crossed, decisions logged)\n");
        return 0;
    }
    printf("kvq-autobits-e2e: FAIL (%d)\n", g_fail);
    return 1;
}
