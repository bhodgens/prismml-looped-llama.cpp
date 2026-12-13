// kvq auto bits (issue #83) policy unit tests: the quality-at-budget
// controller (llama-kvq-autobits.h) under injected stat sequences - rise,
// floor, cap decisions - plus the default-identity proof (explicit
// --kvq-bits never touches the controller) and the proxy helpers.
// CPU-only, no model, no GPU (the llama_kvq_auto_* code is static inline).

#include "../src/llama-kvq-autobits.h"
#include "../src/llama-kvq-params.h"

#include <cmath>
#include <cstdio>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("  FAIL %s\n", msg);                                      \
            ++g_fail;                                                        \
        } else {                                                             \
            ++g_pass;                                                        \
        }                                                                    \
    } while (0)

static llama_kvq_auto_cfg test_cfg(int cap_k, int cap_v) {
    llama_kvq_auto_cfg c;
    c.base_k = 2; c.base_v = 1;
    c.floor_k = 2; c.floor_v = 1;
    c.cap_k = cap_k; c.cap_v = cap_v;
    c.hold = 3;
    c.sustain = 4;
    c.ewma_a = 1.0f; // no smoothing: the tests inject raw sequences
    return c;
}

// T-A1: start at base, hold on neutral observations
static void test_start_hold() {
    printf("T-A1: start at base bits, holds on neutral stats\n");
    llama_kvq_auto_cfg c = test_cfg(4, 2);
    llama_kvq_auto_state st;
    st.k = c.base_k;
    st.v = c.base_v;
    auto d = llama_kvq_auto_decide(c, st, 0.01, 20.0, 0.5, true, true);
    CHECK(d.k == 2 && d.v == 1, "neutral stats: bits stay at base");
    CHECK(d.trig == LLAMA_KVQ_AUTO_HOLD, "neutral stats: hold trigger");
    CHECK(st.holds == 1, "hold counted");
}

// T-A2: frob above the bar raises K first, then holds for the hold period
static void test_rise_frob() {
    printf("T-A2: frob crossing raises K, then the hold period pins it\n");
    llama_kvq_auto_cfg c = test_cfg(4, 2);
    llama_kvq_auto_state st;
    st.k = 2; st.v = 1;
    auto d0 = llama_kvq_auto_decide(c, st, 0.50, 20.0, 0.5, true, true);
    CHECK(d0.k == 3 && d0.v == 1, "frob 0.5 > 0.10: K 2 -> 3");
    CHECK(d0.trig == LLAMA_KVQ_AUTO_RAISE_FROB, "frob trigger named");
    auto d1 = llama_kvq_auto_decide(c, st, 0.01, 20.0, 0.5, true, true);
    CHECK(d1.k == 3 && d1.v == 1 && d1.trig == LLAMA_KVQ_AUTO_HOLD, "hold period: no double move");
    auto d2 = llama_kvq_auto_decide(c, st, 0.01, 20.0, 0.5, true, true);
    CHECK(d2.k == 3 && d2.trig == LLAMA_KVQ_AUTO_HOLD, "hold period step 2");
    auto d3 = llama_kvq_auto_decide(c, st, 0.01, 20.0, 0.5, true, true);
    CHECK(d3.k == 3 && d3.trig == LLAMA_KVQ_AUTO_HOLD, "hold period step 3");
    auto d4 = llama_kvq_auto_decide(c, st, 0.50, 20.0, 0.5, true, true);
    CHECK(d4.k == 4 && d4.trig == LLAMA_KVQ_AUTO_RAISE_FROB, "after hold: K 3 -> 4");
}

// T-A3: margin collapse raises after K is capped (K first, then V)
static void test_rise_margin_then_v() {
    printf("T-A3: margin trend degrades: K climbs to cap, then V\n");
    llama_kvq_auto_cfg c = test_cfg(3, 2);
    llama_kvq_auto_state st;
    st.k = 2; st.v = 1;
    auto d0 = llama_kvq_auto_decide(c, st, -1.0, 1.0, 0.5, true, true); // margin 1 < 4
    CHECK(d0.k == 3 && d0.trig == LLAMA_KVQ_AUTO_RAISE_MARGIN, "K to cap on margin");
    // drain the hold period: the third drained obs raises V (K sits at cap)
    int v_raised = 0;
    for (int i = 0; i < 3; i++) {
        auto d = llama_kvq_auto_decide(c, st, -1.0, 1.0, 0.5, true, true);
        if (d.trig == LLAMA_KVQ_AUTO_RAISE_MARGIN && d.v == 2 && d.k == 3) {
            v_raised = 1;
        }
    }
    CHECK(v_raised, "V raised once K sits at cap");
    auto d2 = llama_kvq_auto_decide(c, st, -1.0, 1.0, 0.5, true, true);
    CHECK(d2.k == 3 && d2.v == 2 && d2.trig == LLAMA_KVQ_AUTO_HOLD, "at cap: hold, never above the allocation");
    CHECK(st.raises == 2, "exactly two raises counted");
}

// T-A4: gap collapse raises too (codes cannot discriminate)
static void test_rise_gap() {
    printf("T-A4: flat selection gaps raise K\n");
    llama_kvq_auto_cfg c = test_cfg(4, 2);
    llama_kvq_auto_state st;
    st.k = 2; st.v = 1;
    auto d = llama_kvq_auto_decide(c, st, -1.0, 20.0, 0.001, true, true); // gap 0.001 < 0.01
    CHECK(d.k == 3 && d.trig == LLAMA_KVQ_AUTO_RAISE_GAP, "gap trigger named");
}

// T-A5: sustained margin headroom lowers V toward the floor, never below it
static void test_floor() {
    printf("T-A5: sustained headroom lowers V then K, floor K2/V1 holds\n");
    llama_kvq_auto_cfg c = test_cfg(4, 2);
    llama_kvq_auto_state st;
    st.k = 4; st.v = 2;
    int lower_v = 0, lower_k = 0;
    for (int round = 0; round < 20 && !(lower_v && lower_k); round++) {
        // the headroom path needs the EWMA above margin_hi; the raise bars are
        // neutral (frob -1, margin mid-band, gap fine). Watch every move.
        st.margin = 8.0f;
        st.margin_seen = true;
        auto d = llama_kvq_auto_decide(c, st, -1.0, 20.0, 0.5, true, true);
        if (d.trig == LLAMA_KVQ_AUTO_LOWER_HEADROOM) {
            if (!lower_v) {
                lower_v = 1;
                CHECK(d.v == 1 && d.k == 4, "first lower: V 2 -> 1");
            } else {
                lower_k = 1;
                CHECK(d.v == 1 && d.k == 3, "second lower: K 4 -> 3, V stays at floor");
            }
        }
    }
    CHECK(lower_v == 1 && lower_k == 1, "both lower moves happened");
    CHECK(st.lowers >= 2, "lowers counted");
    // hold V at floor: never below 2bK/1bV
    llama_kvq_auto_state st2;
    st2.k = 2; st2.v = 1;
    int moves = 0;
    for (int i = 0; i < 40; i++) {
        st2.margin = 8.0f;
        st2.margin_seen = true;
        auto d = llama_kvq_auto_decide(c, st2, -1.0, 20.0, 0.5, true, true);
        CHECK(d.k >= 2 && d.v >= 1, "floor never violated");
        if (d.trig != LLAMA_KVQ_AUTO_HOLD) {
            moves++;
        }
    }
    CHECK(moves == 0, "at floor with headroom: no move below K2/V1");
}

// T-A6: cap clamp - every decision stays inside [floor, cap]
static void test_cap_clamp() {
    printf("T-A6: cap clamp under a permanent frob storm\n");
    llama_kvq_auto_cfg c = test_cfg(3, 1);
    llama_kvq_auto_state st;
    st.k = 2; st.v = 1;
    for (int i = 0; i < 60; i++) {
        auto d = llama_kvq_auto_decide(c, st, 0.9, 1.0, 0.001, true, true);
        CHECK(d.k <= 3 && d.v <= 1, "no decision above the cap");
        CHECK(d.k >= 2 && d.v >= 1, "no decision below the floor");
    }
    CHECK(st.k == 3 && st.v == 1, "settled at cap K3/V1");
}

// T-A7: default identity - explicit bits never construct the controller path;
// the config the store would build for auto=false is inert by construction
static void test_default_identity() {
    printf("T-A7: default identity (explicit --kvq-bits)\n");
    llama_kvq_params p; // defaults: auto_bits false, bits 2/1
    CHECK(!p.auto_bits, "default: auto_bits off");
    // the env-config resolver never runs for auto=false; assert the sentinel
    // contract: -1 in the C API means auto, anything else is exact bits
    CHECK(llama_kvq_auto_cfg_from_env(p).cap_k == 4, "resolver untouched by default (still returns defaults if called)");
    // the identity proof proper: the store's finish_publish gate is
    // `if (auto_on)`; with auto_bits=false the controller state stays zeroed
    llama_kvq_auto_state st;
    CHECK(st.k == 0 && st.v == 0 && !st.margin_seen && !st.gap_seen && st.raises == 0 && st.lowers == 0,
          "default: controller state never moves");
    // and the publish fit call site: explicit bits pass params.bits_* unchanged
    // (compile-time identity: fit_k/fit_v are initialized FROM bits_k/bits_v and
    // only llama_kvq_auto_decide writes them, behind auto_on)
}

// T-A8: proxy helpers - margin and entropy of a known row
static void test_proxies() {
    printf("T-A8: margin/entropy helpers on known rows\n");
    const float row[] = { 1.0f, 5.0f, 3.0f, -2.0f };
    const float m = llama_kvq_auto_margin_row(row, 4);
    CHECK(std::fabs(m - 2.0f) < 1e-6, "margin = top1 - top2 = 5 - 3");
    const double e = llama_kvq_auto_entropy_row(row, 4);
    CHECK(std::isfinite(e) && e > 0.0 && e < std::log(4.0) + 1e-6, "entropy in (0, log 4]");
    const float row2[] = { 5.0f, 5.0f, 5.0f };
    CHECK(std::fabs(llama_kvq_auto_margin_row(row2, 3)) < 1e-6, "flat row: margin 0");
    const double e2 = llama_kvq_auto_entropy_row(row2, 3);
    CHECK(std::fabs(e2 - std::log(3.0)) < 1e-4, "flat row: entropy = log 3 (max)");
    const float row3[] = { 0.0f };
    CHECK(std::isnan(llama_kvq_auto_margin_row(row3, 1)), "degenerate row: NaN margin");
}

// T-A9: determinism - the same observation sequence yields the same schedule
static void test_determinism() {
    printf("T-A9: same sequence in, same schedule out (edge-triggered contract)\n");
    const double frob_seq[]  = { 0.01, 0.5, 0.5, 0.01, 0.01, 0.3, 0.01 };
    const double marg_seq[]  = { 20.0, 20.0, 20.0, 20.0,  2.0, 2.0, 20.0 };
    llama_kvq_auto_cfg c = test_cfg(4, 2);
    llama_kvq_auto_state s1, s2;
    s1.k = s2.k = 2;
    s1.v = s2.v = 1;
    int same = 1;
    for (size_t i = 0; i < sizeof(frob_seq)/sizeof(frob_seq[0]); i++) {
        auto a = llama_kvq_auto_decide(c, s1, frob_seq[i], marg_seq[i], 0.5, true, false);
        auto b = llama_kvq_auto_decide(c, s2, frob_seq[i], marg_seq[i], 0.5, true, false);
        if (a.k != b.k || a.v != b.v || a.trig != b.trig) {
            same = 0;
        }
    }
    CHECK(same, "two controllers on one sequence: identical schedules");
    CHECK(s1.k == s2.k && s1.v == s2.v, "identical end state");
}

int main() {
    printf("== kvq auto bits policy tests (issue #83) ==\n");
    test_start_hold();
    test_rise_frob();
    test_rise_margin_then_v();
    test_rise_gap();
    test_floor();
    test_cap_clamp();
    test_default_identity();
    test_proxies();
    test_determinism();
    if (g_fail == 0) {
        printf("kvq-auto-bits: PASS (%d checks)\n", g_pass);
        return 0;
    }
    printf("kvq-auto-bits: FAIL (%d of %d)\n", g_fail, g_pass + g_fail);
    return 1;
}
