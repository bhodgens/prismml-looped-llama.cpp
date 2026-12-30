// kvq arc v1 test gate (plans/kvq-followups/04-arc-v1/01T-test-gate.md).
//
// Encodes the ARC v1 contracts CB1/CB2 before any implementation exists:
//   RETIRED (2026-12-29, owner ruling): arc_on is hard-false at the ctor - the env cannot activate the policy. F3 identity is now trivially permanent.
//       to today (identity parity on the shared LRU core)
//   F4: env-on policy behavior: victim ranking (score-then-LRU, sinks/trash/
//       req rows excluded), admission filter with ghost-hit hysteresis,
//       chunk score update from the existing readback evidence
//   F5: negative scope (the comment block below; the grep is the reviewer's step)
// RED state: arc_enabled / arc_pick_victim / arc_admit / kvq_arc_state do not
// exist yet, so this file must fail at BUILD/LINK (undefined arc symbols),
// not at assert time. Leaf 02 lands the declarations + decision functions,
// leaf 03 the kvq_arc_state body + the fused score update.
//
// Level split (the store ctor refuses a CPU buffer type, so no CPU-instantiated
// store exists today):
//   - pure cells: the public kvq_test_place_rows static helper (the LRU core
//     of place(), one kv head) - always run. ARC with a constant score is
//     exactly today's oldest-stamp-first rule, so these cells pin the
//     identity special case and the LRU tie-break of the ranking contract.
//   - store cells: need a real kvq-capable device to construct the store;
//     they print an explicit SKIPPED-no-kvq-device marker on a host without
//     one (same pattern as test-kvq-prefill-async.cpp).
//
// F5 negative scope (ARC v1). The reviewer runs
//   grep -rn "cold_codes\|COLD_CODES\|cold_rows\|COLD_ROWS\|re_prefill" src/
// and expects zero hits. Forbidden in v1 (design doc section 4.5 is a
// PROPOSAL behind a later ruling, not shipped here):
//   - COLD-CODES: dropping the device kc/vc/tab sections of a page
//   - COLD-ROWS: page give-back (pages->give) + page_tab[c] = -1
//   - re-prefill recovery of dropped cold rows (the branch-03 path)
// Allowed env surface: LLAMA_KVQ_ARC only (decision D7). Any other new env
// name in this area is scope creep.

#include "../src/llama-kvq-store.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, what) do { ++g_checks; if (!(cond)) { ++g_fails; fprintf(stderr, "FAIL %s\n", what); } } while (0)

// deterministic LCG fixture state, same shape as test-kvq-store.cpp
static uint32_t lcg(uint32_t & s) {
    s = s*1664525u + 1013904223u;
    return s >> 8;
}

// --- T1: identity parity on the shared LRU core -----------------------------
//
// kvq_test_place_rows is the exact code place() runs per (layer, kv head), so
// the identity contract (CB2) applied to the core says: the same fixture with
// the env unset and with the env set must produce byte-identical slot
// assignments. Today the core does not read the env at all, so this holds by
// construction; after leaf 02 wires the env gate into place() it pins the
// env-off path. The store-level parity (env off -> identical place() calls on
// a real store) needs a kvq device and lands with leaf 02's store cells.

static void test_identity_parity() {
    printf("pure cells: identity parity of the LRU core, env unset vs set\n");

    const int32_t n_sink = 2, cap = 4, n_bmw = 1;
    const int32_t n_slots = n_sink + cap + 1; // + trash slot

    auto run_fixture = [&](std::vector<std::vector<int32_t>> & steps) {
        std::vector<int32_t>  ridx((size_t) n_slots, -1);
        std::vector<uint64_t> res(n_bmw, 0), req(n_bmw, 0);
        std::vector<uint32_t> stamp((size_t) n_slots, 0);
        std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
        std::vector<uint8_t> age(cap + 1);
        steps.clear();
        req[0] = (1ull << 3) | (1ull << 9) | (1ull << 4);
        for (uint32_t now = 1; now <= 3; ++now) {
            std::vector<int32_t> oslot, orow;
            llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
                    req.data(), stamp.data(), now, free_s.data(), age.data(), pick.data(), oslot, orow);
            for (size_t k = 0; k < oslot.size(); ++k) {
                res[0] |= 1ull << orow[k];
                ridx[(size_t) oslot[k]] = orow[k];
            }
            req[0] = 0;
            steps.push_back(oslot);
            steps.back().insert(steps.back().end(), orow.begin(), orow.end());
        }
    };

    std::vector<std::vector<int32_t>> off_steps, on_steps, again_steps;
    unsetenv("LLAMA_KVQ_ARC");
    run_fixture(off_steps);
    run_fixture(again_steps);
    if (setenv("LLAMA_KVQ_ARC", "1", 1) != 0) {
        fprintf(stderr, "FAIL setenv LLAMA_KVQ_ARC\n");
        ++g_fails;
    }
    run_fixture(on_steps);
    unsetenv("LLAMA_KVQ_ARC");

    CHECK(off_steps == again_steps, "same env-off fixture twice: identical slot assignments");
    CHECK(off_steps == on_steps, "env unset vs LLAMA_KVQ_ARC=1: identical slot assignments (identity, CB2)");
    CHECK(!off_steps.empty() && !off_steps[0].empty(), "the fixture actually places rows (cell not vacuous)");
}

// --- T2 (CPU-reachable part): victim ranking, pure-LRU special case ----------
//
// Design 4.4: the ARC victim key is (score_ewma, now - slot_stamp), lowest
// wins, so pure LRU is the special case score_ewma == const. kvq_test_place_rows
// exposes exactly that special case (it has no score inputs), so these cells
// pin: oldest stamp wins, sinks/trash/q.req rows never leave, miss rows are
// assigned in ascending row order. The score-ranked half of the contract is
// pinned at the symbol level in touch_arc_surface below (kvq_test_place_rows
// cannot express it - noted limitation, per the leaf's Notes).

static void test_victim_ranking_lru() {
    printf("pure cells: victim ranking, pure-LRU tie rule (score == const)\n");

    const int32_t n_sink = 2, cap = 8, n_bmw = 1;
    const int32_t n_slots = n_sink + cap + 1; // slots 0..9, trash = slot 10
    const uint32_t now = 100;

    // 8 evictable slots occupied by rows 40..47, distinct stamps: slot s
    // holds stamp 100 - 3*(s-2), so slot 9 is the oldest and slot 2 the youngest;
    // the sinks hold rows 0..1 (pinned forever in the real store)
    auto build = [&](std::vector<int32_t> & ridx, std::vector<uint64_t> & res,
            std::vector<uint32_t> & stamp) {
        ridx.assign((size_t) n_slots, -1);
        res.assign(n_bmw, 0);
        stamp.assign((size_t) n_slots, 0);
        for (int32_t s = 0; s < n_sink; ++s) {
            ridx[(size_t) s] = s;
            stamp[(size_t) s] = now;
            res[0] |= 1ull << s;
        }
        for (int32_t s = n_sink; s < n_sink + cap; ++s) {
            ridx[(size_t) s] = 40 + (s - n_sink);
            stamp[(size_t) s] = now - (uint32_t) (3*(s - n_sink) + 2);
            res[0] |= 1ull << ridx[(size_t) s];
        }
    };

    // one miss: exactly one victim, the oldest stamp; sinks and trash stay
    {
        std::vector<int32_t> ridx, oslot, orow;
        std::vector<uint64_t> res(n_bmw, 0), req(n_bmw, 0);
        std::vector<uint32_t> stamp;
        std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
        std::vector<uint8_t> age(cap + 1);
        build(ridx, res, stamp);
        req[0] = 1ull << 60;
        llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
                req.data(), stamp.data(), now, free_s.data(), age.data(), pick.data(), oslot, orow);
        CHECK(oslot.size() == 1 && orow.size() == 1, "one miss takes exactly one slot");
        CHECK(oslot.size() == 1 && oslot[0] == 9, "the oldest-stamp slot (9) is the victim");
        CHECK(oslot.size() == 1 && orow.size() == 1 && orow[0] == 60, "the miss row takes the freed slot");
        bool pinned = true;
        for (int32_t s = 0; s < n_sink; ++s) {
            pinned = pinned && ridx[(size_t) s] >= 0; // sinks untouched (ridx never cleared)
        }
        CHECK(pinned, "sink slots are outside the victim pool");
    }

    // two misses: the two oldest stamps win, in age order; req-resident row 105
    // (slot 7) is never returned
    {
        std::vector<int32_t> ridx, oslot, orow;
        std::vector<uint64_t> res(n_bmw, 0), req(n_bmw, 0);
        std::vector<uint32_t> stamp;
        std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
        std::vector<uint8_t> age(cap + 1);
        build(ridx, res, stamp);
        req[0] = (1ull << 60) | (1ull << 61) | (1ull << 45);
        llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
                req.data(), stamp.data(), now, free_s.data(), age.data(), pick.data(), oslot, orow);
        CHECK(oslot.size() == 2 && orow.size() == 2, "two misses take exactly two slots");
        bool two_oldest = oslot.size() == 2 && oslot[0] == 9 && oslot[1] == 8;
        CHECK(two_oldest, "the two oldest-stamp slots (9 then 8) are the victims");
        bool no_req_slot = true;
        for (int32_t s : oslot) {
            no_req_slot = no_req_slot && s != 7; // slot 7 holds the requested row 45
        }
        CHECK(no_req_slot, "a q.req row is never returned as a victim");
        bool asc = orow.size() == 2 && orow[0] < orow[1];
        CHECK(asc, "miss rows assigned in ascending row order (the cut_request tie rule)");
    }

    // overflow: more misses than free slots is a hard contract of the core
    // (cut_request bounds the request before place, so this never fires live);
    // a scan-shaped sweep still consumes slots oldest-first
    {
        std::vector<int32_t> ridx, oslot, orow;
        std::vector<uint64_t> res(n_bmw, 0), req(n_bmw, 0);
        std::vector<uint32_t> stamp;
        std::vector<int32_t> free_s(cap + 1), pick(cap + 1);
        std::vector<uint8_t> age(cap + 1);
        build(ridx, res, stamp);
        req[0] = (1ull << 60) | (1ull << 61) | (1ull << 62) | (1ull << 63);
        llama_kvq_store::kvq_test_place_rows(n_sink, cap, n_bmw, ridx.data(), res.data(),
                req.data(), stamp.data(), now, free_s.data(), age.data(), pick.data(), oslot, orow);
        bool four_oldest = oslot.size() == 4;
        if (four_oldest) {
            // all 8 evictable slots are free (none of rows 40..47 requested);
            // the core's band rule: the strictly older slots 7, 8, 9 in slot
            // order, then the youngest band slot 6 (age 14 = the band a)
            four_oldest = oslot[0] == 7 && oslot[1] == 8 && oslot[2] == 9 && oslot[3] == 6;
        }
        CHECK(four_oldest, "a 4-miss sweep takes the four oldest-stamp slots in order");
    }
}

// --- T2 (score half), T3, T4: the contract symbols ---------------------------
//
// Contract CB1 (names frozen) and the signatures this gate pins for leaf 02:
//   bool    llama_kvq_store::arc_enabled() const;                       // env read-once at init
//   int32_t llama_kvq_store::arc_pick_victim(const int32_t * ridx,
//           const uint64_t * req, const uint32_t * slot_stamp,
//           const float * score_chunk, int32_t n_sink, int32_t cap,
//           int32_t n_bmw, uint32_t now, int32_t n_miss) const;         // lowest (score, LRU) victim slot
//   bool    llama_kvq_store::arc_admit(int32_t chunk_idx);              // ghost-hit hysteresis filter
//   struct  llama_kvq_store::kvq_arc_state;                             // leaf 03: ghost_hits /
//           resid_hits / score_ewma per chunk, update(chunk, val, resident)
// Leaf 02 may adjust the exact arc_pick_victim parameter list while keeping
// the name and the ordering contract; the store cells it lands then re-pin
// the behavior on a real store.

static void touch_arc_surface(llama_kvq_store & st) {
    // never executed on this RED build: the declarations alone must exist
    if (getenv("LLAMA_KVQ_GATE_UNREACHABLE") == nullptr) {
        return;
    }
    // T1 store row (F3): env unset -> false, env set -> true, read once at init
    const bool on = st.arc_enabled();

    // T2 score half (F4): rank by (score_ewma, LRU) over evictable slots only
    std::vector<int32_t>  ridx(11, -1);
    std::vector<uint64_t> req(1, 0);
    std::vector<uint32_t> stamp(11, 0);
    std::vector<float>    score_chunk(8, 0.0f);
    const int32_t victim = st.arc_pick_victim(ridx.data(), req.data(), stamp.data(),
            score_chunk.data(), 2, 8, 1, 100, 1);
    if (!on && victim >= 0) {
        printf("arc off: victim %d\n", victim);
    }

    // T3 (F4): admission filter with hysteresis - a ghost chunk is denied
    // until its ghost_hits reach 2, then admitted
    bool admit = st.arc_admit(3);
    admit = st.arc_admit(3) && admit;

    // T4 (F4): the ghost-state update consumes the per-row max score the plan
    // path already computes (h_val readback / cut_request evidence), no new
    // device work; ghost vs resident split by the q.res bit
    llama_kvq_store::kvq_arc_state arc;
    arc.update(3, 0.5f, admit);
}

// --- SC3 gate cells (plans/kvq-arc-sc3/00T-test-gate.md) --------------------
//
// C1 pins the kvq_arc_stats struct, the arc_stats() accessor and the
// kvq_test_arc_stats_accum CPU helper; C2 pins the normative hit-rate formula
// hit_rate = (req_rows - miss_rows) / req_rows. RED at link until leaf 01
// lands the symbols in src/llama-kvq-store.h/.cpp.

// T6: accum arithmetic - two partial stat blocks sum exactly, integer math
static void test_stats_accum_arith() {
    llama_kvq_store::kvq_arc_stats a;
    a.pf_fires = 10; a.pf_rows = 100;
    a.req_rows = 600; a.miss_rows = 360;
    a.admitted = 7; a.denied = 3; a.ghost_bumps = 5;
    llama_kvq_store::kvq_arc_stats b;
    b.pf_fires = 1; b.pf_rows = 11;
    b.req_rows = 400; b.miss_rows = 240;
    b.admitted = 2; b.denied = 9; b.ghost_bumps = 4;
    const llama_kvq_store::kvq_arc_stats s = llama_kvq_store::kvq_test_arc_stats_accum(a, b);
    CHECK(s.pf_fires == 11 && s.pf_rows == 111, "T6 accum: pf fields sum exactly");
    CHECK(s.req_rows == 1000 && s.miss_rows == 600, "T6 accum: req/miss rows sum exactly");
    CHECK(s.admitted == 9 && s.denied == 12, "T6 accum: admission outcomes sum exactly");
    CHECK(s.ghost_bumps == 9, "T6 accum: ghost bumps sum exactly");
}

// T7: the normative hit-rate formula, hand-checked values
// arm A accumulates two partials to req=1000 miss=600 -> 0.4
// arm B is req=8000 miss=2000 -> 0.75; the SC3 multiple is a ratio of rates
static void test_hit_rate_formula() {
    llama_kvq_store::kvq_arc_stats p1;
    p1.req_rows = 600; p1.miss_rows = 360;
    llama_kvq_store::kvq_arc_stats p2;
    p2.req_rows = 400; p2.miss_rows = 240;
    const llama_kvq_store::kvq_arc_stats arm_a = llama_kvq_store::kvq_test_arc_stats_accum(p1, p2);
    const float hr_a = (arm_a.req_rows - arm_a.miss_rows) / (float)arm_a.req_rows;
    CHECK(hr_a > 0.4f - 1e-6f && hr_a < 0.4f + 1e-6f, "T7 hit-rate: (1000-600)/1000 == 0.4");

    llama_kvq_store::kvq_arc_stats arm_b;
    arm_b.req_rows = 8000; arm_b.miss_rows = 2000;
    const float hr_b = (arm_b.req_rows - arm_b.miss_rows) / (float)arm_b.req_rows;
    CHECK(hr_b > 0.75f - 1e-6f && hr_b < 0.75f + 1e-6f, "T7 hit-rate: (8000-2000)/8000 == 0.75");

    llama_kvq_store::kvq_arc_stats off;
    off.req_rows = 1000; off.miss_rows = 800;
    const float hr_off = (off.req_rows - off.miss_rows) / (float)off.req_rows;
    CHECK(hr_off > 0.2f - 1e-6f && hr_off < 0.2f + 1e-6f, "T7 hit-rate: (1000-800)/1000 == 0.2");
    const float multiple = hr_a / hr_off;
    CHECK(multiple > 2.0f - 1e-6f && multiple < 2.0f + 1e-6f, "T7 hit-rate: ratio of rates 0.4/0.2 == 2.0");
}

// T8: the arc_stats() accessor is the C1 surface the summary log line reads;
// the arc-on-only print contract is pinned at the symbol level here (the
// print itself lands in leaf 01 at its chosen site)
static void touch_stats_surface(llama_kvq_store & st) {
    // never executed on this RED build: the declarations alone must exist
    if (getenv("LLAMA_KVQ_GATE_UNREACHABLE") == nullptr) {
        return;
    }
    const llama_kvq_store::kvq_arc_stats & s = st.arc_stats();
    if (s.denied > 0) {
        printf("kvq: arc stats pf=%lld/%lld miss=%lld/%lld adm=%lld/%lld ghost=%lld\n",
               (long long)s.pf_fires, (long long)s.pf_rows,
               (long long)s.miss_rows, (long long)s.req_rows,
               (long long)s.admitted, (long long)s.denied,
               (long long)s.ghost_bumps);
    }
}

// --- PF re-arm gate cells (plans/kvq-pf-rearm/00T-test-gate.md) --------------
//
// C1 pins the LLAMA_KVQ_PF_REARM knob helper (env presence, the
// kvq_test_prefill_window pattern) and the 0->>0 transition helper: the
// re-arm bump fires ONCE per session, only on the 0 -> >0 edge of n_coarse,
// never per publish. RED at compile until leaf 01 lands the symbols in
// src/llama-kvq-store.h/.cpp.

// T9: knob presence - unset -> false, set -> true (presence, not value)
static void test_pf_rearm_knob() {
    unsetenv("LLAMA_KVQ_PF_REARM");
    CHECK(!llama_kvq_store::kvq_test_pf_rearm(), "T9 knob: LLAMA_KVQ_PF_REARM unset -> false");
    setenv("LLAMA_KVQ_PF_REARM", "1", 1);
    CHECK(llama_kvq_store::kvq_test_pf_rearm(), "T9 knob: LLAMA_KVQ_PF_REARM set -> true");
    unsetenv("LLAMA_KVQ_PF_REARM");
}

// T10: transition edge table, hand-checked - the bump fires once per
// session, only on the 0 -> >0 edge; growth and the 0 -> 0 no-op are false
static void test_pf_rearm_transition() {
    CHECK(llama_kvq_store::kvq_test_pf_rearm_transition(0, 8192), "T10 transition: (0, 8192) fires");
    CHECK(!llama_kvq_store::kvq_test_pf_rearm_transition(5, 8192), "T10 transition: (5, 8192) no re-fire");
    CHECK(!llama_kvq_store::kvq_test_pf_rearm_transition(0, 0), "T10 transition: (0, 0) no bump");
    CHECK(!llama_kvq_store::kvq_test_pf_rearm_transition(8192, 16384), "T10 transition: (8192, 16384) growth is not re-arm");
}

// touch: pins the helper surface plus the pf_rearm_on member path (the
// member wiring itself is leaf 01's)
static void touch_pf_rearm(llama_kvq_store & st) {
    // never executed on this RED build: the declarations alone must exist
    if (getenv("LLAMA_KVQ_GATE_UNREACHABLE") == nullptr) {
        return;
    }
    st.pf_rearm_on = llama_kvq_store::kvq_test_pf_rearm();
}

static bool dev_is_kvq_capable() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev != nullptr && ggml_backend_dev_supports_kvq_attn(dev);
}

int main() {
    printf("== kvq arc v1 gate (plans/kvq-followups/04-arc-v1 leaf 01T, CB1/CB2, F3-F5) ==\n");

    test_identity_parity();
    test_victim_ranking_lru();

    // SC3 pure cells (CPU-only, leaf 01 lands the symbols; the cells above
    // keep the file RED until then)
    test_stats_accum_arith();
    test_hit_rate_formula();

    // PF re-arm pure cells (plans/kvq-pf-rearm leaf 00T)
    test_pf_rearm_knob();
    test_pf_rearm_transition();

    printf("negative scope (F5): v1 ships NO cold-path symbols; reviewer greps\n");
    printf("  cold_codes|COLD_CODES|cold_rows|COLD_ROWS|re_prefill in src/ (expect zero hits)\n");
    printf("  allowed env surface: LLAMA_KVQ_ARC only\n");

    if (!dev_is_kvq_capable()) {
        printf("SKIP store cells (T1 env rows on a real store, T2 score-ranked victims, T3 hysteresis, T4 score update): SKIPPED-no-kvq-device\n");
        printf("== %d checks, %d failures ==\n", g_checks, g_fails);
        return g_fails == 0 ? 0 : 1;
    }

    // a kvq-capable host: leaf 02 wires the real tiny-geometry store cells
    // (LLAMA_KVQ_TEST_GEOM) behind this probe; the touch_arc_surface link
    // above is the RED proof until then
    llama_kvq_store * st = nullptr;
    if (st != nullptr) {
        touch_arc_surface(*st);
        touch_stats_surface(*st);
        touch_pf_rearm(*st);
    }
    printf("store cells land with leaf 02/03; the arc symbol surface above is the RED proof\n");

    printf("== %d checks, %d failures ==\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
