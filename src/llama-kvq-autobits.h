#pragma once

// kvq adaptive bits Level 3 (issue #83): --kvq-bits auto, the quality-at-budget
// closed loop. The controller moves the per-chunk fit bits (the avg_bits the
// publish fit passes to llama_kvq_fit_bits) between a floor (2bK/1bV) and the
// cap the store allocated at construction, driven by proxies computed from
// quantities the store/context already see - no runtime f16 reference exists,
// so true KLD is unmeasurable online and the proxy set is:
//   (a) per-chunk frob: relative roundtrip error of one sampled row per fit
//       unit (kvq_test_fit_unit probe, auto mode only),
//   (b) output top-1 margin trend: EWMA over the last output row of each
//       decode (llama_context::decode, auto mode only),
//   (c) selection-confidence gap: mean relative top1-vs-runner-up score gap
//       of the prefetch readback (live only when the readback carries scores).
// Raise on frob high OR margin EWMA below the low bar OR gap EWMA below the
// flat bar (codes cannot discriminate); lower toward the floor on sustained
// margin headroom. Every move is edge-triggered with a hold period, so the
// schedule is a pure function of the observation sequence (determinism
// contract, issue #83 requirement 2).
//
// The policy itself is pure state arithmetic here, static inline: the store,
// the CPU cells and the e2e cell compile the SAME code (no drift), the
// kvq_test_* pattern of llama-kvq-store.h. Thresholds are placeholders until
// the C5b band re-arm recalibrates them against an auto config (owner gate):
// an ungated quality knob is an unmeasured guess. The three bars are tunable
// via LLAMA_KVQ_AUTO_FROB_HI / _MARGIN_LO / _MARGIN_HI without recompiling.

#include "llama-kvq-params.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

// auto-mode cap defaults when the explicit --kvq-bits-k/-v are not given:
// one step of headroom per axis over the floor. The device codes are sized at
// the cap, so auto mode trades a bounded allocation (4bK + 2bV at D=128 is
// 2x the floor payload) for the ability to move.
static constexpr int32_t LLAMA_KVQ_AUTO_CAP_K_DEF = 4;
static constexpr int32_t LLAMA_KVQ_AUTO_CAP_V_DEF = 2;

struct llama_kvq_auto_cfg {
    int32_t base_k = 2, base_v = 1;   // start == floor (2bK/1bV, plans/kvq C2)
    int32_t floor_k = 2, floor_v = 1; // never below
    int32_t cap_k   = 4, cap_v   = 2; // the allocation the store was built with
    float   frob_hi   = 0.10f;        // raise: chunk frob rel above
    float   margin_lo = 4.0f;         // raise: margin EWMA below
    float   gap_lo    = 0.01f;        // raise: selection-gap EWMA below
    float   margin_hi = 12.0f;        // lower: margin EWMA above (the C5b bar)
    float   ewma_a    = 0.25f;        // trend smoothing of margin/gap
    int32_t hold      = 8;            // publish events a move stays in force
    int32_t sustain   = 8;            // consecutive headroom obs before a lower
};

struct llama_kvq_auto_state {
    int32_t k = 0, v = 0;      // current fit bits (start = base)
    float   margin = 0.0f;     // EWMA of the decode margin proxy
    float   gap    = 0.0f;     // EWMA of the selection-confidence gap proxy
    bool    margin_seen = false; // any decode observation yet
    bool    gap_seen    = false; // any live gap readback yet
    int32_t cool = 0;          // publish events left before the next move
    int32_t head = 0;          // consecutive headroom observations
    int64_t raises = 0;        // counters for the teardown stats line
    int64_t lowers = 0;
    int64_t holds  = 0;
};

enum llama_kvq_auto_trig {
    LLAMA_KVQ_AUTO_HOLD = 0,
    LLAMA_KVQ_AUTO_RAISE_FROB = 1,
    LLAMA_KVQ_AUTO_RAISE_MARGIN = 2,
    LLAMA_KVQ_AUTO_RAISE_GAP = 3,
    LLAMA_KVQ_AUTO_LOWER_HEADROOM = 4,
};

struct llama_kvq_auto_dec {
    int32_t k = 0, v = 0;
    llama_kvq_auto_trig trig = LLAMA_KVQ_AUTO_HOLD;
};

// thresholds from the env, read once at enable (deterministic per run)
inline llama_kvq_auto_cfg llama_kvq_auto_cfg_from_env(const llama_kvq_params & p) {
    llama_kvq_auto_cfg c;
    if (p.auto_bits) {
        // the explicit --kvq-bits-k/-v are the CAP in auto mode; 0 (the auto
        // sentinel from --kvq-bits auto alone) keeps the per-axis defaults
        if (p.bits_k >= 1 && p.bits_k <= 8) {
            c.cap_k = p.bits_k;
        }
        if (p.bits_v >= 1 && p.bits_v <= 8) {
            c.cap_v = p.bits_v;
        }
    }
    if (const char * e = getenv("LLAMA_KVQ_AUTO_FROB_HI")) {
        c.frob_hi = (float) atof(e);
    }
    if (const char * e = getenv("LLAMA_KVQ_AUTO_MARGIN_LO")) {
        c.margin_lo = (float) atof(e);
    }
    if (const char * e = getenv("LLAMA_KVQ_AUTO_MARGIN_HI")) {
        c.margin_hi = (float) atof(e);
    }
    return c;
}

// one publish event: observe (frob_rel, margin, gap) and decide the bits of
// the subsequent chunks. margin/gap pass NaN or live=false when not seen.
// Pure: same sequence in, same schedule out.
inline llama_kvq_auto_dec llama_kvq_auto_decide(const llama_kvq_auto_cfg & c,
        llama_kvq_auto_state & st, double frob, double margin, double gap,
        bool margin_live, bool gap_live) {
    llama_kvq_auto_dec d;
    d.k = st.k;
    d.v = st.v;

    if (margin_live && std::isfinite(margin)) {
        st.margin = st.margin_seen ? (1 - c.ewma_a)*st.margin + c.ewma_a*(float) margin
                                   : (float) margin;
        st.margin_seen = true;
    }
    if (gap_live && std::isfinite(gap)) {
        st.gap = st.gap_seen ? (1 - c.ewma_a)*st.gap + c.ewma_a*(float) gap
                             : (float) gap;
        st.gap_seen = true;
    }

    // hold period: an edge-triggered controller never moves twice in a row
    if (st.cool > 0) {
        st.cool--;
        st.head = 0;
        st.holds++;
        d.trig = LLAMA_KVQ_AUTO_HOLD;
        return d;
    }

    // raise: frob high, or the margin trend collapsed, or the codes stopped
    // discriminating (flat selection gaps). K climbs first (the K2V1 floor
    // spends its budget on K), then V, each clamped at the cap.
    const bool frob_bad  = std::isfinite(frob) && frob > (double) c.frob_hi;
    const bool marg_bad  = st.margin_seen && st.margin < c.margin_lo;
    const bool gap_bad   = st.gap_seen && st.gap < c.gap_lo;
    if (frob_bad || marg_bad || gap_bad) {
        st.head = 0;
        if (d.k < c.cap_k) {
            d.k++;
        } else if (d.v < c.cap_v) {
            d.v++;
        } else {
            // at cap: nothing to spend, count the hold, keep the trigger honest
            st.cool = c.hold - 1;
            st.holds++;
            d.trig = LLAMA_KVQ_AUTO_HOLD;
            return d;
        }
        st.cool = c.hold - 1;
        st.raises++;
        d.trig = frob_bad ? LLAMA_KVQ_AUTO_RAISE_FROB
               : marg_bad ? LLAMA_KVQ_AUTO_RAISE_MARGIN
                          : LLAMA_KVQ_AUTO_RAISE_GAP;
        st.k = d.k;
        st.v = d.v;
        return d;
    }

    // lower: sustained margin headroom, V down first, clamped at the floor
    if (st.margin_seen && st.margin > c.margin_hi) {
        st.head++;
        if (st.head >= c.sustain && (d.v > c.floor_v || d.k > c.floor_k)) {
            st.head = 0;
            st.cool = c.hold - 1;
            st.lowers++;
            if (d.v > c.floor_v) {
                d.v--;
            } else {
                d.k--;
            }
            d.trig = LLAMA_KVQ_AUTO_LOWER_HEADROOM;
            st.k = d.k;
            st.v = d.v;
            return d;
        }
    } else {
        st.head = 0;
    }

    st.holds++;
    d.trig = LLAMA_KVQ_AUTO_HOLD;
    return d;
}

// the one-line decision log, identical text from the store and the CPU cell
inline int llama_kvq_auto_format(char * buf, size_t n, const llama_kvq_auto_dec & d,
        const llama_kvq_auto_state & st, double frob, int32_t chunk) {
    static const char * names[] = { "hold", "RAISE:frob", "RAISE:margin", "RAISE:gap", "LOWER:headroom" };
    return snprintf(buf, n,
            "kvq: auto-bits %s chunk %d K=%d V=%d (frob %.4f margin %.2f gap %.4f raises %lld lowers %lld)",
            names[d.trig], chunk, d.k, d.v, frob,
            (double) st.margin, (double) st.gap,
            (long long) st.raises, (long long) st.lowers);
}

// activation marker of an auto session, logged once at enable
inline int llama_kvq_auto_format_on(char * buf, size_t n, const llama_kvq_auto_cfg & c) {
    return snprintf(buf, n,
            "kvq: AUTO BITS ON: base K%d/V%d cap K%d/V%d floor K%d/V%d, "
            "frob_hi %.3f margin_lo %.1f margin_hi %.1f hold %d sustain %d",
            c.base_k, c.base_v, c.cap_k, c.cap_v, c.floor_k, c.floor_v,
            (double) c.frob_hi, (double) c.margin_lo, (double) c.margin_hi,
            c.hold, c.sustain);
}

// the output top-1 margin of one logits row: top1 - top2 (numerically stable
// max scan, no softmax needed for a difference). NaN on a degenerate row.
inline float llama_kvq_auto_margin_row(const float * row, int64_t n) {
    if (n < 2) {
        return NAN;
    }
    float m1 = -FLT_MAX, m2 = -FLT_MAX;
    for (int64_t i = 0; i < n; i++) {
        const float x = row[i];
        if (!std::isfinite(x)) {
            continue;
        }
        if (x > m1) {
            m2 = m1;
            m1 = x;
        } else if (x > m2) {
            m2 = x;
        }
    }
    return m1 > -FLT_MAX && m2 > -FLT_MAX ? m1 - m2 : NAN;
}

// Shannon entropy of the softmax of one logits row, nats. The (b) proxy of
// issue #83: the CA-42 depth signature shows up online as rising entropy.
inline double llama_kvq_auto_entropy_row(const float * row, int64_t n) {
    if (n < 1) {
        return NAN;
    }
    double mx = -DBL_MAX;
    for (int64_t i = 0; i < n; i++) {
        const double x = (double) row[i];
        if (std::isfinite(x) && x > mx) {
            mx = x;
        }
    }
    if (mx == -DBL_MAX) {
        return NAN;
    }
    // softmax in place: H = logZ + sum p*(x_i - mx) / sum, all in the shifted domain
    double sum = 0.0, ent = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double x = (double) row[i] - mx;
        if (!std::isfinite(x)) {
            continue;
        }
        const double p = std::exp(x);
        sum += p;
        ent += p*x;
    }
    if (sum <= 0.0) {
        return NAN;
    }
    return std::log(sum) - ent/sum;
}
