#pragma once

// Adapted-from: https://github.com/chenwainuo/qwen4_fast (Apache-2.0, (c) qwen4_fast contributors)
// csrc/metal/sam_lookup.hpp + csrc/engine.cu Wave 24C suffix graft/bypass spans.
// sam_lookup.hpp is itself adapted from DankAttn SamLookup (MIT). Algorithm reimplemented
// for this fork (qwen4_fast is not llama.cpp-based): collision-free suffix automaton relay
// ahead of built-in MTP, gated OFF by default: --spec-sam / LLAMA_SPEC_SAM=0/1.

// Suffix-automaton (SAM) exact draft lookup relay.
//
// Each slot maintains an isolated suffix automaton over its own committed token stream
// (prompt + generated so far): O(1) amortized extend per token, and a longest-suffix-match
// query over (hist ++ id_last) that finds the EXACT longest suffix (>= min_match, default 3)
// occurring earlier in the stream - no n-gram hash collisions, unlike the fixed-4 relay in
// speculative-hybrid-ngram.h (#44). Freshest-occurrence tracking (endpos/prev_endpos) means
// drafts always pull the latest verbatim continuation. Two-slot endpos tracking is exact
// here: the only invalid occurrence end is the stream tail itself (ep == n_hist).
//
// Wave 24C graft/bypass spans, adapted to the #44 relay + AIMD interplay:
//   - match len in [graft_min, bypass_min) (defaults 4..11): graft hit - proposal span capped
//     at graft_k_max (7 -> verify batch T=8 MMVQ sweet spot).
//   - match len >= bypass_min (default 12): bypass hit - AIMD-width span (k_start 7 -> +8 ->
//     k_max 31, T up to 32) pulled verbatim from history.
//   - match len < graft_min: miss.
// Hit rounds skip the neural drafter GPU pass and verify with point-mass verify (empty
// result_q): hits are exact continuations, so the target verifies every token with exact
// rejection sampling / greedy argmax - same correctness argument as #44.
// Full-accept rounds step AIMD up (+k_step) and confirm hot mode; poor acceptance (< 50%)
// resets to base width and applies exponential cooldown (cool_base * 2^(fail-1), capped
// COOL_MAX) so non-repeating prose incurs zero drag.

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

struct common_spec_sam_params {
    static constexpr int32_t COOL_MAX = 64;

    bool    enabled     = false;
    int32_t min_match   = 3;  // LLAMA_SPEC_SAM_MIN_MATCH: SAM query floor (>= 2)
    int32_t graft_min   = 4;  // LLAMA_SPEC_SAM_GRAFT_MIN:   min match for a graft hit
    int32_t bypass_min  = 12; // LLAMA_SPEC_SAM_BYPASS_MIN:  min match for a verbatim bypass hit
    int32_t graft_k_max = 7;  // LLAMA_SPEC_SAM_GRAFT_K_MAX: max span on a graft hit (T=8 MMVQ sweet spot)
    int32_t k_start     = 7;  // LLAMA_SPEC_SAM_START:  initial AIMD span width (7 -> T=8)
    int32_t k_step      = 8;  // LLAMA_SPEC_SAM_STEP:   additive increase (+8: 7 -> 15 -> 23 -> 31)
    int32_t k_max       = 31; // LLAMA_SPEC_SAM_MAX:    max AIMD span width (31 -> T=32)
    int32_t cool_base   = 4;  // LLAMA_SPEC_SAM_COOL:   base cooldown rounds after <50% acceptance
    int32_t max_hops    = 64; // LLAMA_SPEC_SAM_HOPS:   max suffix-link descents per query (latency bound)

    static int32_t env_int(const char * name, int32_t def, int32_t lo, int32_t hi) {
        const char * s = std::getenv(name);
        if (s == nullptr || s[0] == '\0') {
            return def;
        }
        char * end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (end == s || *end != '\0') {
            return def;
        }
        return (int32_t) std::max<long>(lo, std::min<long>(hi, v));
    }

    static bool env_bool(const char * name, bool def) {
        const char * s = std::getenv(name);
        if (s == nullptr || s[0] == '\0') {
            return def;
        }
        if (std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0 ||
                std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0 ||
                std::strcmp(s, "no") == 0 || std::strcmp(s, "NO") == 0) {
            return false;
        }
        if (std::strcmp(s, "1") == 0 || std::strcmp(s, "on") == 0 || std::strcmp(s, "ON") == 0 ||
                std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0 ||
                std::strcmp(s, "yes") == 0 || std::strcmp(s, "YES") == 0) {
            return true;
        }
        return std::atoi(s) != 0;
    }

    // Resolve enabled state: explicit CLI (-1 = auto, 0 = off, 1 = on) wins over env; env wins over default.
    static bool resolve_enabled(int32_t cli_setting, bool default_on = false) {
        if (cli_setting >= 0) {
            return cli_setting != 0;
        }
        return env_bool("LLAMA_SPEC_SAM", default_on);
    }

    static int32_t resolve_k_max() {
        return env_int("LLAMA_SPEC_SAM_MAX", 31, 1, 63);
    }

    static common_spec_sam_params from_env(int32_t cli_setting) {
        common_spec_sam_params p;
        p.enabled     = resolve_enabled(cli_setting);
        p.min_match   = env_int("LLAMA_SPEC_SAM_MIN_MATCH",   p.min_match,   2, 8);
        p.graft_min   = env_int("LLAMA_SPEC_SAM_GRAFT_MIN",   p.graft_min,   p.min_match, 32);
        p.bypass_min  = env_int("LLAMA_SPEC_SAM_BYPASS_MIN",  p.bypass_min,  p.graft_min, 63);
        p.graft_k_max = env_int("LLAMA_SPEC_SAM_GRAFT_K_MAX", p.graft_k_max, 1, 32);
        p.k_max       = env_int("LLAMA_SPEC_SAM_MAX",         p.k_max,       1, 63);
        p.k_start     = env_int("LLAMA_SPEC_SAM_START",       p.k_start,     1, p.k_max);
        p.k_step      = env_int("LLAMA_SPEC_SAM_STEP",        p.k_step,      1, 32);
        p.cool_base   = env_int("LLAMA_SPEC_SAM_COOL",        p.cool_base,   0, COOL_MAX);
        p.max_hops    = env_int("LLAMA_SPEC_SAM_HOPS",        p.max_hops,    1, 4096);
        return p;
    }
};

struct common_spec_sam_match {
    int32_t next = -1; // index in hist of the first draft token (-1 = no match)
    int32_t len  = 0;  // exact suffix match length in tokens (0 = none)
};

// Per-slot suffix automaton over the committed token stream. O(1) amortized extend,
// O(descents) longest-suffix query anchored at the stream tail + id_last. Transitions use
// flat small-vector maps: per-state fan-out in token streams is tiny, and insertion order is
// deterministic, so match order is reproducible across builds.
struct common_spec_sam_index {
    struct node {
        int32_t len         = 0;
        int32_t link        = -1;
        uint32_t endpos     = 0; // 1-based end of freshest occurrence (0 = none)
        uint32_t prev_endpos = 0; // 1-based end of previous occurrence (< endpos)
        std::vector<std::pair<int32_t, int32_t>> next; // (token, target) in insertion order
    };

    std::vector<node>   st;
    int32_t             last        = 0;
    int32_t             n           = 0; // indexed prefix length
    int32_t             n_hist_last = 0; // history length at last update (drop => shift => rebuild)
    int32_t             idx_mid     = 0; // O(1) prefix integrity sentinel index
    llama_token         tok_first   = 0;
    llama_token         tok_mid     = 0;
    llama_token         tok_last    = 0;

    void clear() {
        st.clear();
        st.push_back(node{ 0, -1, 0, 0, {} });
        last        = 0;
        n           = 0;
        n_hist_last = 0;
        idx_mid     = 0;
        tok_first   = 0;
        tok_mid     = 0;
        tok_last    = 0;
    }

    common_spec_sam_index() {
        st.push_back(node{ 0, -1, 0, 0, {} });
    }

    int32_t find_trans(int32_t v, int32_t c) const {
        for (const auto & e : st[(size_t) v].next) {
            if (e.first == c) {
                return e.second;
            }
        }
        return -1;
    }

    void set_trans(int32_t v, int32_t c, int32_t to) {
        for (auto & e : st[(size_t) v].next) {
            if (e.first == c) {
                e.second = to;
                return;
            }
        }
        st[(size_t) v].next.emplace_back(c, to);
    }

    // one SAM extend step for token c (classic DAWG construction + freshest endpos propagation)
    void extend(int32_t c) {
        const uint32_t pos = (uint32_t) n + 1u;
        const int32_t cur  = (int32_t) st.size();
        st.push_back(node{ st[(size_t) last].len + 1, 0, pos, 0, {} });

        int32_t p = last;
        while (p != -1 && find_trans(p, c) < 0) {
            set_trans(p, c, cur);
            p = st[(size_t) p].link;
        }
        if (p < 0) {
            st[(size_t) cur].link = 0;
        } else {
            const int32_t q = find_trans(p, c);
            if (st[(size_t) p].len + 1 == st[(size_t) q].len) {
                st[(size_t) cur].link = q;
            } else {
                const int32_t clone = (int32_t) st.size();
                st.push_back(st[(size_t) q]);
                st[(size_t) clone].len = st[(size_t) p].len + 1;
                while (p != -1) {
                    const int32_t t = find_trans(p, c);
                    if (t != q) {
                        break;
                    }
                    set_trans(p, c, clone);
                    p = st[(size_t) p].link;
                }
                st[(size_t) q].link = cur;
                st[(size_t) cur].link = clone;
            }
        }
        // freshest endpos propagation up the suffix link chain
        for (int32_t u = st[(size_t) cur].link; u > 0 && st[(size_t) u].endpos < pos; u = st[(size_t) u].link) {
            st[(size_t) u].prev_endpos = st[(size_t) u].endpos;
            st[(size_t) u].endpos = pos;
        }
        last = cur;
        n++;
    }

    // Incrementally index hist[0, n_hist). Rebuilds cleanly on shrink, context shift, or prefix mutation.
    void update(const llama_token * hist, int32_t n_hist) {
        if (hist == nullptr || n_hist < 0) {
            return;
        }
        if (n_hist < n || n_hist < n_hist_last ||
                (n > 0 && (hist[0] != tok_first || hist[idx_mid] != tok_mid || hist[n - 1] != tok_last))) {
            clear();
        }
        n_hist_last = n_hist;
        for (int32_t i = n; i < n_hist; ++i) {
            extend((int32_t) hist[i]);
        }
        tok_first = n_hist > 0 ? hist[0] : 0;
        idx_mid   = n_hist / 2;
        tok_mid   = n_hist > 0 ? hist[idx_mid] : 0;
        tok_last  = n_hist > 0 ? hist[n_hist - 1] : 0;
    }

    // Longest suffix of (hist[0, n_hist) ++ id_last) that occurs earlier in hist (i.e. with a
    // token following the occurrence). Returns the freshest valid occurrence: next = index in
    // hist of the first draft token. Bounded by max_hops suffix-link descents per phase.
    common_spec_sam_match find(int32_t n_hist, llama_token id_last, int32_t min_match, int32_t max_hops) const {
        common_spec_sam_match best;
        if (n_hist < min_match || (int32_t) st.size() <= 1) {
            return best;
        }
        const int32_t c = (int32_t) id_last;
        const uint32_t hs = (uint32_t) n_hist;

        // the automaton indexes hist itself, so the full-stream suffix starts at (last, n_hist)
        int32_t  v = last;
        int32_t  l = st[(size_t) v].len;
        int32_t  hops = 0;
        while (v > 0 && find_trans(v, c) < 0 && hops < max_hops) {
            v = st[(size_t) v].link;
            l = st[(size_t) v].len;
            hops++;
        }
        const int32_t to = find_trans(v, c);
        if (to < 0) {
            return best;
        }
        v = to;
        l++;

        // keep only occurrences with a continuation token inside hist (ep < n_hist)
        hops = 0;
        while (v > 0 && l >= min_match && hops <= max_hops) {
            const uint32_t ep = st[(size_t) v].endpos < hs ? st[(size_t) v].endpos : st[(size_t) v].prev_endpos;
            if (ep > 0 && ep < hs) {
                best.next = (int32_t) ep; // hist[ep] is the first draft token
                best.len  = l;
                return best;
            }
            v = st[(size_t) v].link;
            l = st[(size_t) v].len;
            hops++;
        }
        return best;
    }
};

// Per-slot SAM index, graft/bypass classification, AIMD + cooldown state, and telemetry.
struct common_spec_sam_state {
    common_spec_sam_index index;

    int32_t  k_cur     = 0;   // current AIMD span target (0 = start at k_start)
    int32_t  cool      = 0;   // remaining cooldown rounds before next lookup attempt
    int32_t  n_fail    = 0;   // consecutive poor (<50% accept) spans
    bool     hot       = false; // true after a full-accept SAM round
    bool     bypass_round = false; // last propose() hit was a >= bypass_min verbatim bypass
    int32_t  active_n  = 0;   // tokens proposed by SAM relay on the in-flight round (0 = not a SAM round)
    int32_t  last_ep   = -1;  // occurrence start of the in-flight round (for span regen in tests)
    int32_t  last_n_hist = 0; // history length at the in-flight round

    static constexpr int32_t HOT_TTL_INIT = 8;
    int32_t hot_ttl = 0;

    // telemetry
    uint64_t n_lookups = 0;
    uint64_t n_hits    = 0;
    uint64_t n_graft   = 0;
    uint64_t n_bypass  = 0;
    uint64_t n_rounds  = 0;
    uint64_t n_gen     = 0;
    uint64_t n_acc     = 0;
    uint64_t n_full    = 0;
    uint64_t n_poor    = 0;
    uint64_t n_cooled  = 0;
    int32_t  max_k     = 0;

    void reset() {
        index.clear();
        k_cur         = 0;
        cool          = 0;
        n_fail        = 0;
        hot           = false;
        hot_ttl       = 0;
        bypass_round  = false;
        active_n      = 0;
        last_ep       = -1;
        last_n_hist   = 0;
        n_lookups = 0; n_hits = 0; n_graft = 0; n_bypass = 0;
        n_rounds  = 0; n_gen  = 0; n_acc   = 0; n_full    = 0;
        n_poor    = 0; n_cooled = 0; max_k = 0;
    }

    static int32_t base_span(const common_spec_sam_params & cfg, int32_t cap, int32_t rs_cap) {
        int32_t s = std::min(cfg.k_start, cap);
        if (rs_cap > 0) {
            s = std::min(s, rs_cap);
        }
        return std::max<int32_t>(1, s);
    }

    // Attempt to propose a SAM relay span for this slot.
    // Returns empty vector on miss/cooldown (caller falls through to the hybrid relay / neural drafter).
    std::vector<llama_token> propose(
            const common_spec_sam_params & cfg,
            const llama_token * hist, int32_t n_hist, llama_token id_last,
            int32_t cap, int32_t rs_cap = -1) {
        std::vector<llama_token> span;
        active_n      = 0;
        bypass_round  = false;
        last_ep       = -1;
        last_n_hist   = n_hist;

        int32_t eff_cap = std::min(cap, cfg.k_max);
        if (rs_cap > 0) {
            eff_cap = std::min(eff_cap, rs_cap);
        }
        if (!cfg.enabled || eff_cap <= 0 || hist == nullptr || n_hist < cfg.min_match) {
            return span;
        }

        // keep the automaton current even during cooldown so the first round after cooldown is O(1)
        index.update(hist, n_hist);

        if (cool > 0) {
            cool--;
            n_cooled++;
            return span;
        }

        n_lookups++;
        const auto m = index.find(n_hist, id_last, cfg.min_match, cfg.max_hops);
        if (m.next < 0 || m.len < cfg.graft_min) {
            k_cur = 0;
            // miss: decay hot mode
            if (hot && hot_ttl > 0) {
                hot_ttl--;
            }
            if (hot && hot_ttl <= 0) {
                hot = false;
            }
            return span;
        }

        n_hits++;
        bypass_round = m.len >= cfg.bypass_min;
        if (bypass_round) {
            n_bypass++;
        } else {
            n_graft++;
        }

        const int32_t k0 = base_span(cfg, eff_cap, rs_cap);
        int32_t k = k_cur > 0 ? std::min(eff_cap, std::max(k0, k_cur)) : k0;
        if (!bypass_round) {
            k = std::min(k, std::max<int32_t>(1, cfg.graft_k_max)); // graft hits stay in the T=8 sweet spot
        }
        const int32_t avail = n_hist - m.next; // verified continuation inside the indexed stream
        k = std::min(k, avail);
        if (k <= 0) {
            return span;
        }
        last_ep = m.next;
        span.reserve((size_t) k);
        for (int32_t i = 0; i < k; ++i) {
            span.push_back(hist[m.next + i]);
        }
        return span;
    }

    void on_draft(int32_t n) {
        active_n = n;
        if (n > 0) {
            n_rounds++;
            n_gen += (uint64_t) n;
            if (n > max_k) {
                max_k = n;
            }
        }
    }

    // Feedback after target verification of a SAM relay round.
    void on_accept(const common_spec_sam_params & cfg, int32_t n_accepted, int32_t n_drafted = -1) {
        const int32_t n_prop = active_n;
        active_n = 0;
        if (n_prop <= 0) {
            return;
        }
        const int32_t n   = (n_drafted > 0 && n_drafted < n_prop) ? n_drafted : n_prop;
        const int32_t acc = std::max<int32_t>(0, std::min(n_accepted, n));
        n_acc += (uint64_t) acc;

        if (acc >= n) {
            n_full++;
            n_fail = 0;
            hot     = true;
            hot_ttl = HOT_TTL_INIT;
            k_cur   = std::min(cfg.k_max, std::max(cfg.k_start, n) + cfg.k_step);
            return;
        }

        k_cur = 0;
        if (acc * 2 < n) {
            n_poor++;
            hot     = false;
            hot_ttl = 0;
            if (cfg.cool_base > 0) {
                n_fail = std::min(n_fail + 1, 8);
                cool   = std::min(common_spec_sam_params::COOL_MAX, cfg.cool_base << (n_fail - 1));
            }
        } else if (hot) {
            if (hot_ttl > 0) {
                hot_ttl--;
            }
            if (hot_ttl <= 0) {
                hot = false;
            }
        }
    }
};
