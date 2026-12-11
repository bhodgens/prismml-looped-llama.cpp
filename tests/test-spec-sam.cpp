#undef NDEBUG

#include "common.h"
#include "speculative.h"
#include "speculative-sam.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// Adapted-from: https://github.com/chenwainuo/qwen4_fast (Apache-2.0; sam_lookup.hpp upstream
// DankAttn SamLookup, MIT). SAM index correctness vs brute force, Wave 24C graft/bypass spans,
// per-slot isolation, AIMD/cooldown, env gating, and large-stream latency.

typedef std::vector<llama_token> toks;

static void test_set_env(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

// Brute-force reference: longest suffix of (hist ++ id_last) occurring earlier in hist with a
// continuation token inside hist; freshest occurrence wins. next = index of first draft token.
static common_spec_sam_match ref_find(const toks & hist, llama_token id_last, int32_t min_match) {
    common_spec_sam_match best;
    const int32_t n = (int32_t) hist.size();
    for (int32_t len = n; len >= min_match; --len) {
        int32_t freshest = -1;
        for (int32_t i = 0; i + len < n; ++i) {
            bool ok = true;
            for (int32_t k = 0; ok && k + 1 < len; ++k) {
                if (hist[i + k] != hist[n - (len - 1) + k]) {
                    ok = false;
                }
            }
            if (ok && hist[i + len - 1] == id_last) {
                freshest = i + len;
            }
        }
        if (freshest >= 0) {
            best.next = freshest;
            best.len  = len;
            return best;
        }
    }
    return best;
}

static void test_index_correctness_and_edge_cases(void) {
    common_spec_sam_index idx;

    // tiny stream: no match possible below min_match
    {
        toks h = { 7, 9 };
        idx.update(h.data(), (int32_t) h.size());
        assert(idx.find((int32_t) h.size(), 9, 3, 64).next < 0);
    }

    std::mt19937 rng(5150);
    for (int it = 0; it < 800; ++it) {
        const int n = 3 + (int) (rng() % 120);
        toks h((size_t) n);
        for (auto & t : h) {
            t = (llama_token) (rng() % 24); // small vocab => repeated substrings
        }
        idx.update(h.data(), n);
        const llama_token id_last = (llama_token) (rng() % 30);
        const auto got = idx.find(n, id_last, 3, 64);
        const auto ref = ref_find(h, id_last, 3);
        assert(got.len == ref.len);
        if (ref.len > 0) {
            assert(got.next > 0 && got.next < n);
            assert(h[got.next - 1] == id_last);
            for (int32_t k = 0; k + 1 < got.len; ++k) {
                assert(h[got.next - got.len + k] == h[n - (got.len - 1) + k]);
            }
            assert(got.next == ref.next); // freshest occurrence is unique per length
        } else {
            assert(got.next < 0);
        }
    }

    // determinism: identical stream => identical match order/positions
    {
        toks h;
        for (int i = 0; i < 2000; ++i) {
            h.push_back((llama_token) ((i * 7 + (i % 13)) % 29));
        }
        common_spec_sam_index a, b;
        a.update(h.data(), (int32_t) h.size());
        b.update(h.data(), (int32_t) h.size());
        for (llama_token t = 0; t < 32; ++t) {
            const auto ma = a.find((int32_t) h.size(), t, 3, 64);
            const auto mb = b.find((int32_t) h.size(), t, 3, 64);
            assert(ma.next == mb.next && ma.len == mb.len);
        }
    }

    // incremental == bulk
    {
        std::mt19937 r2(99);
        toks h;
        common_spec_sam_index inc, bulk;
        for (int i = 0; i < 500; ++i) {
            h.push_back((llama_token) (r2() % 17));
            inc.update(h.data(), (int32_t) h.size());
        }
        bulk.update(h.data(), (int32_t) h.size());
        assert(inc.st.size() == bulk.st.size());
        assert(inc.n == bulk.n);
        for (llama_token t = 0; t < 17; ++t) {
            const auto ma = inc.find((int32_t) h.size(), t, 3, 64);
            const auto mb = bulk.find((int32_t) h.size(), t, 3, 64);
            assert(ma.next == mb.next && ma.len == mb.len);
        }
    }

    // prefix mutation / shrink (context shift) forces clean rebuild
    {
        toks h1;
        for (int i = 0; i < 100; ++i) {
            h1.push_back((llama_token) (i % 11));
        }
        idx.update(h1.data(), (int32_t) h1.size());
        toks h2 = h1;
        h2[50] = 1000;
        idx.update(h2.data(), (int32_t) h2.size());
        const auto ref = ref_find(h2, h2.back(), 3);
        const auto got = idx.find((int32_t) h2.size(), h2.back(), 3, 64);
        assert(got.len == ref.len && got.next == ref.next);

        toks h3 = h2;
        h3.erase(h3.begin(), h3.begin() + 10);
        idx.update(h3.data(), (int32_t) h3.size());
        const auto ref3 = ref_find(h3, 1000, 3);
        const auto got3 = idx.find((int32_t) h3.size(), 1000, 3, 64);
        assert(got3.len == ref3.len && got3.next == ref3.next);
    }

    // repeated block: freshest valid occurrence is picked
    {
        toks h = { 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5 };
        idx.update(h.data(), (int32_t) h.size());
        const auto m = idx.find((int32_t) h.size(), 6, 3, 64);
        // suffix 1,2,3,4,5,6: only earlier occurrence is hist[0..5], next = 6 (hist[6] = 1)
        assert(m.len == 6);
        assert(m.next == 6 && h[m.next] == 1);
    }

    printf("  test_index_correctness_and_edge_cases OK\n");
}

static void test_graft_bypass_spans(void) {
    common_spec_sam_params cfg;
    cfg.enabled = true; // defaults: min_match 3, graft 4..11, bypass >= 12, graft_k_max 7

    // bypass: >= 12-gram exact match -> verbatim continuation, k_start span
    {
        common_spec_sam_state s;
        toks h;
        for (int i = 0; i < 30; ++i) {
            h.push_back((llama_token) (100 + (i % 23)));
        }
        const toks block(h.begin() + 4, h.begin() + 20); // 16 tokens: 104..119
        h.insert(h.end(), block.begin(), block.end());
        const llama_token id_last = h[20]; // token following the first copy: 120
        auto span = s.propose(cfg, h.data(), (int32_t) h.size(), id_last, 31);
        assert(s.bypass_round);
        assert(s.n_bypass == 1 && s.n_graft == 0);
        assert(s.last_ep == 21 && s.index.find((int32_t) h.size(), id_last, 3, 64).len == 17);
        assert((int32_t) span.size() == cfg.k_start);
        for (size_t i = 0; i < span.size(); ++i) {
            assert(span[i] == h[(size_t) s.last_ep + i]); // exact continuation
        }
        assert(span[0] == 121);
    }

    // graft: 6-gram match -> capped at graft_k_max, continuation bounded by history tail
    {
        common_spec_sam_state s;
        toks h = { 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 5, 6, 7, 8, 9 };
        auto span = s.propose(cfg, h.data(), (int32_t) h.size(), 10, 31);
        assert(!s.bypass_round);
        assert(s.n_graft == 1 && s.n_bypass == 0);
        assert(s.last_ep == 6);
        assert((int32_t) span.size() == cfg.graft_k_max);
        assert(span[0] == 11 && span[4] == 15);
    }

    // match below graft_min (no suffix of len >= 4): miss
    {
        common_spec_sam_state s;
        toks h = { 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3 };
        auto span = s.propose(cfg, h.data(), (int32_t) h.size(), 99, 31);
        assert(span.empty());
        assert(s.n_hits == 0);
    }

    // continuation is capped by remaining history
    {
        common_spec_sam_state s;
        toks h = { 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5 };
        auto span = s.propose(cfg, h.data(), (int32_t) h.size(), 6, 31);
        assert(!span.empty());
        assert((int32_t) span.size() <= (int32_t) h.size() - s.last_ep);
        for (size_t i = 0; i < span.size(); ++i) {
            assert(span[i] == h[(size_t) s.last_ep + i]);
        }
    }

    printf("  test_graft_bypass_spans OK\n");
}

static void test_aimd_and_cooldown(void) {
    common_spec_sam_params cfg;
    cfg.enabled = true;

    common_spec_sam_state s;
    toks h;
    for (int i = 0; i < 40; ++i) {
        h.push_back((llama_token) (200 + (i % 31)));
    }
    const toks block(h.begin() + 2, h.begin() + 38); // 36-token duplicate -> bypass hits
    h.insert(h.end(), block.begin(), block.end());
    const llama_token id_last = h[38];

    auto span = s.propose(cfg, h.data(), (int32_t) h.size(), id_last, 31);
    assert(!span.empty() && s.bypass_round);
    assert((int32_t) span.size() == cfg.k_start);
    s.on_draft((int32_t) span.size());
    assert(s.n_rounds == 1 && s.active_n == cfg.k_start);

    // full accept => hot + AIMD step-up
    s.on_accept(cfg, (int32_t) span.size());
    assert(s.hot && s.k_cur == cfg.k_start + cfg.k_step);
    assert(s.n_full == 1 && s.active_n == 0);

    // stepped-up width on the next hit
    auto span2 = s.propose(cfg, h.data(), (int32_t) h.size(), id_last, 31);
    assert((int32_t) span2.size() == cfg.k_start + cfg.k_step);
    s.on_draft((int32_t) span2.size());

    // poor accept (< 50%) => reset width, drop hot, exponential cooldown
    s.on_accept(cfg, 1);
    assert(s.n_poor == 1 && s.cool == cfg.cool_base && !s.hot && s.k_cur == 0);

    // cooldown rounds skip lookups but keep the automaton current
    const int32_t cool0 = s.cool;
    for (int32_t c = 0; c < cool0; ++c) {
        auto miss = s.propose(cfg, h.data(), (int32_t) h.size(), id_last, 31);
        assert(miss.empty());
        assert(s.n_cooled == (uint64_t) (c + 1));
        assert(s.n_lookups == 2); // no lookups during cooldown
    }

    // after cooldown: hit again at base width (k_start <= graft cap path irrelevant: bypass)
    auto span3 = s.propose(cfg, h.data(), (int32_t) h.size(), id_last, 31);
    assert(!span3.empty() && (int32_t) span3.size() == cfg.k_start);

    // decent partial (>= 50%): no cooldown, width reset
    s.on_draft((int32_t) span3.size());
    s.on_accept(cfg, (int32_t) span3.size() - 1);
    assert(s.cool == 0 && s.k_cur == 0 && s.n_poor == 1);

    printf("  test_aimd_and_cooldown OK\n");
}

static void test_per_slot_isolation(void) {
    common_spec_sam_params cfg;
    cfg.enabled = true;

    common_spec_sam_state a, b;
    toks ha = { 11, 12, 13, 14, 15, 16, 17, 18, 11, 12, 13, 14, 15 };
    toks hb = { 21, 22, 23, 24, 25, 26, 27, 28, 21, 22, 23, 24, 25 };

    auto sa = a.propose(cfg, ha.data(), (int32_t) ha.size(), 16, 31);
    auto sb = b.propose(cfg, hb.data(), (int32_t) hb.size(), 16, 31);
    assert(!sa.empty() && sa[0] == 17);
    assert(sb.empty()); // slot a's context never leaks into b's automaton

    auto sb2 = b.propose(cfg, hb.data(), (int32_t) hb.size(), 26, 31);
    assert(!sb2.empty() && sb2[0] == 27);

    printf("  test_per_slot_isolation OK\n");
}

static void test_reset_and_state(void) {
    common_spec_sam_params cfg;
    cfg.enabled = true;
    common_spec_sam_state s;
    toks h = { 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5 };
    auto span = s.propose(cfg, h.data(), (int32_t) h.size(), 6, 31);
    assert(!span.empty());
    s.on_draft((int32_t) span.size());
    s.on_accept(cfg, (int32_t) span.size());
    s.reset();
    assert(s.n_lookups == 0 && s.n_hits == 0 && s.active_n == 0 && s.k_cur == 0 && !s.hot);
    assert(s.index.st.size() == 1 && s.index.n == 0);
    printf("  test_reset_and_state OK\n");
}

static void test_env_gating(void) {
    test_set_env("LLAMA_SPEC_SAM", nullptr);
    test_set_env("LLAMA_SPEC_SAM_MAX", nullptr);
    test_set_env("LLAMA_SPEC_SAM_GRAFT_MIN", nullptr);
    test_set_env("LLAMA_SPEC_SAM_BYPASS_MIN", nullptr);

    // default off: auto (-1) with no env = disabled
    assert(common_spec_sam_params::resolve_enabled(-1) == false);
    assert(common_spec_sam_params::resolve_enabled(0) == false);
    assert(common_spec_sam_params::resolve_enabled(1) == true);

    // env opt-in wins over auto, CLI wins over env
    test_set_env("LLAMA_SPEC_SAM", "1");
    assert(common_spec_sam_params::resolve_enabled(-1) == true);
    assert(common_spec_sam_params::resolve_enabled(0) == false);
    test_set_env("LLAMA_SPEC_SAM", "0");
    assert(common_spec_sam_params::resolve_enabled(-1) == false);
    assert(common_spec_sam_params::resolve_enabled(1) == true);
    test_set_env("LLAMA_SPEC_SAM", nullptr);

    // env-tuned parameters
    test_set_env("LLAMA_SPEC_SAM_MAX", "15");
    test_set_env("LLAMA_SPEC_SAM_GRAFT_MIN", "6");
    test_set_env("LLAMA_SPEC_SAM_BYPASS_MIN", "20");
    auto cfg = common_spec_sam_params::from_env(1);
    assert(cfg.enabled && cfg.k_max == 15 && cfg.k_start <= 15 && cfg.graft_min == 6 && cfg.bypass_min == 20);
    test_set_env("LLAMA_SPEC_SAM_MAX", nullptr);
    test_set_env("LLAMA_SPEC_SAM_GRAFT_MIN", nullptr);
    test_set_env("LLAMA_SPEC_SAM_BYPASS_MIN", nullptr);

    // disabled config never proposes; gated-off global setting never engages
    common_spec_sam_state s;
    common_spec_sam_params off;
    off.enabled = false;
    toks h = { 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5 };
    assert(s.propose(off, h.data(), (int32_t) h.size(), 7, 31).empty());

    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    common_speculative_set_sam_setting(0);
    assert(!common_speculative_sam_enabled(&sp));
    common_speculative_set_sam_setting(-1);
    assert(!common_speculative_sam_enabled(&sp)); // default off with no env
    test_set_env("LLAMA_SPEC_SAM", "1");
    assert(common_speculative_sam_enabled(&sp));
    test_set_env("LLAMA_SPEC_SAM", nullptr);
    common_speculative_set_sam_setting(1);
    assert(common_speculative_sam_enabled(&sp));
    // no compatible neural drafter -> off
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    assert(!common_speculative_sam_enabled(&sp));
    // synthetic acceptance disables the relay
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sp.synth_rates = { 0.8, 0.6 };
    assert(!common_speculative_sam_enabled(&sp));
    sp.synth_rates.clear();
    common_speculative_set_sam_setting(-1);
    assert(!common_speculative_sam_enabled(&sp));

    printf("  test_env_gating OK\n");
}

static void test_scaling_and_latency(void) {
    common_spec_sam_index idx;
    std::mt19937_64 rng(31337);
    toks h;
    h.reserve(200000);
    const int32_t N = 200000;
    for (int32_t i = 0; i < N; ++i) {
        if (i > 1000 && (i % 97) < 30) {
            h.push_back(h[(size_t) (rng() % (size_t) i)]);
        } else {
            h.push_back((llama_token) rng());
        }
        if (i < N - 16) {
            idx.update(h.data(), (int32_t) h.size());
        }
    }
    // deterministic 16-token tail repeat: last 16 tokens = a copy of h[5000..5016),
    // anchored at id_last = h[5016] (which has a continuation token at 5017)
    const int32_t anchor = 5000;
    for (int32_t k = 0; k < 16; ++k) {
        h[(size_t) (N - 16 + k)] = h[(size_t) (anchor + k)];
        idx.update(h.data(), (int32_t) (N - 16 + k + 1));
    }
    const llama_token id_last = h[(size_t) (anchor + 16)];
    assert(idx.n == N);

    {
        const auto m = idx.find(N, id_last, 3, 64);
        assert(m.len == 17);
        assert(m.next == anchor + 17);
        assert(h[m.next] == h[(size_t) (anchor + 17)]);
    }

    const auto t0 = std::chrono::high_resolution_clock::now();
    int hits = 0;
    for (int q = 0; q < 2000; ++q) {
        const auto m = idx.find(N, id_last, 3, 64);
        if (m.len >= 3) {
            hits++;
            assert(m.next > 0 && m.next < N);
            assert(h[m.next - 1] == id_last);
        }
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double us_per_query = std::chrono::duration<double, std::micro>(t1 - t0).count() / 2000.0;
    printf("  200K stream: %d/2000 anchored hits, %.2f us/query\n", hits, us_per_query);
    assert(hits > 0);
    assert(us_per_query < 1000.0); // bounded hop count => worst case well under a ms
    printf("  test_scaling_and_latency OK\n");
}

int main(void) {
    printf("test-spec-sam: running...\n");
    test_index_correctness_and_edge_cases();
    test_graft_bypass_spans();
    test_aimd_and_cooldown();
    test_per_slot_isolation();
    test_reset_and_state();
    test_env_gating();
    test_scaling_and_latency();
    printf("test-spec-sam: ALL TESTS PASSED\n");
    return 0;
}
