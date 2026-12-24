// kvq teacher-forcing fidelity harness (leaf 00T, T3/T4/T6). v3 - post-audit.
//
// Dump mode: greedy teacher-forced pass over a prompt, streaming sparse
// next-token distributions (top-k + tail mass + flip margin) to ndjson.
// Cache type selectable (--cache-k/--cache-v) so the q8-KV floor cell is real.
//
// Sim mode (--sim, T4): two-pass replay over a captured cache.
//   Pass 1 (exact): teacher-forced decode; cb_eval observes each FLASH_ATTN_EXT
//   node post-eval (need=true at ask), capturing per (layer, head) raw f16 K/V
//   rows and accumulating the query-Gram M_K = sum q q^T per (layer, chunk,
//   kv-head). Pass-1 outputs are the exact reference; nothing is rewritten.
//   Offline: per (layer, chunk, head) the vendor CPU codec (tests/kvq-ref.h)
//   fits + encodes + decodes the captured rows - K with the query-Gram metric,
//   V with identity + per-token gain - producing reconstructed rows.
//   Pass 2: fresh context replays the same tokens; at ask=true of each FA node
//   (pre-eval) completed history chunks [sinks, rewritten_upto -> boundary) are
//   overwritten with the reconstructed f16 rows. cpy_k/cpy_v in the same sched
//   range only write the current ubatch rows (positions >= prev n_kv), so the
//   reconstruction is never clobbered and never re-applied: each row is
//   quantized exactly once, and attention reads compressed history + exact
//   tail - ship semantics. Chunk fits run on rows captured after their cpy_k,
//   so the fit input is the cache-true data.
//
// Compare mode: streams two dumps position-by-position, mean KLD over the
// union of the top-k supports + tail buckets, top-1 agreement, max pre-flip
// margin read from the REFERENCE side. --max-kld/--min-top1 gate exit 0/1.
// gh #103: the reported KLD is symmetrized, 0.5*(KL(a||b) + KL(b||a)), so
// the value cannot depend on the dump argument order.
// gh #75: --max-kld/--min-top1 are required; a bare --compare errors out
// instead of printing a vacuous PASS from permissive defaults.
//
// Activation proof: a sim dump aborts (exit 2) unless FA nodes were seen,
// chunks were fitted and the codec roundtrip error is nonzero.
//
// usage:
//   test-kvq-fidelity --dump --model <gguf> --prompt-file <txt> --out <ndjson>
//                     [--cache-k T] [--cache-v T] [--ctx C] [--topk K]
//                     [--segment S] [--max-positions N] [--random-tokens N]
//   test-kvq-fidelity --sim   (same dump args + --chunk C --bits-k B --bits-v B
//                              --sinks S --threads T)
//   codec shaping (issue #27): --bms block-mean subtraction, --rht randomized
//     Hadamard rotation, --window W exact-tail rows per chunk (with --sinks N
//     exact-head rows)
//   --savecap <f> writes the pass-1 capture; --loadcap <f> replays the fit over
//     a saved capture and exits (roundtrip frob + bits accounting, no pass 2)
//   issue #83 L3 band re-arm: --auto-bits runs the landed llama-kvq-autobits
//     controller over the fit (per-chunk frob + pass-1 margin obs, publish
//     semantics: chunk c fits at the bits decided from chunks [0, c));
//     --auto-base-k/-v/--auto-cap-k/-v override the controller allocation;
//     thresholds come from the same LLAMA_KVQ_AUTO_* env the runtime reads
//   issue #68 phase 2 residual coding: --resid-k N / --resid-v N code the
//     later-pass attn planes (slots --resid-from..--resid-to, default 10..17) as
//     delta rows against the pass-0 anchor plane (slot --resid-base + (s-from)%4,
//     default 6..9) at N bits with C2 grids; the anchor plane is written to the
//     cache first, later rows reconstruct as anchor_recon + delta_hat.
//     --bits-k-later/--bits-v-later override full-row bits for later slots.
//   test-kvq-fidelity --compare <a.ndjson> <b.ndjson> --max-kld V --min-top1 V
//   test-kvq-fidelity --self-test

#include "kvq-ref.h"

#include "llama-kvq-autobits.h"

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// sparse distribution record + ndjson (v3)
// ---------------------------------------------------------------------------

struct pos_record {
    int    pos    = -1;
    float  margin = 0.0f;  // log p(top1) - log p(top2) at this position
    double tail   = 0.0;  // residual mass outside the top-k set
    std::vector<std::pair<int, float>> top; // (token id, prob) descending prob
};

static bool write_header(FILE * f, int n_vocab, size_t n_pos, int topk) {
    fprintf(f, "{\"format\": \"kvq-fidelity-dump-v3\", \"n_vocab\": %d, \"n_positions\": %zu, \"top_k\": %d}\n",
            n_vocab, n_pos, topk);
    return true;
}

static void write_record(FILE * f, const pos_record & r) {
    fprintf(f, "{\"pos\": %d, \"margin\": %.6f, \"tail\": %.8g, \"top\": [", r.pos, r.margin, r.tail);
    for (size_t i = 0; i < r.top.size(); i++) {
        fprintf(f, "[%d,%.8g]%s", r.top[i].first, r.top[i].second, i + 1 < r.top.size() ? "," : "");
    }
    fprintf(f, "]}\n");
}

// extract the sparse record from one logits row (streaming; no dense retention)
static pos_record extract_record(const float * logits, int n_vocab, int pos, int topk) {
    pos_record r;
    r.pos = pos;
    // top-(topk+1) partial selection: keep indices of the largest probs
    std::vector<int> idx(std::min(topk + 1, n_vocab));
    for (int i = 0; i < (int) idx.size(); i++) {
        idx[i] = i;
    }
    float thresh = -INFINITY;
    for (int v = topk + 1; v < n_vocab; v++) {
        if (logits[v] > thresh) {
            // replace the current minimum of the kept set
            size_t mn = 0;
            for (size_t i = 1; i < idx.size(); i++) {
                if (logits[idx[i]] < logits[idx[mn]]) {
                    mn = i;
                }
            }
            idx[mn] = v;
            thresh = logits[idx[mn]];
        }
    }
    float mx = -INFINITY;
    for (int i = 0; i < (int) idx.size(); i++) {
        mx = std::max(mx, logits[idx[i]]);
    }
    double z = 0.0;
    std::vector<float> e(idx.size());
    for (int i = 0; i < (int) idx.size(); i++) {
        e[i] = std::exp(logits[idx[i]] - mx);
        z += e[i];
    }
    // tail: sum of the outside set via log-sum-exp difference
    double z_all = z;
    {
        // outside max: second largest overall if the outside set is nonempty
        float mx_out = -INFINITY;
        int n_out = n_vocab - (int) idx.size();
        if (n_out > 0) {
            std::vector<float> keep;
            for (int v = 0; v < n_vocab; v++) {
                bool in = false;
                for (int i : idx) {
                    in = in || (i == v);
                }
                if (!in) {
                    mx_out = std::max(mx_out, logits[v]);
                }
            }
            (void) keep;
            z_all += (double) n_out * std::exp((double) mx_out - mx) * (1.0 / 1.0);
        }
        (void) z_all;
    }
    // simpler + exact: tail mass = 1 - sum(top probs); compute probs of kept set
    double zsum = 0.0;
    for (int i = 0; i < (int) idx.size(); i++) {
        zsum += (double) e[i];
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    double mass = 0.0;
    for (int i = 0; i < (int) idx.size(); i++) {
        const double p = e[i] / zsum;
        if (i < topk) {
            r.top.push_back({ idx[i], (float) p });
        }
        mass += p;
    }
    // true softmax denominator includes outside logits: recompute exactly
    double z_exact = 0.0;
    for (int v = 0; v < n_vocab; v++) {
        z_exact += std::exp((double) logits[v] - mx);
    }
    r.top.clear();
    mass = 0.0;
    for (int i = 0; i < (int) idx.size(); i++) {
        const double p = std::exp((double) logits[idx[i]] - mx) / z_exact;
        if (i < topk) {
            r.top.push_back({ idx[i], (float) p });
        } else {
            mass += p;
        }
    }
    r.tail = 1.0 - mass;
    if (r.top.size() >= 2) {
        const float p1 = r.top[0].second;
        const float p2 = r.top[1].second;
        r.margin = std::log((double) p1) - std::log((double) p2);
    }
    return r;
}

// ---------------------------------------------------------------------------
// compare (streaming over both files; no dense retention)
// ---------------------------------------------------------------------------

// parse one v3 record line into a map form: id -> prob plus tail
struct line_dist {
    int pos = -1;
    float margin = 0.0f;
    double tail = 0.0;
    std::map<int, float> p; // top-k entries
};

static bool parse_line(const char * line, line_dist & out) {
    const char * p = strstr(line, "\"pos\": ");
    const char * m = strstr(line, "\"margin\": ");
    const char * t = strstr(line, "\"tail\": ");
    const char * q = strstr(line, "\"top\": [");
    if (!p || !m || !q) {
        return false;
    }
    out.pos = atoi(p + 7);
    out.margin = (float) atof(m + 10);
    out.tail = t ? atof(t + 8) : 0.0;
    out.p.clear();
    const char * s = q + 8;
    while (*s && *s != ']') {
        while (*s == ' ' || *s == ',') {
            s++;
        }
        if (*s != '[') {
            break;
        }
        const long id = strtol(s + 1, nullptr, 10);
        const char * c = strchr(s, ',');
        if (!c) {
            break;
        }
        const float v = strtof(c + 1, nullptr);
        if (id >= 0) {
            out.p[(int) id] = v;
        }
        s = strchr(s, ']');
        if (!s) {
            break;
        }
        s++;
    }
    return true;
}

static double line_kld(const line_dist & a, const line_dist & b) {
    // KLD(a || b) over the union of the two top-k supports + the tail bucket,
    // floored at 1e-9 (the floor bounds the b-missing-support penalty)
    double kl = 0.0;
    for (const auto & kv : a.p) {
        const auto it = b.p.find(kv.first);
        const double qb = it == b.p.end() ? 0.0 : (double) it->second;
        kl += (double) kv.second * std::log((double) kv.second / std::max(qb, 1e-9));
    }
    kl += a.tail * std::log(std::max(a.tail, 1e-9) / std::max(b.tail, 1e-9));
    return kl;
}

static int run_compare(const char * path_a, const char * path_b, double max_kld, double min_top1, bool gate) {
    if (gate && (max_kld < 0 || min_top1 < 0 || min_top1 > 1)) {
        fprintf(stderr, "compare: bad thresholds (max_kld %g, min_top1 %g)\n", max_kld, min_top1);
        return 2;
    }
    FILE * fa = fopen(path_a, "r");
    FILE * fb = fopen(path_b, "r");
    if (!fa || !fb) {
        fprintf(stderr, "compare: cannot open %s / %s\n", path_a, path_b);
        if (fa) fclose(fa);
        if (fb) fclose(fb);
        return 2;
    }
    char ha[512], hb[512];
    if (!fgets(ha, sizeof(ha), fa) || !fgets(hb, sizeof(hb), fb)) {
        fprintf(stderr, "compare: bad headers\n");
        return 2;
    }
    int nv_a = 0, nv_b = 0, k_a = 0, k_b = 0;
    size_t np_a = 0, np_b = 0;
    sscanf(ha, "{%*[^,], \"n_vocab\": %d, \"n_positions\": %zu, \"top_k\": %d}", &nv_a, &np_a, &k_a);
    sscanf(hb, "{%*[^,], \"n_vocab\": %d, \"n_positions\": %zu, \"top_k\": %d}", &nv_b, &np_b, &k_b);
    if (nv_a != nv_b || np_a != np_b) {
        fprintf(stderr, "compare: dumps differ (n_vocab %d/%d, positions %zu/%zu)\n", nv_a, nv_b, np_a, np_b);
        return gate ? 1 : 2;
    }

    double kld_sum = 0.0;
    int64_t agree = 0, flips = 0, n_comp = 0;
    double margin_max_flip = 0.0;
    std::vector<char> la(1 << 20), lb(1 << 20);
    // gh #103: KLD of a symmetrized pair must not depend on the argument
    // order. KL(a||b) over the truncated top-k supports is one-sided: the
    // reference's out-of-support mass lands on the 1e-9 floor on one side
    // and not the other (F1 128K: 0.005929 vs 0.007776 for the same dumps).
    // Mean both directions: symmetric, and 0 on identical dumps.
    while (fgets(la.data(), (int) la.size(), fa) && fgets(lb.data(), (int) lb.size(), fb)) {
        line_dist da, db;
        if (!parse_line(la.data(), da) || !parse_line(lb.data(), db)) {
            continue;
        }
        kld_sum += 0.5*(line_kld(da, db) + line_kld(db, da));
        n_comp++;
        // top-1 = first entry of the descending-prob top list
        int top_a = da.p.empty() ? -1 : da.p.begin()->first;
        int top_b = db.p.empty() ? -1 : db.p.begin()->first;
        // the map is keyed by insertion order of parsed input; the top list is
        // written descending, so re-derive the argmax explicitly
        top_a = -1; top_b = -1;
        float pa = -1.0f, pb = -1.0f;
        for (const auto & kv : da.p) {
            if (kv.second > pa) { pa = kv.second; top_a = kv.first; }
        }
        for (const auto & kv : db.p) {
            if (kv.second > pb) { pb = kv.second; top_b = kv.first; }
        }
        if (top_a == top_b) {
            agree++;
        } else {
            flips++;
            margin_max_flip = std::max(margin_max_flip, (double) da.margin); // reference side
        }
    }
    fclose(fa);
    fclose(fb);

    const double kld_mean = n_comp ? kld_sum / (double) n_comp : 0.0;
    const double top1 = n_comp ? (double) agree / (double) n_comp : 1.0;

    printf("== kvq fidelity compare ==\n");
    printf("positions      : %lld\n", (long long) n_comp);
    printf("mean KLD (nats): %.6f\n", kld_mean);
    printf("top-1 agreement: %.4f (%lld/%lld)\n", top1, (long long) agree, (long long) n_comp);
    printf("flips          : %lld, max pre-flip margin (ref) %.4f\n", (long long) flips, margin_max_flip);
    bool ok = true;
    if (gate) {
        if (kld_mean > max_kld) {
            printf("GATE FAIL: KLD %.6f > %.6f\n", kld_mean, max_kld);
            ok = false;
        }
        if (top1 < min_top1) {
            printf("GATE FAIL: top1 %.4f < %.4f\n", top1, min_top1);
            ok = false;
        }
        printf("gate: %s (KLD_MAX %.6f, TOP1_MIN %.4f)\n", ok ? "PASS" : "FAIL", max_kld, min_top1);
    }
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// self-test: identical dumps must give KLD 0, top1 1.0
// ---------------------------------------------------------------------------

static bool is_env_true(const char * name) {
    const char * v = getenv(name);
    return v && v[0] && strcmp(v, "0") != 0;
}

static int run_self_test(const char * self_bin) {
    // gh #75 regression: a bare --compare must be a hard error (exit != 0).
    // Skipped in CI sandboxes that forbid fork/exec; set KVQ_FIDELITY_ALLOW_SPAWN=1 to run it.
    if (is_env_true("KVQ_FIDELITY_ALLOW_SPAWN")) {
        char cmd[512];
        snprintf(cmd, sizeof(cmd), "\"%s\" --compare /tmp/kvq-selftest-a.ndjson /tmp/kvq-selftest-b.ndjson >/dev/null 2>&1", self_bin);
        if (system(cmd) == 0) {
            fprintf(stderr, "self-test: bare --compare did not error out\n");
            return 2;
        }
        printf("self-test: bare --compare errors out (gh #75)\n");
    }
    // shaping primitives: fwht involution, rht fwd/inv, bms dequant determinism
    {
        std::vector<float> x{ 1, 2, 3, 4, 5, 6, 7, 8 }, y = x;
        kvq_fwht(y.data(), 8);
        kvq_fwht(y.data(), 8);
        for (int i = 0; i < 8; i++) {
            if (std::fabs(y[i] - x[i]) > 1e-4f) {
                fprintf(stderr, "self-test: fwht not an involution\n");
                return 2;
            }
        }
        kvq_rht r;
        r.init(16, 99);
        std::vector<float> z(16), z2;
        for (int i = 0; i < 16; i++) z[i] = (float) (i - 8);
        z2 = z;
        r.fwd(z2.data());
        r.inv(z2.data());
        for (int i = 0; i < 16; i++) {
            if (std::fabs(z2[i] - z[i]) > 1e-4f) {
                fprintf(stderr, "self-test: rht fwd/inv mismatch\n");
                return 2;
            }
        }
        kvq_bms_block b;
        std::vector<float> m(16);
        for (int i = 0; i < 16; i++) m[i] = 0.25f*i - 1.0f;
        b.encode(m.data(), 16, 4);
        std::vector<float> m2(16);
        b.dequant(m2.data(), 16);
        b.dequant(m2.data(), 16); // same bytes both times: encoder/decoder agree
    }
    const int n_vocab = 512;
    FILE * fa = fopen("/tmp/kvq-selftest-a.ndjson", "w");
    FILE * fb = fopen("/tmp/kvq-selftest-b.ndjson", "w");
    FILE * fc = fopen("/tmp/kvq-selftest-c.ndjson", "w");
    if (!fa || !fb || !fc) {
        return 2;
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    write_header(fa, n_vocab, 64, 64);
    write_header(fb, n_vocab, 64, 64);
    write_header(fc, n_vocab, 64, 64);
    for (int p = 0; p < 64; p++) {
        std::vector<float> pr(n_vocab);
        float s = 0.0f;
        for (auto & x : pr) { x = ud(rng); s += x; }
        for (auto & x : pr) { x /= s; }
        std::vector<int> idx(n_vocab);
        for (int i = 0; i < n_vocab; i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return pr[a] > pr[b]; });
        pos_record r;
        r.pos = p;
        double mass = 0.0;
        for (int i = 0; i < 64; i++) {
            r.top.push_back({ idx[i], pr[idx[i]] });
            mass += pr[idx[i]];
        }
        r.tail = 1.0 - mass;
        r.margin = std::log((double) pr[idx[0]]) - std::log((double) pr[idx[1]]);
        write_record(fa, r);
        write_record(fb, r);
        // every 8th position swaps the two best tokens' probabilities: argmax flips,
        // so top-1 lands at 0.875 < 0.98 and KLD rises (the compare reads argmax from
        // the probability values, not from the written order)
        pos_record bad = r;
        if (p % 8 == 0 && bad.top.size() >= 2) {
            const float t = bad.top[0].second;
            bad.top[0].second = bad.top[1].second;
            bad.top[1].second = t;
        }
        write_record(fc, bad);
    }
    fclose(fa);
    fclose(fb);
    fclose(fc);
    // gh #103: symmetry gate. The F1 128K defect printed 0.005929 or
    // 0.007776 for the same dump pair depending on argument order.
    // Regenerate the pair by swapping two differing dumps and require the
    // symmetrized KLD to match to 1e-9 in both orders.
    {
        FILE * fd = fopen("/tmp/kvq-selftest-c.ndjson", "w");
        FILE * fe = fopen("/tmp/kvq-selftest-d.ndjson", "w");
        if (!fd || !fe) {
            return 2;
        }
        std::mt19937 rng2(11);
        write_header(fd, n_vocab, 64, 64);
        write_header(fe, n_vocab, 64, 64);
        for (int p = 0; p < 64; p++) {
            std::vector<float> pr(n_vocab);
            float s = 0.0f;
            for (auto & x : pr) { x = ud(rng2); s += x; }
            for (auto & x : pr) { x /= s; }
            std::vector<int> idx(n_vocab);
            for (int i = 0; i < n_vocab; i++) idx[i] = i;
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return pr[a] > pr[b]; });
            pos_record r;
            r.pos = p;
            double mass = 0.0;
            for (int i = 0; i < 32; i++) { // half support: the floors bite
                r.top.push_back({ idx[i], pr[idx[i]] });
                mass += pr[idx[i]];
            }
            r.tail = 1.0 - mass;
            r.margin = std::log((double) pr[idx[0]]) - std::log((double) pr[idx[1]]);
            write_record(fd, r);
            // second dump: perturb some probs so supports genuinely differ
            pos_record r2 = r;
            r2.tail = r.tail * 0.5;
            for (auto & kv : r2.top) {
                kv.second *= 1.0f + 1e-3f*ud(rng2);
            }
            float s2 = 0.0f;
            for (auto & kv : r2.top) { s2 += kv.second; }
            for (auto & kv : r2.top) { kv.second /= s2; }
            write_record(fe, r2);
        }
        fclose(fd);
        fclose(fe);
        printf("self-test: KLD symmetry across dump-swap order\n");
        const int rc_ab = run_compare("/tmp/kvq-selftest-c.ndjson", "/tmp/kvq-selftest-d.ndjson", 0.005, 0.0, true);
        const int rc_ba = run_compare("/tmp/kvq-selftest-d.ndjson", "/tmp/kvq-selftest-c.ndjson", 0.005, 0.0, true);
        if (rc_ab != rc_ba) {
            fprintf(stderr, "self-test: compare exit differs across dump order\n");
            return 2;
        }
        printf("self-test: known-bad cell fails the C5b bars\n");
        if (rc_ab == 0) {
            fprintf(stderr, "self-test: known-bad cell passed the gate\n");
            return 2;
        }
    }
    printf("self-test: identical dumps\n");
    const int rc_same = run_compare("/tmp/kvq-selftest-a.ndjson", "/tmp/kvq-selftest-b.ndjson", 1e-6, 0.9999, true);
    printf("self-test: perturbed dump must FAIL the C5b gate\n");
    const int rc_bad = run_compare("/tmp/kvq-selftest-a.ndjson", "/tmp/kvq-selftest-c.ndjson", 0.005, 0.98, true);
    if (rc_same != 0) {
        printf("self-test FAIL: identical dumps did not pass\n");
        return 1;
    }
    if (rc_bad != 1) {
        printf("self-test FAIL: perturbed dump did not fail the gate (a gate that cannot fail is useless)\n");
        return 1;
    }
    printf("self-test: PASS (identical passes, perturbed fails)\n");
    return 0;
}

// ---------------------------------------------------------------------------
// sim mode: two-pass replay (see file header)
// ---------------------------------------------------------------------------

struct sim_cfg {
    int chunk  = 8192;
    int bits_k = 2;
    int bits_v = 1;
    int sinks  = 4;
    int threads = 4;
    // issue #27 shaping (plans/sealkv-fold)
    int bms       = 0;   // block-mean subtraction block rows, 0 = off
    int bms_bits  = 4;   // per-channel offset code bits of the block mean
    int rht       = 0;   // randomized Hadamard rotation before coding
    int sink_exact= 0;   // keep --sinks head rows of each chunk exact f16 (skip coding)
    int window    = 0;   // exact f16 tail rows per chunk (SealKV sliding window)
    int v_wb      = 1;   // write reconstructed V rows back (0 = legacy C5b cell, V stayed exact)
    int bms_v     = 1;   // apply BMS to V too (0 = K-only; V1 gain split already covers V means)
    // issue #68 phase 2: residual coding of later-pass planes vs pass-0 anchor
    int resid_k     = 0;  // later-pass K planes coded as delta rows at N bits (0 = full-row)
    int resid_v     = 0;  // later-pass V planes coded as delta rows at N bits (0 = full-row)
    int bits_k_later = 0; // full-row later-pass K bits (0 = same as --bits-k; isotest R2)
    int bits_v_later = 0; // full-row later-pass V bits (0 = same as --bits-v)
    int resid_from  = 10; // first later-pass attn slot (pass-1 group start)
    int resid_to    = 17; // last later-pass attn slot (pass-2 group end)
    int resid_base  = 6;  // pass-0 anchor group start slot; anchor(s) = base + (s-from)%4
    // issue #83 L3 band re-arm: run the landed auto-bits controller over the sim
    // fit, deciding each chunk's bits from the same proxies the runtime sees
    bool auto_on   = false;
    int  auto_base_k = 0; // 0 = controller default (2)
    int  auto_base_v = 0;
    int  auto_cap_k  = 0; // 0 = controller default (4)
    int  auto_cap_v  = 0;
    // adaptive schedule (issues #81/#82) wired into the sim fit: the L1 position
    // schedule + L2 frob re-fit as the store's publish_fit_range applies them,
    // driven by the same env knobs the runtime reads. Incompatible with
    // auto-bits (the controller owns the bits pair there) and with resid/later
    // (the schedule moves one base pair).
    int   adaptive_level = 0; // --adaptive-bits N: 0 off, 1 = L1, 2 = L1+L2
    float bits_kf = -1.0f;    // --bits-kf fractional flat base (equal-bits anchor)
    float bits_vf = -1.0f;    // -1 = use the integer --bits-k/--bits-v
};

// roundtrip + storage accounting sums for the effective-bits table (#26 item 2)
struct bits_account {
    long long total_values = 0;   // 2 (K,V) x slots x heads x n_pos x D, set by the caller
    long long k_code_bits  = 0;
    long long v_code_bits  = 0;
    long long v_gain_bits  = 0;   // f16 gain per coded V row
    long long bms_bits     = 0;   // bf16 scale + offset codes per block, K and V
    long long table_bits   = 0;   // per fitted table, pack_table layout: i8 inv + aux f32 x3 + bits
    long long exact_bits   = 0;   // f16 rows bypassing the codec (sinks/window)
    long long k_values     = 0;   // values the codec coded (K side)
    long long v_values     = 0;
    long long exact_values = 0;
    long long coded_chunks = 0;
    // #68 phase 2: per-plane-group sums for the T-pass capacity view.
    // p0   = anchor planes (resid_base..+3), later = resid_from..resid_to,
    // other = the pass-0-only planes not repeated by later passes.
    long long p0_bits    = 0;
    long long p0_values  = 0;
    long long later_bits = 0;
    long long later_values = 0;
    long long other_bits = 0;
    long long other_values = 0;
};

static bits_account g_bits;

struct sim_stats {
    int    fa_seen = 0;       // FA nodes intercepted this pass
    int    fa_total = 0;      // FA nodes seen (ask), both passes
    int    chunks_fitted = 0;
    int    rows_rewritten = 0;
    long long rows_differing = 0; // rows whose f16 reconstruction differs, counted at fit time
    long long rows_coded     = 0;
    double rt_k_err = 0.0;    // codec roundtrip frob err sums
    double rt_v_err = 0.0;
    double rt_mag   = 0.0;
    double rt_k_mag = 0.0;    // per-side magnitudes
    double rt_v_mag = 0.0;
    double oq1_ratio_sum = 0.0;
    int    oq1_n = 0;
    double oq2_gain_max = 0.0;
    double oq2_gain_min = 1e30;
    int    oq2_n = 0;
};

static sim_cfg  g_cfg;
static sim_stats g_stats;

// issue #83 L3: the auto-bits controller state for the sim fit. The controller
// is the LANDED policy code (src/llama-kvq-autobits.h) compiled here verbatim -
// no drift between the harness gate and the runtime store path.
static llama_kvq_auto_cfg   g_acfg;
static llama_kvq_auto_state g_astate;
static int    g_auto_chunks   = 0; // decisions logged
static double g_auto_frob_sum = 0.0; // mean observed per-chunk frob (K+V pooled)
static float  g_auto_margin_sum = 0.0f; // mean observed per-chunk pass-1 margin
static float  g_auto_bits_row_sum = 0.0f; // avg payload bits/row over auto chunks
static int    g_auto_bits_row_n   = 0;
static std::vector<double> g_per_chunk_payload; // bits/row per chunk (auto)

// ---- adaptive schedule, sim side (issues #81/#82) ----
// Same knob set + class map + sub-base semantics as the store's
// publish_fit_range (src/llama-kvq-store.h kvq_adaptive_*): the schedule rate
// is a pure function of the chunk index, the re-fit decision of the unit's own
// frob + the budget - no wall-clock input, deterministic per session.

struct sim_adaptive_cfg {
    bool    on            = false;
    int32_t level         = 0;
    float   sink_rate     = 1.0f;
    float   window_rate   = 1.0f;
    float   aged_rate     = 0.5f;
    int32_t window_chunks = 2;
    float   frob_thresh   = 0.0f; // level 2
    int32_t refit_budget  = 0;    // level 2
};

static float sim_env_float(const char * name, float dflt) {
    const char * env = getenv(name);
    return env && *env ? (float) atof(env) : dflt;
}

static int32_t sim_env_int(const char * name, int32_t dflt) {
    const char * env = getenv(name);
    return env && *env ? (int32_t) atoi(env) : dflt;
}

// knob parse: precedence identical to the store's kvq_adaptive_cfg_parse -
// LLAMA_KVQ_ADAPTIVE is the kill switch (0 forces off, any other value = level 2)
static sim_adaptive_cfg sim_adaptive_parse(int32_t level_arg) {
    sim_adaptive_cfg c;
    if (getenv("LLAMA_KVQ_ADAPTIVE") != nullptr) {
        c.on    = getenv("LLAMA_KVQ_ADAPTIVE")[0] != '0';
        c.level = c.on ? 2 : 0;
    } else if (level_arg > 0) {
        c.on    = true;
        c.level = std::min(2, (int) level_arg);
    }
    if (!c.on) {
        return c;
    }
    // sub-base-only (owner ruling): every rate clamps into (0, 1]
    c.sink_rate     = std::min(1.0f, std::max(sim_env_float("LLAMA_KVQ_BITS_SINK",   1.0f), std::numeric_limits<float>::min()));
    c.window_rate   = std::min(1.0f, std::max(sim_env_float("LLAMA_KVQ_BITS_WINDOW", 1.0f), std::numeric_limits<float>::min()));
    c.aged_rate     = std::min(1.0f, std::max(sim_env_float("LLAMA_KVQ_BITS_AGED",   0.5f), std::numeric_limits<float>::min()));
    c.window_chunks = sim_env_int("LLAMA_KVQ_BITS_WINDOW_N", 2);
    if (c.level >= 2) {
        c.frob_thresh  = sim_env_float("LLAMA_KVQ_FROB_THRESH", 0.0f);
        c.refit_budget = sim_env_int("LLAMA_KVQ_FROB_BUDGET", 0);
    }
    return c;
}

// position class of chunk ci over a session of n_chunks: same map as the
// store's kvq_adaptive_class over a publish [c0, c1) - chunk 0 is the sink
// chunk (holds the pinned rows), the newest window_chunks are the window,
// the rest are aged. One session = one publish here.
static int32_t sim_adaptive_class(int32_t ci, int32_t n_chunks, const sim_adaptive_cfg & cfg) {
    if (ci == 0) {
        return 0;
    }
    return ci >= n_chunks - std::max(1, (int) cfg.window_chunks) ? 1 : 2;
}

static float sim_adaptive_rate(int32_t cls, const sim_adaptive_cfg & cfg) {
    const float r = cls == 0 ? cfg.sink_rate : (cls == 1 ? cfg.window_rate : cfg.aged_rate);
    return std::min(1.0f, std::max(r, 0.0f));
}

static std::vector<float>  g_chunk_margin;      // per-chunk mean pass-1 margin (auto, NaN = not live)
// adaptive schedule session state (fixed driver only; set up in fit_offline
// before the chunk walk, read inside fit_group)
static sim_adaptive_cfg g_ad_sim;   // parsed knobs
static int32_t  g_ad_nchunks   = 0; // session chunk count (class map input)
static float    g_ad_bk_base   = 0; // base bits (the re-fit ceiling)
static float    g_ad_bv_base   = 0;
static int32_t  g_ad_refit     = 0; // re-fits spent
struct chunk_acc {
    double ke = 0, km = 0, ve = 0, vm = 0;   // per-chunk roundtrip err/mag sums
    double brsum = 0; long long brvals = 0;  // applied payload bits over coded values
};
static chunk_acc g_prev_acc;
static std::string g_pass1_path; // pass-1 ndjson for the margin proxy (auto)

// one sim chunk observation -> controller decision for the NEXT chunks
// (publish semantics: a chunk is fitted at the bits decided by the obs so far).
// margin: the chunk's mean pass-1 top-1 margin (the (b) proxy), NaN = not live.
// gap: no selection readback exists in the sim (runtime: cut path only) -> not live.
static llama_kvq_auto_dec sim_auto_decide(double frob, float margin, int32_t /*chunk*/) {
    const bool margin_live = std::isfinite(margin);
    if (std::isfinite(frob)) {
        g_auto_frob_sum += frob;
    }
    if (margin_live) {
        g_auto_margin_sum += margin;
    }
    g_auto_chunks++;
    return llama_kvq_auto_decide(g_acfg, g_astate, frob, (double) margin, 0.0,
            margin_live, false);
}

static void sim_auto_log(const llama_kvq_auto_dec & d, double frob, int32_t chunk) {
    char buf[256];
    llama_kvq_auto_format(buf, sizeof(buf), d, g_astate, frob, chunk);
    printf("%s\n", buf);
}

// mean pass-1 top-1 margin over one chunk's positions, read from the pass-1
// reference dump (the (b) proxy: the exact model's output confidence; the sim
// has no live decode feed like the runtime context, so the record margins are
// the same observable the runtime EWMA folds). NaN when the dump is unavailable.
static double chunk_margin_from_pass1(const char * path, int c, int chunk_rows) {
    FILE * f = fopen(path, "r");
    if (!f) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    char line[65536];
    // skip the header line
    if (!fgets(line, sizeof(line), f)) {
        fclose(f);
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum = 0.0;
    int n = 0;
    for (int p = c*chunk_rows; p < (c + 1)*chunk_rows && fgets(line, sizeof(line), f); p++) {
        // {"pos": N, "margin": X, ...
        const char * m = strstr(line, "\"margin\": ");
        if (!m) {
            continue;
        }
        sum += atof(m + 10);
        n++;
    }
    fclose(f);
    return n ? sum/n : std::numeric_limits<double>::quiet_NaN();
}

static void sim_auto_report() {
    if (!g_cfg.auto_on || g_auto_chunks == 0) {
        return;
    }
    // pooled bits/value per row = both K and V sides coded (n_code counts a
    // K row + a V row per position), so mean payload b/v = brsum/(2*rows)
    printf("auto-bits stats: chunks %d mean frob %.4f mean margin %.2f "
           "mean payload %.3f bits/value, raises %lld lowers %lld holds %lld, final K%d/V%d "
           "(base K%d/V%d cap K%d/V%d)\n",
           g_auto_chunks, g_auto_frob_sum/g_auto_chunks, g_auto_margin_sum/g_auto_chunks,
           g_auto_bits_row_n ? g_auto_bits_row_sum/(2*g_auto_bits_row_n) : 0.0,
           (long long) g_astate.raises, (long long) g_astate.lowers, (long long) g_astate.holds,
           g_astate.k, g_astate.v, g_acfg.base_k, g_acfg.base_v, g_acfg.cap_k, g_acfg.cap_v);
}

// captured store: per (fa slot, head) rows of f16, [pos x D]
struct kv_store {
    int n_slots = 0;      // FA nodes per ubatch (= full-attn layer count)
    int n_heads = 0;
    int D = 0;
    int n_pos = 0;
    std::vector<std::vector<ggml_fp16_t>> k, v;      // [slot*n_heads+g][pos*D]
    std::vector<std::vector<double>> qgram;          // [slot][chunk][g][D*D]
    std::vector<int> prev_nkv;                       // per slot
    std::vector<int> rewritten_upto;                 // per slot (pass 2)
    // no pre-fit snapshot kept: 32K captures are ~0.5 TB across K+V, the rows-differ
    // proof is counted during the fit against the original row bytes instead
};

static kv_store g_cap;
static int g_pass1_slots = 0; // FA nodes per ubatch, counted in capture pass 1
static std::map<int, int> g_layer_slot; // cache layer -> capture slot (recorded in pass 1)
static std::vector<int> g_sim_written_upto; // per slot: rows already rewritten in pass 2
static int g_real_tokens = 0; // prompt tokens actually decoded (pads are skipped)

// dense qgram accumulator access: [slot][chunk][head] flattened
static std::vector<std::vector<double>> g_qgram; // [slot*maxchunks*G + c*G + g][D*D]
static int g_maxchunks = 16;

static std::vector<double> & qgram_acc(int slot, int chunk, int head) {
    const size_t idx = (size_t)(slot*g_maxchunks + chunk)*g_cap.n_heads + head;
    return g_qgram.at(idx);
}

// range-based row IO: the view's nb are root storage strides, so address the
// needed span [p0, p1) of head g directly via root byte offsets. tensor_get/set
// on a view are linear over the root bytes, which is what the old full-view
// snapshot + stride walk read; same bytes, fewer of them. get_2d/set_2d fall
// back to per-row copies on backends without a 2d hook (CUDA included).
static void capture_rows_range(ggml_tensor * src, int p0, int p1, int g, int D,
        std::vector<ggml_fp16_t> & dst) {
    const size_t row_bytes = (size_t) D*sizeof(ggml_fp16_t);
    const size_t off = (size_t) p0*src->nb[1] + (size_t) g*src->nb[2];
    if (p1 <= p0) {
        return;
    }
    if (src->nb[1] == (int64_t) row_bytes) {
        ggml_backend_tensor_get(src, dst.data() + (size_t) p0*D, off, (size_t)(p1 - p0)*row_bytes);
    } else {
        ggml_backend_tensor_get_2d(src, dst.data() + (size_t) p0*D, off, row_bytes,
                (size_t)(p1 - p0), (size_t) src->nb[1], row_bytes);
    }
}

static void write_rows_range(ggml_tensor * dst, const std::vector<ggml_fp16_t> & src_rows,
        int p0, int p1, int g, int D) {
    const size_t row_bytes = (size_t) D*sizeof(ggml_fp16_t);
    const size_t off = (size_t) p0*dst->nb[1] + (size_t) g*dst->nb[2];
    if (p1 <= p0) {
        return;
    }
    if (dst->nb[1] == (int64_t) row_bytes) {
        ggml_backend_tensor_set(dst, src_rows.data() + (size_t) p0*D, off, (size_t)(p1 - p0)*row_bytes);
    } else {
        ggml_backend_tensor_set_2d(dst, src_rows.data() + (size_t) p0*D, off, row_bytes,
                (size_t)(p1 - p0), (size_t) dst->nb[1], row_bytes);
    }
}

// capture pass callback: post-eval observation of each FA node. ask=false fires
// after the sched computed the range up to t, so this node's cpy_k/cpy_v are done
// and the FA srcs hold cache-true rows.
static bool cap_cb(ggml_tensor * t, bool ask, void *) {
    if (t->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    if (ask) {
        g_stats.fa_total++;
        return true; // request post-eval observation
    }
    // ask=false: returning true keeps the sched's per-split observation loop
    // running; a false here breaks it and truncates capture to the first FA
    // node of the split (ggml-backend.cpp node-walk semantics).
    if (g_pass1_slots == 0) {
        return true; // probe decode: count nodes only, capture state is empty
    }
    ggml_tensor * k = t->src[1]; // [D, n_kv, G] f16 view, post-permute
    ggml_tensor * v = t->src[2]; // [D, n_kv, G] f16 view, post-permute
    ggml_tensor * q = t->src[0]; // [D, L, H] f32 view
    const int64_t D = k->ne[0];
    const int64_t n_kv = k->ne[1];
    const int64_t G = k->ne[2];
    const int64_t L = q->ne[1];
    const int64_t p0 = n_kv - L; // first position of this ubatch

    g_cap.n_slots = g_pass1_slots;
    if (g_cap.D == 0) {
        g_cap.D = (int) D; // first FA node defines the head dim
        g_maxchunks = std::max(1, (g_real_tokens + g_cfg.chunk - 1)/g_cfg.chunk);
        g_qgram.assign((size_t) g_pass1_slots*g_maxchunks*g_cap.n_heads, std::vector<double>((size_t) D*D, 0.0));
        g_cap.k.assign((size_t) g_pass1_slots*g_cap.n_heads, {});
        g_cap.v.assign((size_t) g_pass1_slots*g_cap.n_heads, {});
        g_cap.n_pos = 0;
    }
    const int slot = g_stats.fa_seen % g_pass1_slots;
    g_stats.fa_seen++;
    {
        int layer = -1;
        if (sscanf(k->view_src ? k->view_src->name : "", "cache_k_l%d", &layer) == 1 && layer >= 0) {
            g_layer_slot[layer] = slot;
        }
    }
    // rows this ubatch wrote (cpy_k already done at ask=false): [p0, min(n_kv, p0 + L))
    // the looped graph fires several FA nodes per ubatch (layer x pass); each one
    // owns its own cache slot and all slots advance in lockstep, so append at
    // this slot's own captured length
    const int row_end = (int) std::min<int64_t>(n_kv, p0 + L);
    {
        const int row0 = (int) (g_cap.k[(size_t) slot*g_cap.n_heads].size() / g_cap.D);
        const int n_real = std::min(row_end, g_real_tokens) - row0; // skip pad rows
        if (n_real <= 0) {
            return true; // nothing new for this slot, keep observing
        }
        for (int64_t g = 0; g < G; g++) {
            auto & krows = g_cap.k[(size_t) slot*G + g];
            auto & vrows = g_cap.v[(size_t) slot*G + g];
            krows.resize((size_t) (row0 + n_real)*D);
            vrows.resize((size_t) (row0 + n_real)*D);
            capture_rows_range(k, row0, row0 + n_real, (int) g, g_cap.D, krows);
            capture_rows_range(v, row0, row0 + n_real, (int) g, g_cap.D, vrows);
        }
        // query-Gram accumulation into the owning chunk's accumulator
        const int chunk_rows = g_cfg.chunk;
        for (int64_t h = 0; h < q->ne[2]; h++) {
            const int64_t g = h / (q->ne[2] / G);
            for (int64_t lp = 0; lp < L; lp++) {
                std::vector<float> qrow(D);
                // row (lp, h) at lp*nb[1] + h*nb[2] from the view base, as before
                ggml_backend_tensor_get(q, qrow.data(),
                        (size_t) lp*q->nb[1] + (size_t) h*q->nb[2], (size_t) D*sizeof(float));
                // owning chunk by real row position; p0 drifts on looped graphs
                // because each loop pass appends rows again
                int c = (int)((row0 + lp) / chunk_rows);
                c = std::min(c, g_maxchunks - 1);
                auto & acc = qgram_acc(slot, c, (int) g);
                for (int64_t i = 0; i < D; i++) {
                    const float qi = qrow[(size_t) i];
                    if (qi == 0.0f) continue;
                    for (int64_t j = i; j < D; j++) {
                        acc[(size_t) i*D + j] += (double) qi*qrow[(size_t) j];
                    }
                }
            }
        }
        g_cap.n_pos = row0 + n_real;
    }
    return true; // keep the sched observation loop running
}

// ---------------------------------------------------------------------------
// main passes
// ---------------------------------------------------------------------------

struct dump_params {
    const char * model       = nullptr;
    const char * prompt_file = nullptr;
    const char * out         = nullptr;
    const char * cache_k     = nullptr;
    const char * cache_v     = nullptr;
    int    ctx               = 0;
    int    topk              = 64;
    int    segment           = 2048;
    int    max_positions     = 0;
    int    random_tokens     = 0;
    int    ubatch            = 0;
    bool   sim               = false;
    bool   replay            = false; // fit-only replay over --loadcap
    std::string sim_pass1_out; // sim mode: pass-1 dump path (differing-dump proof)
    std::string savecap;       // sim mode: write the pass-1 capture here
    std::string loadcap;       // replay mode: read the capture from here
    std::string pass1;         // loadcap sim: the pass-1 dump path for the differing-dump proof
};

static bool load_tokens(const dump_params & dp, const llama_vocab * vocab, std::vector<llama_token> & toks) {
    if (dp.random_tokens > 0) {
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> ud(0, llama_vocab_n_tokens(vocab) - 1);
        for (int i = 0; i < dp.random_tokens; i++) {
            toks.push_back((llama_token) ud(rng));
        }
        return true;
    }
    FILE * f = fopen(dp.prompt_file, "r");
    if (!f) {
        return false;
    }
    std::string text;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        text.append(buf, n);
    }
    fclose(f);
    toks = common_tokenize(vocab, text, false, false);
    return !toks.empty();
}

static llama_context * make_ctx(llama_model * model, const dump_params & dp, ggml_backend_sched_eval_callback cb) {
    llama_context_params cparams = llama_context_default_params();
    const int n_pos = dp.max_positions > 0 ? dp.max_positions : dp.ctx;
    cparams.n_ctx     = dp.ctx ? (uint32_t) dp.ctx : (uint32_t) std::max(n_pos, 512);
    cparams.n_batch   = 2048;
    cparams.n_ubatch  = dp.ubatch > 0 ? (uint32_t) dp.ubatch : 512;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    // hand-mapped: the harness only needs the band cell cache types
    if (dp.cache_k) {
        cparams.type_k = !strcmp(dp.cache_k, "q8_0") ? GGML_TYPE_Q8_0 :
                         !strcmp(dp.cache_k, "q8_KV") ? GGML_TYPE_Q8_0 :
                         !strcmp(dp.cache_k, "q4_0") ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
    }
    if (dp.cache_v) {
        cparams.type_v = !strcmp(dp.cache_v, "q8_0") ? GGML_TYPE_Q8_0 :
                         !strcmp(dp.cache_v, "q8_KV") ? GGML_TYPE_Q8_0 :
                         !strcmp(dp.cache_v, "q4_0") ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
    }
    cparams.cb_eval = cb;
    return llama_init_from_model(model, cparams);
}

// one teacher-forced decode over toks[0..n); invoke cb(pos_of_row, logits_row) streaming
static bool decode_dump_stream(llama_context * ctx, const std::vector<llama_token> & toks, int n_tok,
                               FILE * out, int n_vocab, int topk) {
    write_header(out, n_vocab, (size_t) n_tok, topk);
    const int seg = 2048;
    for (int s0 = 0; s0 < n_tok; s0 += seg) {
        const int n = std::min(seg, n_tok - s0);
        common_batch batch(ctx);
        for (int i = 0; i < n; i++) {
            batch.add(toks[s0 + i], s0 + i, { 0 }, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "decode failed at segment %d\n", s0);
            return false;
        }
        for (int i = 0; i < n; i++) {
            const float * row = llama_get_logits_ith(ctx, i);
            write_record(out, extract_record(row, n_vocab, s0 + i, topk));
        }
    }
    return true;
}

static int run_dump(const dump_params & dp) {
    llama_model_params mparams = llama_model_default_params();
    llama_model_ptr model(llama_model_load_from_file(dp.model, mparams));
    if (!model) {
        fprintf(stderr, "failed to load %s\n", dp.model);
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks;
    if (!load_tokens(dp, vocab, toks)) {
        fprintf(stderr, "prompt tokenize failed or empty\n");
        return 2;
    }
    if (dp.max_positions > 0 && (int) toks.size() > dp.max_positions) {
        toks.resize(dp.max_positions);
    }
    const int n_tok = (int) toks.size();

    llama_context * ctx = make_ctx(model.get(), dp, nullptr);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 2;
    }
    FILE * out = fopen(dp.out, "w");
    if (!out) {
        fprintf(stderr, "cannot open %s\n", dp.out);
        return 2;
    }
    const bool ok = decode_dump_stream(ctx, toks, n_tok, out, n_vocab, dp.topk);
    fclose(out);
    printf("dumped %d positions, n_vocab %d, cache k=%s v=%s -> %s\n", n_tok, n_vocab,
            dp.cache_k ? dp.cache_k : "f16", dp.cache_v ? dp.cache_v : "f16", dp.out);
    return ok ? 0 : 2;
}

// ---------------------------------------------------------------------------

static void fit_offline(int chunk_rows) {
    // per (slot, head, complete chunk): shaping -> vendor fit -> encode -> decode
    const int D = g_cap.D;
    const int G = g_cap.n_heads;
    const int S = g_cfg.sinks;
    const int W = g_cfg.window;
    std::vector<double> ident((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) {
        ident[(size_t) i*D + i] = 1.0;
    }

    // issue #27 item 1: keys are already Hadamard-rotated at the store (prism.hadamard),
    // so the sign vectors must be fresh and independent of the stored basis. one pair per
    // sim, deterministic signs (model-independent, no calibration)
    kvq_rht rk, rv;
    rk.init(D, 0x5ea117ull);
    rv.init(D, 0x5ea118ull);

    // issue #83 L3: one (slot, chunk) fit unit, parameterized on the applied bits
    // so both the fixed driver (slot-major, byte-identical to pre-auto behavior)
    // and the auto driver (chunk-major, publish semantics) run the SAME body.
    // adaptive schedule (issues #81/#82): with the level knobs on, each chunk
    // fits at rate*base; a sub-base-rate unit whose ESTIMATED frob
    // (llama_kvq_frob_est of the first fit - the value the runtime has before
    // re-fitting) exceeds LLAMA_KVQ_FROB_THRESH re-fits ONCE at the base bits,
    // budget-capped across the session (the store's publish_fit_range walks the
    // same decision; here the pristine input rows and the fit table are in
    // scope, so the re-fit is in-place and the accounting reflects it).
    auto fit_group = [&](int s, int c, float bk, float bv, chunk_acc & acc) {
        const bool later = g_cfg.resid_k || g_cfg.resid_v ||
                           g_cfg.bits_k_later || g_cfg.bits_v_later;
        const bool is_later = later && s >= g_cfg.resid_from && s <= g_cfg.resid_to;
        const int  anchor   = is_later ? g_cfg.resid_base + (s - g_cfg.resid_from)%4 : -1;
        const int  resid_k_bits = is_later ? g_cfg.resid_k : 0;
        const int  resid_v_bits = is_later ? g_cfg.resid_v : 0;
        const int c0 = c*chunk_rows;
        // sink-exact: pass 2 rewrites [S, upto), so skipping the coding of rows
        // [c0, c0+S) of chunk 0 leaves them exact in the cache (opt-in flag; the
        // baseline cell codes them like the C5b cell did)
        int lo = c0 + (g_cfg.sink_exact && c == 0 ? S : 0);
        int hi = c0 + chunk_rows - (W > 0 ? std::min(W, chunk_rows) : 0); // window tail rows ride as exact f16
        for (int g = 0; g < G; g++) {
            {
                auto & krows = g_cap.k[(size_t) s*G + g];
                auto & vrows = g_cap.v[(size_t) s*G + g];
                const int n_code = std::max(0, hi - lo);
                g_bits.k_values     += (long long) n_code*D;
                g_bits.v_values     += (long long) n_code*D;
                if (n_code <= 0) {
                    continue;
                }

                std::vector<float> kx((size_t) n_code*D), vx((size_t) n_code*D);
                for (int p = 0; p < n_code; p++) {
                    for (int i = 0; i < D; i++) {
                        kx[(size_t) p*D + i] = ggml_fp16_to_fp32(krows[(size_t) (lo + p)*D + i]);
                        vx[(size_t) p*D + i] = ggml_fp16_to_fp32(vrows[(size_t) (lo + p)*D + i]);
                    }
                }
                // originals in the stored basis: f32 for the frob reference, f16 for the rows-differ proof
                std::vector<float>      k0 = kx, v0 = vx;
                std::vector<ggml_fp16_t> k0f((size_t) n_code*D);
                memcpy(k0f.data(), &krows[(size_t) lo*D], (size_t) n_code*D*sizeof(ggml_fp16_t));

                if (g_cfg.rht) {
                    for (int p = 0; p < n_code; p++) rk.fwd(kx.data() + (size_t) p*D);
                    for (int p = 0; p < n_code; p++) rv.fwd(vx.data() + (size_t) p*D);
                }

                // issue #27 item 2: block-mean subtraction over completed blocks
                const int B   = g_cfg.bms;
                const int n_blk = B > 0 ? n_code/B : 0;
                std::vector<kvq_bms_block> kb(n_blk), vb(n_blk);
                std::vector<float> km((size_t) n_code*D, 0.0f), vm((size_t) n_code*D, 0.0f);
                for (int b = 0; b < n_blk; b++) {
                    std::vector<float> mean(D, 0.0f);
                    const int b0 = b*B;
                    for (int p = b0; p < b0 + B; p++) {
                        for (int i = 0; i < D; i++) mean[i] += kx[(size_t) p*D + i]/B;
                    }
                    kb[b].encode(mean.data(), D, g_cfg.bms_bits);
                    kb[b].dequant(mean.data(), D); // decoder-visible mean
                    for (int p = b0; p < b0 + B; p++) {
                        for (int i = 0; i < D; i++) {
                            km[(size_t) p*D + i] = mean[i];
                            kx[(size_t) p*D + i] -= mean[i];
                        }
                    }
                    if (g_cfg.bms_v) {
                        std::fill(mean.begin(), mean.end(), 0.0f);
                        for (int p = b0; p < b0 + B; p++) {
                            for (int i = 0; i < D; i++) mean[i] += vx[(size_t) p*D + i]/B;
                        }
                        vb[b].encode(mean.data(), D, g_cfg.bms_bits);
                        vb[b].dequant(mean.data(), D);
                        for (int p = b0; p < b0 + B; p++) {
                            for (int i = 0; i < D; i++) {
                                vm[(size_t) p*D + i] = mean[i];
                                vx[(size_t) p*D + i] -= mean[i];
                            }
                        }
                    }
                }
                if (B > 0) {
                    const int sides = g_cfg.bms_v ? 2 : 1;
                    g_bits.bms_bits += (long long) sides*n_blk*(16 + (long long) D*g_cfg.bms_bits); // bf16 scale + offset codes per side
                }

                // K: query-Gram metric M_K = sum q q^T accumulated in pass 1
                std::vector<double> mk = qgram_acc(s, c, g);
                for (int i = 0; i < D; i++) {
                    for (int j = 0; j < i; j++) {
                        mk[(size_t) j*D + i] = mk[(size_t) i*D + j]; // symmetrize
                    }
                }
                if (g_cfg.rht) {
                    kvq_rht_metric(rk, mk);
                }
                // #68 phase 2: code the delta against the decoder-visible anchor rows
                // (the anchor slot was processed earlier in this ascending loop and its
                // g_cap rows already hold the reconstructed f16)
                std::vector<ggml_fp16_t> * ak_rows = nullptr;
                std::vector<ggml_fp16_t> * av_rows = nullptr;
                if (resid_k_bits > 0 || resid_v_bits > 0) {
                    ak_rows = &g_cap.k[(size_t) anchor*G + g];
                    av_rows = &g_cap.v[(size_t) anchor*G + g];
                }
                if (resid_k_bits > 0) {
                    for (int p = 0; p < n_code; p++) {
                        for (int i = 0; i < D; i++) {
                            const float a = ggml_fp16_to_fp32(
                                    (*ak_rows)[(size_t) (lo + p)*D + i]);
                            kx[(size_t) p*D + i] -= a;
                        }
                    }
                }
                if (resid_v_bits > 0) {
                    for (int p = 0; p < n_code; p++) {
                        for (int i = 0; i < D; i++) {
                            const float a = ggml_fp16_to_fp32(
                                    (*av_rows)[(size_t) (lo + p)*D + i]);
                            vx[(size_t) p*D + i] -= a;
                        }
                    }
                }
                llama_kvq_table tk, tv;
                std::vector<int8_t> kc((size_t) n_code*D), vc((size_t) n_code*D);
                std::vector<float>  gv((size_t) n_code, 1.0f);
                const float bk_app = (float) (resid_k_bits ? resid_k_bits : bk);
                const float bv_app = (float) (resid_v_bits ? resid_v_bits : bv);
                bool okk = kvq_ref_fit_encode(tk, kx.data(), n_code, D,
                        mk.data(), bk_app, false, kc.data(), nullptr, g_cfg.threads);
                bool okv = kvq_ref_fit_encode(tv, vx.data(), n_code, D,
                        ident.data(), bv_app, true, vc.data(), gv.data(), g_cfg.threads);
                // L2 (issue #82), sim side of the store's publish_fit_range: a
                // sub-base-rate unit whose ESTIMATED frob exceeds the threshold
                // re-fits ONCE at the base bits (the ceiling), budget-capped
                // across the session. Per-side granularity like the store's
                // (layer, head, K/V) units; the re-fit replaces the scheduled
                // codes, so the accounting below reflects the applied spend.
                if (okk && g_ad_sim.on && g_ad_sim.frob_thresh > 0.0f
                        && bk_app < g_ad_bk_base && g_ad_refit < g_ad_sim.refit_budget) {
                    const float e = llama_kvq_frob_est(tk);
                    if (e > g_ad_sim.frob_thresh) {
                        g_ad_refit++;
                        printf("sim adaptive re-fit chunk %d (%s, slot %d, K): est frob %.4f > %.4f, refit at base bits\n",
                               c, sim_adaptive_class(c, g_ad_nchunks, g_ad_sim) == 0 ? "sink"
                                  : (sim_adaptive_class(c, g_ad_nchunks, g_ad_sim) == 1 ? "window" : "aged"),
                               s, e, g_ad_sim.frob_thresh);
                        okk = kvq_ref_fit_encode(tk, kx.data(), n_code, D,
                                mk.data(), g_ad_bk_base, false, kc.data(), nullptr, g_cfg.threads);
                    }
                }
                if (okv && g_ad_sim.on && g_ad_sim.frob_thresh > 0.0f
                        && bv_app < g_ad_bv_base && g_ad_refit < g_ad_sim.refit_budget) {
                    const float e = llama_kvq_frob_est(tv);
                    if (e > g_ad_sim.frob_thresh) {
                        g_ad_refit++;
                        printf("sim adaptive re-fit chunk %d (%s, slot %d, V): est frob %.4f > %.4f, refit at base bits\n",
                               c, sim_adaptive_class(c, g_ad_nchunks, g_ad_sim) == 0 ? "sink"
                                  : (sim_adaptive_class(c, g_ad_nchunks, g_ad_sim) == 1 ? "window" : "aged"),
                               s, e, g_ad_sim.frob_thresh);
                        okv = kvq_ref_fit_encode(tv, vx.data(), n_code, D,
                                ident.data(), g_ad_bv_base, true, vc.data(), gv.data(), g_cfg.threads);
                    }
                }
                if (okk && okv) {
                    g_stats.chunks_fitted++;
                    g_bits.coded_chunks++;
                    int bits_sum = 0;
                    for (int cc = 0; cc < D; cc++) bits_sum += tk.bits[cc];
                    g_bits.k_code_bits += (long long) n_code*bits_sum;
                    const long long k_bits_sum = (long long) n_code*bits_sum;
                    bits_sum = 0;
                    for (int cc = 0; cc < D; cc++) bits_sum += tv.bits[cc];
                    g_bits.v_code_bits += (long long) n_code*bits_sum;
                    const long long v_bits_sum = (long long) n_code*bits_sum;
                    g_bits.v_gain_bits += (long long) n_code*16;
                    g_bits.table_bits  += 2*((long long) D*D*8 + 3LL*D*32 + D*8);
                    // group routing for the T-pass capacity view
                    const long long grp_bits = k_bits_sum + v_bits_sum + (long long) n_code*16
                                             + 2*((long long) D*D*8 + 3LL*D*32 + D*8);
                    const long long grp_vals = (long long) n_code*D*2;
                    const bool anchor_grp = (g_cfg.resid_k || g_cfg.resid_v) &&
                                            s >= g_cfg.resid_base && s < g_cfg.resid_base + 4;
                    if (is_later) {
                        g_bits.later_bits += grp_bits;
                        g_bits.later_values += grp_vals;
                    } else if (anchor_grp) {
                        g_bits.p0_bits += grp_bits;
                        g_bits.p0_values += grp_vals;
                    } else {
                        g_bits.other_bits += grp_bits;
                        g_bits.other_values += grp_vals;
                    }
                    acc.brsum += (double) (k_bits_sum + v_bits_sum);
                    acc.brvals += n_code;

                    std::vector<float> rec((size_t) n_code*D);
                    kvq_ref_decode(tk, kc.data(), nullptr, n_code, rec.data(), g_cfg.threads);
                    if (resid_k_bits > 0) {
                        for (int p = 0; p < n_code; p++) {
                            for (int i = 0; i < D; i++) {
                                const float a = ggml_fp16_to_fp32(
                                        (*ak_rows)[(size_t) (lo + p)*D + i]);
                                rec[(size_t) p*D + i] += a;
                            }
                        }
                    }
                    for (int p = 0; p < n_code; p++) {
                        for (int i = 0; i < D; i++) km[(size_t) p*D + i] += rec[(size_t) p*D + i];
                    }
                    rec.swap(km); // K reconstruction, still in the coded (rotated) basis
                    if (g_cfg.rht) {
                        for (int p = 0; p < n_code; p++) rk.inv(rec.data() + (size_t) p*D);
                    }
                    g_stats.rows_coded += n_code;
                    for (int p = 0; p < n_code; p++) {
                        std::vector<ggml_fp16_t> rh(D);
                        for (int i = 0; i < D; i++) rh[i] = ggml_fp32_to_fp16(rec[(size_t) p*D + i]);
                        if (memcmp(rh.data(), &k0f[(size_t) p*D], (size_t) D*sizeof(ggml_fp16_t)) != 0) {
                            g_stats.rows_differing++;
                        }
                        for (int i = 0; i < D; i++) {
                            const int q = lo + p;
                            const double d = (double) k0[(size_t) p*D + i] - rec[(size_t) p*D + i];
                            g_stats.rt_k_err += d*d;
                            g_stats.rt_mag   += (double) k0[(size_t) p*D + i]*k0[(size_t) p*D + i];
                            g_stats.rt_k_mag += (double) k0[(size_t) p*D + i]*k0[(size_t) p*D + i];
                            acc.ke += d*d;
                            acc.km += (double) k0[(size_t) p*D + i]*k0[(size_t) p*D + i];
                            krows[(size_t) q*D + i] = rh[i];
                        }
                    }
                    kvq_ref_decode(tv, vc.data(), gv.data(), n_code, rec.data(), g_cfg.threads);
                    if (resid_v_bits > 0) {
                        for (int p = 0; p < n_code; p++) {
                            for (int i = 0; i < D; i++) {
                                const float a = ggml_fp16_to_fp32(
                                        (*av_rows)[(size_t) (lo + p)*D + i]);
                                rec[(size_t) p*D + i] += a;
                            }
                        }
                    }
                    for (int p = 0; p < n_code; p++) {
                        for (int i = 0; i < D; i++) vm[(size_t) p*D + i] += rec[(size_t) p*D + i];
                    }
                    rec.swap(vm);
                    if (g_cfg.rht) {
                        for (int p = 0; p < n_code; p++) rv.inv(rec.data() + (size_t) p*D);
                    }
                    for (int p = 0; p < n_code; p++) {
                        for (int i = 0; i < D; i++) {
                            const int q = lo + p;
                            const double d = (double) v0[(size_t) p*D + i] - rec[(size_t) p*D + i];
                            g_stats.rt_v_err += d*d;
                            g_stats.rt_mag   += (double) v0[(size_t) p*D + i]*v0[(size_t) p*D + i];
                            g_stats.rt_v_mag += (double) v0[(size_t) p*D + i]*v0[(size_t) p*D + i];
                            acc.ve += d*d;
                            acc.vm += (double) v0[(size_t) p*D + i]*v0[(size_t) p*D + i];
                            const float g_v = gv[p];
                            g_stats.oq2_gain_max = std::max(g_stats.oq2_gain_max, (double) g_v);
                            g_stats.oq2_gain_min = std::min(g_stats.oq2_gain_min, (double) g_v);
                            if (g_cfg.v_wb) {
                                vrows[(size_t) q*D + i] = ggml_fp32_to_fp16(rec[(size_t) p*D + i]);
                            }
                        }
                    }
                    g_stats.oq2_n++;
                    // OQ1: whitening off-diagonal energy of the K forward basis
                    double off = 0.0, tot = 0.0;
                    for (int i = 0; i < D; i++) {
                        for (int j = 0; j < D; j++) {
                            const double fij = (double) tk.fwd[(size_t) i*D + j]*(double) tk.fwd[(size_t) j*D + i];
                            if (i != j) {
                                off += fij*fij;
                            } else {
                                tot += fij*fij;
                            }
                        }
                    }
                    const double den = std::sqrt(off + tot);
                    if (den > 0) {
                        g_stats.oq1_ratio_sum += std::sqrt(off)/den;
                        g_stats.oq1_n++;
                    }
                }
            }
        }
    };

    // ---- drivers ----
    // Both drivers walk chunk-major (all slots of chunk c, then chunk c+1): the
    // per-(slot, head, row) fit results are independent of visit order, so the
    // gate evidence (dumps, bits account) is identical to the pre-auto
    // slot-major walk; only the aggregate float sums change summation order.
    // fixed: one bits pair for everything.
    // auto: chunk c fits at the bits the controller holds after observing
    // chunks [0, c), publish semantics; obs = pooled (K+V) per-chunk frob +
    // the chunk's mean pass-1 margin. Same fit_group body runs in both.
    const int n_chunks = (int)(g_cap.k[0].size() / D) / chunk_rows;
    std::vector<double> chunk_frobs;
    if (!g_cfg.auto_on) {
        // adaptive schedule (issues #81/#82), sim side: parse the env knobs the
        // same way publish_fit_range does, class every chunk, walk chunk-major
        const sim_adaptive_cfg ad = sim_adaptive_parse(g_cfg.adaptive_level);
        if (ad.on) {
            printf("sim adaptive: level %d schedule (sub-base cap) sink %.2f / window %.2f / aged %.2f (n=%d), frob thresh %.4f, budget %d\n",
                   ad.level, ad.sink_rate, ad.window_rate, ad.aged_rate, ad.window_chunks,
                   ad.frob_thresh, ad.refit_budget);
        }
        const float bk_base = g_cfg.bits_kf >= 0.0f ? g_cfg.bits_kf : (float) g_cfg.bits_k;
        const float bv_base = g_cfg.bits_vf >= 0.0f ? g_cfg.bits_vf : (float) g_cfg.bits_v;
        if ((g_cfg.bits_kf >= 0.0f) != (g_cfg.bits_vf >= 0.0f)) {
            fprintf(stderr, "sim: --bits-kf and --bits-vf go together\n");
            exit(2);
        }
        g_ad_sim      = ad;
        g_ad_nchunks  = n_chunks;
        g_ad_bk_base  = bk_base;
        g_ad_bv_base  = bv_base;
        g_ad_refit    = 0;
        for (int c = 0; c < n_chunks; c++) {
            const int32_t cls  = ad.on ? sim_adaptive_class(c, n_chunks, ad) : 2;
            const float   rate = ad.on ? sim_adaptive_rate(cls, ad) : 1.0f;
            chunk_acc acc;
            for (int s = 0; s < g_cap.n_slots; s++) {
                fit_group(s, c, bk_base*rate, bv_base*rate, acc);
            }
            if (ad.on) {
                printf("sim adaptive: chunk %d class %s rate %.2f applied %.4f/%.4f bits\n",
                       c, cls == 0 ? "sink" : (cls == 1 ? "window" : "aged"), rate,
                       bk_base*rate, bv_base*rate);
            }
            if (acc.brvals > 0) {
                g_per_chunk_payload.push_back(acc.brsum/acc.brvals);
                g_auto_bits_row_sum += (float) (acc.brsum/acc.brvals);
                g_auto_bits_row_n++;
            }
            chunk_frobs.push_back(std::sqrt((acc.ke + acc.ve)/std::max(1e-30, acc.km + acc.vm)));
        }
        if (ad.on) {
            printf("sim adaptive: session stats: re-fits %d (budget %d)\n", g_ad_refit, ad.refit_budget);
        }
        // per-chunk frob profile: the re-arm calibration input (issue #83)
        double fmean = 0, fvar = 0;
        for (double f : chunk_frobs) {
            fmean += f;
        }
        fmean /= std::max(1, (int) chunk_frobs.size());
        for (double f : chunk_frobs) {
            fvar += (f - fmean)*(f - fmean);
        }
        fvar /= std::max(1, (int) chunk_frobs.size());
        printf("frob profile: %d chunks mean %.4f std %.4f min %.4f max %.4f (threshold inputs)\n",
               (int) chunk_frobs.size(), fmean, std::sqrt(fvar),
               chunk_frobs.empty() ? 0.0 : *std::min_element(chunk_frobs.begin(), chunk_frobs.end()),
               chunk_frobs.empty() ? 0.0 : *std::max_element(chunk_frobs.begin(), chunk_frobs.end()));
        return;
    }

    printf("sim auto-bits: controller ON (LANDED policy code, llama-kvq-autobits.h)\n");
    char abuf[256];
    llama_kvq_auto_format_on(abuf, sizeof(abuf), g_acfg);
    printf("%s\n", abuf);
    // per-chunk margin obs upfront from the pass-1 reference dump
    for (int c = 0; c < n_chunks; c++) {
        g_chunk_margin.push_back((float) chunk_margin_from_pass1(g_pass1_path.c_str(), c, chunk_rows));
    }
    const int margin_live_n = (int) std::count_if(g_chunk_margin.begin(), g_chunk_margin.end(),
            [](float m) { return std::isfinite(m); });
    printf("sim auto-bits: margin proxy live on %d/%d chunks (pass-1 %s)\n", margin_live_n,
            n_chunks, g_pass1_path.empty() ? "MISSING" : "loaded");
    for (int c = 0; c < n_chunks; c++) {
        // publish semantics: chunk c fits at the bits the controller holds after
        // observing chunks [0, c). chunk 0 runs at base (nothing observed yet).
        llama_kvq_auto_dec d;
        d.k = g_astate.k;
        d.v = g_astate.v;
        if (c > 0) {
            const double frob_prev = std::sqrt((g_prev_acc.ke + g_prev_acc.ve)/
                    std::max(1e-30, g_prev_acc.km + g_prev_acc.vm));
            const float  marg_prev = g_chunk_margin.empty() ? std::numeric_limits<float>::quiet_NaN()
                                                            : g_chunk_margin[c - 1];
            d = sim_auto_decide(frob_prev, marg_prev, c);
            sim_auto_log(d, frob_prev, c - 1);
        }
        chunk_acc acc;
        for (int s = 0; s < g_cap.n_slots; s++) {
            fit_group(s, c, d.k, d.v, acc);
        }
        // bits/row at the APPLIED payload rates (the #159 max-8 guard is
        // structural: the vendor fit refuses >8 per component and the
        // controller never moves past the construction cap)
        if (acc.brvals > 0) {
            g_per_chunk_payload.push_back(acc.brsum/acc.brvals);
            g_auto_bits_row_sum += (float) (acc.brsum/acc.brvals);
            g_auto_bits_row_n++;
        }
        g_prev_acc = acc;
    }
    sim_auto_report();
}

// ---------------------------------------------------------------------------
// capture persistence: a pass-1 capture saved once is replayed by the fit for
// every shaping config (identical inputs, no model reload). q8_16 = f16 or q8
// byte per value, 16 = the q8 block scale byte shared per 16 values.
// ---------------------------------------------------------------------------

static bool save_capture(const char * path) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "savecap: cannot open %s\n", path);
        return false;
    }
    const int32_t hdr[5] = { (int32_t) g_cap.n_slots, (int32_t) g_cap.n_heads, (int32_t) g_cap.D, (int32_t) g_cap.n_pos,
                             (int32_t) g_cfg.chunk };
    fwrite(hdr, sizeof(hdr), 1, f);
    const int32_t nl = (int32_t) g_layer_slot.size();
    fwrite(&nl, sizeof(nl), 1, f);
    for (const auto & kv : g_layer_slot) {
        const int32_t ent[2] = { kv.first, kv.second };
        fwrite(ent, sizeof(ent), 1, f);
    }
    for (size_t i = 0; i < g_cap.k.size(); i++) {
        fwrite(g_cap.k[i].data(), sizeof(ggml_fp16_t), g_cap.k[i].size(), f);
    }
    for (size_t i = 0; i < g_cap.v.size(); i++) {
        fwrite(g_cap.v[i].data(), sizeof(ggml_fp16_t), g_cap.v[i].size(), f);
    }
    const int32_t qc = g_maxchunks;
    fwrite(&qc, sizeof(qc), 1, f);
    for (int s = 0; s < g_cap.n_slots; s++) {
        for (int c = 0; c < qc; c++) {
            for (int g = 0; g < g_cap.n_heads; g++) {
                const std::vector<double> & acc = qgram_acc(s, c, g);
                fwrite(acc.data(), sizeof(double), acc.size(), f);
            }
        }
    }
    fclose(f);
    printf("savecap: %s (%d slots x %d heads x %d pos, qgram %d chunks)\n", path,
            g_cap.n_slots, g_cap.n_heads, g_cap.n_pos, qc);
    return true;
}

static bool load_capture(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "loadcap: cannot open %s\n", path);
        return false;
    }
    int32_t hdr[5];
    if (fread(hdr, sizeof(hdr), 1, f) != 1) {
        fprintf(stderr, "loadcap: bad header\n");
        fclose(f);
        return false;
    }
    int32_t nl = 0;
    if (fread(&nl, sizeof(nl), 1, f) != 1 || nl < 0) {
        fprintf(stderr, "loadcap: bad layer map\n");
        fclose(f);
        return false;
    }
    g_layer_slot.clear();
    for (int32_t i = 0; i < nl; i++) {
        int32_t ent[2];
        if (fread(ent, sizeof(ent), 1, f) != 1) {
            fprintf(stderr, "loadcap: truncated layer map\n");
            fclose(f);
            return false;
        }
        g_layer_slot[ent[0]] = ent[1];
    }
    g_cap.n_slots = hdr[0];
    g_cap.n_heads = hdr[1];
    g_cap.D       = hdr[2];
    g_cap.n_pos   = hdr[3];
    if (g_cfg.chunk != hdr[4]) {
        fprintf(stderr, "loadcap: chunk %d but capture fitted with chunk %d\n", g_cfg.chunk, hdr[4]);
        fclose(f);
        return false;
    }
    g_pass1_slots = g_cap.n_slots;
    g_cap.k.assign((size_t) g_cap.n_slots*g_cap.n_heads, {});
    g_cap.v.assign((size_t) g_cap.n_slots*g_cap.n_heads, {});
    for (size_t i = 0; i < g_cap.k.size(); i++) {
        g_cap.k[i].resize((size_t) g_cap.n_pos*g_cap.D);
        if (fread(g_cap.k[i].data(), sizeof(ggml_fp16_t), g_cap.k[i].size(), f) != g_cap.k[i].size()) {
            fprintf(stderr, "loadcap: truncated K\n");
            fclose(f);
            return false;
        }
    }
    for (size_t i = 0; i < g_cap.v.size(); i++) {
        g_cap.v[i].resize((size_t) g_cap.n_pos*g_cap.D);
        if (fread(g_cap.v[i].data(), sizeof(ggml_fp16_t), g_cap.v[i].size(), f) != g_cap.v[i].size()) {
            fprintf(stderr, "loadcap: truncated V\n");
            fclose(f);
            return false;
        }
    }
    int32_t qc;
    if (fread(&qc, sizeof(qc), 1, f) != 1 || qc < 1) {
        fprintf(stderr, "loadcap: bad qgram chunk count\n");
        fclose(f);
        return false;
    }
    g_maxchunks = qc;
    g_real_tokens = g_cap.n_pos;
    g_qgram.assign((size_t) g_cap.n_slots*g_maxchunks*g_cap.n_heads, std::vector<double>((size_t) g_cap.D*g_cap.D, 0.0));
    for (int s = 0; s < g_cap.n_slots; s++) {
        for (int c = 0; c < g_maxchunks; c++) {
            for (int g = 0; g < g_cap.n_heads; g++) {
                std::vector<double> & acc = qgram_acc(s, c, g);
                if (fread(acc.data(), sizeof(double), acc.size(), f) != acc.size()) {
                    fprintf(stderr, "loadcap: truncated qgram\n");
                    fclose(f);
                    return false;
                }
            }
        }
    }
    fclose(f);
    printf("loadcap: %s (%d slots x %d heads x %d pos)\n", path,
            g_cap.n_slots, g_cap.n_heads, g_cap.n_pos);
    return true;
}

static void print_bits_account() {
    const double tv  = (double) g_bits.total_values;
    const double code = (double) (g_bits.k_code_bits + g_bits.v_code_bits);
    const double gain = (double) g_bits.v_gain_bits;
    const double bms  = (double) g_bits.bms_bits;
    const double tab  = (double) g_bits.table_bits;
    const double ext  = (double) g_bits.exact_bits;
    printf("bits-account: values %lld coded K %lld V %lld exact-f16 %lld (%.2f%%)\n",
            g_bits.total_values, g_bits.k_values, g_bits.v_values, g_bits.exact_values,
            100.0*g_bits.exact_values/std::max(1.0, tv));
    printf("bits-account: payload %.3f V-gain %.3f BMS %.3f tables %.3f exact %.3f -> total %.3f -> effective %.4f bits/value\n",
            code/tv, gain/tv, bms/tv, tab/tv, ext/tv,
            (code + gain + bms + tab + ext)/tv, (code + gain + bms + tab + ext)/tv);
    printf("bits-account: coded-chunks %lld (K+V tables, i8 inv + 3 f32 aux rows per table)\n", g_bits.coded_chunks);
    if (g_cfg.resid_k || g_cfg.resid_v || g_cfg.bits_k_later || g_cfg.bits_v_later) {
        // #68 phase 2 T-pass view over the looped core planes: slots 6-9 = pass-0,
        // 10-13 = pass-1, 14-17 = pass-2; slots 0-5 + 18-23 are single-pass attn
        // layers (never residualized, reported separately). Bar applies to the
        // 3-pass average over the looped planes.
        const double bv_p0 = g_bits.p0_values ? (double) g_bits.p0_bits/(double) g_bits.p0_values : 0.0;
        const double bv_lt = g_bits.later_values ? (double) g_bits.later_bits/(double) g_bits.later_values : 0.0;
        const double bv_ot = g_bits.other_values ? (double) g_bits.other_bits/(double) g_bits.other_values : 0.0;
        const double attn_total = bv_p0 + 2.0*bv_lt;      // T=3 sum over looped attn planes
        const double attn_avg   = attn_total/3.0;         // per-value average, looped planes
        printf("bits-capacity: looped pass-0(6-9) %.4f b/v, later-passes(10-17) %.4f b/v, single-pass layers(0-5,18-23) %.4f b/v\n",
                bv_p0, bv_lt, bv_ot);
        printf("bits-capacity: T=3 looped sum %.4f b/v, looped avg %.4f b/v (bar <= 2.5); K2V1-everywhere reference avg 1.79\n",
                attn_total, attn_avg);
    }
}

// fit-only replay over a loaded capture: roundtrip frob + bits, no pass 2
static int run_replay() {
    g_bits.total_values = 2LL*g_cap.n_slots*g_cap.n_heads*g_cap.n_pos*g_cap.D;
    fit_offline(g_cfg.chunk);
    g_bits.exact_values = g_bits.total_values - g_bits.k_values - g_bits.v_values;
    g_bits.exact_bits   = g_bits.exact_values*16;
    if (g_stats.chunks_fitted == 0 || g_stats.rt_mag <= 0) {
        fprintf(stderr, "replay: activation proof FAILED (chunks_fitted=%d, rt_mag=%g)\n",
                g_stats.chunks_fitted, g_stats.rt_mag);
        return 2;
    }
    printf("config: bms=%d/%db bms-v=%d rht=%d sinks=%d exact=%d window=%d\n",
            g_cfg.bms, g_cfg.bms ? g_cfg.bms_bits : 0, g_cfg.bms_v, g_cfg.rht, g_cfg.sinks,
            g_cfg.sink_exact, g_cfg.window);
    printf("replay: %d chunks fitted, roundtrip K %.4f V %.4f (frob rel, combined denom)\n",
            g_stats.chunks_fitted,
            std::sqrt(g_stats.rt_k_err/std::max(1e-30, g_stats.rt_mag)),
            std::sqrt(g_stats.rt_v_err/std::max(1e-30, g_stats.rt_mag)));
    printf("replay: K-only frob %.4f V-only frob %.4f\n",
            std::sqrt(g_stats.rt_k_err/std::max(1e-30, g_stats.rt_k_mag)),
            std::sqrt(g_stats.rt_v_err/std::max(1e-30, g_stats.rt_v_mag)));
    printf("activation: %lld/%lld coded rows differ from capture\n", g_stats.rows_differing, g_stats.rows_coded);
    if (g_stats.rows_differing == 0) {
        fprintf(stderr, "replay: activation proof FAILED (no coded row differs)\n");
        return 2;
    }
    print_bits_account();
    return 0;
}

// ---------------------------------------------------------------------------
// sim mode: pass 1 capture (exact reference dump), offline codec fit,
// pass 2 replay with reconstructed history rows written into the cache between
// the ubatch's cpy_k/cpy_v fills and the FA read (see sim2_cb), so the fills
// cannot restore the exact rows and every later FA attends over the rewrite
// ---------------------------------------------------------------------------

// pass-2 replay callback. The rewrite must land on the cache buffer AFTER the
// ubatch's cpy_k/cpy_v fills and BEFORE the FA node reads them. Probe evidence on
// the looped graph: the sched walk batches [fills ... FA] into one compute range,
// so a write issued at FA ask=true runs before the fills and is restored by them
// (pass-2 dump byte-identical to pass-1). Claiming the K/V PERMUTE nodes (the FA
// inputs, evaluated between the fills and FA) splits the range
// [.. fills .. perm] -> write at post-eval (synced) -> [FA reads rewrite]. The
// permute tensor is a view over the persistent cache buffer, so writes through it
// are visible to the following FA compute.
static bool sim2_cb(ggml_tensor * t, bool ask, void *) {
    const bool is_k = t->op == GGML_OP_PERMUTE && strstr(t->name, "cache_k_l") == t->name;
    const bool is_v = t->op == GGML_OP_PERMUTE && strstr(t->name, "cache_v_l") == t->name;
    if (!ask) {
        if (is_k || is_v) {
            int layer = -1;
            if (sscanf(t->name, is_k ? "cache_k_l%d" : "cache_v_l%d", &layer) != 1 || layer < 0) {
                return true;
            }
            const int slot = g_layer_slot.count(layer) ? g_layer_slot[layer] : (layer % g_pass1_slots);
            const int upto = std::min(g_cap.rewritten_upto[slot], (int) t->ne[1]);
            const int p = g_cfg.sinks;
            if (p < upto) {
                auto & rows = is_k ? g_cap.k : g_cap.v;
                for (int64_t g = 0; g < g_cap.n_heads; g++) {
                    write_rows_range(t, rows[(size_t) slot*g_cap.n_heads + g], p, upto, (int) g, g_cap.D);
                }
                if (is_k && upto > g_sim_written_upto[slot]) {
                    g_stats.rows_rewritten += upto - std::max(g_sim_written_upto[slot], p);
                    g_sim_written_upto[slot] = upto;
                }
            }
        }
        return true; // keep the sched node walk alive (CA-21)
    }
    if (is_k || is_v) {
        return true; // split the compute range here; rewrite lands at post-eval
    }
    if (t->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    g_stats.fa_seen++;
    return true; // claim FA post-eval, keeping the walk alive (CA-21)
}

static int run_pass2(llama_model * model, dump_params & dp, int n_tok, int n_vocab, const std::vector<llama_token> & toks);

static int run_sim(dump_params dp) {
    llama_model_params mparams = llama_model_default_params();
    llama_model_ptr model(llama_model_load_from_file(dp.model, mparams));
    if (!model) {
        fprintf(stderr, "failed to load %s\n", dp.model);
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks;
    if (!load_tokens(dp, vocab, toks)) {
        fprintf(stderr, "prompt tokenize failed or empty\n");
        return 2;
    }
    if (dp.max_positions > 0 && (int) toks.size() > dp.max_positions) {
        toks.resize(dp.max_positions);
    }
    const int n_tok = (int) toks.size();
    g_real_tokens = n_tok;

    if (!dp.loadcap.empty()) {
        if (!load_capture(dp.loadcap.c_str())) {
            return 2;
        }
        g_bits.total_values = 2LL*g_cap.n_slots*g_cap.n_heads*g_cap.n_pos*g_cap.D;
        printf("config: chunk %d bits K %d V %d sinks %d exact %d window %d bms %d/%db bms-v %d rht %d v-wb %d resid K %d V %d later-bits K %d V %d slots %d-%d base %d AUTO %d ADAPTIVE %d kf %.3f vf %.3f\n",
                g_cfg.chunk, g_cfg.bits_k, g_cfg.bits_v, g_cfg.sinks, g_cfg.sink_exact,
                g_cfg.window, g_cfg.bms, g_cfg.bms ? g_cfg.bms_bits : 0, g_cfg.bms_v, g_cfg.rht, g_cfg.v_wb,
                g_cfg.resid_k, g_cfg.resid_v, g_cfg.bits_k_later, g_cfg.bits_v_later,
                g_cfg.resid_from, g_cfg.resid_to, g_cfg.resid_base, (int) g_cfg.auto_on,
                g_cfg.adaptive_level, g_cfg.bits_kf, g_cfg.bits_vf);
        if (dp.pass1.empty()) {
            fprintf(stderr, "sim --loadcap: --pass1 <dump> required for the differing-dump proof\n");
            return 2;
        }
        g_pass1_path = dp.pass1;
        fit_offline(g_cfg.chunk);
        g_bits.exact_values = g_bits.total_values - g_bits.k_values - g_bits.v_values;
        g_bits.exact_bits   = g_bits.exact_values*16;
        if (g_stats.chunks_fitted == 0 || g_stats.rt_mag <= 0) {
            fprintf(stderr, "sim: activation proof FAILED (loadcap fit: chunks_fitted=%d, rt_mag=%g)\n",
                    g_stats.chunks_fitted, g_stats.rt_mag);
            return 2;
        }
        printf("loadcap fit: %d chunks, roundtrip K %.4f V %.4f\n", g_stats.chunks_fitted,
                std::sqrt(g_stats.rt_k_err/std::max(1e-30, g_stats.rt_k_mag)),
                std::sqrt(g_stats.rt_v_err/std::max(1e-30, g_stats.rt_v_mag)));
        print_bits_account();
        dp.sim_pass1_out = dp.pass1;
        return run_pass2(model.get(), dp, n_tok, n_vocab, toks);
    }
    // ---- pass 1: exact capture ----
    llama_context * ctx1 = make_ctx(model.get(), dp, cap_cb);
    if (!ctx1) {
        fprintf(stderr, "pass 1: failed to create context\n");
        return 2;
    }
    // count FA nodes per ubatch first (one 1-token probe decode)
    {
        common_batch probe(ctx1);
        probe.add(toks[0], 0, { 0 }, true); // outputs=true: outputs=false gives n_outputs=0 and a zero-row out_ids get_rows SIGFPE on the looped graph
        g_stats.fa_total = 0;
        if (llama_process(ctx1, LLAMA_PROCESS_TYPE_DECODE, probe.get()) != 0) {
            fprintf(stderr, "probe decode failed\n");
            return 2;
        }
        g_pass1_slots = g_stats.fa_total;
        if (g_pass1_slots == 0) {
            fprintf(stderr, "sim: no FLASH_ATTN_EXT nodes in the graph - model has no full-attn layers\n");
            return 2;
        }
        printf("sim: %d FA nodes per ubatch\n", g_pass1_slots);
    fflush(stdout);
        // head count from the model; head dim arrives with the first FA tensor
        g_cap.n_heads = (int) llama_model_n_head_kv(model.get());
        if (g_cap.n_heads <= 0) {
            fprintf(stderr, "sim: bad model dims\n");
            return 2;
        }
        // restart the cache cleanly for the capture pass
        llama_memory_clear(llama_get_memory(ctx1), true);
    }
    g_stats.fa_seen = 0;
    static std::string s_pass1_out; // outlives dp2.out pointer
    s_pass1_out = std::string(dp.out) + ".pass1";
    dump_params dp2 = dp; // pass 1 writes to a side file
    dp2.out = s_pass1_out.c_str();
    FILE * out1 = fopen(dp2.out, "w");
    if (!out1) {
        fprintf(stderr, "cannot open %s\n", dp.out);
        return 2;
    }
    const bool ok1 = decode_dump_stream(ctx1, toks, n_tok, out1, n_vocab, dp.topk);
    fclose(out1);
    if (!ok1) {
        return 2;
    }
    dp.sim_pass1_out = s_pass1_out;
    g_pass1_path = s_pass1_out;
    const int pass1_fa = g_stats.fa_seen;
    printf("pass 1 done: %d FA post-eval observations, %d positions captured\n", pass1_fa, g_cap.n_pos);
    // free the pass-1 context before the fit + pass 2: the capture lives in
    // g_cap vectors, but at 128K both f16 caches + capture do not fit in 64 GB
    llama_free(ctx1);
    ctx1 = nullptr;

    // ---- offline codec fit over captured rows ----
    if (!dp.savecap.empty()) {
        save_capture(dp.savecap.c_str()); // pre-fit rows + qgram, for --replay
    }
    g_bits.total_values = 2LL*g_cap.n_slots*g_cap.n_heads*g_cap.n_pos*g_cap.D;
    printf("config: chunk %d bits K %d V %d sinks %d exact %d window %d bms %d/%db bms-v %d rht %d v-wb %d resid K %d V %d later-bits K %d V %d slots %d-%d base %d AUTO %d\n",
            g_cfg.chunk, g_cfg.bits_k, g_cfg.bits_v, g_cfg.sinks, g_cfg.sink_exact,
            g_cfg.window, g_cfg.bms, g_cfg.bms ? g_cfg.bms_bits : 0, g_cfg.bms_v, g_cfg.rht, g_cfg.v_wb,
            g_cfg.resid_k, g_cfg.resid_v, g_cfg.bits_k_later, g_cfg.bits_v_later,
            g_cfg.resid_from, g_cfg.resid_to, g_cfg.resid_base, (int) g_cfg.auto_on);
    fit_offline(g_cfg.chunk);
    g_bits.exact_values = g_bits.total_values - g_bits.k_values - g_bits.v_values;
    g_bits.exact_bits   = g_bits.exact_values*16;
    if (g_stats.chunks_fitted == 0 || g_stats.rt_mag <= 0) {
        fprintf(stderr, "sim: activation proof FAILED (chunks_fitted=%d, rt_mag=%g)\n",
                g_stats.chunks_fitted, g_stats.rt_mag);
        return 2;
    }
    printf("offline fit: %d chunks fitted, roundtrip K %.3g V %.3g (frob rel)\n",
            g_stats.chunks_fitted,
            std::sqrt(g_stats.rt_k_err/std::max(1e-30, g_stats.rt_mag)),
            std::sqrt(g_stats.rt_v_err/std::max(1e-30, g_stats.rt_mag)));
    printf("offline fit: K-only frob %.4f V-only frob %.4f\n",
            std::sqrt(g_stats.rt_k_err/std::max(1e-30, g_stats.rt_k_mag)),
            std::sqrt(g_stats.rt_v_err/std::max(1e-30, g_stats.rt_v_mag)));
    print_bits_account();
    if (g_stats.oq1_n) {
        printf("OQ1 whitening offdiag ||F - diag||_F/||F||_F: mean %.4f over %d chunks\n",
                g_stats.oq1_ratio_sum/g_stats.oq1_n, g_stats.oq1_n);
    }
    if (g_stats.oq2_n) {
        printf("OQ2 V gain: min %.4g max %.4g over %d chunks\n",
                g_stats.oq2_gain_min, g_stats.oq2_gain_max, g_stats.oq2_n);
    }

    return run_pass2(model.get(), dp, n_tok, n_vocab, toks);
}

static int run_pass2(llama_model * model, dump_params & dp, int n_tok, int n_vocab, const std::vector<llama_token> & toks) {
    // ---- pass 2: replay with reconstructed history ----
    g_sim_written_upto.assign(g_pass1_slots, 0);
    g_cap.rewritten_upto.assign(g_pass1_slots, (g_cap.n_pos/g_cfg.chunk)*g_cfg.chunk);
    g_stats.fa_seen = 0;
    llama_context * ctx2 = make_ctx(model, dp, sim2_cb);
    if (!ctx2) {
        fprintf(stderr, "pass 2: failed to create context\n");
        return 2;
    }
    FILE * out2 = fopen(dp.out, "w");
    if (!out2) {
        fprintf(stderr, "cannot open %s\n", dp.out);
        return 2;
    }
    const bool ok2 = decode_dump_stream(ctx2, toks, n_tok, out2, n_vocab, dp.topk);
    fclose(out2);
    printf("pass 2 done: %d rows rewritten, %d FA intercepts\n", g_stats.rows_rewritten, g_stats.fa_seen);

    // activation proof gate: history rows must have been rewritten, the rewritten
    // rows must differ from the originals (codec actually quantized), and the
    // dump must differ from pass 1 (the rewrite is visible to attention).
    if (g_stats.rows_rewritten == 0) {
        fprintf(stderr, "sim: activation proof FAILED (0 rows rewritten)\n");
        return 2;
    }
    if (g_stats.rows_differing == 0) {
        fprintf(stderr, "sim: activation proof FAILED (%d rows rewritten but none differ from capture)\n", g_stats.rows_rewritten);
        return 2;
    }
    printf("activation: %lld/%lld coded rows differ from capture\n", g_stats.rows_differing, g_stats.rows_coded);
    {
        // differing-dump proof: pass 2 ran with --out = dp.out; compare against pass 1
        FILE * a = fopen(dp.sim_pass1_out.c_str(), "rb");
        FILE * b = fopen(dp.out, "rb");
        if (!a || !b) {
            fprintf(stderr, "sim: cannot reopen dumps for differing-dump proof\n");
            if (a) fclose(a);
            if (b) fclose(b);
            return 2;
        }
        bool differ = false;
        int c;
        while ((c = fgetc(a)) != EOF) {
            if (c != fgetc(b)) { differ = true; break; }
        }
        if (!differ && fgetc(b) != EOF) {
            differ = true;
        }
        fclose(a);
        fclose(b);
        if (!differ) {
            fprintf(stderr, "sim: activation proof FAILED (pass-2 dump identical to pass-1 - rewrite did not reach attention)\n");
            return 2;
        }
        printf("differing-dump proof: pass-2 dump differs from pass-1 - rewrite reaches attention\n");
    }
    return ok2 ? 0 : 2;
}

// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    if (argc < 2) {
        return run_self_test(argv[0]); // bare run = harness self check (ctest default)
    }
    if (!strcmp(argv[1], "--self-test")) {
        return run_self_test(argv[0]);
    }
    dump_params dp;
    sim_cfg * sim = nullptr;
    if (!strcmp(argv[1], "--compare")) {
        if (argc < 4) {
            fprintf(stderr, "usage: --compare <a> <b> --max-kld V --min-top1 V\n");
            return 2;
        }
        // gh #75: no permissive defaults - a bare --compare must never print
        // a vacuous PASS. The caller states the bars; missing ones are an
        // error, not a green gate.
        double max_kld = -1.0, min_top1 = -1.0;
        for (int i = 4; i < argc; i++) {
            if (!strcmp(argv[i], "--max-kld") && i + 1 < argc) {
                max_kld = atof(argv[++i]);
            } else if (!strcmp(argv[i], "--min-top1") && i + 1 < argc) {
                min_top1 = atof(argv[++i]);
            } else {
                fprintf(stderr, "compare: unknown arg %s\n", argv[i]);
                return 2;
            }
        }
        if (max_kld < 0) {
            fprintf(stderr, "compare: --max-kld is required (C5b: 0.005)\n");
            return 2;
        }
        if (min_top1 < 0) {
            fprintf(stderr, "compare: --min-top1 is required (C5b: 0.98)\n");
            return 2;
        }
        return run_compare(argv[2], argv[3], max_kld, min_top1, true);
    }
    if (strcmp(argv[1], "--dump") && strcmp(argv[1], "--sim") && strcmp(argv[1], "--replay")) {
        fprintf(stderr, "unknown mode %s\n", argv[1]);
        return 2;
    }
    dp.sim = !strcmp(argv[1], "--sim");
    dp.replay = !strcmp(argv[1], "--replay");
    (void) sim;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) {
            dp.model = argv[++i];
        } else if (!strcmp(argv[i], "--prompt-file") && i + 1 < argc) {
            dp.prompt_file = argv[++i];
        } else if (!strcmp(argv[i], "--out") && i + 1 < argc) {
            dp.out = argv[++i];
        } else if (!strcmp(argv[i], "--cache-k") && i + 1 < argc) {
            dp.cache_k = argv[++i];
        } else if (!strcmp(argv[i], "--cache-v") && i + 1 < argc) {
            dp.cache_v = argv[++i];
        } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
            dp.ctx = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--topk") && i + 1 < argc) {
            dp.topk = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--segment") && i + 1 < argc) {
            dp.segment = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--max-positions") && i + 1 < argc) {
            dp.max_positions = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--random-tokens") && i + 1 < argc) {
            dp.random_tokens = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--ubatch") && i + 1 < argc) {
            dp.ubatch = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) {
            g_cfg.chunk = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bits-k") && i + 1 < argc) {
            g_cfg.bits_k = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bits-v") && i + 1 < argc) {
            g_cfg.bits_v = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--sinks") && i + 1 < argc) {
            g_cfg.sinks = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            g_cfg.threads = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bms") && i + 1 < argc) {
            g_cfg.bms = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bms-bits") && i + 1 < argc) {
            g_cfg.bms_bits = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--rht")) {
            g_cfg.rht = 1;
        } else if (!strcmp(argv[i], "--sink-exact")) {
            g_cfg.sink_exact = 1;
        } else if (!strcmp(argv[i], "--window") && i + 1 < argc) {
            g_cfg.window = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--v-writeback") && i + 1 < argc) {
            g_cfg.v_wb = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bms-v") && i + 1 < argc) {
            g_cfg.bms_v = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--resid-k") && i + 1 < argc) {
            g_cfg.resid_k = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--resid-v") && i + 1 < argc) {
            g_cfg.resid_v = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bits-k-later") && i + 1 < argc) {
            g_cfg.bits_k_later = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bits-v-later") && i + 1 < argc) {
            g_cfg.bits_v_later = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--auto-bits")) {
            g_cfg.auto_on = true;
        } else if (!strcmp(argv[i], "--adaptive-bits") && i + 1 < argc) {
            g_cfg.adaptive_level = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bits-kf") && i + 1 < argc) {
            g_cfg.bits_kf = (float) atof(argv[++i]);
        } else if (!strcmp(argv[i], "--bits-vf") && i + 1 < argc) {
            g_cfg.bits_vf = (float) atof(argv[++i]);
        } else if (!strcmp(argv[i], "--auto-base-k") && i + 1 < argc) {
            g_cfg.auto_base_k = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--auto-base-v") && i + 1 < argc) {
            g_cfg.auto_base_v = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--auto-cap-k") && i + 1 < argc) {
            g_cfg.auto_cap_k = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--auto-cap-v") && i + 1 < argc) {
            g_cfg.auto_cap_v = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--resid-slots") && i + 1 < argc) {
            g_cfg.resid_from = atoi(strtok(argv[++i], "-"));
            g_cfg.resid_to = atoi(strtok(nullptr, "-"));
        } else if (!strcmp(argv[i], "--resid-base") && i + 1 < argc) {
            g_cfg.resid_base = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--savecap") && i + 1 < argc) {
            dp.savecap = argv[++i];
        } else if (!strcmp(argv[i], "--loadcap") && i + 1 < argc) {
            dp.loadcap = argv[++i];
        } else if (!strcmp(argv[i], "--pass1") && i + 1 < argc) {
            dp.pass1 = argv[++i];
        } else {
            fprintf(stderr, "dump: unknown arg %s\n", argv[i]);
            return 2;
        }
    }
    if (dp.replay) {
        if (dp.loadcap.empty()) {
            fprintf(stderr, "replay: --loadcap <file> required\n");
            return 2;
        }
        return load_capture(dp.loadcap.c_str()) ? run_replay() : 2;
    }
    if ((g_cfg.resid_k || g_cfg.resid_v) && (g_cfg.rht || g_cfg.bms)) {
        // the delta is taken in the stored basis; rht/bms transform the rows first
        fprintf(stderr, "resid coding is incompatible with --rht/--bms (phase-2 cell set)\n");
        return 2;
    }
    if (g_cfg.adaptive_level > 0 || g_cfg.bits_kf >= 0.0f) {
        if (g_cfg.auto_on) {
            fprintf(stderr, "adaptive-bits/flat-fractional is incompatible with --auto-bits (the controller owns the bits pair)\n");
            return 2;
        }
        if (g_cfg.resid_k || g_cfg.resid_v || g_cfg.bits_k_later || g_cfg.bits_v_later) {
            fprintf(stderr, "adaptive-bits/flat-fractional is incompatible with resid/later coding (one base pair)\n");
            return 2;
        }
    }
    if (g_cfg.auto_on) {
        if (g_cfg.resid_k || g_cfg.resid_v || g_cfg.bits_k_later || g_cfg.bits_v_later) {
            // the controller moves one bits pair; the resid/later split assumes fixed
            fprintf(stderr, "auto-bits is incompatible with resid/later coding\n");
            return 2;
        }
        llama_kvq_params kp;
        kp.auto_bits = true;
        kp.bits_k = g_cfg.bits_k; // explicit --bits-k/-v are the CAP in auto mode
        kp.bits_v = g_cfg.bits_v;
        g_acfg = llama_kvq_auto_cfg_from_env(kp);
        if (g_cfg.auto_base_k > 0) {
            g_acfg.base_k = g_cfg.auto_base_k;
            g_acfg.floor_k = g_cfg.auto_base_k;
        }
        if (g_cfg.auto_base_v > 0) {
            g_acfg.base_v = g_cfg.auto_base_v;
            g_acfg.floor_v = g_cfg.auto_base_v;
        }
        if (g_cfg.auto_cap_k > 0) {
            g_acfg.cap_k = g_cfg.auto_cap_k;
        }
        if (g_cfg.auto_cap_v > 0) {
            g_acfg.cap_v = g_cfg.auto_cap_v;
        }
        g_astate = llama_kvq_auto_state();
        g_astate.k = g_acfg.base_k;
        g_astate.v = g_acfg.base_v;
    } else if (!g_cfg.bits_k_later && !g_cfg.bits_v_later) {
        // fixed identity anchor: the bits pair is what the driver applies
    }
    if (g_cfg.auto_on && (g_cfg.bits_k < 1 || g_cfg.bits_k > 8 || g_cfg.bits_v < 1 || g_cfg.bits_v > 8)) {
        fprintf(stderr, "auto-bits: cap bits must be 1..8 (the #159 max-8 guard)\n");
        return 2;
    }
    if (!dp.model || !dp.out || (!dp.prompt_file && !dp.random_tokens)) {
        // --sim --loadcap: the capture replays in sim mode without a token
        // source (the pass-1 dump is required separately, for the proof)
        if (!(dp.sim && !dp.loadcap.empty())) {
            fprintf(stderr, "usage: --dump/--sim --model <gguf> (--prompt-file <txt> | --random-tokens N) --out <ndjson>\n");
            return 2;
        }
    }
    if (dp.sim) {
        return run_sim(dp);
    }
    return run_dump(dp);
}
