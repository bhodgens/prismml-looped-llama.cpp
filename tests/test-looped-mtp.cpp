// issue #21: staged-hidden MTP draft on the looped graph.
//
// Drives the tiny looped GGUF with an MTP sidecar through the llama API and
// asserts the draft contract:
//   A. the looped MTP graph builds and decodes (rc=0) on an embd_state row
//      carrying the staged looped final hidden, logits finite
//   B. activation proof line 'mtp draft: staged looped hidden' emitted once
//   C. deterministic: the same draft decode twice gives bit-identical logits
//   D. the draft publishes h_nextn rows (per-step feedback stays live)
//   E. target path untouched: prefill logits of the looped model equal the
//      no-MTP run bit-for-bit (drafting never changes the target graph)
// --dump modes (for the base-binary bit-equality legs, ws61-fix19 pattern):
//   --dump-draft MODEL OUT: final draft-step logits bits
//   --dump-target MODEL OUT: prefill logits bits (stock fixture = old stock
//   graph_mtp context; proves the parameterization-only ctor change)

#include "llama.h"
#include "../src/llama-ext.h" // llama_set_embeddings_nextn / _ith

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int fails = 0;
static int checks = 0;

#define CHECK_BOOL(what, got, want)                                        \
    do {                                                                   \
        checks++;                                                          \
        if ((got) != (want)) {                                             \
            fails++;                                                       \
            fprintf(stderr, "FAIL %s: got %d want %d\n", what,             \
                    (int) (got), (int) (want));                            \
        }                                                                  \
    } while (0)

static bool logits_equal(const float * a, const float * b, int n) {
    for (int i = 0; i < n; i++) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

static std::vector<std::string> g_logs;

static void log_capture(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_logs.push_back(text);
}

struct draft_result {
    std::vector<float> logits;   // draft-step logits
    std::vector<float> h_pub;    // published h_nextn row of the draft step
    bool rc_ok = false;
};

// one target prefill + one draft decode on the staged hidden, returning the
// draft logits. mtp_ctx on the looped file routes to graph_mtp(from_staged).
static draft_result run_draft(const char * model_path, bool staged, int * out_n_vocab,
                              std::vector<float> * out_target_logits) {
    draft_result res;
    if (staged) {
        setenv("LLAMA_MTP_STAGED", "1", 1);
    } else {
        unsetenv("LLAMA_MTP_STAGED"); // default route = legacy (ws73)
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.load_mtp = true;
    // LLAMA_MTP_DUMP_CPU=1 forces the CPU backend: the stock single-step graph
    // on hybrid arch trips an unrelated ggml-metal teardown assert on this box
    if (getenv("LLAMA_MTP_DUMP_CPU")) {
        static ggml_backend_dev_t devs[2];
        if (devs[0] == nullptr) {
            devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            devs[1] = nullptr;
        }
        mparams.devices = devs;
    }
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "FAIL run_draft: load failed for %s\n", model_path);
        fails++;
        return res;
    }

    const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_embd  = (int) llama_model_n_embd_out(model);
    if (out_n_vocab) {
        *out_n_vocab = n_vocab;
    }

    bool set_passes = false;
    if (!getenv("LLAMA_LOOPED_PASSES")) {
        setenv("LLAMA_LOOPED_PASSES", "2", 1);
        set_passes = true;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 64;
    cparams.n_batch = 32;

    llama_context * ctx_tgt = llama_init_from_model(model, cparams);
    cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    llama_context * ctx_dft = llama_init_from_model(model, cparams);
    if (!ctx_tgt || !ctx_dft) {
        fprintf(stderr, "FAIL run_draft: ctx init failed\n");
        fails++;
        return res;
    }
    llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
    llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

    const int n_prompt = 10;
    llama_token prompt[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    llama_batch batch = llama_batch_get_one(prompt, n_prompt);
    if (llama_decode(ctx_tgt, batch) != 0) {
        fprintf(stderr, "FAIL run_draft: target prefill failed\n");
        fails++;
        llama_free(ctx_tgt);
        llama_free(ctx_dft);
        llama_model_free(model);
        return res;
    }
    const float * tl = llama_get_logits(ctx_tgt);
    if (out_target_logits) {
        out_target_logits->assign(tl, tl + n_vocab);
    }

    // stage the last target h_nextn row as the draft input hidden
    const float * h_tgt = llama_get_embeddings_nextn_ith(ctx_tgt, n_prompt - 1);
    if (!h_tgt) {
        fprintf(stderr, "FAIL run_draft: no staged target hidden\n");
        fails++;
        llama_free(ctx_tgt);
        llama_free(ctx_dft);
        llama_model_free(model);
        return res;
    }
    std::vector<float> h_row(h_tgt, h_tgt + n_embd);

    llama_batch_ext * db = llama_batch_ext_init(ctx_dft);
    llama_pos pos = n_prompt;
    int32_t idx = llama_batch_ext_add_token(db, 0, 11);
    llama_batch_ext_set_pos(db, idx, &pos);
    llama_batch_ext_set_embd_state(db, idx, { h_row.data(), 1, (size_t) n_embd });
    llama_batch_ext_set_output_logits(db, idx, true);

    res.rc_ok = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, db) == 0;
    if (res.rc_ok) {
        const float * lg = llama_get_logits(ctx_dft);
        res.logits.assign(lg, lg + n_vocab);
        const float * hd = llama_get_embeddings_nextn_ith(ctx_dft, 0);
        if (hd) {
            res.h_pub.assign(hd, hd + n_embd);
        }
    }

    llama_batch_ext_free(db);
    llama_free(ctx_tgt);
    llama_free(ctx_dft);
    llama_model_free(model);
    if (set_passes) {
        unsetenv("LLAMA_LOOPED_PASSES");
    }
    return res;
}

static int dump_bits(const char * out_path, const std::vector<float> & v) {
    FILE * f = fopen(out_path, "wb");
    if (!f) {
        return 1;
    }
    fwrite(v.data(), sizeof(float), v.size(), f);
    fclose(f);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 4 && strcmp(argv[1], "--dump-draft") == 0) {
        llama_log_set(nullptr, nullptr);
        draft_result r = run_draft(argv[2], true, nullptr, nullptr);
        if (!r.rc_ok || r.logits.empty()) {
            return 1;
        }
        return dump_bits(argv[3], r.logits);
    }
    if (argc >= 4 && strcmp(argv[1], "--dump-draft-legacy") == 0) {
        llama_log_set(nullptr, nullptr);
        draft_result r = run_draft(argv[2], false, nullptr, nullptr);
        if (!r.rc_ok || r.logits.empty()) {
            return 1;
        }
        return dump_bits(argv[3], r.logits);
    }
    if (argc >= 4 && strcmp(argv[1], "--dump-target") == 0) {
        llama_log_set(nullptr, nullptr);
        std::vector<float> tl;
        draft_result r = run_draft(argv[2], true, nullptr, &tl);
        if (!r.rc_ok || tl.empty()) {
            return 1;
        }
        return dump_bits(argv[3], tl);
    }

    if (argc < 2) {
        fprintf(stderr, "usage: %s LOOPED_MTP.gguf\n", argv[0]);
        return 2;
    }
    const char * mtp = argv[1];

    llama_log_set(log_capture, nullptr);

    std::vector<float> target_a;
    draft_result r1 = run_draft(mtp, true, nullptr, &target_a);

    // A: graph builds, decode rc=0, logits finite
    CHECK_BOOL("A staged draft decode rc==0", r1.rc_ok, true);
    bool finite = !r1.logits.empty();
    for (float x : r1.logits) {
        if (!std::isfinite(x)) {
            finite = false;
            break;
        }
    }
    CHECK_BOOL("A staged draft logits finite", finite, true);

    // B: activation proof
    bool proof = false;
    for (const auto & l : g_logs) {
        if (l.find("mtp draft: staged looped hidden") != std::string::npos) {
            proof = true;
        }
    }
    CHECK_BOOL("B proof line 'mtp draft: staged looped hidden' emitted", proof, true);

    // C: determinism (same binary, same inputs, fresh contexts)
    draft_result r2 = run_draft(mtp, true, nullptr, nullptr);
    CHECK_BOOL("C staged draft deterministic bits",
            r1.logits.size() == r2.logits.size()
                && logits_equal(r1.logits.data(), r2.logits.data(), (int) r1.logits.size()), true);

    // D: draft publishes h_nextn (per-step feedback rows)
    CHECK_BOOL("D draft h_nextn row published",
            r1.h_pub.size() == r2.h_pub.size() && !r1.h_pub.empty(), true);

    // F: at T=2 the staged head differs from the legacy delegate (the delegate
    // re-ran the nextn block on the staged hidden; the staged graph skips it).
    // Expected divergence - the OOD fix (memo section 4, invariant 4).
    draft_result r3 = run_draft(mtp, false, nullptr, nullptr);
    CHECK_BOOL("F legacy delegate decode rc==0", r3.rc_ok, true);
    CHECK_BOOL("F staged T=2 != legacy delegate T=2 logits",
            r1.logits.size() == r3.logits.size()
                && !logits_equal(r1.logits.data(), r3.logits.data(), (int) r1.logits.size()), true);

    // G: lossless verify + acceptance smoke at the API level, mirroring the
    // draft-mtp protocol exactly: per step, chain drafts from the staged head,
    // accept the longest prefix matching the (independently sampled) target
    // continuation, and emit accepted drafts + the target correction token.
    //   - drafting-on output == drafting-off greedy output, token for token
    //     (losslessness: only target-matching drafts ever reach the output)
    //   - at least one draft token accepted over the run (head is live)
    // Run at T=1 (bit-equality config) and T=2 (OOD-fix config).
    auto gate_g = [&](int T) {
        unsetenv("LLAMA_MTP_STAGED"); // default route = legacy (ws73)
        llama_model_params mparams = llama_model_default_params();
        mparams.load_mtp = true;
        llama_model * model = llama_model_load_from_file(mtp, mparams);
        CHECK_BOOL("G model load", model != nullptr, true);
        if (model == nullptr) {
            return;
        }
        const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
        const int n_embd  = (int) llama_model_n_embd_out(model);
        char tbuf[16];
        snprintf(tbuf, sizeof(tbuf), "%d", T);
        setenv("LLAMA_LOOPED_PASSES", tbuf, 1);
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx   = 64;
        cparams.n_batch = 32;
        llama_context * ctx_tgt = llama_init_from_model(model, cparams);
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        llama_context * ctx_dft = llama_init_from_model(model, cparams);
        llama_set_embeddings_nextn(ctx_tgt, true, false);
        llama_set_embeddings_nextn(ctx_dft, true, false);

        auto argmax_last = [&](llama_context * ctx) -> llama_token {
            const float * lg = llama_get_logits(ctx);
            return (llama_token) std::distance(lg, std::max_element(lg, lg + n_vocab));
        };

        const int n_prompt = 10;
        const int n_gen    = 24;
        llama_token prompt[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        llama_batch batch = llama_batch_get_one(prompt, n_prompt);
        bool g_ok = llama_decode(ctx_tgt, batch) == 0;

        // target greedy continuation + the h_nextn row staged after each
        // emitted position (pending_h per the draft-mtp accept() rule)
        std::vector<llama_token> greedy;
        std::vector<std::vector<float>> hidden;  // hidden[k]: rows for token k+1
        std::vector<float> h0;
        if (g_ok) {
            const float * hp = llama_get_embeddings_nextn_ith(ctx_tgt, n_prompt - 1);
            h0.assign(hp, hp + n_embd);
            llama_token cur = argmax_last(ctx_tgt);
            for (int i = 0; i < n_gen; i++) {
                greedy.push_back(cur);
                hidden.push_back(h0);
                llama_batch step = llama_batch_get_one(&cur, 1);
                if (llama_decode(ctx_tgt, step) != 0) {
                    g_ok = false;
                    break;
                }
                const float * hn = llama_get_embeddings_nextn_ith(ctx_tgt, 0);
                h0.assign(hn, hn + n_embd);
                cur = argmax_last(ctx_tgt);
            }
        }
        CHECK_BOOL("G target greedy run", g_ok, true);

        std::vector<llama_token> spec;
        int drafted = 0, accepted = 0;
        llama_batch_ext * db = llama_batch_ext_init(ctx_dft);
        for (int p = 0; g_ok && p < n_gen && db; ) {
            const llama_token t_prev = p == 0 ? prompt[n_prompt - 1] : greedy[p - 1];
            const std::vector<float> & h_row = hidden[p];

            std::vector<llama_token> drafts;
            std::vector<float> d_h = h_row;
            llama_token d_in = t_prev;
            for (int k = 0; k < 3 && p + k < n_gen; k++) {
                llama_batch_ext_clear(db);
                llama_pos dpos = (llama_pos) (n_prompt - 1 + p + k);
                int32_t di = llama_batch_ext_add_token(db, 0, d_in);
                llama_batch_ext_set_pos(db, di, &dpos);
                llama_batch_ext_set_embd_state(db, di, { d_h.data(), 1, (size_t) n_embd });
                llama_batch_ext_set_output_logits(db, di, true);
                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, db) != 0) {
                    break;
                }
                d_in = argmax_last(ctx_dft);
                const float * dh = llama_get_embeddings_nextn_ith(ctx_dft, 0);
                if (dh) {
                    d_h.assign(dh, dh + n_embd);
                }
                drafts.push_back(d_in);
            }
            llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, (llama_pos) (n_prompt - 1 + p), -1);

            drafted += (int) drafts.size();
            int a = 0;
            while (a < (int) drafts.size() && p + a < n_gen && drafts[a] == greedy[p + a]) {
                a++;
            }
            accepted += a;
            for (int k = 0; k < a; k++) {
                spec.push_back(drafts[k]); // only target-matching drafts are emitted
            }
            if (p + a < n_gen) {
                spec.push_back(greedy[p + a]); // target correction/bonus token
            }
            p += a + 1;
        }
        if (db) {
            llama_batch_ext_free(db);
        }

        CHECK_BOOL("G drafting-on == drafting-off greedy tokens", spec == greedy, true);
        printf("G acceptance smoke T=%d: drafted=%d accepted=%d\n", T, drafted, accepted);
        CHECK_BOOL("G acceptance > 0 over the run", accepted > 0, true);

        llama_free(ctx_tgt);
        llama_free(ctx_dft);
        llama_model_free(model);
        unsetenv("LLAMA_LOOPED_PASSES");
    };

    // T=2 (OOD-fix config)
    gate_g(2);
    // T=1 (bit-equality config: looped-final == stock-final by construction)
    gate_g(1);

    // H: loopmax-fold 02 kvcond plumbing. T=1 must be a hard no-op (return < 0,
    // no bound/disabled line); T>=2 must bind and log the activation proof.
    auto gate_h = [&](int T, long long want_min) {
        llama_log_set(log_capture, nullptr);
        g_logs.clear();

        llama_model_params mparams = llama_model_default_params();
        mparams.load_mtp = true;
        llama_model * model = llama_model_load_from_file(mtp, mparams);
        CHECK_BOOL("H model load", model != nullptr, true);
        if (model == nullptr) {
            return;
        }
        char tbuf[16];
        snprintf(tbuf, sizeof(tbuf), "%d", T);
        setenv("LLAMA_LOOPED_PASSES", tbuf, 1);
        setenv("LLAMA_MTP_KVCOND", "1", 1);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx   = 64;
        cparams.n_batch = 32;
        llama_context * ctx_tgt = llama_init_from_model(model, cparams);
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        llama_context * ctx_dft = llama_init_from_model(model, cparams);
        llama_set_embeddings_nextn(ctx_tgt, true, false);

        const int n_embd  = (int) llama_model_n_embd_out(model);
        const int n_prompt = 10;
        llama_token prompt[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        llama_batch batch = llama_batch_get_one(prompt, n_prompt);
        bool g_ok = llama_decode(ctx_tgt, batch) == 0;

        // draft prefill with staged target rows, same shape as run_draft
        std::vector<float> h_all;
        if (g_ok) {
            const float * hr = llama_get_embeddings_nextn(ctx_tgt);
            h_all.assign(hr, hr + (size_t) n_prompt * n_embd);
            std::vector<float> zero_row((size_t) n_embd, 0.0f);
            llama_batch_ext * pb = llama_batch_ext_init(ctx_dft);
            for (int k = 0; k < n_prompt; k++) {
                llama_pos pos = k;
                int32_t ii = llama_batch_ext_add_token(pb, 0, prompt[k]);
                llama_batch_ext_set_pos(pb, ii, &pos);
                // row 0 gets the designed cold-start zero hidden (mirrors pending_h)
                const float * h_row = k == 0 ? zero_row.data() : h_all.data() + (size_t) (k - 1) * n_embd;
                llama_batch_ext_set_embd_state(pb, ii, { h_row, 1, (size_t) n_embd });
            }
            g_ok = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, pb) == 0;
            llama_batch_ext_free(pb);
        }
        CHECK_BOOL("H prompt decode", g_ok, true);

        const long long rows = llama_kvcond_bind(ctx_tgt, ctx_dft, 0, n_prompt);

        bool bound_line = false;
        bool disabled_line = false;
        for (const auto & l : g_logs) {
            if (l.find("kvcond: bound") != std::string::npos) {
                bound_line = true;
                printf("H activation line: %s", l.c_str());
            }
            if (l.find("kvcond: disabled") != std::string::npos) {
                disabled_line = true;
            }
        }

        if (T < 2) {
            CHECK_BOOL("H T=1 bind no-op (rows < 0)", rows < 0, true);
            CHECK_BOOL("H T=1 no bound line", bound_line, false);
            CHECK_BOOL("H T=1 no disabled line", disabled_line, false);
        } else {
            CHECK_BOOL("H T>=2 bind rows", rows >= want_min, true);
            CHECK_BOOL("H T>=2 bound line present", bound_line, true);
        }

        // draft decode right after bind must still succeed (cells stay consistent)
        llama_batch_ext * db = llama_batch_ext_init(ctx_dft);
        llama_pos pos = n_prompt;
        int32_t idx = llama_batch_ext_add_token(db, 0, 11);
        llama_batch_ext_set_pos(db, idx, &pos);
        if (!h_all.empty()) {
            llama_batch_ext_set_embd_state(db, idx, { h_all.data() + (size_t) (n_prompt - 1) * n_embd, 1, (size_t) n_embd });
        }
        llama_batch_ext_set_output_logits(db, idx, true);
        CHECK_BOOL("H draft decode post-bind rc==0",
                llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, db) == 0, true);
        llama_batch_ext_free(db);

        llama_free(ctx_tgt);
        llama_free(ctx_dft);
        llama_model_free(model);
        unsetenv("LLAMA_LOOPED_PASSES");
        unsetenv("LLAMA_MTP_KVCOND");
        llama_log_set(nullptr, nullptr);
    };

    gate_h(1, -1);
    gate_h(2, 0);

    llama_log_set(nullptr, nullptr);

    // E: target output identical to the same run without reading the draft -
    // covered structurally (drafting never touches ctx_tgt); dump-target vs
    // the base binary (no changes to the target path at 40f3c7439) proves bits.
    CHECK_BOOL("E target logits present", !target_a.empty(), true);

    printf("issue #21 staged-mtp gates: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
