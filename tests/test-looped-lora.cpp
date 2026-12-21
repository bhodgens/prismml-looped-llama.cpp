// issue #19: loop LoRA application gates (qwen35_looped).
//
// Drives the tiny looped fixtures through the llama API and asserts the
// numeric contract bit-for-bit:
//   A. nonzero-LoRA fixture T=2 differs from the zero-LoRA fixture T=2
//      (core LoRA is applied on extra passes - was loaded-but-dead pre-#19)
//   B. LLAMA_LOOPED_DISABLE_LORA=1 reproduces the mixer-only (zero-LoRA)
//      fixture bits exactly (kill-switch attaches no ctx: today's graph)
//   C. T=1 is LoRA-free by reference semantics (core p>=1 only, coda T>1
//      only): nonzero == zero at T=1, and the T=1 greedy tokens match stock
//   D. T=3 differs from T=2 on the nonzero fixture (p_idx/rem_idx gate rows
//      are actually selected per pass)
//   E. the load-time proof line 'loop lora: core=24 coda=12 ...' is emitted
//      (tiny geometry: 4 core slots x 6 families + 2 coda slots x 6)
//   G. issue #2 O3 gain knob: T=1 is gain-invariant (bit-identical sweep),
//      gain=1.0/unset are identical, T>=2 outputs move with gain, and a
//      garbage value falls back to 1.0
//   H. gh #69 opt-in coda attach at T=1 (GGUF loop.coda_attach_at_t1):
//      flag-on T=1 attaches nonzero coda (differs from kill-switch), default
//      fixtures stay LoRA-free at T=1, the kill-switch still wins over the
//      flag, and T=2 with the flag stays the ordinary lora-live graph
// The in-graph coverage kill-circuit (every loaded family must be applied)
// is a GGML_ASSERT in the shared builders: a violation aborts these runs.

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// issue #23: frozen signature (test-looped-config.cpp pattern) - implemented
// in src/models/qwen35-looped.cpp, the eps the overlay norm sites must use.
extern const float LOOPED_OVERLAY_NORM_EPS;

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

static bool logits_differ(const float * a, const float * b, int n) {
    return !logits_equal(a, b, n);
}

static std::vector<std::string> g_logs;

static void log_capture(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_logs.push_back(text);
}

struct run_result {
    std::vector<float> logits;   // final-token logits of the prefill
    std::vector<llama_token> gen; // greedy continuation
};

static run_result run_case_dev(const char * model_path, int T, bool disable_lora, int n_gen, bool cpu_only);

// one deterministic run: prefill PROMPT, capture logits, greedy-decode N more
// issue #38: gates A-G compare two runs on THIS machine for bit-equality, so
// they must not depend on the default backend choice: pin CPU + 1 thread
// (pattern: test-looped-golden / test-looped-mtp cpu_devs). GPU coverage is a
// separate non-bit smoke below.
static run_result run_case(const char * model_path, int T, bool disable_lora, int n_gen) {
    return run_case_dev(model_path, T, disable_lora, n_gen, /*cpu_only=*/true);
}

static run_result run_case_dev(const char * model_path, int T, bool disable_lora, int n_gen, bool cpu_only) {
    run_result out;

    if (disable_lora) {
        setenv("LLAMA_LOOPED_DISABLE_LORA", "1", 1);
    } else {
        unsetenv("LLAMA_LOOPED_DISABLE_LORA");
    }

    llama_model_params mparams = llama_model_default_params();
    static ggml_backend_dev_t cpu_devs[2] = { nullptr, nullptr };
    if (cpu_only) {
        if (!cpu_devs[0]) {
            cpu_devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        }
        if (cpu_devs[0]) {
            cpu_devs[1] = nullptr;
            mparams.devices = cpu_devs;
        }
        mparams.n_gpu_layers = 0;
    }
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "FAIL run_case: model load failed for %s\n", model_path);
        fails++;
        return out;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 64;
    cparams.n_batch   = 32;
    if (cpu_only) {
        cparams.n_threads = 1;         // fixed reduction order for bit-exact gates
        cparams.n_threads_batch = 1;
    }

    char tbuf[16];
    snprintf(tbuf, sizeof(tbuf), "%d", T);
    setenv("LLAMA_LOOPED_PASSES", tbuf, 1);

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "FAIL run_case: ctx init failed for %s\n", model_path);
        fails++;
        llama_model_free(model);
        return out;
    }

    const int n_prompt = 10;
    llama_token prompt[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    llama_batch batch = llama_batch_get_one(prompt, n_prompt);
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "FAIL run_case: prefill failed for %s T=%d\n", model_path, T);
        fails++;
    } else {
        const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
        const float * lg = llama_get_logits(ctx);
        out.logits.assign(lg, lg + n_vocab);
    }

    llama_token tok = out.logits.empty() ? 0 :
        (llama_token) std::distance(out.logits.begin(),
            std::max_element(out.logits.begin(), out.logits.end()));
    for (int i = 0; i < n_gen && !out.logits.empty(); i++) {
        out.gen.push_back(tok);
        llama_batch step = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, step) != 0) {
            fprintf(stderr, "FAIL run_case: decode step failed for %s T=%d\n", model_path, T);
            fails++;
            break;
        }
        const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
        const float * lg = llama_get_logits(ctx);
        tok = (llama_token) std::distance(lg, std::max_element(lg, lg + n_vocab));
    }

    unsetenv("LLAMA_LOOPED_PASSES");
    unsetenv("LLAMA_LOOPED_DISABLE_LORA");
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

// issue #2 O3: gain arms. run_case reads env per graph build, so set/unset
// around the call (same shape as the LLAMA_LOOPED_PASSES knob).
static run_result run_gain(const char * model_path, int T, const char * gain, int n_gen) {
    if (gain) {
        setenv("LLAMA_LOOPED_LORA_GAIN", gain, 1);
    } else {
        unsetenv("LLAMA_LOOPED_LORA_GAIN");
    }
    run_result r = run_case(model_path, T, false, n_gen);
    unsetenv("LLAMA_LOOPED_LORA_GAIN");
    return r;
}

static double logits_l1(const float * a, const float * b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        s += std::fabs((double) a[i] - (double) b[i]);
    }
    return s;
}

int main(int argc, char ** argv) {
    // dump mode: write one run's final prefill logits (raw f32 bits) to a
    // file. Compiled against both the pre-#19 base build and the fix build to
    // prove the kill-switch reproduces the old binary's bits exactly.
    if (argc >= 5 && strcmp(argv[1], "--dump") == 0) {
        llama_log_set(nullptr, nullptr);
        run_result r = run_case(argv[3], atoi(argv[4]), argc > 5 && strcmp(argv[5], "DISABLE") == 0, 24);
        if (r.logits.empty()) {
            return 1;
        }
        FILE * f = fopen(argv[2], "wb");
        if (!f) {
            return 1;
        }
        fwrite(r.logits.data(), sizeof(float), r.logits.size(), f);
        for (auto t : r.gen) {
            fwrite(&t, sizeof(t), 1, f);
        }
        fclose(f);
        return 0;
    }

    if (argc < 6) {
        fprintf(stderr, "usage: %s NONZERO.gguf MIXER.gguf ZERO.gguf STOCK.gguf T1.gguf\n", argv[0]);
        return 2;
    }
    const char * nz    = argv[1];
    const char * mixer = argv[2];
    const char * zero  = argv[3];
    const char * stock = argv[4];
    const char * t1    = argv[5];

    llama_log_set(log_capture, nullptr);

    // E: load-time proof line (captured during the first run's model load)
    run_result nz_t2 = run_case(nz, 2, false, 8);
    llama_log_set(nullptr, nullptr);
    bool proof_line = false;
    bool proof_counts = false;
    for (const auto & l : g_logs) {
        if (l.find("loop lora: core=24 coda=12 gated=yes disabled_env=0") != std::string::npos) {
            proof_line = true;
            proof_counts = true;
        } else if (l.find("loop lora: core=") != std::string::npos) {
            proof_line = true;
        }
    }
    CHECK_BOOL("proof log line emitted", proof_line, true);
    CHECK_BOOL("proof log core/coda counts (tiny fixture 24/12)", proof_counts, true);

    run_result zero_t2  = run_case(zero, 2, false, 8);
    run_result mix_t2   = run_case(mixer, 2, false, 8);   // nonzero mixer, zero lora
    run_result nz_t2d   = run_case(nz, 2, true, 8);       // kill-switch
    run_result nz_t1    = run_case(nz, 1, false, 8);
    run_result zero_t1  = run_case(zero, 1, false, 8);
    run_result stock_t1 = run_case(stock, 1, false, 8);
    run_result nz_t3    = run_case(nz, 3, false, 8);
    run_result nz_t3d   = run_case(nz, 3, true, 8);    // kill-switch at T=3
    run_result zero_t3  = run_case(zero, 3, false, 8);

    CHECK_BOOL("fixtures produced logits", !nz_t2.logits.empty() && !zero_t2.logits.empty(), true);

    // A: core LoRA changes the extra-pass output (loaded AND applied).
    // nz vs mixer: identical nonzero mixer values, lora-only delta -> isolates
    // the LoRA contribution (A2); nz vs zero: the full old-vs-new behavior gap
    CHECK_BOOL("A nonzero T=2 != zero T=2 (lora live)",
            logits_differ(nz_t2.logits.data(), zero_t2.logits.data(), (int) nz_t2.logits.size()), true);
    CHECK_BOOL("A2 nonzero T=2 != mixer-only T=2 (delta is the LoRA itself)",
            logits_differ(nz_t2.logits.data(), mix_t2.logits.data(), (int) nz_t2.logits.size()), true);

    // B: kill-switch == mixer-only (zero-LoRA) bits exactly: disabling the ctx
    // must reproduce today's graph, adapters loaded and all
    run_result mix_t3 = run_case(mixer, 3, false, 8);
    CHECK_BOOL("B disabled_env T=2 == mixer-only T=2 bits",
            logits_equal(nz_t2d.logits.data(), mix_t2.logits.data(), (int) nz_t2d.logits.size()), true);
    CHECK_BOOL("B disabled_env gen tokens == mixer-only gen tokens",
            nz_t2d.gen == mix_t2.gen, true);
    CHECK_BOOL("B disabled_env T=3 == mixer-only T=3 bits",
            logits_equal(nz_t3d.logits.data(), mix_t3.logits.data(), (int) nz_t3d.logits.size()), true);

    // issue #38 GPU-path smoke: the kill-switch must also work on the default
    // device, but only as a functional check - cross-backend bit-equality is
    // NOT the contract (CUDA FA/norm instances differ by ULPs), which is why
    // gates A-G above now run CPU-pinned.
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        run_result nz_t2_gpu  = run_case_dev(nz, 2, false, 8, /*cpu_only=*/false);
        run_result nz_t2d_gpu = run_case_dev(nz, 2, true, 8, /*cpu_only=*/false);
        run_result mix_t2_gpu = run_case_dev(mixer, 2, false, 8, /*cpu_only=*/false);
        const int nvg = (int) nz_t2_gpu.logits.size();
        CHECK_BOOL("B-gpu smoke: lora live on GPU path (nz != disabled)",
                logits_differ(nz_t2_gpu.logits.data(), nz_t2d_gpu.logits.data(), nvg), true);
        const double d = logits_l1(nz_t2d_gpu.logits.data(), mix_t2_gpu.logits.data(), nvg);
        printf("GPU-path smoke: kill-switch L1 vs mixer-only = %.9f\n", d);
        CHECK_BOOL("B-gpu smoke: disabled_env T=2 near mixer-only (non-bit)", d < 1e-2, true);
        CHECK_BOOL("B-gpu smoke: disabled_env gen tokens == mixer-only", nz_t2d_gpu.gen == mix_t2_gpu.gen, true);
    } else {
        printf("GPU-path smoke: no GPU backend, skipped\n");
    }

    // C: T=1 stays LoRA-free (reference windows: core p>=1, coda T>1)
    CHECK_BOOL("C nonzero T=1 == zero T=1 bits",
            logits_equal(nz_t1.logits.data(), zero_t1.logits.data(), (int) nz_t1.logits.size()), true);
    // stock-vs-looped T=1 compares at greedy-token level (the looped graph
    // defers the output-row crop after result_norm, so bit-identity is not
    // the contract; the zero-adapter T=1==stock text parity is validated by
    // run_validation.sh stage 5)
    CHECK_BOOL("C nonzero T=1 greedy tokens == stock T=1",
            nz_t1.gen == stock_t1.gen, true);

    // D: per-pass gating selects different delta rows at T=2 vs T=3
    CHECK_BOOL("D nonzero T=3 != nonzero T=2 (gate rows live)",
            logits_differ(nz_t3.logits.data(), nz_t2.logits.data(), (int) nz_t3.logits.size()), true);
    // and the zero fixture must also differ across T (gate row selection
    // is a lora effect; on zero adapters T=2 == T=3 stays identity-ish)
    CHECK_BOOL("D nonzero T=3 != zero T=3 (lora live at T=3 too)",
            logits_differ(nz_t3.logits.data(), zero_t3.logits.data(), (int) nz_t3.logits.size()), true);

    // G (issue #2 O3): LoRA gain knob.
    // G1: T=1 is gain-invariant by construction (core p>=1 gated, coda T>1):
    //     sweep arms must be bit-identical to the unset-gain T=1 run.
    run_result nz_t1_g05 = run_gain(nz, 1, "0.5", 8);
    run_result nz_t1_g20 = run_gain(nz, 1, "2.0", 8);
    const int nvp = (int) nz_t1.logits.size();
    CHECK_BOOL("G1 T=1 gain=0.5 == T=1 gain-unset bits",
            logits_equal(nz_t1_g05.logits.data(), nz_t1.logits.data(), nvp), true);
    CHECK_BOOL("G1 T=1 gain=2.0 == T=1 gain-unset bits",
            logits_equal(nz_t1_g20.logits.data(), nz_t1.logits.data(), nvp), true);
    CHECK_BOOL("G1 T=1 gain arms greedy tokens == unset",
            nz_t1_g05.gen == nz_t1.gen && nz_t1_g20.gen == nz_t1.gen, true);

    // G2: unset == explicit 1.0 (default is a no-op multiplier)
    run_result nz_t2_g10 = run_gain(nz, 2, "1.0", 8);
    CHECK_BOOL("G2 T=2 gain=1.0 == gain-unset bits",
            logits_equal(nz_t2_g10.logits.data(), nz_t2.logits.data(), nvp), true);

    // G3: T>=2 output changes with gain (nonzero-LoRA fixture)
    run_result nz_t2_g05 = run_gain(nz, 2, "0.5", 8);
    run_result nz_t2_g20 = run_gain(nz, 2, "2.0", 8);
    run_result nz_t3_g20 = run_gain(nz, 3, "2.0", 8);
    CHECK_BOOL("G3 T=2 gain=0.5 != gain-unset bits",
            logits_differ(nz_t2_g05.logits.data(), nz_t2.logits.data(), nvp), true);
    CHECK_BOOL("G3 T=2 gain=2.0 != gain-unset bits",
            logits_differ(nz_t2_g20.logits.data(), nz_t2.logits.data(), nvp), true);
    CHECK_BOOL("G3 T=3 gain=2.0 != gain-unset bits",
            logits_differ(nz_t3_g20.logits.data(), nz_t3.logits.data(), nvp), true);

    // G4: direction/magnitude sanity - delta scales ~linearly with gain, so
    // distance(|1-0.5| = |2.0-1.0| = 0.5) is near-equal and both clearly
    // exceed the near-identity arm |1-1.05|.
    run_result nz_t2_g105 = run_gain(nz, 2, "1.05", 8);
    const double d05  = logits_l1(nz_t2_g05.logits.data(),  nz_t2.logits.data(), nvp);
    const double d20  = logits_l1(nz_t2_g20.logits.data(),  nz_t2.logits.data(), nvp);
    const double d105 = logits_l1(nz_t2_g105.logits.data(), nz_t2.logits.data(), nvp);
    printf("G4 L1 vs gain=1: 0.5->%.6f 2.0->%.6f 1.05->%.6f\n", d05, d20, d105);
    CHECK_BOOL("G4 gain=2.0 further from 1.0 than gain=1.05", d20 > d105, true);
    CHECK_BOOL("G4 gain=0.5 further from 1.0 than gain=1.05", d05 > d105, true);
    // 0.5 and 2.0 are equal-distance multiplier arms; linear regime -> same order
    CHECK_BOOL("G4 gain=0.5 and 2.0 same order of divergence", d05 * 0.2 < d20 && d20 * 0.2 < d05, true);

    // G5: a bad gain value falls back to 1.0 (warn + ignore), never breaks the run
    run_result nz_t2_bad = run_gain(nz, 2, "not-a-number", 8);
    CHECK_BOOL("G5 T=2 gain=garbage == gain-unset bits",
            logits_equal(nz_t2_bad.logits.data(), nz_t2.logits.data(), nvp), true);

    // H (gh #69): opt-in coda attach at T=1 via loop.coda_attach_at_t1.
    // The t1 fixture carries the same weights/seed as nz/mixer/zero with the
    // flag key set, so its T=1 run isolates the flag's effect.
    run_result t1_on  = run_case(t1, 1, false, 8);   // flag on, coda attaches
    run_result t1_off = run_case(t1, 1, true, 8);    // kill-switch wins at T=1
    run_result t1_t2  = run_case(t1, 2, false, 8);   // flag on, T=2 normal path
    const int nvt1 = (int) t1_on.logits.size();
    // H1: flag on -> nonzero coda moves T=1 (was the invisible-at-T=1 bug).
    // Bit-level logits check is the contract; greedy tokens may coincide
    // (the tiny coda delta does not always flip the argmax within 8 steps).
    CHECK_BOOL("H1 flag-on T=1 != kill-switch T=1 (coda attaches)",
            logits_differ(t1_on.logits.data(), t1_off.logits.data(), nvt1), true);
    // H2: default fixtures unchanged - nonzero T=1 still equals zero T=1
    // (no flag key in those GGUFs -> attach stays off)
    CHECK_BOOL("H2 default fixture T=1 stays LoRA-free",
            logits_equal(nz_t1.logits.data(), zero_t1.logits.data(), nvp), true);
    // H3: kill-switch still wins over the flag (env precedes metadata)
    CHECK_BOOL("H3 flag-on kill-switch T=1 == default T=1 bits (no attach)",
            logits_equal(t1_off.logits.data(), zero_t1.logits.data(),
                (int) t1_off.logits.size()), true);
    // H4: flag on at T=2 stays the ordinary lora-live graph (no double attach)
    CHECK_BOOL("H4 flag-on T=2 != flag-on T=1 (T=2 full path)",
            logits_differ(t1_t2.logits.data(), t1_on.logits.data(),
                (int) t1_t2.logits.size()), true);

    // issue #23: the three overlay weight-norm sites (ws norm_s/norm_a, mixer
    // norm) normalize at 1e-5 like the reference (plugin.zig:668-669,699); the
    // rms_match ratio floor stays 1e-6 (pinned by test-looped-config.cpp).
    // Reverting the constant breaks the build (static_assert) and the value
    // check; rerouting a site back to build_norm silences its probe line.
    CHECK_BOOL("P23 overlay norm eps constant is 1e-5", LOOPED_OVERLAY_NORM_EPS == 1e-5f, true);
    int overlay_sites = 0;
    for (const auto & l : g_logs) {
        for (int s = 0; s < 3; s++) {
            char key[64];
            snprintf(key, sizeof(key), "loop overlay norm site=%d eps=1e-05", s);
            if (l.find(key) != std::string::npos) {
                overlay_sites++;
                break;
            }
        }
    }
    CHECK_BOOL("P23 all three overlay norm sites route via 1e-5", overlay_sites, 3);

    // issue #15: init from unparsed common_params must not blow up the output/
    // threadpool sizing. Before the fix this aborted with a ~16 TB allocation
    // (n_threads = -1 sentinel reaches ggml_threadpool_new_impl unchecked).
    {
        common_params p15;                    // struct defaults only, no CLI parsing
        p15.model.path = zero;

        common_init_result_ptr init15(common_init_from_params(p15));
        llama_context * ctx15 = init15 ? init15->context() : nullptr;
        CHECK_BOOL("I15 common_init_from_params without arg parsing succeeds", ctx15 != nullptr, true);

        if (ctx15) {
            // buffer sanity: batch sizing stayed bounded by the tiny model
            // capacity (fixture n_ctx_train = 64), not the raw 2048 default
            const uint32_t nb15 = llama_n_batch(ctx15);
            CHECK_BOOL("I15 n_batch derived from model capacity", nb15 >= 1 && nb15 <= 64, true);

            llama_token t15[4] = { 1, 2, 3, 4 };
            llama_batch b15 = llama_batch_get_one(t15, 4);
            bool ok15 = llama_decode(ctx15, b15) == 0;
            CHECK_BOOL("I15 decode after unparsed init", ok15, true);
            if (ok15) {
                const int nvp15 = (int) llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx15)));
                const float * lg15 = llama_get_logits_ith(ctx15, 3);
                bool finite15 = lg15 != nullptr;
                for (int i = 0; finite15 && i < nvp15; i++) {
                    finite15 = std::isfinite(lg15[i]);
                }
                CHECK_BOOL("I15 logits finite after unparsed init", finite15, true);
            }
        }
    }

    printf("issue #19 loop-lora gates: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
