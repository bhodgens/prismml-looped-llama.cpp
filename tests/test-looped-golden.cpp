// issue #20 (scoped): golden-output harness for the qwen35_looped overlay math.
//
// Layer 1 (oracle): engine pure helpers (looped_rms_match / extrapolate /
//   cross_pass_mixer / inv_rms / lora_scale, qwen35-looped.h) vs
//   tools/loopedqwen-convert/tests/goldens/overlay_goldens.json computed by
//   make_goldens.py from the reference formula chains (looped_qwen38.py
//   sections 1/2/4/5). Chain legs (gate/mixer/lora-apply over synthetic
//   vectors) are f32 transcriptions checked against the f64 oracle: they pin
//   op order, concat order, tanh placement and slot clamps. Attention/GDN/MLP
//   layers are deliberately NOT oracled (scope: loop overlay only).
// Layer 2 (regression pin, no oracle): final logits of the engine on the tiny
//   looped fixtures at T=1/2/3 (+thinking-off, mixer-only, zero-overlay)
//   compared bit-exact vs goldens/rows/*.f32. Pins catch behaviour drift, not
//   reference parity; refresh flow in goldens/README.md.
// Guards: 'looped graph passes = T' log per build; loaded-vs-applied:
//   'loop lora: core=N coda=M' > 0 on the nonzero fixture AND per-build
//   'loop lora build: core_applied=/core_gated=/coda_applied=' counters > 0
//   at T>=2, == 0 at T=1 (test-looped-lora only checks the static load line);
//   divergence: T=1 != T=2 != T=3, thinking-off != thinking-on, nz != mixer.
//
// modes:
//   --check overlay_goldens.json engine_pins.json NZ.gguf MIX.gguf LOOP.gguf
//   --dump  OUTDIR NZ.gguf MIX.gguf LOOP.gguf   (writes <case>.f32 raw dumps)

#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using json = nlohmann::json;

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

// --- engine surface (frozen signatures, src/models/qwen35-looped.h) ------

void  looped_rms_match(float * out, const float * m, const float * ref, int n);
void  looped_extrapolate(float * out, const float * m_last, const float * ref, float omega, int n);
void  looped_cross_pass_mixer(float * out, const float * xf, const float * dk, const float * g, const float * delta, int n);
float looped_inv_rms(const float * v, int n);
float looped_lora_scale(int rank, int d_in, int d_out, float alpha);

// --- json helpers ---------------------------------------------------------

static std::vector<float> jvec(const json & j) {
    std::vector<float> v;
    v.reserve(j.size());
    for (const auto & x : j) {
        v.push_back(x.get<float>());
    }
    return v;
}

static std::vector<int32_t> jvec_i32(const json & j) {
    std::vector<int32_t> v;
    v.reserve(j.size());
    for (const auto & x : j) {
        v.push_back(x.get<int32_t>());
    }
    return v;
}

static std::vector<std::vector<float>> jmat(const json & j) {
    std::vector<std::vector<float>> m;
    m.reserve(j.size());
    for (const auto & row : j) {
        m.push_back(jvec(row));
    }
    return m;
}

static json jload(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    fseek(f, 0, SEEK_END);
    std::string buf(ftell(f), '\0');
    rewind(f);
    if (fread(&buf[0], 1, buf.size(), f) != buf.size()) {
        fclose(f);
        throw std::runtime_error("short read " + path);
    }
    fclose(f);
    return json::parse(buf);
}

// rel band: |got-want| <= tol*(1+|want|)
static bool vec_close(const std::vector<float> & got, const std::vector<float> & want, float tol) {
    if (got.size() != want.size()) {
        fprintf(stderr, "  size %zu != %zu\n", got.size(), want.size());
        return false;
    }
    for (size_t i = 0; i < got.size(); i++) {
        if (std::fabs(got[i] - want[i]) > tol * (1.0f + std::fabs(want[i]))) {
            fprintf(stderr, "  [%zu] got %.9g want %.9g\n", i,
                    (double) got[i], (double) want[i]);
            return false;
        }
    }
    return true;
}

// --- layer 1 ---------------------------------------------------------------

// f32 transcription of loop_lora_apply (llama-graph.cpp): h = A(x); if gated
// h *= 1+pd[pi]+rd[ri] (slot clamp); y += (scale != 1) ? scale * B(h) : B(h)
static std::vector<float> chain_lora_apply(const std::vector<float> & y, const std::vector<float> & x,
        const std::vector<std::vector<float>> & A, const std::vector<std::vector<float>> & B,
        const std::vector<std::vector<float>> * pd, const std::vector<std::vector<float>> * rd,
        int p, int r, int max_slot, float scale, bool gated) {
    std::vector<float> h(A.size());
    for (size_t k = 0; k < h.size(); k++) {
        float s = 0.0f;
        for (size_t j = 0; j < x.size(); j++) {
            s += A[k][j] * x[j];
        }
        h[k] = s;
    }
    if (gated && p >= 0 && r >= 0 && pd && rd) {
        const int cap_pd = std::min((int) pd->size() - 1, std::max(0, max_slot));
        const int cap_rd = std::min((int) rd->size() - 1, std::max(0, max_slot));
        const int pi = std::max(0, std::min(p, cap_pd));
        const int ri = std::max(0, std::min(r, cap_rd));
        for (size_t k = 0; k < h.size(); k++) {
            h[k] *= 1.0f + (*pd)[pi][k] + (*rd)[ri][k];
        }
    }
    std::vector<float> out = y;
    for (size_t o = 0; o < B.size(); o++) {
        float s = 0.0f;
        for (size_t k = 0; k < h.size(); k++) {
            s += B[o][k] * h[k];
        }
        out[o] = y[o] + (scale != 1.0f ? s * scale : s);
    }
    return out;
}

static std::vector<float> rmsnorm_f32(const std::vector<float> & v, const std::vector<float> & w, float eps) {
    double ss = 0.0;
    for (float x : v) {
        ss += (double) x * x;
    }
    const float r = (float) std::sqrt(ss / v.size() + eps);
    std::vector<float> o(v.size());
    for (size_t i = 0; i < o.size(); i++) {
        o[i] = v[i] / r * w[i];
    }
    return o;
}

// f32 chain of build_workspace_gate + the pure rms_match helper (eps 1e-5 norm,
// 1e-6 match, concat state-first, tanh on gs, anchor residual)
static std::vector<float> chain_gate(const std::vector<float> & anchor, const std::vector<float> & s_prev,
        const json & W, int p_idx, int rem_idx, int max_slot, std::vector<float> * s_hat_out) {
    const float eps_norm = (float) W["eps_norm"].get<double>();
    std::vector<float> ns = rmsnorm_f32(s_prev, jvec(W["norm_s"]), eps_norm);
    std::vector<float> na = rmsnorm_f32(anchor, jvec(W["norm_a"]), eps_norm);
    std::vector<float> s_hat(anchor.size());
    looped_rms_match(s_hat.data(), ns.data(), anchor.data(), (int) ns.size());
    if (s_hat_out) {
        *s_hat_out = s_hat;
    }
    std::vector<float> cat = ns;
    cat.insert(cat.end(), na.begin(), na.end());
    auto mm = [&](const std::vector<std::vector<float>> & M, const std::vector<float> & v) {
        std::vector<float> o(M.size());
        for (size_t r = 0; r < M.size(); r++) {
            float s = 0.0f;
            for (size_t c = 0; c < v.size(); c++) {
                s += M[r][c] * v[c];
            }
            o[r] = s;
        }
        return o;
    };
    std::vector<float> delta = mm(jmat(W["entry_b"]), mm(jmat(W["entry_a"]), cat));
    const auto gsp = jmat(W["g_state_pass"]);
    const auto gsr = jmat(W["g_state_rem"]);
    const auto gmp = jmat(W["g_mix_pass"]);
    const auto gmr = jmat(W["g_mix_rem"]);
    const auto gsb = jvec(W["g_state_base"]);
    const auto gmb = jvec(W["g_mix_base"]);
    const int cap = std::min((int) gsp.size() - 1, std::max(0, max_slot));
    const int pi = std::max(0, std::min(p_idx, cap));
    const int ri = std::max(0, std::min(rem_idx, cap));
    std::vector<float> out(anchor.size());
    for (size_t i = 0; i < out.size(); i++) {
        const float gs = gsb[i] + gsp[pi][i] + gsr[ri][i];
        const float gm = gmb[i] + gmp[pi][i] + gmr[ri][i];
        out[i] = anchor[i] + std::tanh(gs) * (s_hat[i] - anchor[i]) + gm * delta[i];
    }
    return out;
}

// f32 chain of build_cross_pass_mixer; final combine via the pure helper
static std::vector<float> chain_mixer(const std::vector<float> & x, const std::vector<float> & m_prev,
        const json & W, int p_idx, int rem_idx, int max_slot) {
    const float eps_norm = (float) W["eps_norm"].get<double>();
    std::vector<float> u = rmsnorm_f32(m_prev, jvec(W["mix_norm"]), eps_norm);
    std::vector<float> t = [&] {
        const auto a = jmat(W["mix_a"]);
        std::vector<float> o(a.size());
        for (size_t r = 0; r < a.size(); r++) {
            float s = 0.0f;
            for (size_t c = 0; c < u.size(); c++) {
                s += a[r][c] * u[c];
            }
            o[r] = s;
        }
        return o;
    }();
    const auto b = jmat(W["mix_b"]);
    std::vector<float> delta(b.size());
    for (size_t r = 0; r < b.size(); r++) {
        float s = 0.0f;
        for (size_t k = 0; k < t.size(); k++) {
            s += b[r][k] * t[k];
        }
        delta[r] = s;
    }
    const auto gpass = jmat(W["gamma_pass"]);
    const auto grec = jmat(W["gamma_rem"]);
    const auto gbase = jvec(W["gamma"]);
    const auto dpass = jmat(W["dkappa_pass"]);
    const auto drec = jmat(W["dkappa_rem"]);
    const auto dbase = jvec(W["dkappa"]);
    const int cap = std::min((int) gpass.size() - 1, std::max(0, max_slot));
    const int pi = std::max(0, std::min(p_idx, cap));
    const int ri = std::max(0, std::min(rem_idx, cap));
    std::vector<float> g_eff(x.size()), dk_eff(x.size());
    for (size_t i = 0; i < g_eff.size(); i++) {
        g_eff[i] = gbase[i] + gpass[pi][i] + grec[ri][i];
        dk_eff[i] = dbase[i] + dpass[pi][i] + drec[ri][i];
    }
    std::vector<float> out(x.size());
    looped_cross_pass_mixer(out.data(), x.data(), dk_eff.data(), g_eff.data(), delta.data(), (int) x.size());
    return out;
}

static int run_layer1(const std::string & path) {
    json g = jload(path);
    const float tol_pure = g["meta"]["tol_pure"].get<float>();
    const float tol_comp = g["meta"]["tol_composed"].get<float>();
    char label[160];

    for (const auto & c : g["rms_match"]) {
        auto m = jvec(c["m"]), ref = jvec(c["ref"]);
        std::vector<float> got(m.size());
        looped_rms_match(got.data(), m.data(), ref.data(), (int) m.size());
        snprintf(label, sizeof(label), "L1 rms_match %s", c["case"].get<std::string>().c_str());
        CHECK_BOOL(label, vec_close(got, jvec(c["out"]), tol_pure), true);
    }
    for (const auto & c : g["inv_rms"]) {
        auto v = jvec(c["v"]);
        const float got = looped_inv_rms(v.data(), (int) v.size());
        const float want = c["inv"].get<float>();
        snprintf(label, sizeof(label), "L1 inv_rms %s", c["case"].get<std::string>().c_str());
        checks++;
        if (std::fabs(got - want) > tol_pure * (1.0f + std::fabs(want))) {
            fails++;
            fprintf(stderr, "FAIL %s: got %.9g want %.9g\n", label, (double) got, (double) want);
        }
    }
    for (const auto & c : g["cross_pass_mixer"]) {
        auto xf = jvec(c["xf"]), dk = jvec(c["dk"]), gg = jvec(c["g"]), dl = jvec(c["delta"]);
        std::vector<float> got(xf.size());
        looped_cross_pass_mixer(got.data(), xf.data(), dk.data(), gg.data(), dl.data(), (int) xf.size());
        snprintf(label, sizeof(label), "L1 mixer %s", c["case"].get<std::string>().c_str());
        CHECK_BOOL(label, vec_close(got, jvec(c["out"]), tol_pure), true);
    }
    for (const auto & c : g["loopcd_extrapolate"]) {
        auto last = jvec(c["m_last"]), ref = jvec(c["m_ref"]);
        std::vector<float> got(last.size());
        looped_extrapolate(got.data(), last.data(), ref.data(), c["omega"].get<float>(), (int) last.size());
        snprintf(label, sizeof(label), "L1 loopcd %s", c["case"].get<std::string>().c_str());
        CHECK_BOOL(label, vec_close(got, jvec(c["out"]), tol_pure), true);
    }
    for (const auto & c : g["lora_scale_grid"]) {
        const float got = looped_lora_scale(c["rank"], c["d_in"], c["d_out"], c["alpha"].get<float>());
        const float want = c["scale"].get<float>();
        snprintf(label, sizeof(label), "L1 lora_scale %s", c["case"].get<std::string>().c_str());
        CHECK_BOOL(label, got == want, true);
    }
    for (const auto & c : g["lora_apply"]) {
        auto x = jvec(c["x"]);
        auto A = jmat(c["A"]), B = jmat(c["B"]);
        auto y = jvec(c["base_y"]);
        std::vector<std::vector<float>> pd, rd;
        if (!c["pd"].is_null()) {
            pd = jmat(c["pd"]);
            rd = jmat(c["rd"]);
        }
        const int p = c["p"].is_null() ? -1 : c["p"].get<int>();
        const int r = c["r"].is_null() ? -1 : c["r"].get<int>();
        auto got = chain_lora_apply(y, x, A, B, pd.empty() ? nullptr : &pd, rd.empty() ? nullptr : &rd,
                p, r, c["max_slot"].get<int>(), c["scale"].get<float>(), c["gated"].get<bool>());
        snprintf(label, sizeof(label), "L1 lora_apply %s", c["case"].get<std::string>().c_str());
        CHECK_BOOL(label, vec_close(got, jvec(c["out"]), tol_comp), true);
    }
    for (const auto & ch : g["pass_chains"]) {
        const int T = ch["T"];
        const int max_slot = ch["max_slot"].get<int>();
        const std::vector<float> anchor = jvec(ch["anchor"]);
        const json & gW = ch["gate_W"];
        std::vector<float> m_prev;
        for (const auto & s : ch["stages"]) {
            const std::string stage = s["stage"];
            snprintf(label, sizeof(label), "L1 chain T=%d %s", T, stage.c_str());
            if (stage.rfind("gate_", 0) == 0) {
                std::vector<float> s_hat;
                auto got = chain_gate(anchor, jvec(s["in_m_prev"]), gW,
                        s["p_idx"].get<int>(), s["rem_idx"].get<int>(), max_slot, &s_hat);
                CHECK_BOOL(label, vec_close(got, jvec(s["out"]), tol_comp), true);
                snprintf(label, sizeof(label), "L1 chain T=%d %s s_hat", T, stage.c_str());
                CHECK_BOOL(label, vec_close(s_hat, jvec(s["s_hat"]), tol_comp), true);
                m_prev = got;
            } else if (stage.rfind("mixer_", 0) == 0) {
                const int core_i = s["core_i"].get<int>();
                const json & cW = ch["mixer_W"][(size_t) core_i];
                auto got = chain_mixer(jvec(s["in_x"]), jvec(s["in_m_prev"]), cW,
                        s["p_idx"].get<int>(), s["rem_idx"].get<int>(), max_slot);
                CHECK_BOOL(label, vec_close(got, jvec(s["out"]), tol_comp), true);
                m_prev = got;
            } else { // loopcd
                auto last = jvec(s["in_m_last"]);
                auto ref = jvec(s["in_m_ref"]);
                std::vector<float> got(last.size());
                looped_extrapolate(got.data(), last.data(), ref.data(),
                        s["omega"].get<float>(), (int) last.size());
                CHECK_BOOL(label, vec_close(got, jvec(s["out"]), tol_pure), true);
                m_prev = got;
            }
        }
        snprintf(label, sizeof(label), "L1 chain T=%d final", T);
        CHECK_BOOL(label, vec_close(m_prev, jvec(ch["final"]), tol_comp), true);
    }
    return 0;
}

// --- engine runs + layer 2 --------------------------------------------------

// issue #38: layer-2 pins are host-CPU-arch specific (arm64 NEON vs x86 AVX
// reduce in different orders), so the manifest is keyed by arch and the rows
// live in rows-<arch>/. Arch comes from a CMake define (CMAKE_SYSTEM_PROCESSOR);
// WS_GOLDEN_ARCH overrides it in the test to prove the SKIP path.
#ifndef LOOPED_GOLDEN_ARCH
#define LOOPED_GOLDEN_ARCH "unknown"
#endif

static std::string golden_arch() {
    const char * env = getenv("WS_GOLDEN_ARCH");
    return env && *env ? env : LOOPED_GOLDEN_ARCH;
}

static std::vector<std::string> g_logs;

static void log_capture(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_logs.push_back(text);
}

// fixture paths, bound in main()
static std::string g_nz, g_mix, g_loop;

struct run_result {
    std::vector<float> logits;
    std::vector<int32_t> gen;
    int passes_logged = -1;
    int load_core = -1, load_coda = -1;
    int build_core_applied = -1, build_core_gated = -1, build_coda_applied = -1;
};

// deterministic CPU-only run: prefill {1,2,3,4}, final logits, greedy 8
static run_result run_case(const std::string & model_path, int T, bool thinking) {
    run_result out;
    const size_t logs0 = g_logs.size();

    setenv("LLAMA_LOOPED_PASSES", std::to_string(T).c_str(), 1);
    unsetenv("LLAMA_LOOPED_DISABLE_LORA");
    if (thinking) {
        unsetenv("LLAMA_LOOPED_THINKING");
    } else {
        setenv("LLAMA_LOOPED_THINKING", "0", 1);
    }

    llama_model_params mparams = llama_model_default_params();
    static ggml_backend_dev_t cpu_devs[2] = { nullptr, nullptr };
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu) {
        cpu_devs[0] = cpu;
        cpu_devs[1] = nullptr;
        mparams.devices = cpu_devs;
    }
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "FAIL run_case: load %s\n", model_path.c_str());
        fails++;
        return out;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 32;
    cparams.n_threads = 1;         // fixed reduction order for bit-exact pins
    cparams.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "FAIL run_case: ctx %s\n", model_path.c_str());
        fails++;
        llama_model_free(model);
        return out;
    }

    llama_token prompt[4] = { 1, 2, 3, 4 };
    llama_batch batch = llama_batch_get_one(prompt, 4);
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "FAIL run_case: prefill %s T=%d\n", model_path.c_str(), T);
        fails++;
    } else {
        const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
        const float * lg = llama_get_logits(ctx);
        out.logits.assign(lg, lg + n_vocab);
        auto argmax = [&](const float * p) {
            int best = 0;
            for (int i = 1; i < n_vocab; i++) {
                if (p[i] > p[best]) {
                    best = i;
                }
            }
            return (llama_token) best;
        };
        llama_token tok = argmax(out.logits.data());
        for (int k = 0; k < 8; k++) {
            out.gen.push_back((int32_t) tok);
            llama_batch step = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx, step) != 0) {
                break;
            }
            tok = argmax(llama_get_logits(ctx));
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    unsetenv("LLAMA_LOOPED_PASSES");
    unsetenv("LLAMA_LOOPED_THINKING");

    for (size_t i = logs0; i < g_logs.size(); i++) {
        const std::string & l = g_logs[i];
        size_t pos;
        if ((pos = l.find("looped graph passes = ")) != std::string::npos) {
            out.passes_logged = atoi(l.c_str() + pos + strlen("looped graph passes = "));
        }
        if ((pos = l.find("loop lora: core=")) != std::string::npos) {
            out.load_core = atoi(l.c_str() + pos + 16);
            size_t cp = l.find("coda=", pos);
            if (cp != std::string::npos) {
                out.load_coda = atoi(l.c_str() + cp + 5);
            }
        }
        if ((pos = l.find("loop lora build:")) != std::string::npos) {
            size_t ap = l.find("core_applied=");
            size_t gp = l.find("core_gated=");
            size_t xp = l.find("coda_applied=");
            if (ap != std::string::npos) {
                out.build_core_applied = atoi(l.c_str() + ap + 13);
            }
            if (gp != std::string::npos) {
                out.build_core_gated = atoi(l.c_str() + gp + 11);
            }
            if (xp != std::string::npos) {
                out.build_coda_applied = atoi(l.c_str() + xp + 13);
            }
        }
    }
    return out;
}

static int run_layer2(const std::string & pins_path) {
    json p = jload(pins_path);
    const std::string arch = golden_arch();

    // issue #38: pick the pin set generated for this CPU arch; a host with no
    // matching set cannot reproduce the rows bit-exactly -> SKIP, not FAIL.
    const json * arch_set = nullptr;
    if (p.contains("arches") && p["arches"].contains(arch)) {
        arch_set = &p["arches"][arch];
    }
    if (!arch_set) {
        std::string have;
        if (p.contains("arches")) {
            for (auto it = p["arches"].begin(); it != p["arches"].end(); ++it) {
                if (!have.empty()) {
                    have += ", ";
                }
                have += it.key();
            }
        }
        printf("SKIP issue #38: no layer-2 pin set for arch '%s' (generated for: %s)\n",
               arch.c_str(), have.empty() ? "none" : have.c_str());
        return 77;
    }
    const json & pin_cases = (*arch_set)["cases"];
    const std::filesystem::path rows_dir =
        std::filesystem::path(pins_path).parent_path() / ("rows-" + arch);

    struct pin_case { const char * name; const char * fixture; int T; bool thinking; };
    const std::vector<pin_case> cases = {
        { "nz_t1", "nz", 1, true }, { "nz_t2", "nz", 2, true }, { "nz_t3", "nz", 3, true },
        { "nz_t3_nothink", "nz", 3, false }, { "mix_t2", "mix", 2, true },
        { "loop_t2", "loop", 2, true },
    };

    std::vector<float> last_nz_t1, last_nz_t2, last_nz_t3, last_nz_t3n, last_mix_t2;
    run_result loaded;

    for (const auto & pc : cases) {
        const json * want = nullptr;
        for (const auto & c : pin_cases) {
            if (c["name"] == pc.name) {
                want = &c;
                break;
            }
        }
        if (!want) {
            fprintf(stderr, "FAIL pin case missing: %s\n", pc.name);
            fails++;
            continue;
        }
        const std::string fx = pc.fixture == std::string("nz") ? g_nz
                             : pc.fixture == std::string("mix") ? g_mix : g_loop;
        run_result got = run_case(fx, pc.T, pc.thinking);
        if (got.logits.empty()) {
            continue;
        }
        if (std::string(pc.name) == "nz_t2") {
            loaded = got;
        }

        char label[160];
        // bit-exact pin vs the stored golden row
        const std::filesystem::path row = rows_dir / (std::string(pc.name) + ".f32");
        FILE * rf = fopen(row.c_str(), "rb");
        checks++;
        if (!rf) {
            fails++;
            fprintf(stderr, "FAIL missing golden row %s\n", row.c_str());
        } else {
            fseek(rf, 0, SEEK_END);
            const long sz = ftell(rf);
            rewind(rf);
            std::vector<float> ref(sz / 4);
            bool bits = fread(ref.data(), 4, ref.size(), rf) == (size_t) (sz / 4)
                && ref.size() == got.logits.size();
            fclose(rf);
            for (size_t i = 0; bits && i < ref.size(); i++) {
                if (memcmp(&ref[i], &got.logits[i], 4) != 0) {
                    fprintf(stderr, "FAIL pin %s bit drift at [%zu] got %.9g want %.9g\n",
                            pc.name, i, (double) got.logits[i], (double) ref[i]);
                    bits = false;
                }
            }
            snprintf(label, sizeof(label), "L2 pin %s bit-exact", pc.name);
            CHECK_BOOL(label, bits, true);
        }

        // top-8 ids + greedy tokens (readable drift detail)
        std::vector<int32_t> order(got.logits.size());
        for (size_t i = 0; i < order.size(); i++) {
            order[i] = (int32_t) i;
        }
        std::stable_sort(order.begin(), order.end(),
                [&](int32_t a, int32_t b) { return got.logits[a] > got.logits[b]; });
        bool top8 = order.size() >= 8;
        for (int k = 0; top8 && k < 8; k++) {
            if (order[k] != (*want)["top8_ids"][k].get<int32_t>()) {
                top8 = false;
            }
        }
        snprintf(label, sizeof(label), "L2 top8 ids %s", pc.name);
        CHECK_BOOL(label, top8, true);
        snprintf(label, sizeof(label), "L2 greedy tokens %s", pc.name);
        CHECK_BOOL(label, got.gen == jvec_i32((*want)["gen_tokens"]), true);

        // guard 1: the pass-count log line must report this T
        snprintf(label, sizeof(label), "L2 log 'looped graph passes = %d' for %s", pc.T, pc.name);
        CHECK_BOOL(label, got.passes_logged == pc.T, true);

        if (pc.fixture == std::string("nz")) {
            if (pc.T == 1 && pc.thinking) {
                last_nz_t1 = got.logits;
            } else if (pc.T == 2 && pc.thinking) {
                last_nz_t2 = got.logits;
            } else if (pc.T == 3 && pc.thinking) {
                last_nz_t3 = got.logits;
            } else if (pc.T == 3 && !pc.thinking) {
                last_nz_t3n = got.logits;
            }
        } else if (pc.fixture == std::string("mix")) {
            last_mix_t2 = got.logits;
        }
    }

    char label[160];
    // guard 3: loaded-vs-applied (extends #19's static load-line check with the
    // per-build applied counters, which the load line does not cover)
    snprintf(label, sizeof(label), "L3 loaded: 'loop lora: core>0 coda>0' on nonzero");
    CHECK_BOOL(label, loaded.load_core > 0 && loaded.load_coda > 0, true);
    CHECK_BOOL("L3 applied: build core_applied>0 at T=2", loaded.build_core_applied > 0, true);
    CHECK_BOOL("L3 applied: build core_gated>0 at T=2 (gate rows used)", loaded.build_core_gated > 0, true);
    CHECK_BOOL("L3 applied: build coda_applied>0 at T=2", loaded.build_coda_applied > 0, true);
    {
        run_result t1 = run_case(g_nz, 1, true);
        CHECK_BOOL("L3 applied: zero applications at T=1 (reference windows)",
                t1.build_core_applied == 0 && t1.build_coda_applied == 0, true);
    }

    // divergence proof: passes must move the logits, not just load weights
    CHECK_BOOL("L2 divergence nz T=2 != T=1", !last_nz_t1.empty() && last_nz_t1 != last_nz_t2, true);
    CHECK_BOOL("L2 divergence nz T=3 != T=2", !last_nz_t2.empty() && last_nz_t2 != last_nz_t3, true);
    CHECK_BOOL("L2 divergence thinking off != on at T=3", !last_nz_t3.empty() && last_nz_t3 != last_nz_t3n, true);
    CHECK_BOOL("L2 divergence nonzero-LoRA T=2 != mixer-only T=2",
            !last_mix_t2.empty() && last_nz_t2 != last_mix_t2, true);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s --check overlay_goldens.json engine_pins.json NZ.gguf MIX.gguf LOOP.gguf\n"
                        "       %s --dump OUTDIR NZ.gguf MIX.gguf LOOP.gguf\n", argv[0], argv[0]);
        return 2;
    }
    const std::string mode = argv[1];

    if (mode == "--dump") {
        if (argc < 6) {
            return 2;
        }
        llama_log_set(log_capture, nullptr);
        const std::string dir = argv[2];
        std::filesystem::create_directories(dir);
        g_nz = argv[3];
        g_mix = argv[4];
        g_loop = argv[5];
        struct pin_case { const char * name; const char * fixture; int T; bool thinking; };
        const std::vector<pin_case> cases = {
            { "nz_t1", "nz", 1, true }, { "nz_t2", "nz", 2, true }, { "nz_t3", "nz", 3, true },
            { "nz_t3_nothink", "nz", 3, false }, { "mix_t2", "mix", 2, true }, { "loop_t2", "loop", 2, true },
        };
        for (const auto & pc : cases) {
            const std::string fx = pc.fixture == std::string("nz") ? g_nz
                                 : pc.fixture == std::string("mix") ? g_mix : g_loop;
            run_result r = run_case(fx, pc.T, pc.thinking);
            if (r.logits.empty()) {
                return 1;
            }
            const std::string path = dir + "/" + pc.name + ".f32";
            FILE * f = fopen(path.c_str(), "wb");
            const int32_t n_vocab = (int32_t) r.logits.size();
            fwrite(&n_vocab, 4, 1, f);
            fwrite(r.logits.data(), 4, r.logits.size(), f);
            fwrite(r.gen.data(), 4, r.gen.size(), f);
            fclose(f);
            printf("dumped %s (%d vocab, %zu gen tokens)\n", path.c_str(), n_vocab, r.gen.size());
        }
        return fails == 0 ? 0 : 1;
    }

    if (mode != "--check" || argc < 7) {
        return 2;
    }
    llama_log_set(log_capture, nullptr);
    g_nz = argv[4];
    g_mix = argv[5];
    g_loop = argv[6];
    run_layer1(argv[2]);
    const int l2 = run_layer2(argv[3]);
    if (l2 == 77 && fails == 0) {
        printf("issue #20 golden harness: layer 1 passed, layer 2 SKIP (arch %s)\n",
               golden_arch().c_str());
        return 77;
    }
    printf("issue #20 golden harness: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
