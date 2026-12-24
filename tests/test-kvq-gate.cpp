// kvq-no-loop leaf 00T test gate (plans/kvq-no-loop/00T-test-gate.md).
//
// Encodes the kvq engagement matrix (F1-F3) and the T>=2 loop guard (T3)
// per contracts C1/C3 of plans/kvq-no-loop/master.md:
//   F1: default depth (LLAMA_LOOPED_PASSES unset) + kvq on: the looped
//       graph selects T = 1, so the eligibility passes-term holds and no
//       'kvq refused' line appears
//   F2: LLAMA_LOOPED_PASSES=1 + kvq on: engaged (same passes-term)
//   F3: LLAMA_LOOPED_PASSES=2 + kvq on: 'kvq refused, loop passes = 2'
//       and the kvq switch cleared (dense path)
//   T3: LLAMA_LOOPED_PASSES=2 with kvq off: 'looped graph passes = 2'
//       (pure loop behavior, must stay green through leaves 02/03)
// Two levels:
//   - predicate cells: llama_graph_kvq_eligible with cparams variants and a
//     fake kvq-capable device (CPU-safe, always run)
//   - e2e cells: the tiny looped fixture through the llama API with captured
//     logs (test-looped-golden capture pattern), CPU-restricted
//   - the real store engagement proof needs a non-CPU kvq-capable device:
//     it runs there and prints an explicit SKIPPED-no-kvq-device marker
//     otherwise (the CPU device never serves kvq at runtime)

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include "../src/llama-cparams.h"
#include "../src/llama-hparams.h"
#include "../src/llama-model.h"
#include "../src/llama-graph.h"
// the fake kvq-capable device needs the complete device struct
#include "../ggml/src/ggml-backend-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, what) do { ++g_checks; if (!(cond)) { ++g_fails; fprintf(stderr, "FAIL %s\n", what); } } while (0)

// --- predicate cells --------------------------------------------------------

// model stand-in (llama_model is not final; same shape as
// test-llama-kvq-eligibility.cpp)
struct fake_model : llama_model_base {
    fake_model() : llama_model_base(llama_model_default_params()) {}
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

static bool fake_kvq_supports(ggml_backend_dev_t dev) {
    (void) dev;
    return true;
}

// a GPU device with the C6 kvq marker; lets the predicate cells run on a
// CPU-only host (the e2e engagement proof uses a real device instead)
static ggml_backend_dev_t fake_kvq_dev() {
    static ggml_backend_device dev = [] {
        ggml_backend_device d = {};
        d.iface.supports_kvq_attn = fake_kvq_supports;
        d.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        return d;
    }();
    return &dev;
}

static bool pred_cell(int32_t passes, bool set_passes, bool env_disable) {
    if (env_disable) {
        setenv("LLAMA_KVQ_DISABLE", "1", 1);
    } else {
        unsetenv("LLAMA_KVQ_DISABLE");
    }
    llama_cparams cp = {};
    cp.kvq.enabled  = true;
    cp.kvq.tier     = LLAMA_KVQ_TIER_VRAM;
    cp.flash_attn   = true;
    cp.causal_attn  = true;
    cp.n_seq_max    = 1;
    // default depth: loop_passes keeps its cparams default (= 1,
    // llama-cparams.h), the value the graph selects with the env unset
    if (set_passes) {
        cp.loop_passes = passes;
    }
    cp.n_ctx    = 512;
    cp.n_ctx_seq = 512;
    cp.n_batch  = 64;
    cp.n_ubatch = 64;

    fake_model model;
    model.hparams.n_layer_all        = 1;
    model.hparams.n_embd_head_k_full = 128;
    model.hparams.is_swa_impl[0]     = 0;

    const bool got = llama_graph_kvq_eligible(cp, model.hparams, fake_kvq_dev());
    unsetenv("LLAMA_KVQ_DISABLE");
    return got;
}

static void test_predicate_matrix() {
    printf("predicate matrix (llama_graph_kvq_eligible, fake kvq device)\n");
    char label[160];
    snprintf(label, sizeof(label), "F1 predicate: default depth (loop_passes default) eligible");
    CHECK(pred_cell(1, false, false), label);
    snprintf(label, sizeof(label), "F2 predicate: LLAMA_LOOPED_PASSES=1 eligible");
    CHECK(pred_cell(1, true, false), label);
    snprintf(label, sizeof(label), "F3 predicate: LLAMA_LOOPED_PASSES=2 refused");
    CHECK(!pred_cell(2, true, false), label);
    snprintf(label, sizeof(label), "T=3 refused");
    CHECK(!pred_cell(3, true, false), label);
    snprintf(label, sizeof(label), "T=4 refused (tiny fixture T_max)");
    CHECK(!pred_cell(4, true, false), label);
    snprintf(label, sizeof(label), "LLAMA_KVQ_DISABLE kill switch refuses");
    CHECK(!pred_cell(1, false, true), label);
}

// --- e2e cells --------------------------------------------------------------

static std::vector<std::string> g_logs;

static void log_capture(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_logs.push_back(text);
}

struct gate_run {
    int  passes_logged = -1;
    bool kvq_refused   = false;
    bool store_enabled = false;
};

static gate_run scan_logs(size_t from) {
    gate_run out;
    for (size_t i = from; i < g_logs.size(); ++i) {
        const std::string & l = g_logs[i];
        size_t pos;
        if ((pos = l.find("looped graph passes = ")) != std::string::npos) {
            out.passes_logged = atoi(l.c_str() + pos + strlen("looped graph passes = "));
        }
        if (l.find("kvq refused") != std::string::npos) {
            out.kvq_refused = true;
        }
        if (l.find("kvq: store enabled") != std::string::npos) {
            out.store_enabled = true;
        }
    }
    return out;
}

static gate_run run_gate_case(const char * model_path, const char * passes_env, bool kvq_on, bool cpu_only) {
    gate_run out;
    const size_t logs0 = g_logs.size();

    unsetenv("LLAMA_KVQ_DISABLE");
    if (passes_env) {
        setenv("LLAMA_LOOPED_PASSES", passes_env, 1);
    } else {
        unsetenv("LLAMA_LOOPED_PASSES");
    }

    llama_model_params mparams = llama_model_default_params();
    static ggml_backend_dev_t cpu_devs[2] = { nullptr, nullptr };
    if (cpu_only) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu) {
            cpu_devs[0] = cpu;
            cpu_devs[1] = nullptr;
            mparams.devices = cpu_devs;
        }
        mparams.n_gpu_layers = 0;
    }

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "FAIL run_gate_case: model load %s\n", model_path);
        ++g_checks;
        ++g_fails;
        unsetenv("LLAMA_LOOPED_PASSES");
        return out;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 64;
    cparams.n_batch   = 32;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    cparams.kvq_enabled = kvq_on ? 1 : 0;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "FAIL run_gate_case: ctx init %s\n", model_path);
        ++g_checks;
        ++g_fails;
    } else {
        llama_token prompt[4] = { 1, 2, 3, 4 };
        if (llama_decode(ctx, llama_batch_get_one(prompt, 4)) != 0) {
            fprintf(stderr, "FAIL run_gate_case: decode %s\n", model_path);
            ++g_checks;
            ++g_fails;
        }
        llama_free(ctx);
    }
    llama_model_free(model);
    unsetenv("LLAMA_LOOPED_PASSES");
    return scan_logs(logs0);
}

static void test_e2e_matrix(const char * fixture) {
    printf("e2e matrix (tiny looped fixture, CPU-restricted runs)\n");

    gate_run f1 = run_gate_case(fixture, nullptr, true, true);
    CHECK(f1.passes_logged == 1, "F1 e2e: default depth selects T = 1");
    CHECK(!f1.kvq_refused, "F1 e2e: no kvq refusal at default depth");

    gate_run f2 = run_gate_case(fixture, "1", true, true);
    CHECK(f2.passes_logged == 1, "F2 e2e: LLAMA_LOOPED_PASSES=1 selects T = 1");
    CHECK(!f2.kvq_refused, "F2 e2e: no kvq refusal at T = 1");

    gate_run f3 = run_gate_case(fixture, "2", true, true);
    CHECK(f3.passes_logged == 2, "F3 e2e: LLAMA_LOOPED_PASSES=2 reports passes = 2");
    CHECK(f3.kvq_refused, "F3 e2e: kvq refused at T = 2");

    // T3 regression guard: pure loop behavior with kvq off
    gate_run t3 = run_gate_case(fixture, "2", false, true);
    CHECK(t3.passes_logged == 2, "T3 guard: looped graph passes = 2 with kvq off");
    CHECK(!t3.kvq_refused, "T3 guard: no refusal with kvq off");

    // engagement proof: the store enable line needs a real kvq-capable device
    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gdev != nullptr && ggml_backend_dev_supports_kvq_attn(gdev)) {
        gate_run f1d = run_gate_case(fixture, nullptr, true, false);
        CHECK(f1d.store_enabled, "F1 e2e engagement: kvq store enabled at default depth");
        CHECK(f1d.passes_logged == 1 && !f1d.kvq_refused, "F1 e2e engagement: T = 1, no refusal");
    } else {
        printf("SKIP F1 e2e engagement proof: SKIPPED-no-kvq-device\n");
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <tiny-looped.gguf>\n", argv[0]);
        return 2;
    }
    llama_log_set(log_capture, nullptr);

    printf("== kvq gate matrix (leaf 00T, F1-F3 + T3 guard) ==\n");
    test_predicate_matrix();
    test_e2e_matrix(argv[1]);

    printf("== %d checks, %d failures ==\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
