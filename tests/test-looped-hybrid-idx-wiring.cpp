// plans/sparse-prefill leaf 02 wiring smoke: qwen35_looped instantiates
// llama_memory_hybrid_idx when LLAMA_Q35_QUEST is set.
//
// The memory layer is wired through hparams: the flag sizes
// indexer_head_size/indexer_kpool in load_arch_hparams, create_memory then
// picks hybrid_idx with the FA layers on filter_idx. The evidence here is the
// hybrid_idx construction log ("creating indexer KV cache"), the load-time
// Quest banner, a working alloc + decode and finite logits on both sides of
// the flag.
//
// Drives the llama API directly with token IDs (the tiny fixtures have no
// working text tokenizer, see test-looped-sparse-smoke.cpp).

#include "llama.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int fails = 0;

static std::string g_log;
static bool g_log_idx_cache   = false;
static bool g_log_quest_banner = false;

static void smoke_log_callback(ggml_log_level level, const char * text, void * user) {
    (void) level;
    (void) user;
    if (text) {
        g_log += text;
        if (strstr(text, "creating indexer KV cache")) {
            g_log_idx_cache = true;
        }
        if (strstr(text, "LLAMA_Q35_QUEST set")) {
            g_log_quest_banner = true;
        }
    }
}

static void check(bool ok, const char * what) {
    if (!ok) {
        fails++;
        fprintf(stderr, "FAIL %s\n", what);
    } else {
        fprintf(stderr, "ok   %s\n", what);
    }
}

static bool logits_finite(const float * logits, int n) {
    for (int i = 0; i < n; i++) {
        if (!std::isfinite(logits[i])) {
            return false;
        }
    }
    return true;
}

// shallow prompt: the loop overlay goes non-finite at high depth on the tiny
// fixture (pre-existing, fixture quirk), so the smoke decodes 64 tokens and
// asserts completion + finite logits, not text quality
static std::vector<float> run_decode(llama_model * model, int n_prompt) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 256;
    cparams.n_batch    = 64;
    cparams.no_perf    = true;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "FAIL context init\n");
        fails++;
        return {};
    }

    std::vector<llama_token> tokens;
    for (int i = 0; i < n_prompt; i++) {
        tokens.push_back((llama_token) (i % 128));
    }

    int n_past = 0;
    while (n_past < n_prompt) {
        const int chunk = std::min(64, n_prompt - n_past);
        llama_batch batch = llama_batch_get_one(tokens.data() + n_past, chunk);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "FAIL decode at %d\n", n_past);
            fails++;
            break;
        }
        n_past += chunk;
    }

    std::vector<float> out;
    if (n_past == n_prompt) {
        const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
        const float * lg = llama_get_logits(ctx);
        out.assign(lg, lg + n_vocab);
    }
    llama_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.GGUF\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];

    llama_backend_init();
    llama_log_set(smoke_log_callback, nullptr);

    llama_model_params mparams = llama_model_default_params();

    // ---- cell 1: flag OFF, the dense hybrid, no indexer cache ----
    unsetenv("LLAMA_Q35_QUEST");
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "FAIL model load (flag off)\n");
        return 1;
    }
    check(!g_log_quest_banner, "flag OFF: no Quest banner");
    check(!g_log_idx_cache, "flag OFF: no indexer KV cache (dense hybrid kept)");

    std::vector<float> logits = run_decode(model, 64);
    check(!logits.empty(), "flag OFF: decode completes");
    check(logits_finite(logits.data(), (int) logits.size()), "flag OFF: finite logits");
    llama_model_free(model);

    // ---- cell 2: flag ON, hybrid_idx instantiated, alloc + decode work ----
    setenv("LLAMA_Q35_QUEST", "1", 1);
    g_log.clear();
    g_log_idx_cache    = false;
    g_log_quest_banner = false;

    model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "FAIL model load (flag on)\n");
        return 1;
    }
    check(g_log_quest_banner, "flag ON: Quest banner logged");

    logits = run_decode(model, 64);
    // create_memory runs at context init (inside run_decode), so the indexer
    // cache evidence lands here
    check(g_log_idx_cache, "flag ON: hybrid_idx indexer KV cache created");
    check(!logits.empty(), "flag ON: decode completes");
    check(logits_finite(logits.data(), (int) logits.size()), "flag ON: finite logits");
    llama_model_free(model);

    unsetenv("LLAMA_Q35_QUEST");
    llama_log_set(nullptr, nullptr);
    llama_backend_free();

    if (fails == 0) {
        fprintf(stderr, "hybrid-idx wiring smoke: PASS\n");
        return 0;
    }
    fprintf(stderr, "hybrid-idx wiring smoke: %d FAILURES\n", fails);
    return 1;
}
