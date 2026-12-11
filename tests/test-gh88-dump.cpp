// gh88 static lane: dump looped graph node lists per T via LLAMA_DOT_DUMP.
// usage: test-gh88-dump LOOPED.gguf STOCK.gguf OUT_PREFIX
// prefill n in {4,16,32}, then 2 decode steps, at T=1..3 and stock.
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int run(const char * model, int T, const char * prefix) {
    char buf[16];
    snprintf(buf, sizeof(buf), "%d", T);
    setenv("LLAMA_LOOPED_PASSES", buf, 1);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(model, mp);
    if (!m) {
        fprintf(stderr, "load failed: %s\n", model);
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 64;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) {
        llama_model_free(m);
        return 1;
    }
    for (int n : { 4, 16, 32 }) {
        std::vector<llama_token> tok(n);
        for (int i = 0; i < n; i++) {
            tok[i] = 1 + (llama_token) (i % 40);
        }
        char path[512];
        snprintf(path, sizeof(path), "%s_T%d_N%d", prefix, T, n);
        setenv("LLAMA_DOT_DUMP", path, 1);
        llama_batch b = llama_batch_get_one(tok.data(), n);
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "prefill failed T=%d n=%d\n", T, n);
        }
        if (n == 32) {
            // decode steps, to size the per-step graph at each T
            snprintf(path, sizeof(path), "%s_T%d_DEC", prefix, T);
            setenv("LLAMA_DOT_DUMP", path, 1);
            llama_token t1 = 1;
            llama_token t2 = 2;
            llama_batch d = llama_batch_get_one(&t1, 1);
            llama_decode(ctx, d);
            d = llama_batch_get_one(&t2, 1);
            llama_decode(ctx, d);
        }
    }
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s LOOPED.gguf STOCK.gguf OUT_PREFIX\n", argv[0]);
        return 2;
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    for (int T : { 1, 2, 3 }) {
        run(argv[1], T, argv[3]);
    }
    run(argv[2], 1, argv[3]);
    return 0;
}
