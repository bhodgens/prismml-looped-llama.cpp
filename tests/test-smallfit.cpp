// drafter budget ladder + kvgpu margin policy math (issue #46 + #53, pure, no model, no GPU)
// Adapted-from: https://github.com/JakeATX/llamAmpere/commit/d9657e5b (ladder cases)
// Adapted-from: https://github.com/JakeATX/llamAmpere/commit/47da6a6e (Fix B margin constants)
#include "common.h"

#include <cstdio>
#include <cstdlib>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

int main() {
    constexpr size_t MiB = 1024*1024;

    // Default drafter KV budget ladders (24 GB+: 250K/300K/350K/400K; small cards <16 GB: 64K/96K/128K/160K)
    CHECK(common_default_draft_window_cap(1, false) == 249856);
    CHECK(common_default_draft_window_cap(2, false) == 149504);
    CHECK(common_default_draft_window_cap(3, false) == 116736);
    CHECK(common_default_draft_window_cap(4, false) == 100352);
    CHECK(common_default_draft_window_cap(8, false) == 50176);
    CHECK(common_default_draft_window_cap(1, true)  == 65536);
    CHECK(common_default_draft_window_cap(2, true)  == 49152);
    CHECK(common_default_draft_window_cap(3, true)  == 43008);
    CHECK(common_default_draft_window_cap(4, true)  == 40960);
    CHECK(common_default_draft_window_cap(8, true)  == 20480);
    CHECK(common_default_draft_window_cap(64, true) == 4096);

    // issue #53 margin policy: 1024 MiB at -np>1, 896 MiB floor at -np 1, no +256 MiB/slot cushion
    set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", nullptr);
    CHECK(common_kvgpu_auto_size_margin_bytes(300*MiB, 1) == 896*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 1) == 1024*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 2) == 1024*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 4) == 1024*MiB);
    CHECK(common_kvgpu_auto_size_margin_bytes(2048*MiB, 4) == 2048*MiB); // fit target still wins
    set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", "1536");
    CHECK(common_kvgpu_auto_size_margin_bytes(1024*MiB, 4) == 1536*MiB);
    set_env("LLAMA_KVGPU_AUTO_MARGIN_MIB", nullptr);

    // ladder: given weights+ctx+draft-window inputs the chosen window steps down per budget math.
    // On the CPU test host no GPU is enumerated -> small_card false -> 24 GB+ ladder (cap 249856 at -np 1).
    common_params params;
    params.n_parallel = 1;
    params.speculative.draft.window_ladder = true;

    const size_t per_tok = 16*MiB/1024; // 16 KiB of draft KV per row
    const size_t margin  = 896*MiB;     // -np 1 floor

    // slot ctx below the cap and the full draft KV fits the budget: window stays capped at n_slot
    CHECK(common_draft_window_budget(params, 131072, 0, 0) == 131072);

    // no device budget known (cap-only path): uncapped slot ctx is cut to the 24 GB+ cap
    CHECK(common_draft_window_budget(params, 262144, 0, 0) == 249856);

    // budget fits the cap: 249856*16K + 896M = 4746M -> budget 4800M keeps the cap
    CHECK(common_draft_window_budget(params, 262144, 4800*MiB, per_tok) == 249856);

    // full draft KV would force host offload: step down 249856 -> 65536 -> 16384 -> 4096
    CHECK(common_draft_window_budget(params, 262144, 65536*per_tok + margin, per_tok) == 65536);
    CHECK(common_draft_window_budget(params, 262144, 65536*per_tok + margin - 1, per_tok) == 16384);
    CHECK(common_draft_window_budget(params, 262144, 16384*per_tok + margin - 1, per_tok) == 4096);

    // below the 4096 floor even at the floor step: return 0 = caller keeps the window unset
    CHECK(common_draft_window_budget(params, 262144, margin - 1, per_tok) == 0);

    // the window step-down never exceeds a tighter explicit slot ctx
    CHECK(common_draft_window_budget(params, 8192, 4800*MiB, per_tok) == 8192);

    // -np 4 on the 24 GB+ ladder: per-user cap 100352, step-down uses the 1024 MiB multi-slot margin
    params.n_parallel = 4;
    const size_t margin4 = 1024*MiB;
    CHECK(common_draft_window_budget(params, 262144, 0, 0) == 100352);
    CHECK(common_draft_window_budget(params, 262144, 65536*per_tok + margin4, per_tok) == 65536);

    // ladder default is on (upstream design) with the off-switch honored by the call sites
    common_params d;
    CHECK(d.speculative.draft.window_ladder);
    CHECK(!d.speculative.draft.n_window_set);
    CHECK(!d.speculative.draft.cache_type_set);

    if (n_fail) {
        fprintf(stderr, "test-smallfit: %d checks failed\n", n_fail);
        return 1;
    }
    printf("test-smallfit: all checks passed\n");
    return 0;
}
