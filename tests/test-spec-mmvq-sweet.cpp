#include "speculative.h"

#undef NDEBUG
#include <cassert>
#include <cstdlib>
#include <cstdio>

// MMVQ 8-row sweet-spot batching policy (issue #48).
// Adapted from https://github.com/JakeATX/llamAmpere (MIT), commit d0f8f3f3: policy half only
// (verify-row cap); the fit-side attn_window ladder and copy-first span parts are not ported here.

static void set_sweet(const char * val) {
    if (val) {
        setenv("LLAMA_SPEC_MMVQ_SWEET", val, 1);
    } else {
        unsetenv("LLAMA_SPEC_MMVQ_SWEET");
    }
}

int main() {
    // default off: behavior unchanged, cap disabled
    set_sweet(nullptr);
    assert(!common_spec_mmvq_sweet_spot_enabled());
    assert(common_spec_mmvq_ngram_rs_cap(31) == -1);

    set_sweet("0");
    assert(!common_spec_mmvq_sweet_spot_enabled());
    assert(common_spec_mmvq_ngram_rs_cap(31) == -1);

    // gated on: drafts + anchor stay inside the 8-row MMVQ fast path
    set_sweet("1");
    assert(common_spec_mmvq_sweet_spot_enabled());

    // typical RS window (draft n_max 31): cap at 7 so verify is 8 rows
    assert(common_spec_mmvq_ngram_rs_cap(31) == 7);
    assert(common_spec_mmvq_ngram_rs_cap(64) == 7);

    // smaller windows bind first and keep the +1 anchor within 8 rows
    assert(common_spec_mmvq_ngram_rs_cap(7) == 7);
    assert(common_spec_mmvq_ngram_rs_cap(3) == 3);
    assert(common_spec_mmvq_ngram_rs_cap(1) == 1);

    // non-RS / unknown window: policy off for that target
    assert(common_spec_mmvq_ngram_rs_cap(0) == -1);
    assert(common_spec_mmvq_ngram_rs_cap(-1) == -1);

    printf("ok\n");
    return 0;
}
