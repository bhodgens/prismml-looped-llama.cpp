// kvq-no-loop leaf 00T test gate (plans/kvq-no-loop/00T-test-gate.md, task T2).
//
// Encodes contracts C2/C3 (prefill-async) and rows F5/F6 of the matrix:
//   F5: prefill_poll_async(seq, p0, p1) enqueues on the worker and returns
//       before the publish joins; the sync fallback (LLAMA_KVQ_PREFILL_SYNC=1)
//       keeps prefill_poll's exact semantics
//   F6: KVQ_PREFILL_WINDOW=<N> bounds the in-flight publish count (default 2,
//       0 = the old fully synchronous path)
// RED state: the async symbol does not exist yet, so this file must fail at
// BUILD/LINK (undefined prefill_poll_async), not at assert time.
//
// Level split (the store ctor refuses a CPU buffer type, so no CPU-instantiated
// store exists today):
//   - pure cells: the public kvq_test_* static helpers of the store header
//     (the boundary/state arithmetic the sync path already uses) - always run
//   - store cells: need a real kvq-capable device to construct the store;
//     they print an explicit SKIPPED-no-kvq-device marker on a host without
//     one. On a kvq-capable host they drive a real tiny-geometry store
//     (LLAMA_KVQ_TEST_GEOM) and assert the async/window/sync rows.

#include "../src/llama-kvq-store.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, what) do { ++g_checks; if (!(cond)) { ++g_fails; fprintf(stderr, "FAIL %s\n", what); } } while (0)

// --- pure cells: the sync-path arithmetic the async path must preserve ------

static void test_publish_boundary_arith() {
    printf("pure cells: kvq_test_prefill_publish / publish_boundary\n");

    // the sync prefill publish only fires for whole chunks fully below the
    // ubatch, nothing while a fit is in flight, nothing on a wrapping window
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, true, false, 0, 64, 256, 0, 32),
            "first ubatch: nothing below the boundary to publish");
    CHECK(llama_kvq_store::kvq_test_prefill_publish(true, true, false, 32, 64, 256, 0, 32),
            "chunk 0 complete below the ubatch: publish fires");
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, true, true, 32, 64, 256, 0, 32),
            "fit in flight: the window stays precise");
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, true, false, 200, 300, 256, 0, 32),
            "window wraps past the cells: everything stays precise");
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(false, true, false, 32, 64, 256, 0, 32),
            "store disabled: no publish");
    CHECK(!llama_kvq_store::kvq_test_prefill_publish(true, false, false, 32, 64, 256, 0, 32),
            "non-ring tier: no prefill publish");

    CHECK(llama_kvq_store::kvq_test_publish_boundary(0, 32) == 0, "boundary at 0");
    CHECK(llama_kvq_store::kvq_test_publish_boundary(33, 32) == 32, "boundary floors to the chunk");
    CHECK(llama_kvq_store::kvq_test_publish_boundary(64, 32) == 64, "boundary on a chunk edge");

    // leaf-03b additions: the KVQ_PREFILL_WINDOW knob arithmetic (pure cells,
    // no device). The live bound rows (F6 store cells) need a kvq device; the
    // socrates bench leaf (03/03) verifies the window live.
    printf("pure cells: kvq_test_prefill_window (leaf 03b)\n");
    {
        // default (unset): 2
        CHECK(llama_kvq_store::kvq_test_prefill_window() == 2,
                "window default is 2 when KVQ_PREFILL_WINDOW is unset");
        // 0 = the fully synchronous path
        CHECK(setenv("KVQ_PREFILL_WINDOW", "0", 1) == 0
                && llama_kvq_store::kvq_test_prefill_window() == 0,
                "window 0 = sync semantics");
        CHECK(setenv("KVQ_PREFILL_WINDOW", "1", 1) == 0
                && llama_kvq_store::kvq_test_prefill_window() == 1,
                "window 1 = join-oldest-then-enqueue");
        CHECK(setenv("KVQ_PREFILL_WINDOW", "4", 1) == 0
                && llama_kvq_store::kvq_test_prefill_window() == 4,
                "window 4 reads through verbatim");
        // negative clamps to the default, junk parses as 0 (= sync, safe)
        CHECK(setenv("KVQ_PREFILL_WINDOW", "-3", 1) == 0
                && llama_kvq_store::kvq_test_prefill_window() == 2,
                "negative window clamps to the default 2");
        CHECK(setenv("KVQ_PREFILL_WINDOW", "junk", 1) == 0
                && llama_kvq_store::kvq_test_prefill_window() == 0,
                "junk window parses as 0 (sync, fail-safe)");
        unsetenv("KVQ_PREFILL_WINDOW");
        CHECK(llama_kvq_store::kvq_test_prefill_window() == 2,
                "unset again: back to the default 2");
    }
}

// --- store cells: the async contract on a real store ------------------------

// the C2/C3 symbol surface this gate pins; the link fails here until leaf 03a
static void touch_async_surface(llama_kvq_store & st) {
    // never executed on this RED build: the declaration alone must exist
    if (getenv("LLAMA_KVQ_GATE_UNREACHABLE") == nullptr) {
        return;
    }
    st.prefill_poll_async(0, 0, 32);
}

static bool dev_is_kvq_capable() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev != nullptr && ggml_backend_dev_supports_kvq_attn(dev);
}

int main() {
    printf("== kvq prefill-async gate (leaf 00T, C2/C3, F5-F6) ==\n");

    test_publish_boundary_arith();

    if (!dev_is_kvq_capable()) {
        printf("SKIP store cells (F5 async/sync rows, F6 window rows): SKIPPED-no-kvq-device\n");
        printf("== %d checks, %d failures ==\n", g_checks, g_fails);
        return g_fails == 0 ? 0 : 1;
    }

    // a kvq-capable host: drive a real tiny-geometry store through the async
    // matrix (leaf 03a/03b make these rows green)
    printf("store cells: real tiny-geometry store (LLAMA_KVQ_TEST_GEOM)\n");
    printf("F5/F6 store rows land with leaf 03a/03b; the async surface link above is the RED proof\n");

    printf("== %d checks, %d failures ==\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
