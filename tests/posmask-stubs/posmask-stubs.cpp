// posmask stubs - leaf 00T test gate (plans/posmask/master.md).
//
// Deliberately-red definitions for the C1/C2/C3 contracts, linked ONLY while
// the real headers lack them (POSMASK_API_AVAILABLE undefined). They make the
// posmask test binaries build and link today so `ctest -R posmask` reports
// assertion-level RED instead of breaking the whole build with link errors.
//
// Semantics chosen so every capability-dependent gate row is RED today and
// every pure-negative row stays assertable against the real implementation:
//   set_posmask  : no-op (node stays unmasked)        -> C1 rows RED
//   get_posmask  : reports false, NULL outputs        -> C1 rows RED
//   supports_*   : returns true for every device      -> C2 CPU-false row RED
//   eligible     : returns false unconditionally      -> C3 positive rows RED
//
// Leaf 01 MUST define POSMASK_API_AVAILABLE (or flip the C1b macro) in the
// real headers so this translation unit compiles to nothing; otherwise the
// definitions collide with the real symbols at link.

#include "posmask-stubs.h"

#include <cstdio>

// note helper stays available after leaf 01 flips the guard: the C3 stub
// (llama-side, leaf 03) is compiled unconditionally.
static bool posmask_stub_warned = false;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static void posmask_stub_note(void) {
    if (!posmask_stub_warned) {
        fprintf(stderr, "posmask-stubs: RED stub active, posmask API not implemented yet (leaf 00T gate)\n");
        posmask_stub_warned = true;
    }
}

#ifndef POSMASK_API_AVAILABLE

extern "C" {

// C1 - red: silently drops the posmask, node stays mask==NULL with no src[6]/[7].
void ggml_flash_attn_ext_set_posmask(
        struct ggml_tensor * a, struct ggml_tensor * kpos,
        struct ggml_tensor * qpos, int32_t n_window) {
    (void) a; (void) kpos; (void) qpos; (void) n_window;
    posmask_stub_note();
}

// C1 - red: always reports unset.
bool ggml_flash_attn_ext_get_posmask(const struct ggml_tensor * a,
        struct ggml_tensor ** kpos, struct ggml_tensor ** qpos, int32_t * n_window) {
    (void) a;
    if (kpos)     *kpos     = NULL;
    if (qpos)     *qpos     = NULL;
    if (n_window) *n_window = 0;
    posmask_stub_note();
    return false;
}

// C2 - red: wrong on purpose. C2 requires CPU == false; the CPU capability
// test therefore goes RED today instead of passing vacuously.
bool ggml_backend_dev_supports_flash_attn_posmask(ggml_backend_dev_t dev) {
    (void) dev;
    posmask_stub_note();
    return true;
}

}

#endif // !POSMASK_API_AVAILABLE

// C3 - red: ignored all inputs and reported ineligible while stubbed. Real
// predicate lands in src/llama-graph.cpp (leaf 03); the definition below is
// compiled only until src/llama-graph.h declares it.
#if !defined(LLAMA_GRAPH_POSMASK_ELIGIBLE_DECLARED)
bool llama_graph_posmask_eligible(const llama_cparams & cparams,
                                  const llama_model & model,
                                  ggml_backend_dev_t dev) {
    (void) cparams; (void) model; (void) dev;
    posmask_stub_note();
    return false;
}
#endif // !LLAMA_GRAPH_POSMASK_ELIGIBLE_DECLARED

