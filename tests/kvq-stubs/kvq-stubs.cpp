// kvq stubs - leaf 00T test gate (plans/kvq/master.md).
//
// Deliberately-red definitions for the C1 op contract, linked ONLY while the
// real headers lack GGML_OP_KVQ_ATTN (KVQ_API_AVAILABLE undefined). The
// declarations come from kvq-stubs.h; the C3 codec functions are NOT stubbed
// here (kvq-ref.h provides the real ported math - codec cases assert green
// today). C1 rows are RED by assertion: the stub builds a node that can never
// be a real KVQ node, so every case that requires the op fails its CHECK.
//
// Leaf 01 MUST define KVQ_API_AVAILABLE (GGML_OP_KVQ_ATTN in ggml.h) so this
// translation unit compiles to nothing; otherwise the definitions collide
// with the real symbols at link.

#include "kvq-stubs.h"

#include <cstdio>

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static bool kvq_stub_warned = false;

static void kvq_stub_note(void) {
    if (!kvq_stub_warned) {
        fprintf(stderr, "kvq-stubs: RED stub active, GGML_OP_KVQ_ATTN not implemented yet (leaf 00T gate)\n");
        kvq_stub_warned = true;
    }
}

#if !KVQ_API_AVAILABLE

// C1 - red: returns NULL (a real op never does), so callers fail loudly.
extern "C" struct ggml_tensor * ggml_kvq_attn(
        struct ggml_context * ctx,
        struct ggml_tensor * q,
        struct ggml_tensor * kc,
        struct ggml_tensor * vc,
        struct ggml_tensor * tab,
        struct ggml_tensor * pt,
        struct ggml_tensor * k,
        struct ggml_tensor * v,
        struct ggml_tensor * rkv,
        struct ggml_tensor * ridx,
        struct ggml_tensor * mask,
        float scale, int n_coarse, int n_chunk_rows, int mode,
        struct ggml_tensor * loopres_plane_k,
        struct ggml_tensor * loopres_plane_v,
        struct ggml_tensor * loopres_dtab) {
    (void) ctx; (void) q; (void) kc; (void) vc; (void) tab; (void) pt;
    (void) k; (void) v; (void) rkv; (void) ridx; (void) mask;
    (void) scale; (void) n_coarse; (void) n_chunk_rows; (void) mode;
    (void) loopres_plane_k; (void) loopres_plane_v; (void) loopres_dtab;
    kvq_stub_note();
    return nullptr;
}

#endif // !KVQ_API_AVAILABLE
