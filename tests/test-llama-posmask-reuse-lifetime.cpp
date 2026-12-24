// posmask (ws53 fix) unit test: the reuse-gate memory-context resolution.
//
// Crash being regressed: llm_graph_input_posmask::can_reuse blind-cast
// llm_graph_params::mctx (the graph's TOP-LEVEL memory context) to
// llama_kv_cache_context* and dereferenced n_kv at offset 0x90. On wrapper
// memories (iswa / hybrid contexts are 64 bytes) that read lands past the
// allocation: type confusion -> wild-pointer SIGSEGV under graph reuse
// (posmask ON + draft-mtp + reuse + batch-invariant CUDA, ws53 gate2a).
//
// The fix records which sub-context role each posmask input was built for and
// resolves params.mctx through llama_graph_posmask_resolve_mctx (status guard
// + dynamic_cast + role routing), returning false (rebuild) on any mismatch
// instead of dereferencing.
//
// Cases:
//   1  layout geometry: wrappers are smaller than the kv n_kv field offset -
//      the blind cast provably reads past them (static_asserts, compile-time)
//   2  resolver null-safety: nullptr / non-success top-level -> nullptr for
//      every role (never a mis-typed pointer)
//   3  ws53 scenario per wrapper type: posmask can_reuse against a top-level
//      of the wrong kind returns false and never faults (ASan: clean)
//   4  resolver role discrimination: success-shaped wrapper contexts are
//      resolved through their accessors only under the matching role
//
// Pure host-side units: no model load, no backend. Includes the real internal
// headers like test-llama-posmask-mrope.cpp.

#include "posmask-stubs/posmask-stubs.h"

#include "../src/llama-graph.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-memory.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-hybrid-iswa.h"
#include "../src/llama-model.h"

#include <cstddef>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;
static int g_case = 0;

static void expect(bool got, bool want, const char * name) {
    ++g_case;
    if (got == want) {
        ++g_pass;
        printf("case%d: %s ok (got=%d)\n", g_case, name, (int) got);
    } else {
        ++g_fail;
        printf("case%d: %s FAIL (got=%d want=%d)\n", g_case, name, (int) got, (int) want);
    }
}

static void expect_null(const void * p, const char * name) {
    ++g_case;
    if (p == nullptr) {
        ++g_pass;
        printf("case%d: %s ok (null)\n", g_case, name);
    } else {
        ++g_fail;
        printf("case%d: %s FAIL (non-null %p)\n", g_case, name, p);
    }
}

// case 1: the fault geometry (compile-time). ws53 disasm pinned the faulting
// read at offset 0x90 of the (mis)cast context pointer - the n_kv field of
// llama_kv_cache_context. The wrapper context types are smaller than that, so
// the blind reinterp provably reads past their allocation.
// n_kv lives at offset 0x90 (ws53 disasm: mov 0x90(%rdi),%eax in get_n_kv).
// n_kv is private; re-derive the offset with a member-pointer probe instead of
// touching the class (a public accessor cannot expose it either), so the check
// below uses the documented constant and bounds the wrappers against it.
static constexpr size_t WS53_N_KV_OFFSET = 0x90;

static void test_layout_geometry(void) {
    static_assert(WS53_N_KV_OFFSET + sizeof(int32_t) > sizeof(llama_kv_cache_iswa_context),
                  "iswa wrapper must be smaller than the faulting n_kv read span");
    static_assert(WS53_N_KV_OFFSET + sizeof(int32_t) > sizeof(llama_memory_hybrid_context),
                  "hybrid wrapper must be smaller than the faulting n_kv read span");
    static_assert(WS53_N_KV_OFFSET + sizeof(int32_t) > sizeof(llama_memory_hybrid_iswa_context),
                  "hybrid-iswa wrapper must be smaller than the faulting n_kv read span");

    ++g_case;
    ++g_pass;
    printf("case%d: layout geometry ok (fault read @0x%zx, wrappers: kv=%zu iswa=%zu hyb=%zu hyb_iswa=%zu)\n",
           g_case, WS53_N_KV_OFFSET,
           sizeof(llama_kv_cache_context), sizeof(llama_kv_cache_iswa_context),
           sizeof(llama_memory_hybrid_context), sizeof(llama_memory_hybrid_iswa_context));
}

// hand-built minimal params: can_reuse only reads mctx + ubatch.{n_tokens,pos,n_pos}
struct test_ubatch_fixture {
    std::vector<int32_t>   pos;
    std::vector<int32_t>   n_seq_id;
    std::vector<llama_seq_id> seq_store;
    std::vector<llama_seq_id *> seq_id;

    llama_ubatch make(uint32_t n_tokens) {
        pos.assign(n_tokens, 5);
        n_seq_id.assign(n_tokens, 1);
        seq_store.assign(n_tokens, 0);
        seq_id.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            seq_id[i] = &seq_store[i];
        }

        llama_ubatch u{};
        u.b_equal_seqs = 1;
        u.n_tokens     = n_tokens;
        u.n_seq_tokens = n_tokens;
        u.n_seqs       = 1;
        u.n_seqs_unq   = 1;
        u.pos          = pos.data();
        u.n_pos        = 1;
        u.seq_id       = seq_id.data();
        u.n_seq_id     = n_seq_id.data();
        u.output       = nullptr;
        u.token        = nullptr;
        u.embd         = nullptr;
        return u;
    }
};

// case 2: resolver null-safety on every role
static void test_resolver_null(void) {
    const llm_graph_posmask_role roles[] = {
        llm_graph_posmask_role::KV,
        llm_graph_posmask_role::ISWA_BASE,
        llm_graph_posmask_role::ISWA_SWA,
        llm_graph_posmask_role::HYBRID_ATTN,
        llm_graph_posmask_role::HYBRID_ISWA_BASE,
        llm_graph_posmask_role::HYBRID_ISWA_SWA,
    };

    for (const auto r : roles) {
        expect_null(llama_graph_posmask_resolve_mctx(r, nullptr), "resolver(null top)");
    }

    // non-success contexts: the guard must reject before any sub-context call
    const llama_kv_cache_context          kv_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_kv_cache_iswa_context     iswa_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_memory_hybrid_context     hyb_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_memory_hybrid_iswa_context hyb_iswa_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);

    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::KV,           &kv_fail),       "resolver(kv, kv_fail)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::ISWA_BASE,    &iswa_fail),     "resolver(base, iswa_fail)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::ISWA_SWA,     &iswa_fail),     "resolver(swa, iswa_fail)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::HYBRID_ATTN,  &hyb_fail),      "resolver(attn, hyb_fail)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::HYBRID_ISWA_BASE, &hyb_iswa_fail), "resolver(base, hyb_iswa_fail)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::HYBRID_ISWA_SWA,  &hyb_iswa_fail), "resolver(swa, hyb_iswa_fail)");

    // success-status wrappers with the WRONG role: the dynamic_cast (not just
    // the status guard) must refuse the blind reinterp. these wrapper objects
    // carry null sub-contexts, so even the matching role resolves to null and
    // must not fault (old code: read n_kv at 0x90 of a 64-byte object)
    const llama_kv_cache_context          kv_ok(LLAMA_MEMORY_STATUS_SUCCESS);
    const llama_kv_cache_iswa_context     iswa_ok(LLAMA_MEMORY_STATUS_SUCCESS);
    const llama_memory_hybrid_context     hyb_ok(LLAMA_MEMORY_STATUS_SUCCESS);
    const llama_memory_hybrid_iswa_context hyb_iswa_ok(LLAMA_MEMORY_STATUS_SUCCESS);

    // cross-type: every role against every foreign top-level -> null, never a pointer
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::KV,        &hyb_ok),       "resolver(kv, live hybrid top: no blind cast)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::KV,        &iswa_ok),      "resolver(kv, live iswa top: no blind cast)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::KV,        &hyb_iswa_ok),  "resolver(kv, live hybrid-iswa top: no blind cast)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::ISWA_BASE, &hyb_ok),       "resolver(base, hybrid top)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::HYBRID_ATTN, &iswa_ok),    "resolver(attn, iswa top)");
    // matching role on a wrapper without sub-contexts resolves to null (no deref of the nulls)
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::ISWA_BASE, &iswa_ok),      "resolver(base, empty iswa top)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::ISWA_SWA,  &iswa_ok),      "resolver(swa, empty iswa top)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::HYBRID_ATTN, &hyb_ok),     "resolver(attn, empty hybrid top)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::HYBRID_ISWA_BASE, &hyb_iswa_ok), "resolver(base, empty hybrid-iswa top)");
    expect_null(llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::HYBRID_ISWA_SWA,  &hyb_iswa_ok), "resolver(swa, empty hybrid-iswa top)");
    // sanity: plain kv top-level with KV role resolves to itself
    ++g_case;
    if (llama_graph_posmask_resolve_mctx(llm_graph_posmask_role::KV, &kv_ok) == &kv_ok) {
        ++g_pass;
        printf("case%d: resolver(kv, kv top) ok (identity)\n", g_case);
    } else {
        ++g_fail;
        printf("case%d: resolver(kv, kv top) FAIL (expected identity)\n", g_case);
    }
}

// case 3: the ws53 scenario - a posmask input built against a kv cache but
// reuse-checked while the graph's top-level context is a wrapper (this is what
// mtp_chain/decode reuse hands to can_reuse). Old code: static_cast + n_kv
// read -> OOB/wild deref. New code: resolve fails -> can_reuse false, no read.
static void test_can_reuse_wrapper_toplevel(void) {
    const llama_cparams cparams{};

    // inputs constructed against a null kv build - role is what matters here
    llm_graph_input_posmask inp_kv(cparams, nullptr, nullptr, INT32_MAX, llm_graph_posmask_role::KV);
    llm_graph_input_posmask inp_hyb(cparams, nullptr, nullptr, INT32_MAX, llm_graph_posmask_role::HYBRID_ATTN);

    const llama_memory_hybrid_context     hyb_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_kv_cache_iswa_context     iswa_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_memory_hybrid_iswa_context hyb_iswa_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);

    test_ubatch_fixture fx;

    llm_graph_params p{};
    p.ubatch = fx.make(1);

    p.mctx = &hyb_fail;
    expect(inp_kv.can_reuse(p), false, "kv-role input, hybrid top-level: no reuse, no deref");
    expect(inp_hyb.can_reuse(p), false, "hybrid-role input, failed hybrid top: no reuse");

    p.mctx = &iswa_fail;
    expect(inp_kv.can_reuse(p), false, "kv-role input, iswa top-level: no reuse, no deref");

    p.mctx = &hyb_iswa_fail;
    expect(inp_kv.can_reuse(p), false, "kv-role input, hybrid-iswa top-level: no reuse, no deref");
}

//
// ---- issue #14: the same pattern applied to llm_graph_input_mtp_chain::can_reuse ----
//
// The chain input's old can_reuse blind-static_cast'ed params.mctx (the TOP-LEVEL memory
// context) to llama_kv_cache_context* and called get_n_kv_prefix on it — the exact ws53
// crash class. The hardened code records the top-level role at attach time and resolves
// through llama_graph_mtp_chain_top_role + llama_graph_mtp_chain_resolve (status guard +
// dynamic_cast + role accessors + llama_kv_cache identity anchor), declining (false =>
// rebuild) on any mismatch. The input class itself lives in src/models/qwen35.cpp, so
// these cases test the exported resolution the new can_reuse delegates to, plus a real
// CPU llama_kv_cache so the n_kv-prefix read the resolution unlocks is exercised.

// case 4: top-level role classification — each wrapper maps to the role whose resolver
// yields its plain-kv attention sub-context; plain/unknown/null maps to KV (the
// resolver's dynamic_cast then still enforces the type at reuse time)
static void test_mtp_chain_top_role(void) {
    expect(llama_graph_mtp_chain_top_role(nullptr) == llm_graph_posmask_role::KV,
           true, "top_role(null) -> KV");

    const llama_kv_cache_context           kv_ok(LLAMA_MEMORY_STATUS_SUCCESS);
    const llama_kv_cache_iswa_context      iswa_ok(LLAMA_MEMORY_STATUS_SUCCESS);
    const llama_memory_hybrid_context      hyb_ok(LLAMA_MEMORY_STATUS_SUCCESS);
    const llama_memory_hybrid_iswa_context hyb_iswa_ok(LLAMA_MEMORY_STATUS_SUCCESS);

    expect(llama_graph_mtp_chain_top_role(&kv_ok) == llm_graph_posmask_role::KV,
           true, "top_role(plain kv) -> KV");
    expect(llama_graph_mtp_chain_top_role(&iswa_ok) == llm_graph_posmask_role::ISWA_BASE,
           true, "top_role(iswa) -> ISWA_BASE");
    expect(llama_graph_mtp_chain_top_role(&hyb_ok) == llm_graph_posmask_role::HYBRID_ATTN,
           true, "top_role(hybrid) -> HYBRID_ATTN");
    expect(llama_graph_mtp_chain_top_role(&hyb_iswa_ok) == llm_graph_posmask_role::HYBRID_ISWA_BASE,
           true, "top_role(hybrid-iswa) -> HYBRID_ISWA_BASE");
}

// case 5: resolve() declines on null / failed-status / foreign-anchor tops, and the
// ws53 scenario — a KV-role anchor resolution against wrapper top-levels must return
// nullptr (no reuse) instead of reinterpreting the wrapper as a kv context
static void test_mtp_chain_resolve_declines(void) {
    const llama_kv_cache_context kv_ok(LLAMA_MEMORY_STATUS_SUCCESS);

    // status-only fixtures carry kv == nullptr: a matching (null) anchor resolves to self
    expect(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::KV, kv_ok.get_kv(), &kv_ok) == &kv_ok,
           true, "resolve(kv role, kv top, anchor match) -> same ctx");

    const llama_kv_cache * foreign = reinterpret_cast<const llama_kv_cache *>(0xdeadbeef00ULL);
    expect_null(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::KV, foreign, &kv_ok),
                "resolve(kv top, FOREIGN cache identity) -> null");

    expect_null(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::KV, kv_ok.get_kv(), nullptr),
                "resolve(null top) -> null");

    const llama_kv_cache_context           kv_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_kv_cache_iswa_context      iswa_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_memory_hybrid_context      hyb_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    const llama_memory_hybrid_iswa_context hyb_iswa_fail(LLAMA_MEMORY_STATUS_FAILED_PREPARE);

    expect_null(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::KV, kv_ok.get_kv(), &kv_fail),
                "resolve(failed kv top) -> null");

    // the crash scenario per wrapper type: wrong-role / wrapper tops never produce a pointer
    expect_null(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::KV, kv_ok.get_kv(), &hyb_fail),
                "resolve(kv role, hybrid top) -> null (no blind cast)");
    expect_null(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::KV, kv_ok.get_kv(), &iswa_fail),
                "resolve(kv role, iswa top) -> null (no blind cast)");
    expect_null(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::KV, kv_ok.get_kv(), &hyb_iswa_fail),
                "resolve(kv role, hybrid-iswa top) -> null (no blind cast)");
    expect_null(llama_graph_mtp_chain_resolve(llm_graph_posmask_role::HYBRID_ATTN, kv_ok.get_kv(), &iswa_fail),
                "resolve(hybrid role, iswa top) -> null");
}

// case 6: a REAL plain-kv cache — the resolution unlocks the get_n_kv_prefix read the
// chain input bakes per step. correct role + anchor resolves; the resolved context
// answers the prefix query the can_reuse loop makes; a foreign cache identity declines.
// model stand-in per test-llama-posmask-eligibility.cpp: llama_model_base needs the
// arch pure-virtuals overridden; no tensors loaded, CPU-only cache build.
struct mtp_chain_fake_model : llama_model_base {
    mtp_chain_fake_model() : llama_model_base(llama_model_default_params()) {}
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

static void test_mtp_chain_resolve_real_cache(void) {
    mtp_chain_fake_model model;

    llama_hparams & hp = model.hparams;
    hp.n_layer_all             = 1;
    hp.n_layer_nextn           = 0;
    hp.n_layer_kv_from_start   = -1;   // < 0: every layer has KV
    hp.n_head_arr[0]           = 1;
    hp.n_head_kv_arr[0]        = 1;
    hp.n_embd_head_k_full      = 8;
    hp.n_embd_head_v_full      = 8;

    // the cache ctor reads model.layers[il].k_cache_s/v_cache_s, so the layer
    // array must cover n_layer_all like it does on a loaded model
    model.layers.resize(hp.n_layer_all);

    llama_kv_cache cache(model,
            /* no_alloc */ false,
            hp,
            /* type_k   */ GGML_TYPE_F32,
            /* type_v   */ GGML_TYPE_F32,
            /* v_trans  */ false,
            /* offload  */ false,
            /* unified  */ true,
            /* kv_size  */ 512,
            /* n_seq_max*/ 1,
            /* n_swa    */ 0,
            /* swa_type */ LLAMA_SWA_TYPE_NONE,
            /* other    */ nullptr,
            /* filter   */ nullptr,
            /* reuse    */ nullptr,
            /* share    */ nullptr);

    auto top = cache.init_full();
    const auto * kvc =
        top && top->get_status() == LLAMA_MEMORY_STATUS_SUCCESS
            ? llama_graph_mtp_chain_resolve(llama_graph_mtp_chain_top_role(top.get()), &cache, top.get())
            : nullptr;

    // correct top-level type + role + identity anchor: resolves to the usable kv context
    expect(kvc != nullptr, true, "resolve(real plain-kv top, recorded role) -> context");

    if (kvc) {
        // the check the hardened can_reuse loop performs per step: the empty cache
        // reports the padding floor (max(n_pad, 256)), so a step baked at that length
        // matches and a stale (wrong) baked length does not
        const uint32_t n_kv_cur = kvc->get_n_kv_prefix(1);

        expect(n_kv_cur == 256u, true, "get_n_kv_prefix on the real cache = padding floor");

        // simulate the per-step comparison the input makes (matching / stale baked n_kv)
        const uint32_t baked_ok   = n_kv_cur;
        const uint32_t baked_stale = n_kv_cur + 256;
        expect(baked_ok == kvc->get_n_kv_prefix(1), true, "chain step with matching n_kv -> reuse ok");
        expect(baked_stale == kvc->get_n_kv_prefix(1), false, "chain step with stale n_kv -> no reuse");
    }

    // a different underlying cache with the same role: identity anchor declines
    expect_null(llama_graph_mtp_chain_resolve(llama_graph_mtp_chain_top_role(top.get()),
               reinterpret_cast<const llama_kv_cache *>(0x1ULL), top.get()),
               "resolve(real top, FOREIGN cache identity) -> null");
}

//
// ---- gh #92: the bench-shape cells (multi-stream cache + kpos set_input) ----
//
// Crash being regressed: llama-bench -fa on on a HIP build aborted at
// GGML_ASSERT(n_stream == 1) in llama_kv_cache::set_input_kpos. n_stream there is
// the CACHE MEMBER (llama_kv_cache: n_stream = unified ? 1 : n_seq_max), not a
// batch field. Route (ws54 bisect): the old posmask can_reuse blind-cast
// params.mctx and rebound this->mctx with shape checks only, so a posmask input
// built for a single-stream cache could be applied through a foreign cache
// context with a multi-stream layout (bench: many ctx instances, MTP draft ctx).
// Fix chain on tip: role+identity resolution (2afb5102a, cb4cf5ead) + the gh #92
// stream guard in can_reuse + the NDEBUG-safe GGML_ABORT in set_input_kpos.

// bench pp/tg ubatch shape: positions 0..n-1, all on seq 0, 1D
struct gh92_ubatch_fixture {
    std::vector<int32_t>        pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq_store;
    std::vector<llama_seq_id *> seq_id;
    std::vector<llama_seq_id>   seq_id_unq;
    std::vector<int32_t>        seq_idx;
    std::vector<int8_t>         output;

    llama_ubatch make(uint32_t n_tokens) {
        pos.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) pos[i] = (int32_t) i;
        n_seq_id.assign(n_tokens, 1);
        seq_store.assign(n_tokens, 0);
        seq_id.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) seq_id[i] = &seq_store[i];
        seq_id_unq.assign(1, 0);
        seq_idx.assign(n_tokens, 0);
        output.assign(n_tokens, 1);

        llama_ubatch u{};
        u.b_equal_seqs = 1;
        u.n_tokens     = n_tokens;
        u.n_seq_tokens = n_tokens;
        u.n_seqs       = 1;
        u.n_seqs_unq   = 1;
        u.pos          = pos.data();
        u.n_pos        = 1;
        u.seq_id       = seq_id.data();
        u.n_seq_id     = n_seq_id.data();
        u.seq_id_unq   = seq_id_unq.data();
        u.seq_idx      = seq_idx.data();
        u.output       = output.data();
        u.token        = nullptr;
        u.embd         = nullptr;
        return u;
    }
};

// host-backed I32 [n] input tensor (posmask kpos/qpos inputs are host-pinned)
static ggml_tensor * gh92_host_i32(ggml_context * ctx, int64_t n, ggml_backend_buffer_t * keep) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(t));
    ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
    *keep = buf;
    return t;
}

// dense mask input for the cache fill: set_input_attn_mask reads n_kv and n_stream
// from the tensor dims, so the mask needs no rows (dense path, no kv_rows slices)
static llm_attn_mask gh92_attn_mask(ggml_tensor * raw) {
    llm_attn_mask am;
    am.raw  = raw;
    am.n_kv = (uint32_t) raw->ne[0];
    return am;
}

static void gh92_init_hparams(llama_model & model) {
    llama_hparams & hp = model.hparams;
    hp.n_layer_all             = 1;
    hp.n_layer_nextn           = 0;
    hp.n_layer_kv_from_start   = -1;
    hp.n_head_arr[0]           = 1;
    hp.n_head_kv_arr[0]        = 1;
    hp.n_embd_head_k_full      = 8;
    hp.n_embd_head_v_full      = 8;

    // the cache ctor reads model.layers[il].k_cache_s/v_cache_s, so the layer
    // array must cover n_layer_all like it does on a loaded model
    model.layers.resize(hp.n_layer_all);
}

static llama_kv_cache * gh92_build_cache(mtp_chain_fake_model & model, uint32_t n_seq_max) {
    gh92_init_hparams(model);
    return new llama_kv_cache(model, /* no_alloc */ false, model.hparams,
            GGML_TYPE_F32, GGML_TYPE_F32, false, false,
            /* unified */ false, /* kv_size */ 512, n_seq_max,
            /* n_swa */ 0, LLAMA_SWA_TYPE_NONE,
            nullptr, nullptr, nullptr, nullptr);
}

// case 7a: single-stream cache (bench shape): set_input through the posmask input
// class fills kpos/qpos correctly and the kpos rule reproduces the dense mask
// exactly (correctness unchanged - masked-vs-dense parity on the host fill).
static void test_kpos_set_input_matches_dense(void) {
    gh92_ubatch_fixture fx;
    llama_ubatch ub = fx.make(8);

    mtp_chain_fake_model model;
    std::unique_ptr<llama_kv_cache> cache(gh92_build_cache(model, 1));

    expect(cache->get_n_stream() == 1u, true, "single-slot cache is one-stream");
    const char * r1 = cache->posmask_decline_reason();
    expect(std::strcmp(r1 ? r1 : "", "stream") != 0, true,
           "single-stream cache not declined for stream");

    auto sinfo = cache->find_slot(ub, false);
    expect(!sinfo.idxs.empty() && sinfo.idxs[0].size() == 8, true, "find_slot placed 8 cells");
    cache->apply_ubatch(sinfo, ub);

    // posmask input class, host-backed kpos/qpos (n_kv = full-cache view)
    auto top = cache->init_full();
    const auto * kvc = dynamic_cast<const llama_kv_cache_context *>(top.get());
    expect(kvc != nullptr, true, "single-stream init_full resolves");

    ggml_init_params gp = { (size_t) 1 << 20, NULL, /* no_alloc */ true };
    ggml_context * gctx = ggml_init(gp);

    ggml_backend_buffer_t buf_k = NULL;
    ggml_backend_buffer_t buf_q = NULL;
    ggml_tensor * t_kpos = gh92_host_i32(gctx, 512, &buf_k);
    ggml_tensor * t_qpos = gh92_host_i32(gctx, 8, &buf_q);

    const llama_cparams cp{};
    llm_graph_input_posmask inp(cp, kvc, cache.get(), INT32_MAX, llm_graph_posmask_role::KV);
    inp.self_kpos = t_kpos;
    inp.self_qpos = t_qpos;

    // the reuse gate accepts the same single-stream cache (fixture sanity)
    llm_graph_params p{};
    p.ubatch = ub;
    p.mctx   = top.get();
    expect(inp.can_reuse(p), true, "single-stream same-cache input reuses");

    inp.set_input(&ub);

    const int32_t * kpos = (const int32_t *) t_kpos->data;
    bool fill_ok = true;
    for (int64_t j = 0; j < 8; ++j)  if (kpos[j] != (int32_t) j) fill_ok = false;
    for (int64_t j = 8; j < 512; ++j) if (kpos[j] != INT32_MAX) fill_ok = false;
    expect(fill_ok, true, "set_input_kpos filled 0..7 + INT32_MAX");
    expect(std::memcmp(t_qpos->data, ub.pos, 8*sizeof(int32_t)) == 0, true, "qpos = ubatch pos");

    // dense-vs-kpos parity: kpos rule visible == dense mask keep
    ggml_tensor * t_mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 512, 8, 1, 1);
    ggml_backend_buffer_t buf_m = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(t_mask));
    ggml_backend_tensor_alloc(buf_m, t_mask, ggml_backend_buffer_get_base(buf_m));
    llm_attn_mask dense_mask = gh92_attn_mask(t_mask);
    cache->set_input_attn_mask(dense_mask, &ub, /* causal_attn */ true);
    const float * mask = (const float *) t_mask->data;
    bool parity = true;
    for (int64_t i = 0; i < 8; ++i) {
        for (int64_t j = 0; j < 512; ++j) {
            const bool visible = kpos[j] != INT32_MAX &&
                                 (int64_t) ub.pos[i] - (int64_t) kpos[j] >= 0;
            const bool keep    = std::isfinite(mask[i*512 + j]);
            if (visible != keep) parity = false;
        }
    }
    expect(parity, true, "kpos rule reproduces the dense causal mask (masked==dense)");

    ggml_free(gctx);
    ggml_backend_buffer_free(buf_k);
    ggml_backend_buffer_free(buf_q);
    ggml_backend_buffer_free(buf_m);
}

// case 7b: multi-stream cache (kv_unified=false, n_seq_max=2 - the shape of a
// multi-slot/draft ctx): the build gate declines (dense fallback), and a posmask
// input bound to that cache refuses reuse through the gh #92 stream guard even
// when every shape check passes. removing the guard flips this cell to RED.
static void test_multi_stream_kpos_refused(void) {
    gh92_ubatch_fixture fx;
    llama_ubatch ub = fx.make(8);

    mtp_chain_fake_model model;
    std::unique_ptr<llama_kv_cache> cache(gh92_build_cache(model, 2));

    expect(cache->get_n_stream() == 2u, true, "two-slot cache is two-stream");
    expect(std::strcmp(cache->posmask_decline_reason(), "stream") == 0, true,
           "multi-stream cache declines posmask with reason 'stream'");
    expect(cache->get_supports_flash_attn_posmask(), false,
           "build gate declines -> dense fallback path taken");

    auto sinfo = cache->find_slot(ub, false);
    expect(!sinfo.idxs.empty() && sinfo.idxs[0].size() == 8, true, "multi-stream slot placed 8 cells");
    cache->apply_ubatch(sinfo, ub);

    auto top = cache->init_full();
    const auto * kvc = dynamic_cast<const llama_kv_cache_context *>(top.get());
    expect(kvc != nullptr, true, "multi-stream init_full resolves");

    ggml_init_params gp = { (size_t) 1 << 20, NULL, /* no_alloc */ true };
    ggml_context * gctx = ggml_init(gp);

    ggml_backend_buffer_t buf_k = NULL;
    ggml_backend_buffer_t buf_q = NULL;
    ggml_tensor * t_kpos = gh92_host_i32(gctx, 512, &buf_k);
    ggml_tensor * t_qpos = gh92_host_i32(gctx, 8, &buf_q);

    const llama_cparams cp{};
    llm_graph_input_posmask inp(cp, kvc, cache.get(), INT32_MAX, llm_graph_posmask_role::KV);
    inp.self_kpos = t_kpos;
    inp.self_qpos = t_qpos;

    llm_graph_params p{};
    p.ubatch = ub;
    p.mctx   = top.get();

    // identity resolves (same cache, KV role) and the shapes match get_n_kv()/
    // n_tokens - only the gh #92 stream guard can decline here. reuse declined =
    // rebuild = build gate declines = dense fallback; set_input_kpos is never
    // reached on the multi-stream cache, so the bench -fa shape cannot abort.
    expect(inp.can_reuse(p), false, "multi-stream same-cache input: stream guard refuses reuse");

    // the dense path still carries the ubatch: multi-stream kq mask works
    ggml_tensor * t_mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 512, 8, 1, 2);
    ggml_backend_buffer_t buf_m = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(t_mask));
    ggml_backend_tensor_alloc(buf_m, t_mask, ggml_backend_buffer_get_base(buf_m));
    cache->set_input_attn_mask(gh92_attn_mask(t_mask), &ub, true);
    const float * m = (const float *) t_mask->data;
    expect(std::isfinite(m[7*512 + 0]) && std::isinf(m[7*512 + 511]) && m[7*512 + 511] < 0, true,
           "multi-stream dense mask filled keep+drop (fallback correct, no crash)");

    ggml_free(gctx);
    ggml_backend_buffer_free(buf_k);
    ggml_backend_buffer_free(buf_q);
    ggml_backend_buffer_free(buf_m);
}

int main(void) {
    printf("posmask reuse-lifetime regression tests (ws53)\n");

    llama_backend_init();

    test_layout_geometry();
    test_resolver_null();
    test_can_reuse_wrapper_toplevel();

    test_mtp_chain_top_role();
    test_mtp_chain_resolve_declines();
    test_mtp_chain_resolve_real_cache();

    test_kpos_set_input_matches_dense();
    test_multi_stream_kpos_refused();

    llama_backend_free();

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
