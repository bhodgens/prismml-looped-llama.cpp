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
#include <cstdio>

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

    llama_kv_cache cache(model, hp,
            /* type_k   */ GGML_TYPE_F32,
            /* type_v   */ GGML_TYPE_F32,
            /* v_trans  */ false,
            /* offload  */ false,
            /* unified  */ true,
            /* kv_size  */ 512,
            /* n_seq_max*/ 1,
            /* n_pad    */ 1,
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

int main(void) {
    printf("posmask reuse-lifetime regression tests (ws53)\n");

    llama_backend_init();

    test_layout_geometry();
    test_resolver_null();
    test_can_reuse_wrapper_toplevel();

    test_mtp_chain_top_role();
    test_mtp_chain_resolve_declines();
    test_mtp_chain_resolve_real_cache();

    llama_backend_free();

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
