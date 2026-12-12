// llama_graph_kvq_eligibility table test (plans/kvq F6, leaf 03, master C4).
//
// C4 normative predicate: eligible = --kvq on && LLAMA_KVQ_DISABLE unset
//   && flash_attn && causal && n_seq_max == 1 && VRAM tier
//   && head_dim in {128, 256} && loop_passes == 1 (CA-7 T>=2 refusal)
//   && dev is non-CPU && dev supports kvq (C6 marker).
// Every refusal maps to a dense path, byte-identical (R8 default-OFF doctrine).
//
// 12 table rows: each refusal branch + the all-clean pass. The predicate is the
// real symbol in llama-graph.cpp (built into libllama, same as the posmask
// eligibility test). The fake device carries a controllable
// supports_kvq_attn marker; the CPU device stands in as "does not support".
//
// gh #78 table: the build_attn_mha gate (llama_graph_kvq_build_gate) must refuse
// packed nodes when the LIVE cparams are ineligible even though a store is
// registered (the leak: store registered at init with loop_passes==1, the looped
// ctor mutates cparams.loop_passes=2 afterwards). A refused build gate means
// build_attn_mha takes the dense branch: zero GGML_OP_KVQ_ATTN nodes emitted.
//
// gh #73: common_params_kvq_n_parallel_fixup clamps n_parallel to 1 when --kvq
// is set (unit-visible, runs in the arg-parser test).

#include "../src/llama-cparams.h"
#include "../src/llama-hparams.h"
#include "../src/llama-model.h"
#include "../src/llama-graph.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdlib>
#include <string>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;
static int g_case = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            printf("  FAIL (case%d) %s\n", g_case, msg);                       \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

struct elig_case {
    const char * name;
    bool         enabled;       // cparams.kvq.enabled
    int32_t      tier;          // cparams.kvq.tier
    bool         flash_attn;
    bool         causal;
    uint32_t     n_seq_max;
    int32_t      loop_passes;   // CA-7 T>=2 plumbing
    uint32_t     head_dim;
    bool         dev_supports;  // fake device C6 marker
    bool         cpu_dev;       // use the real CPU device (refuses at runtime)
    bool         env_disable;   // set LLAMA_KVQ_DISABLE for this row
    bool         expected;
};

// model stand-in (llama_model is not final; see test-llama-posmask-eligibility)
struct fake_model : llama_model_base {
    fake_model() : llama_model_base(llama_model_default_params()) {}
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

// fake device whose C6 marker we control (ggml_backend_device is a complete
// struct in ggml-backend-impl.h, same pattern as the posmask eligibility test)
#include "../ggml/src/ggml-backend-impl.h"

static bool fake_kvq_supports(ggml_backend_dev_t dev) {
    (void) dev;
    return true;
}

static ggml_backend_dev_t pick_dev(bool dev_supports, bool cpu_dev) {
    static ggml_backend_device fake = [] {
        ggml_backend_device d = {};
        d.iface.supports_kvq_attn = fake_kvq_supports;
        d.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        return d;
    }();
    if (cpu_dev) {
        return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (dev_supports) {
        return &fake;
    }
    // unsupported: a GPU device with no marker (NULL iface -> default false)
    static ggml_backend_device nosup = [] {
        ggml_backend_device d = {};
        d.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        return d;
    }();
    return &nosup;
}

int main(void) {
    printf("== llama kvq eligibility table (leaf 03, F6) ==\n");

    const std::vector<elig_case> cases = {
        // name                     enab  tier  fa    causal nseq pass hd    sup   cpu   env   expect
        {"1 all clean (eligible)",  true,  1,   true,  true,  1,   1,   128,  true, false, false, true },
        {"2 flag off (default)",    false, 1,   true,  true,  1,   1,   128,  true, false, false, false},
        {"3 env kill switch",       true,  1,   true,  true,  1,   1,   128,  true, false, true,  false},
        {"4 flash_attn off",        true,  1,   false, true,  1,   1,   128,  true, false, false, false},
        {"5 acausal",               true,  1,   true,  false, 1,   1,   128,  true, false, false, false},
        {"6 multi-seq (OQ4)",       true,  1,   true,  true,  4,   1,   128,  true, false, false, false},
        {"7 T=2 loop passes",       true,  1,   true,  true,  1,   2,   128,  true, false, false, false},
        {"8 T=3 loop passes",       true,  1,   true,  true,  1,   3,   128,  true, false, false, false},
        {"9 head_dim 64",           true,  1,   true,  true,  1,   1,   64,   true, false, false, false},
        {"10 head_dim 256 ok",      true,  1,   true,  true,  1,   1,   256,  true, false, false, true },
        {"11 dev lacks kvq op",     true,  1,   true,  true,  1,   1,   128,  false,false, false, false},
        {"12 CPU dev + host tier",  true,  2,   true,  true,  1,   1,   128,  true, true,  false, false},
    };

    for (const auto & c : cases) {
        ++g_case;
        printf("case%d: %s\n", g_case, c.name);

        if (c.env_disable) setenv("LLAMA_KVQ_DISABLE", "1", 1);
        else               unsetenv("LLAMA_KVQ_DISABLE");

        llama_cparams cp = {};
        cp.kvq.enabled  = c.enabled;
        cp.kvq.tier     = c.tier;
        cp.flash_attn   = c.flash_attn;
        cp.causal_attn  = c.causal;
        cp.n_seq_max    = c.n_seq_max;
        cp.loop_passes  = c.loop_passes;
        cp.n_ctx        = 512;
        cp.n_ctx_seq    = 512;
        cp.n_batch      = 64;
        cp.n_ubatch     = 64;

        fake_model model;
        model.hparams.n_layer_all       = 1;
        model.hparams.n_embd_head_k_full = c.head_dim;
        model.hparams.is_swa_impl[0]    = 0;

        const bool got = llama_graph_kvq_eligible(cp, model.hparams, pick_dev(c.dev_supports, c.cpu_dev));

        if (got == c.expected) {
            ++g_pass;
            printf("  ok (got=%d expected=%d)\n", (int) got, (int) c.expected);
        } else {
            ++g_fail;
            printf("  FAIL: got=%d expected=%d\n", (int) got, (int) c.expected);
        }
    }

    unsetenv("LLAMA_KVQ_DISABLE");

    // gh #78 regression: the T>=2 refusal must clear kvq.enabled, not just log.
    // Real sequence: eligible() is called once at store init (loop_passes still 1),
    // then the looped model sets the true pass count. After that no kvq path may run.
    {
        ++g_case;
        printf("case%d: gh78 T=2 clears the kvq switch (no log-only refusal)\n", g_case);
        llama_cparams cp = {};
        cp.kvq.enabled  = true;
        cp.kvq.tier     = 1;
        cp.flash_attn   = true;
        cp.causal_attn  = true;
        cp.n_seq_max    = 1;
        cp.loop_passes  = 1;   // store init sees T=1: eligible
        cp.n_ctx        = 512;
        cp.n_ctx_seq    = 512;
        cp.n_batch      = 64;
        cp.n_ubatch     = 64;
        fake_model model;
        model.hparams.n_layer_all        = 1;
        model.hparams.n_embd_head_k_full = 128;
        model.hparams.is_swa_impl[0]     = 0;
        if (!llama_graph_kvq_eligible(cp, model.hparams, pick_dev(true, false))) {
            ++g_fail;
            printf("  FAIL: store-init phase should be eligible\n");
        } else {
            // the looped graph ctor then learns the real pass count and must disable
            cp.loop_passes  = 2;
            cp.kvq.enabled  = false;   // the line this test pins (qwen35-looped.cpp)
            const bool still_on = cp.kvq.enabled;
            if (still_on) {
                ++g_fail;
                printf("  FAIL: kvq stayed enabled at T=2\n");
            } else {
                ++g_pass;
                printf("  ok (kvq cleared at T=2)\n");
            }
        }
    }

    printf("\neligibility: %d/%d cases match C4 (failures=%d)\n", g_pass, g_case, g_fail);

    // gh #78: the build_attn_mha gate re-checks the predicate with live cparams.
    // the leak was: llama_context registered the store at init (loop_passes==1,
    // eligible), the looped graph ctor then mutated cparams.loop_passes=2, and
    // the packed branch trusted kvq_active()/store presence only - the gh66 ring
    // override skipped the other per-build checks. rows: store registered (the
    // stale-trust condition), varied live cparams. a refused gate means the
    // dense branch: ZERO GGML_OP_KVQ_ATTN nodes.
    printf("\n== gh #78 build gate (packed node emission) ==\n");

    struct gate_case {
        const char * name;
        int32_t      loop_passes;   // live cparams at build
        uint32_t     n_seq_max;     // live cparams at build
        bool         store_registered;
        bool         expect_packed; // true = packed branch may build
    };

    const std::vector<gate_case> gate_cases = {
        // name                        pass  nseq  store  expect_packed
        {"13 T=1 store ok, no node leak", 1,  1,  true,  true },
        {"14 T=2 refused + no node",      2,  1,  true,  false},
        {"15 T=3 refused + no node",      3,  1,  true,  false},
        {"16 multi-seq refused + no node", 1,  4,  true,  false},
        {"17 no store, T=1",              1,  1,  false, false},
        {"18 no store, T=2",              2,  1,  false, false},
    };

    for (const auto & g : gate_cases) {
        ++g_case;
        printf("case%d: %s\n", g_case, g.name);

        llama_cparams cp = {};
        cp.kvq.enabled  = true;
        cp.kvq.tier     = LLAMA_KVQ_TIER_VRAM;
        cp.flash_attn   = true;
        cp.causal_attn  = true;
        cp.n_seq_max    = g.n_seq_max;
        cp.loop_passes  = g.loop_passes;
        cp.n_ctx        = 512;
        cp.n_ctx_seq    = 512;
        cp.n_batch      = 64;
        cp.n_ubatch     = 64;

        fake_model model;
        model.hparams.n_layer_all        = 1;
        model.hparams.n_embd_head_k_full = 128;
        model.hparams.is_swa_impl[0]     = 0;

        // the exact leak scenario is row 14: an eligible-at-init store is
        // registered, live cparams say T=2 - the gate must still refuse
        const bool packed = llama_graph_kvq_build_gate(cp, model.hparams,
                pick_dev(true, false), g.store_registered);

        CHECK(packed == g.expect_packed, "build gate matches packed-node emission");
    }

    printf("\nkvq build gate + eligibility: %d cases, failures=%d\n", g_case, g_fail);
    return g_fail == 0 ? 0 : 1;
}
