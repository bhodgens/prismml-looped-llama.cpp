// llama_graph_posmask_eligibility table test (leaf 00T, plan C3; C6 amendment).
//
// C3 normative predicate (as amended by C6 - model-level use_mrope() decline
// REMOVED; mrope is gated per-ubatch on text-only dims in the graph builders,
// see tests/test-llama-posmask-mrope.cpp):
//   eligible = cparams.flash_attn
//           && dev supports posmask
//           && !alibi_on_tokens
//           && cparams.n_seq_max == 1
//           && !getenv("LLAMA_ATTN_POS_MASK_DISABLE")
//
// 10 table cases. llama_graph_posmask_eligible is the C3 symbol declared in
// tests/posmask-stubs; while the stub is active it returns false unconditionally,
// so every ELIGIBLE=true expectation is RED-BY-ASSERT and every false
// expectation is green. The env-disable and predicate-negatives rows can also
// be re-checked green-to-green once leaf 03 lands (the stub's false must not
// be the reason they pass, hence the supports/alibi flags drive both halves).
//
// The test builds llama_model / llama_cparams directly (internal headers,
// like test-batch-alloc / test-dspark-forward) with a fake backend device
// whose iface we control, mirroring the C2 stub's constant true: the fake
// dev's identity is irrelevant to the stub today, and matters only once the
// real predicate consults ggml_backend_dev_supports_flash_attn_posmask.

#include "posmask-stubs/posmask-stubs.h"

#include "../src/llama-cparams.h"
#include "../src/llama-hparams.h"
#include "../src/llama-model.h"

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
    bool         flash_attn;
    bool         dev_supports;   // intended C2 answer for the fake device
    bool         alibi;          // hparams.use_alibi (the alibi_on_tokens source)
    bool         mrope;          // rope_sections[0],[1] > 0 -> use_mrope()
    uint32_t     n_seq_max;
    bool         env_disable;    // set LLAMA_ATTN_POS_MASK_DISABLE for this row
    bool         expected;       // normative C3 answer
};

// model stand-in: llama_model is not final; instantiating llama_model_base
// needs the 3 arch pure-virtuals overridden. hparams live in the base struct.
struct fake_model : llama_model_base {
    fake_model() : llama_model_base(llama_model_default_params()) {}
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

// C3 consults C2 on the passed device. The real CPU device must report false
// (and rows expecting ineligible=true would then be unfair on CPU/Metal
// hosts), so rows that expect a capable device use a synthesized device
// struct whose iface reports true. ggml_backend_device is a complete struct
// in ggml-backend-impl.h (same pattern as test-alloc.cpp).
#include "../ggml/src/ggml-backend-impl.h"

static bool fake_dev_supports(ggml_backend_dev_t dev) {
    (void) dev;
    return true;
}

static ggml_backend_dev_t pick_dev(bool dev_supports) {
    static ggml_backend_device fake = [] {
        ggml_backend_device d = {};
        d.iface.supports_flash_attn_posmask = fake_dev_supports;
        d.iface.get_type = [](ggml_backend_dev_t) {
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        return d;
    }();
    if (dev_supports) {
        return &fake;
    }
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

int main(void) {
    printf("== llama posmask eligibility table (leaf 00T, C3) ==\n");

    const std::vector<elig_case> cases = {
        // name                        fa    sup   alibi mrope nseq env  expected
        {"1 baseline all-clean",       true,  true,  false, false, 1, false, true },
        {"2 flash_attn off",           false, true,  false, false, 1, false, false},
        {"3 dev unsupported",          true,  false, false, false, 1, false, false},
        {"4 alibi on tokens",          true,  true,  true,  false, 1, false, false},
        {"5 mrope model (C6 relax)",   true,  true,  false, true,  1, false, true }, // C6: no model-level decline
        {"6 n_seq_max > 1",            true,  true,  false, false, 4, false, false},
        {"7 env disable set",          true,  true,  false, false, 1, true,  false},
        {"8 swa model still eligible", true,  true,  false, false, 1, false, true },
        {"9 multi-negative",           false, false, true,  true,  2, true,  false},
        {"10 fa on, seq 1, clean",     true,  true,  false, false, 1, false, true },
    };

    for (const auto & c : cases) {
        ++g_case;
        printf("case%d: %s\n", g_case, c.name);

        if (c.env_disable) setenv("LLAMA_ATTN_POS_MASK_DISABLE", "1", 1);
        else               unsetenv("LLAMA_ATTN_POS_MASK_DISABLE");

        llama_cparams cp = {};
        cp.flash_attn = c.flash_attn;
        cp.n_seq_max  = c.n_seq_max;
        cp.n_ctx      = 512;
        cp.n_ctx_seq  = 512;
        cp.n_batch    = 64;
        cp.n_ubatch   = 64;
        cp.causal_attn = true;

        fake_model model;
        model.hparams.use_alibi = c.alibi;
        const bool is_swa_row = std::string(c.name).find("swa") != std::string::npos;
        model.hparams.n_swa = is_swa_row ? 128u : 0u;
        model.hparams.rope_sections = {0, 0, 0, 0};
        if (c.mrope) {
            model.hparams.rope_sections[0] = 16;
            model.hparams.rope_sections[1] = 16;
        }
        CHECK(!c.mrope || model.hparams.use_mrope(), "mrope hparams wired");
        CHECK(c.mrope || !model.hparams.use_mrope(), "non-mrope hparams wired");

        bool got = llama_graph_posmask_eligible(cp, model, pick_dev(c.dev_supports));

        if (got == c.expected) {
            ++g_pass;
            printf("  ok (got=%d expected=%d)\n", (int) got, (int) c.expected);
        } else {
            ++g_fail;
            printf("  FAIL: got=%d expected=%d\n", (int) got, (int) c.expected);
        }
    }

    unsetenv("LLAMA_ATTN_POS_MASK_DISABLE");
    printf("\neligibility: %d/%d cases match C3 (failures=%d)\n", g_pass, g_case, g_fail);
    return g_fail == 0 ? 0 : 1;
}
