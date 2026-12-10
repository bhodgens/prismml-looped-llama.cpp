// issue #16 unit test: the FA-or-mul_mat fallback warn in build_attn_mha.
//
// Defect: with -fa on, a node the FA branch declines silently builds the dense
// mul_mat path; the only log (llama-context.cpp 'flash_attn = <type>') reflects
// the REQUEST, not what the graph used. The fix emits one LLAMA_LOG_WARN when
// cparams.flash_attn is set but use_flash_attn computes false, with the reason
// taken from the same condition (kq_b != nullptr; decision point at
// src/llama-graph.cpp build_attn_mha).
//
// Observable on Mac CPU: build_attn_mha's branch is a graph-build decision
// (cparams + kq_b), backend-independent, so a no-model harness exercises the
// exact production line. Like test-llama-posmask-eligibility.cpp, this links
// llama and includes the internal headers directly; llm_graph_context and
// llm_graph_result are exported symbols of libllama.
//
// Cases:
//   1  FA requested + kq_b node  -> the warn fires and the graph shows the
//      dense ops (SOFT_MAX), zero FLASH_ATTN_EXT: the silent-degradation pair
//   2  FA requested + no kq_b    -> FLASH_ATTN_EXT node built, no new warn
//   3  FA off + kq_b             -> dense, no warn (nothing was requested)
//   4  another declining node    -> no second warn (warn-once)

#include "../src/llama-graph.h"
#include "../src/llama-cparams.h"
#include "../src/llama-hparams.h"
#include "../src/llama-impl.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <cstdio>
#include <cstring>
#include <string>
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

// capture llama's internal log lines (the warn goes through llama_log_internal)
static std::vector<std::string> g_logs;

static void capture_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        g_logs.emplace_back(text);
    }
}

static int count_warns(const char * needle) {
    int n = 0;
    for (const auto & l : g_logs) {
        if (l.find(needle) != std::string::npos) {
            ++n;
        }
    }
    return n;
}

// graph fixture: one llm_graph_result + one llm_graph_context sized like the
// tiny-looped fixture (head 32 here to keep the dense mul_mat shapes valid;
// the branch under test does not depend on head size). no sched needed
// (build_attn_mha touches it only on the offload_kqv=false dense branch),
// no model, no backend.
struct graph_fixture {
    llm_graph_params params;

    llm_graph_result    res;
    llm_graph_context * gctx;

    graph_fixture(bool fa) : res(1024) {
        llama_hparams & hp = params.hparams;

        hp.n_embd             = 128;
        hp.n_layer_all        = 2;
        hp.n_rot_full         = 32;
        hp.n_rot_swa          = 32;
        hp.n_embd_head_k_full = 32;
        hp.n_embd_head_v_full = 32;
        hp.f_norm_eps         = 1e-5f;
        hp.f_norm_rms_eps     = 1e-6f;

        for (uint32_t il = 0; il < LLAMA_MAX_LAYERS; ++il) {
            hp.n_head_arr[il]        = 4;
            hp.n_head_kv_arr[il]     = 2;
            hp.n_ff_arr[il]          = 128;
            hp.n_expert_used_arr[il] = 0;
            hp.is_swa_impl[il]       = false;
        }

        llama_cparams & cp = params.cparams;
        cp.flash_attn   = fa;
        cp.causal_attn  = true;
        cp.offload_kqv  = true;
        cp.n_seq_max    = 1;
        cp.n_ctx        = 512;
        cp.n_batch      = 8;
        cp.n_ubatch     = 8;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.op_offload   = true;
        cp.warmup       = false;

        llama_ubatch ub = {};
        ub.b_equal_seqs = 1;
        ub.n_tokens     = 1;
        ub.n_seq_tokens = 1;
        ub.n_seqs       = 1;
        ub.n_seqs_unq   = 1;

        params.arch       = LLM_ARCH_QWEN2; // arch is unused by build_attn_mha except the Grok softcap branch
        params.ubatch     = ub;
        params.gtype      = LLM_GRAPH_TYPE_DEFAULT;
        params.sched      = nullptr;
        params.backend_cpu = nullptr;
        params.cvec       = nullptr;
        params.loras      = nullptr;
        params.mctx       = nullptr;
        params.cross      = nullptr;
        params.moe_cache  = nullptr;
        params.n_outputs  = 1;
        params.res        = &res;

        gctx = new llm_graph_context(params);
    }

    ~graph_fixture() {
        delete gctx;
    }

    // header layouts: q [D, H, T], k/v cache views [D, Hkv, n_kv], mask [n_kv, T, 1, 1] f16.
    // v stays the FA layout in both cases; the dense branch cont-transposes it itself.
    void build_tensors(ggml_tensor * & q, ggml_tensor * & k, ggml_tensor * & v, ggml_tensor * & mask, bool fa_layout) {
        GGML_UNUSED(fa_layout);
        ggml_context * ctx = res.get_ctx();

        q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 4,  1, 1);
        k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 2, 64, 1);
        v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 2, 64, 1);

        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 1, 1, 1);
        ggml_set_input(mask);
    }

    // kq bias shaped like the dense kq tensor [n_kv, T, H]
    ggml_tensor * new_kq_b() {
        return ggml_new_tensor_4d(res.get_ctx(), GGML_TYPE_F32, 64, 1, 4, 1);
    }

    int count_op(ggml_op op) const {
        ggml_cgraph * gf = res.get_gf();
        int n = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            if (ggml_graph_node(gf, i)->op == op) {
                ++n;
            }
        }
        return n;
    }
};

int main(void) {
    llama_log_set(capture_log, nullptr);

    const char * needle = "flash-attn requested but not used";

    // case 1: FA requested, node carries kq_b -> dense fallback + warn fires
    {
        graph_fixture f(true);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask, true);

        f.gctx->build_attn_mha(q, k, v, f.new_kq_b(), mask, nullptr, nullptr, 0, 0.15f, 0);

        expect(count_warns(needle) == 1, true, "kq_b decline emits the FA-fallback warn");
        expect(f.count_op(GGML_OP_FLASH_ATTN_EXT) == 0, true, "declined node builds zero FA nodes");
        expect(f.count_op(GGML_OP_SOFT_MAX) >= 1, true, "declined node builds the dense soft_max path");
    }

    // case 2: FA requested, no kq_b -> the FA node is built, no new warn
    {
        graph_fixture f(true);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask, true);

        const int before = count_warns(needle);
        f.gctx->build_attn_mha(q, k, v, nullptr, mask, nullptr, nullptr, 0, 0.15f, 0);

        expect(f.count_op(GGML_OP_FLASH_ATTN_EXT) == 1, true, "FA requested + eligible node builds FLASH_ATTN_EXT");
        expect(f.count_op(GGML_OP_SOFT_MAX) == 0, true, "FA path has no dense soft_max");
        expect(count_warns(needle) == before, true, "eligible node emits no warn");
    }

    // case 3: FA off, kq_b node -> dense, no warn (nothing was requested)
    {
        graph_fixture f(false);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask, false);

        const int before = count_warns(needle);
        f.gctx->build_attn_mha(q, k, v, f.new_kq_b(), mask, nullptr, nullptr, 0, 0.15f, 0);

        expect(count_warns(needle) == before, true, "FA off + dense node emits no warn");
        expect(f.count_op(GGML_OP_SOFT_MAX) >= 1, true, "FA off builds the dense soft_max path");
    }

    // case 4: second declining node -> no second warn (warn-once latch)
    {
        graph_fixture f(true);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask, true);

        const int before = count_warns(needle);
        f.gctx->build_attn_mha(q, k, v, f.new_kq_b(), mask, nullptr, nullptr, 0, 0.15f, 1);

        expect(count_warns(needle) == before, true, "warn latches after the first decline");
    }

    // case 5: C3b node-form decline. posmask inputs are given but the cache
    // device's supports_op rejects the built node -> the node silently reverts
    // to dense-mask FA. The fix warns once with 'posmask declined'. Fake device
    // like test-llama-posmask-eligibility.cpp.
    {
        static ggml_backend_device reject_dev = [] {
            ggml_backend_device d = {};
            d.iface.get_name = [](ggml_backend_dev_t) { return "fake-reject"; };
            d.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
            return d;
        }();

        graph_fixture f(true);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask, true);

        ggml_context * ctx = f.res.get_ctx();
        ggml_tensor * kpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64); // k rows post-permute = n_kv
        ggml_tensor * qpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);  // q rows post-permute = n_tokens

        const int before = count_warns("posmask declined");
        ggml_tensor * cur = f.gctx->build_attn_mha(q, k, v, nullptr, mask, nullptr, nullptr, 0, 0.15f, 0,
                kpos, qpos, 0, &reject_dev);

        // the function returns the 2D reshape on top of the FA node
        ggml_tensor * fa = cur->src[0];

        expect(fa->op == GGML_OP_FLASH_ATTN_EXT, true, "C3b decline still keeps the FA op (dense-mask form)");
        expect(fa->src[3] == mask, true, "C3b decline restores the dense mask on the node");
        expect(fa->src[6] == nullptr, true, "C3b decline clears the kpos link");
        expect(count_warns("posmask declined") == before + 1, true, "C3b decline emits its warn once");
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
