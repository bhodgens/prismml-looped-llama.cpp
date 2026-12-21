// issue #16 unit test: the FA-or-mul_mat fallback warn in build_attn_mha.
//
// Defect: with -fa on, a node the FA branch declines silently builds the dense
// mul_mat path; the only log (llama-context.cpp 'flash_attn = <type>') reflects
// the REQUEST, not what the graph used. The fix emits one LLAMA_LOG_WARN when
// cparams.flash_attn is set but use_flash_attn computes false, with the reason
// taken from the same condition (bias != nullptr; decision point at
// src/llama-graph.cpp build_attn_mha).
//
// issue #63 extends coverage to the SCHEDULING-time path: with auto_fa=false
// (explicit -fa on) the resolve_fused_ops device-mismatch recheck was skipped,
// so a device-mismatched FLASH_ATTN_EXT node survived with no log. Cases 6-10
// pin the pure decision table (llama_fused_op_recheck_decision); case 11 is an
// activation probe: a real tiny-model context under flash_attn_type=ENABLED
// must run the FA recheck scan (the 'scan clean' log, absent pre-fix) and must
// actually execute FLASH_ATTN_EXT nodes at decode (via cb_eval), proving the
// auto_fa=false path both scans and activates instead of silently degrading.
//
// Observable on Mac CPU: build_attn_mha's branch is a graph-build decision
// (cparams + bias), backend-independent, so a no-model-run harness exercises the
// exact production line. Like test-llama-posmask-eligibility.cpp, this links
// llama and includes the internal headers directly; llm_graph_context and
// llm_graph_result are exported symbols of libllama.
//
// Cases:
//   1  FA requested + bias node  -> the warn fires and the graph shows the
//      dense ops (SOFT_MAX), zero FLASH_ATTN_EXT: the silent-degradation pair
//   2  FA requested + no bias    -> FLASH_ATTN_EXT node built, no new warn
//   3  FA off + bias             -> dense, no warn (nothing was requested)
//   4  another declining node    -> no second warn (warn-once)
//   5  C3b posmask node decline  -> 'posmask declined' warn once
//   6  decision: auto + mismatch    -> disable + warn (pre-#63 behavior kept)
//   7  decision: auto + clean       -> enable + log
//   8  decision: explicit FA + mismatch -> keep + warn (#63 fix, no silent survive)
//   9  decision: explicit FA + clean    -> scan, no log action
//  10  decision: explicit non-FA + mismatch -> silent disable (pre-#63 kept)
//  11 E2E: tiny model, -fa on -> FA recheck scan logged, FA nodes activated

#include "../src/llama-graph.h"
#include "../src/llama-cparams.h"
#include "../src/llama-hparams.h"
#include "../src/llama-impl.h"
#include "../src/llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"

#include "llama-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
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
static std::vector<std::string> g_logs_all; // incl. INFO, for the #63 resolve-scan probe

static void capture_log(ggml_log_level level, const char * text, void *) {
    g_logs_all.emplace_back(text);
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        g_logs.emplace_back(text);
    }
}

static int count_logs_all(const char * needle) {
    int n = 0;
    for (const auto & l : g_logs_all) {
        if (l.find(needle) != std::string::npos) {
            ++n;
        }
    }
    return n;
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

// model stand-in: llama_model is not final; instantiating llama_model_base needs
// the 3 arch pure-virtuals overridden. The hparams the graph builder reads live
// in the base struct, so this gives llm_graph_context a real llama_model without
// loading weights.
struct fake_model : llama_model_base {
    fake_model() : llama_model_base(llama_model_default_params()) {}
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

// writes arch-resolved GGUF keys into a fixture context, the test-side
// equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }
};

// graph fixture: one llm_graph_result + one llm_graph_context sized like the
// tiny-looped fixture (head 32 here to keep the dense mul_mat shapes valid;
// the branch under test does not depend on head size). no sched needed
// (build_attn_mha touches it only on the offload_kqv=false dense branch),
// no backend, no weights.
struct graph_fixture {
    fake_model        model;
    llama_prec_policy prec;

    llm_graph_params params{};

    llm_graph_result    res;
    llm_graph_context * gctx;

    explicit graph_fixture(bool fa) : res(1024) {
        llama_hparams & hp = model.hparams;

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

        llama_ubatch ub = {};
        ub.b_equal_seqs = 1;
        ub.n_tokens     = 1;
        ub.n_seq_tokens = 1;
        ub.n_seqs       = 1;
        ub.n_seqs_unq   = 1;

        params.model       = &model;
        params.prec_policy = &prec;
        params.ubatch      = ub;
        params.gtype       = LLM_GRAPH_TYPE_DEFAULT;
        params.sched       = nullptr;
        params.backend_cpu = nullptr;
        params.cvec        = nullptr;
        params.loras       = nullptr;
        params.mctx        = nullptr;
        params.cross       = nullptr;
        params.moe_cache   = nullptr;
        params.n_outputs   = 1;
        params.res         = &res;

        gctx = new llm_graph_context(params);
    }

    ~graph_fixture() {
        delete gctx;
    }

    // header layouts: q [D, H, T], k/v cache views [D, Hkv, n_kv], mask [n_kv, T, 1, 1] f16.
    // v stays the FA layout in both cases; the dense branch cont-transposes it itself.
    void build_tensors(ggml_tensor * & q, ggml_tensor * & k, ggml_tensor * & v, ggml_tensor * & mask) {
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

    // case 1: FA requested, node carries a kq bias -> dense fallback + warn fires
    {
        graph_fixture f(true);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask);

        f.gctx->build_attn_mha(q, k, v, mask, nullptr, f.new_kq_b(), nullptr, nullptr, nullptr, 0, 0.15f, 0);

        expect(count_warns(needle) == 1, true, "bias decline emits the FA-fallback warn");
        expect(f.count_op(GGML_OP_FLASH_ATTN_EXT) == 0, true, "declined node builds zero FA nodes");
        expect(f.count_op(GGML_OP_SOFT_MAX) >= 1, true, "declined node builds the dense soft_max path");
    }

    // case 2: FA requested, no bias -> the FA node is built, no new warn
    {
        graph_fixture f(true);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask);

        const int before = count_warns(needle);
        f.gctx->build_attn_mha(q, k, v, mask, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0.15f, 0);

        expect(f.count_op(GGML_OP_FLASH_ATTN_EXT) == 1, true, "FA requested + eligible node builds FLASH_ATTN_EXT");
        expect(f.count_op(GGML_OP_SOFT_MAX) == 0, true, "FA path has no dense soft_max");
        expect(count_warns(needle) == before, true, "eligible node emits no warn");
    }

    // case 3: FA off, bias node -> dense, no warn (nothing was requested)
    {
        graph_fixture f(false);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask);

        const int before = count_warns(needle);
        f.gctx->build_attn_mha(q, k, v, mask, nullptr, f.new_kq_b(), nullptr, nullptr, nullptr, 0, 0.15f, 0);

        expect(count_warns(needle) == before, true, "FA off + dense node emits no warn");
        expect(f.count_op(GGML_OP_SOFT_MAX) >= 1, true, "FA off builds the dense soft_max path");
    }

    // case 4: second declining node -> no second warn (warn-once latch)
    {
        graph_fixture f(true);
        ggml_tensor *q, *k, *v, *mask;
        f.build_tensors(q, k, v, mask);

        const int before = count_warns(needle);
        f.gctx->build_attn_mha(q, k, v, mask, nullptr, f.new_kq_b(), nullptr, nullptr, nullptr, 0, 0.15f, 1);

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
        f.build_tensors(q, k, v, mask);

        ggml_context * ctx = f.res.get_ctx();
        ggml_tensor * kpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64); // k rows post-permute = n_kv
        ggml_tensor * qpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);  // q rows post-permute = n_tokens

        const int before = count_warns("posmask declined");
        ggml_tensor * cur = f.gctx->build_attn_mha(q, k, v, mask, nullptr, nullptr, nullptr, nullptr, nullptr,
                0, 0.15f, 0, kpos, qpos, 0, &reject_dev);

        // the function returns the 2D reshape on top of the FA node
        ggml_tensor * fa = cur->src[0];

        expect(fa->op == GGML_OP_FLASH_ATTN_EXT, true, "C3b decline still keeps the FA op (dense-mask form)");
        expect(fa->src[3] == mask, true, "C3b decline restores the dense mask on the node");
        expect(fa->src[8] == nullptr, true, "C3b decline clears the kpos link");
        expect(count_warns("posmask declined") == before + 1, true, "C3b decline emits its warn once");
    }

    // cases 6-10 (issue #63): pin the resolve_fused_ops decision table for the
    // auto_fa=false recheck hole without needing a GPU/mismatch environment
    expect(llama_fused_op_recheck_decision(LLM_FUSED_OP_FLASH_ATTN, true,  true)
            == LLM_FUSED_OP_RECHECK_DISABLE_WITH_WARN, true,
            "auto + mismatch still disables with warn");
    expect(llama_fused_op_recheck_decision(LLM_FUSED_OP_FLASH_ATTN, true,  false)
            == LLM_FUSED_OP_RECHECK_ENABLE, true,
            "auto + clean still enables with log");
    expect(llama_fused_op_recheck_decision(LLM_FUSED_OP_FLASH_ATTN, false, true)
            == LLM_FUSED_OP_RECHECK_KEEP_WARN, true,
            "explicit FA + mismatch keeps the node but warns (no silent survive)");
    expect(llama_fused_op_recheck_decision(LLM_FUSED_OP_FLASH_ATTN, false, false)
            == LLM_FUSED_OP_RECHECK_NONE, true,
            "explicit FA + clean takes no disable action");
    expect(llama_fused_op_recheck_decision(LLM_FUSED_OP_TOP_K_MASK, false, true)
            == LLM_FUSED_OP_RECHECK_DISABLE_SILENT, true,
            "explicit non-FA + mismatch keeps the pre-#63 silent disable");

    // case 11 (issue #63): E2E activation probe. tiny synthetic llama model, a
    // context with flash_attn_type=ENABLED (auto_fa=false, the skipped-recheck
    // config), decode, and assert: the resolve FA scan ran (logs 'scan clean'
    // or the #63 mismatch warn - pre-fix, this path logged neither), FA was
    // not auto-disabled, and FLASH_ATTN_EXT nodes actually executed (cb_eval
    // fires on them at eval time). CPU-only: this tree supports FA on CPU.
    {
        auto fa_activation_probe = [] {
            struct probe_state { int n_fa = 0; } st;

            gguf_context_ptr gguf(gguf_init_empty());

            kv_writer ms(LLM_ARCH_LLAMA, gguf.get());

            const uint32_t n_vocab = 128, n_embd = 256, n_head = 2, n_ff = 384, n_layer = 2, n_ctx = 128;
            const uint32_t n_embd_head = n_embd / n_head;

            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx);
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
            ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,       false);
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({ n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4 }));
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            size_t seed = 63;
            auto set_tensor_data = [](struct ggml_tensor * tensor, void * userdata) {
                std::hash<std::string> h;
                std::mt19937 gen(h(tensor->name) + *(const size_t *) userdata);
                std::normal_distribution<float> dis(0.0f, 1.0e-2f);
                std::vector<float> tmp(ggml_nelements(tensor));
                for (auto & v : tmp) v = dis(gen);
                ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
            };

            llama_model_params mparams = llama_model_default_params();
            llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mparams));
            if (!model) {
                return std::pair<int, int>(-1, -1);
            }

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = n_ctx;
            cparams.n_batch         = 32;
            cparams.n_ubatch        = 32;
            cparams.n_threads       = 2;
            cparams.n_threads_batch = 2;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cparams.cb_eval         = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
                if (!ask && t->op == GGML_OP_FLASH_ATTN_EXT) {
                    ((probe_state *) user_data)->n_fa++;
                }
                return true;
            };
            cparams.cb_eval_user_data = &st;

            const int before = count_logs_all("resolve_fused_ops: Flash Attention");

            llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
            if (!ctx) {
                return std::pair<int, int>(-1, -1);
            }

            std::vector<llama_token> tokens(n_ctx/4);
            std::mt19937 gen(7);
            for (auto & tk : tokens) tk = gen() % n_vocab;

            llama_batch batch = llama_batch_get_one(tokens.data(), (int) tokens.size());
            const int32_t rc = llama_decode(ctx.get(), batch);

            const int n_scan = count_logs_all("resolve_fused_ops: Flash Attention") - before;
            return std::pair<int, int>(rc == 0 ? n_scan : -1, rc == 0 ? st.n_fa : -1);
        };

        const auto [n_scan, n_fa] = fa_activation_probe();

        expect(n_scan >= 1, true, "auto_fa=false context runs the resolve FA scan (pre-#63: skipped silently)");
        expect(count_logs_all("Flash Attention not supported, set to disabled") == 0, true,
                "explicit -fa is not auto-disabled by the scan on this host");
        expect(n_fa > 0, true, "FLASH_ATTN_EXT nodes actually execute at decode (activation count)");
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
