#pragma once
// qwen35_looped: Bonsai 2.5 looping port (plans/looped-qwen35, master C3).
// Forward-pass formulas: docs/looped-qwen35-spec.md sections 1-6.

#include "models.h"

#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

// arch enum row landed by branch 02 (src/llama-arch.h:50, name table
// src/llama-arch.cpp:45 "qwen35_looped"); the placeholder value is gone.
#define QWEN35_LOOPED_ARCH LLM_ARCH_QWEN35_LOOPED

// Pure-math surface consumed by tests/test-looped-config.cpp (C03-2, master C5).
struct loop_cfg {
    uint32_t n_phys;     // physical layer count
    uint32_t core_start; // first core layer index
    uint32_t core_end;   // one-past-last core layer index (exclusive)
    uint32_t runtime_t;  // requested pass count, 0 is invalid
    uint32_t rank;       // loop adapter rank, 0 is invalid
};

uint32_t looped_n_slots(uint32_t n_phys, uint32_t core_start, uint32_t core_end, uint32_t t_max);
uint32_t looped_layer_phys(uint32_t il, uint32_t n_phys, uint32_t core_start, uint32_t core_end);
uint32_t looped_pass_of(uint32_t il, uint32_t n_phys, uint32_t core_span);
bool     looped_validate_cfg(const loop_cfg * cfg);
uint32_t looped_clamp_passes(uint32_t runtime_t, uint32_t gguf_count, bool ternary);
void     looped_rms_match(float * out, const float * m, const float * ref, int n);
void     looped_extrapolate(float * out, const float * m_last, const float * ref, float omega, int n);
void     looped_cross_pass_mixer(float * out, const float * xf, const float * dk, const float * g, const float * delta, int n);
float    looped_inv_rms(const float * v, int n);
bool     looped_ngl_short(int n_gpu_layers, uint32_t n_layer_all);
float    looped_lora_scale(int rank, int d_in, int d_out, float alpha);

// issue #23: eps for the loop overlay weight-norms (ws_norm_s/ws_norm_a,
// core mixer norm). Reference pins 1e-5 (loopedqwen plugin.zig:668-669,699).
// The rms_match ratio floor stays 1e-6 (plugin.zig:672,738; looped_qwen38.py:61).
// The graph's three overlay norm sites are required to pass this value; a
// build-time assert in qwen35-looped.cpp and test-looped-lora.cpp pin it.
extern const float LOOPED_OVERLAY_NORM_EPS;

// issue #19: per-projection lora pack (C2 *.lora_a/.lora_b/.pass_delta/.rem_delta).
// Hoisted to file scope so loop_lora_ctx can reference it before the model
// struct; the class keeps a using-alias for the existing qualified spellings.
struct loop_proj_lora {
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * pass_delta = nullptr;
    ggml_tensor * rem_delta = nullptr;
    // reference looped_qwen38.py:364-367: scale = alpha/eff_rank when
    // alpha > 0, else 1.0 for a live rank (v1 unscaled LoRA)
    float scale = 1.0f;
};

// issue #19: projection slots for the coverage kill-circuit bitmaps. The names
// are the GGUF lora family segments (loop_core.N.layer.<module>.<proj>.lora_a).
enum loop_proj_bit {
    LOOP_PROJ_Q       = 1 << 0,  // self_attn.q_proj   (fused wqkv q slice)
    LOOP_PROJ_K       = 1 << 1,  // self_attn.k_proj   (fused wqkv k slice)
    LOOP_PROJ_V       = 1 << 2,  // self_attn.v_proj   (fused wqkv v slice)
    LOOP_PROJ_O       = 1 << 3,  // self_attn.o_proj   (wo)
    LOOP_PROJ_IN_QKV  = 1 << 4,  // linear_attn.in_proj_qkv (wqkv)
    LOOP_PROJ_IN_A    = 1 << 5,  // linear_attn.in_proj_a   (ssm_alpha)
    LOOP_PROJ_IN_B    = 1 << 6,  // linear_attn.in_proj_b   (ssm_beta)
    LOOP_PROJ_OUT     = 1 << 7,  // linear_attn.out_proj    (ssm_out)
    LOOP_PROJ_UP      = 1 << 8,  // mlp.up_proj      (ffn_up)
    LOOP_PROJ_DOWN    = 1 << 9,  // mlp.down_proj    (ffn_down)
};

int loop_proj_bit_of(const char * proj);

// issue #19: per-graph-build loop LoRA injection context. The looped graph
// fills it per core/exit layer and hangs it on llm_graph_context (loop_lora);
// the shared per-layer builders call loop_lora_apply() after each projection.
// nullptr ctx (stock qwen35, pass 0, coda at T=1, or the kill-switch env)
// leaves the builders computing exactly today's graph.
//
// Semantics (reference looped_qwen38.py LoRALinear.__call__ 397-425):
//   y = base(x); h = x @ A^T; if gated: h *= (1 + pass_delta[p] + rem_delta[r]);
//   y += (h @ B^T) * scale   with   scale = alpha / rank (alpha > 0), else 1.0
// Pass gating (p_idx/rem_idx >= 0) applies to core LoRA only; coda LoRA runs
// ungated (reference _coda wraps with max_extra_passes=0, looped_qwen38.py:657-666).
// Activity windows (reference forward(), looped_qwen38.py:1220-1257):
//   core  active only on extra passes p >= 1 (line 1228/_set_core_lora_active)
//   coda  active only when T > 1 and not ablated (line 1257)
// so T=1 stays LoRA-free and the T=1 == stock identity survives #19.
struct loop_lora_ctx {
    const std::unordered_map<std::string, loop_proj_lora> * by_proj = nullptr;
    // issue #2 O3: per-family runtime gain, multiplied into l.scale at apply.
    // 1.0 = no change (bit-exact default); read per graph build from env.
    float gain = 1.0f;
    int p_idx = -1;    // >=0 with a live core pass-gate
    int rem_idx = -1;
    int max_slot = 0;  // row clamp, spec section 3 (T_max - 2)
    // activation proof counters, owned by the looped graph (null on non-proof paths)
    int * counter = nullptr;        // lora deltas applied
    int * gated_counter = nullptr;  // deltas applied through the pass gate
    // coverage kill-circuit: required_bits is the union of by_proj keys at
    // attach time; loop_lora_apply sets applied_bits; the looped graph aborts
    // when applied != required after a layer-run (loaded-but-dead is #19)
    int required_bits = 0;
    int applied_bits = 0;
};

struct llama_model_qwen35_looped : public llama_model_qwen35 {
    llama_model_qwen35_looped(const struct llama_model_params & params)
        : llama_model_qwen35(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;

    // master C1 loop config
    struct loop_model_cfg {
        uint32_t start = 0;
        uint32_t end = 0;
        uint32_t count = 0; // GGUF loop.count stores T_max
        uint32_t max_passes = 0;
        uint32_t mixer_rank = 0;
        uint32_t entry_rank = 0;
        uint32_t lora_rank = 0;
        uint32_t coda_lora_rank = 0;
        uint32_t coda_lora_layers = 0;
        float lora_alpha = 0.0f;
        std::string lora_targets;
        float omega_t2 = 0.0f;
        float omega_t3 = 0.0f;
        bool rms_match = true;
        // gh #69: opt-in coda attach at T=1 (GGUF
        // qwen35_looped.loop.coda_attach_at_t1). Default off: T=1 stays
        // LoRA-free (issue #19/#22 identity contract).
        bool coda_attach_at_t1 = false;
    };
    loop_model_cfg cfg;

    // master C2 loop_ws.* overlay tensors
    ggml_tensor * ws_entry_a = nullptr;     // [entry_rank, 2*n_embd]
    ggml_tensor * ws_entry_b = nullptr;     // [n_embd, entry_rank]
    ggml_tensor * ws_norm_a = nullptr;      // [n_embd]
    ggml_tensor * ws_norm_s = nullptr;      // [n_embd]
    ggml_tensor * ws_g_mix_base = nullptr;  // [n_embd]
    ggml_tensor * ws_g_mix_pass = nullptr;  // [n_slots-1, n_embd]
    ggml_tensor * ws_g_mix_rem = nullptr;   // [n_slots-1, n_embd]
    ggml_tensor * ws_g_state_base = nullptr;
    ggml_tensor * ws_g_state_pass = nullptr;
    ggml_tensor * ws_g_state_rem = nullptr;

    // per core-step mixer adapter (C2 loop_core.N.mixer.*)
    struct core_adapter {
        ggml_tensor * mix_a = nullptr;        // [mixer_rank, n_embd]
        ggml_tensor * mix_b = nullptr;        // [n_embd, mixer_rank]
        ggml_tensor * mix_norm = nullptr;     // [n_embd]
        ggml_tensor * gamma = nullptr;        // [n_embd]
        ggml_tensor * gamma_pass = nullptr;   // [n_slots-1, n_embd]
        ggml_tensor * gamma_rem = nullptr;    // [n_slots-1, n_embd]
        ggml_tensor * delta_kappa = nullptr;  // [n_embd]
        ggml_tensor * dkappa_pass = nullptr;  // [n_slots-1, n_embd]
        ggml_tensor * dkappa_rem = nullptr;   // [n_slots-1, n_embd]
    };
    std::vector<core_adapter> core;

    // per-projection lora pack (C2 *.lora_a/.lora_b/.pass_delta/.rem_delta)
    // (issue #19: hoisted to file scope as loop_proj_lora for loop_lora_ctx)
    using proj_lora = loop_proj_lora;
    std::vector<std::unordered_map<std::string, proj_lora>> core_lora;
    std::vector<std::unordered_map<std::string, proj_lora>> coda_lora;

    // issue #19: loop_proj_bit union of the loaded families per slot, built at
    // load; the graph asserts every required bit is applied (coverage circuit)
    std::vector<int> core_lora_projs;
    std::vector<int> coda_lora_projs;

    // issue #19 activation-proof counters (logged at load; graph increments
    // them per build - mutable so the const graph ctor can update them)
    mutable int core_lora_applied = 0;
    mutable int core_lora_deltas = 0;
    mutable int coda_lora_applied = 0;
    bool loop_lora_disabled_env = false;

protected:
    ggml_tensor * create_loop_tensor(llama_model_loader & ml, const char * name,
            const std::initializer_list<int64_t> & ne, bool required);
    void load_proj_lora(llama_model_loader & ml, const char * prefix,
            std::unordered_map<std::string, proj_lora> & dst, int idx, bool core_lora_base,
            const char * module_seg, bool is_recr_slot, int rank, float alpha, int * proj_bits, int phys);

    // Unrolled looped graph; reuses the stock qwen35 per-layer builders via the
    // protected shim in models.h (master C4).
    struct graph : public llama_model_qwen35::graph {
        graph(const llama_model & model, const llm_graph_params & params);

        // master C4 frozen builder names; pass slots arrive pre-clamped
        ggml_tensor * build_workspace_gate(ggml_tensor * anchor, ggml_tensor * m_prev, int p_idx, int rem_idx);
        ggml_tensor * build_cross_pass_mixer(ggml_tensor * cur, ggml_tensor * m_prev, int core_i, int p_idx, int rem_idx);
        ggml_tensor * build_loopcd_hidden(ggml_tensor * m_prev, ggml_tensor * m_ref, float omega);
        ggml_tensor * build_rms_match(ggml_tensor * x, ggml_tensor * ref);
        ggml_tensor * build_core_pass(ggml_tensor * cur, int pass,
                llm_graph_input_rs * inp, llm_graph_input_attn_kv * inp_attn);
        // issue #23: overlay weight-norm at LOOPED_OVERLAY_NORM_EPS (1e-5), not
        // the stock hparams rms eps; reference plugin.zig:668-669,699
        ggml_tensor * build_norm_overlay(ggml_tensor * cur, ggml_tensor * mw, int site);

        int sections_m[4];
        ggml_tensor * inp_pos_m = nullptr;
        int passes = 1;
    };
};
