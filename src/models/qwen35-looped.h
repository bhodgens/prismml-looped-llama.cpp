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
    struct proj_lora {
        ggml_tensor * a = nullptr;
        ggml_tensor * b = nullptr;
        ggml_tensor * pass_delta = nullptr;
        ggml_tensor * rem_delta = nullptr;
    };
    std::vector<std::unordered_map<std::string, proj_lora>> core_lora;
    std::vector<std::unordered_map<std::string, proj_lora>> coda_lora;

protected:
    ggml_tensor * create_loop_tensor(llama_model_loader & ml, const char * name,
            const std::initializer_list<int64_t> & ne, bool required);
    void load_proj_lora(llama_model_loader & ml, const char * prefix,
            std::unordered_map<std::string, proj_lora> & dst, int idx, bool core_lora_base,
            const char * module_seg, bool is_recr_slot);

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

        int sections_m[4];
        ggml_tensor * inp_pos_m = nullptr;
        int passes = 1;
    };
};
