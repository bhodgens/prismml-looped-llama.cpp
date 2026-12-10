// qwen35_looped: Bonsai 2.5 looping port (plans/looped-qwen35 leaf 01).
// Forward-pass formulas: docs/looped-qwen35-spec.md, sections cited per builder.

#include "qwen35-looped.h"

#include "llama-impl.h"
#include "llama-context.h"
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid.h"
#include "llama-kv-cache.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------
// pure-math surface (C03-2 / master C4; consumed by tests/test-looped-config.cpp)
// ---------------------------------------------------------------------------

uint32_t looped_n_slots(uint32_t n_phys, uint32_t core_start, uint32_t core_end, uint32_t t_max) {
    if (t_max == 0) {
        return n_phys;
    }
    return n_phys + (t_max - 1) * (core_end - core_start);
}

uint32_t looped_layer_phys(uint32_t il, uint32_t n_phys, uint32_t core_start, uint32_t core_end) {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

uint32_t looped_pass_of(uint32_t il, uint32_t n_phys, uint32_t core_span) {
    return il < n_phys ? 0 : (il - n_phys) / core_span;
}

bool looped_validate_cfg(const loop_cfg * cfg) {
    if (cfg == nullptr) {
        return false;
    }
    if (cfg->runtime_t == 0 || cfg->rank == 0) {
        return false;
    }
    if (cfg->core_start >= cfg->core_end || cfg->core_end > cfg->n_phys) {
        return false;
    }
    return true;
}

uint32_t looped_clamp_passes(uint32_t runtime_t, uint32_t gguf_count, bool ternary) {
    if (runtime_t == 0) {
        return 0;
    }
    uint32_t t = std::min(runtime_t, gguf_count);
    if (ternary) {
        t = std::min(t, 3u);
    }
    return t;
}

// rms_match: out_i = m_i * rms(ref) / rms(m), rms(v) = sqrt(sum(v^2)/n + eps).
// eps 1e-6 floors the ratio so an all-zero m stays finite. This is the
// rms_match ratio floor (plugin.zig:672,738; looped_qwen38.py:61) - issue #23
// keeps it at 1e-6; only the overlay weight-norms moved to 1e-5.
void looped_rms_match(float * out, const float * m, const float * ref, int n) {
    float ms = 0.0f;
    float rs = 0.0f;
    for (int i = 0; i < n; ++i) {
        ms += m[i] * m[i];
        rs += ref[i] * ref[i];
    }
    const float eps = 1e-6f;
    const float scale = sqrtf(rs / n + eps) / sqrtf(ms / n + eps);
    for (int i = 0; i < n; ++i) {
        out[i] = m[i] * scale;
    }
}

// extrapolate: pre = last + omega * (last - ref); out = rms_match(pre, last)
void looped_extrapolate(float * out, const float * m_last, const float * ref, float omega, int n) {
    std::vector<float> pre(n);
    for (int i = 0; i < n; ++i) {
        pre[i] = m_last[i] + omega * (m_last[i] - ref[i]);
    }
    looped_rms_match(out, pre.data(), m_last, n);
}

// cross-pass mixer: out_i = xf_i * (1 + dk_i) + g_i * delta_i. The "+1" is the
// residual identity; dk zero-init leaves the stream at xf when g is zero.
void looped_cross_pass_mixer(float * out, const float * xf, const float * dk,
        const float * g, const float * delta, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = xf[i] * (1.0f + dk[i]) + g[i] * delta[i];
    }
}

// per-token reciprocal RMS used by the loopcd norm path: 1 / sqrt(sum(v^2)/n + eps).
// eps 1e-6 floors the denominator, so a row with a zero channel stays finite.
float looped_inv_rms(const float * v, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        ss += v[i] * v[i];
    }
    return 1.0f / sqrtf(ss / n + 1e-6f);
}

// -ngl below the expanded loop slot count leaves part of the stack on CPU.
bool looped_ngl_short(int n_gpu_layers, uint32_t n_layer_all) {
    return n_gpu_layers > 0 && (uint32_t) n_gpu_layers < n_layer_all;
}

// issue #19: LoRALinear scale (looped_qwen38.py:362-366): eff_rank =
// min(rank, in_dims, out_dims); alpha/rank when both live, 1.0 for a live
// rank with alpha<=0, 0 for no rank.
float looped_lora_scale(int rank, int d_in, int d_out, float alpha) {
    const int eff_rank = rank > 0 ? std::min(rank, std::min(d_in, d_out)) : 0;
    if (eff_rank <= 0) {
        return 0.0f;
    }
    return alpha > 0.0f ? alpha / (float) eff_rank : 1.0f;
}

// issue #23: eps for the loop overlay weight-norms (ws norm_s, ws norm_a, core
// mixer norm). Reference pins 1e-5 (loopedqwen plugins/looped_qwen38/plugin.zig:668-669,699);
// the rms_match ratio floor stays 1e-6 (plugin.zig:672,738; looped_qwen38.py:61).
// build_norm_overlay below is the only path allowed to consume this value.
// The pin helper keeps the static_assert integral (C++17); flipping the
// constant to anything but 1e-5 fails the build.
constexpr float LOOPED_OVERLAY_NORM_EPS_VAL = 1e-5f;

constexpr int looped_overlay_eps_pin() {
    return LOOPED_OVERLAY_NORM_EPS_VAL == 1e-5f ? 1 : 0;
}
static_assert(looped_overlay_eps_pin() == 1,
        "issue #23: overlay norm eps must stay 1e-5 (plugin.zig:668-669,699)");

// header declares this extern; the definition here exports it so
// tests/test-looped-lora.cpp can assert the value at runtime
const float LOOPED_OVERLAY_NORM_EPS = LOOPED_OVERLAY_NORM_EPS_VAL;

// ---------------------------------------------------------------------------
// placeholder arch/tensor enum ids (orchestrator integration point)
// ---------------------------------------------------------------------------
// Branch 02 owns the real llama-arch.h rows (LLM_ARCH_QWEN35_LOOPED after
// QWEN35MOE; LLM_TENSOR_QW35_LOOP_* name rows byte-exact per master C1/C2).
// Until that lands, this TU carries matching placeholder ids so the class
// compiles standalone; integration = delete this block, the names below are
// already referenced everywhere else in this file. Runtime key lookup uses raw
// GGUF strings, so only the tensor-name rows gate execution, not compilation.

// ---------------------------------------------------------------------------
// config load (master C1; keys read as raw GGUF strings)
// ---------------------------------------------------------------------------

// row view of a [n_embd, n_slots] conditioning tensor
static ggml_tensor * loop_cond_row(ggml_context * ctx0, ggml_tensor * t, int idx) {
    return ggml_view_1d(ctx0, t, t->ne[0], idx * t->nb[1]);
}

void llama_model_qwen35_looped::load_arch_hparams(llama_model_loader & ml) {
    // stock qwen35 hparams first (rms eps, rope sections, ssm dims, rec layers)
    llama_model_qwen35::load_arch_hparams(ml);

    ml.get_key<uint32_t>("qwen35_looped.loop.start",         cfg.start, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.end",           cfg.end, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.count",         cfg.count, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.max_passes",    cfg.max_passes, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.mixer_rank",    cfg.mixer_rank, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.entry_rank",    cfg.entry_rank, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.lora_rank",     cfg.lora_rank, true);
    ml.get_key<float>     ("qwen35_looped.loop.lora_alpha",  cfg.lora_alpha, true);
    ml.get_key<std::string>("qwen35_looped.loop.lora_targets", cfg.lora_targets, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.coda_lora_rank",   cfg.coda_lora_rank, true);
    ml.get_key<uint32_t>("qwen35_looped.loop.coda_lora_layers", cfg.coda_lora_layers, true);
    ml.get_key<float>("qwen35_looped.loop.think_omega_t2", cfg.omega_t2, true);
    ml.get_key<float>("qwen35_looped.loop.think_omega_t3", cfg.omega_t3, true);
    ml.get_key<bool>("qwen35_looped.loop.rms_match", cfg.rms_match, true);

    // n_layer_all here is still the physical block count (expansion below)
    const uint32_t n_phys = hparams.n_layer_all;

    loop_cfg check = { n_phys, cfg.start, cfg.end, cfg.count, cfg.mixer_rank };
    if (!looped_validate_cfg(&check)) {
        throw std::runtime_error(format("qwen35_looped: invalid loop config [%u, %u) count %u for %u layers",
                    cfg.start, cfg.end, cfg.count, n_phys));
    }

    // master C5: expand the cache slots BEFORE load_tensors allocates layers
    // and memory (inkling2 pattern). T_max scales: n_slots = n_phys + (T_max-1)*span.
    const uint32_t n_slots = looped_n_slots(n_phys, cfg.start, cfg.end, cfg.count);
    if (n_slots > (uint32_t) LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("qwen35_looped: %u cache slots exceed the maximum of %d", n_slots, LLAMA_MAX_LAYERS));
    }

    // +1 for the MTP/nextn block when a sidecar is packaged
    hparams.n_layer_all = n_slots + (hparams.n_layer_nextn > 0 ? 1u : 0u);
    for (uint32_t il = n_phys; il < n_slots; ++il) {
        const uint32_t p = looped_layer_phys(il, n_phys, cfg.start, cfg.end);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
    // the MTP block is a dense full-attention block (qwen35.cpp: MTP layers are
    // dense attention-only, non-recurrent)
    if (hparams.n_layer_nextn > 0) {
        const uint32_t il = n_slots;
        const uint32_t attn_ref = cfg.start + 3 > 0 ? 3 : 0; // layer 3 is a full-attn trunk layer
        hparams.n_head_arr[il]        = hparams.n_head_arr[attn_ref];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[attn_ref];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[attn_ref];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[attn_ref];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[attn_ref];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[attn_ref];
        hparams.is_recr_impl[il]      = 0;
    }

    LLAMA_LOG_INFO("%s: loop core [%u, %u) T_max %u max_passes %u, %u physical -> %u cache slots\n",
            __func__, cfg.start, cfg.end, cfg.count, cfg.max_passes, n_phys, n_slots);

    // loop expansion lifts n_layer_all above the base block count; a smaller
    // -ngl silently leaves the top loop slots on CPU and runs far slower.
    const int ngl = (int) n_gpu_layers();
    if (looped_ngl_short(ngl, hparams.n_layer_all)) {
        LLAMA_LOG_WARN("%s: -ngl %d is below the %u looped cache slots; %u slot(s) stay on CPU (use -ngl %u)\n",
                __func__, ngl, hparams.n_layer_all, hparams.n_layer_all - (uint32_t) ngl, hparams.n_layer_all);
    }
}

// ---------------------------------------------------------------------------
// overlay tensor load (master C2)
// ---------------------------------------------------------------------------

ggml_tensor * llama_model_qwen35_looped::create_loop_tensor(llama_model_loader & ml,
        const char * name, const std::initializer_list<int64_t> & ne, bool required) {
    // verify shape against the file when present
    const ggml_tensor * meta = ml.get_tensor_meta(name);
    if (meta == nullptr) {
        if (required) {
            throw std::runtime_error(format("qwen35_looped: missing loop tensor '%s'", name));
        }
        return nullptr;
    }
    int64_t n_file = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        n_file *= meta->ne[i];
    }
    int64_t n_exp = 1;
    bool check = false;
    for (int64_t v : ne) {
        check = true; // any declared dim means "verify"
        n_exp *= v;
    }
    if (check && n_file != n_exp) {
        throw std::runtime_error(format("qwen35_looped: tensor '%s' has wrong element count: expected %lld, got %lld",
                    name, (long long) n_exp, (long long) n_file));
    }
    GGML_UNUSED(ne);
    GGML_UNUSED(required);
    // name-string probing only; real creation happens through the enum-driven
    // create_tensor at each load site (see load_arch_tensors)
    return nullptr;
}

void llama_model_qwen35_looped::load_proj_lora(llama_model_loader & ml, const char * prefix,
        std::unordered_map<std::string, proj_lora> & dst, int idx, bool core_lora_base,
        const char * module_seg, bool is_recr_slot, int rank, float alpha, int * proj_bits, int phys) {
    // real ckpt names carry a module segment: linear_attn.* on GDN slots,
    // self_attn.* on attention slots, mlp.* on every slot
    static const char * attn_projs[] = { "q_proj", "k_proj", "v_proj", "o_proj", nullptr };
    static const char * gdn_projs[]  = { "in_proj_a", "in_proj_b", "in_proj_qkv", "out_proj", nullptr };
    static const char * mlp_projs[]  = { "up_proj", "down_proj", nullptr };
    struct named_proj { const char * mod; const char * proj; };
    named_proj projs[8];
    int n_proj = 0;
    const char ** src = is_recr_slot ? gdn_projs : attn_projs;
    const char * attn_mod = is_recr_slot ? "linear_attn" : "self_attn";
    for (int i = 0; src[i] != nullptr; ++i) projs[n_proj++] = { attn_mod, src[i] };
    for (int i = 0; mlp_projs[i] != nullptr; ++i) projs[n_proj++] = { "mlp", mlp_projs[i] };
    projs[n_proj] = { nullptr, nullptr };

    const llm_tensor t_a  = core_lora_base ? LLM_TENSOR_QW35_LOOP_CORE_LORA_A : LLM_TENSOR_QW35_LOOP_CODA_LORA_A;
    const llm_tensor t_b  = core_lora_base ? LLM_TENSOR_QW35_LOOP_CORE_LORA_B : LLM_TENSOR_QW35_LOOP_CODA_LORA_B;
    const llm_tensor t_pd = LLM_TENSOR_QW35_LOOP_CORE_PASS_DELTA;
    const llm_tensor t_rd = LLM_TENSOR_QW35_LOOP_CORE_REM_DELTA;
    const bool has_deltas = core_lora_base;
    // probe existence by raw name (presence), then create through the enum
    // table with the module.proj.kind riding the suffix: str() = base + "." + suffix
    for (int pi = 0; pi < n_proj; ++pi) {
        const char * proj = projs[pi].proj;
        const std::string sa = std::string(projs[pi].mod) + "." + proj + ".lora_a";
        if (ml.get_tensor_meta(tn(t_a, sa.c_str(), idx).str().c_str()) == nullptr) {
            continue;
        }
        // shapes come from the file meta: rank and proj dims vary per proj;
        // passing empty ne makes check_tensor_dims's shape loop index out of range
        proj_lora l;
        const ggml_tensor * ma = ml.get_tensor_meta(tn(t_a, sa.c_str(), idx).str().c_str());
        l.a = create_tensor(ml, tn(t_a, sa.c_str(), idx), { ma->ne[0], ma->ne[1] }, TENSOR_NOT_REQUIRED);
        const ggml_tensor * mb = ml.get_tensor_meta(tn(t_b, (std::string(projs[pi].mod) + "." + proj + ".lora_b").c_str(), idx).str().c_str());
        if (mb != nullptr) {
            l.b = create_tensor(ml, tn(t_b, (std::string(projs[pi].mod) + "." + proj + ".lora_b").c_str(), idx), { mb->ne[0], mb->ne[1] }, TENSOR_NOT_REQUIRED);
        }
        if (has_deltas) {
            const ggml_tensor * mp = ml.get_tensor_meta(tn(t_pd, (std::string(projs[pi].mod) + "." + proj + ".pass_delta").c_str(), idx).str().c_str());
            const ggml_tensor * mr = ml.get_tensor_meta(tn(t_rd, (std::string(projs[pi].mod) + "." + proj + ".rem_delta").c_str(), idx).str().c_str());
            if (mp != nullptr) {
                l.pass_delta = create_tensor(ml, tn(t_pd, (std::string(projs[pi].mod) + "." + proj + ".pass_delta").c_str(), idx), { mp->ne[0], mp->ne[1] }, TENSOR_NOT_REQUIRED);
            }
            if (mr != nullptr) {
                l.rem_delta = create_tensor(ml, tn(t_rd, (std::string(projs[pi].mod) + "." + proj + ".rem_delta").c_str(), idx), { mr->ne[0], mr->ne[1] }, TENSOR_NOT_REQUIRED);
            }
        }
        // issue #19: reference scale (looped_qwen38.py:362-366): eff_rank =
        // min(rank, in_dims, out_dims) from the projection dims, not the stored rows
        if (l.a != nullptr && l.b != nullptr) {
            // validate against the site's base projection: a family that does
            // not fit the site dims cannot be applied (the shapes the graph
            // hooks see are fixed by the base weight). Skip + warn rather
            // than load dead weights.
            int64_t d_in = -1;
            int64_t d_out = -1;
            const llama_layer & L = layers[phys];
            const int64_t ne = hparams.n_embd;
            if (strcmp(proj, "in_proj_a") == 0 || strcmp(proj, "in_proj_b") == 0) {
                d_in = ne; d_out = hparams.ssm_dt_rank;
            } else if (strcmp(proj, "in_proj_qkv") == 0) {
                d_in = ne; d_out = L.wqkv ? L.wqkv->ne[1] : -1;
            } else if (strcmp(proj, "out_proj") == 0) {
                d_in = L.ssm_out ? L.ssm_out->ne[0] : -1; d_out = L.ssm_out ? L.ssm_out->ne[1] : -1;
            } else if (strcmp(proj, "q_proj") == 0) {
                d_in = ne; d_out = L.wq ? L.wq->ne[1] : (int64_t) hparams.n_embd_head_k() * hparams.n_head(phys) * 2;
            } else if (strcmp(proj, "k_proj") == 0) {
                d_in = ne; d_out = L.wk ? L.wk->ne[1] : (int64_t) hparams.n_embd_k_gqa();
            } else if (strcmp(proj, "v_proj") == 0) {
                d_in = ne; d_out = L.wv ? L.wv->ne[1] : (int64_t) hparams.n_embd_v_gqa();
            } else if (strcmp(proj, "o_proj") == 0) {
                d_in = L.wo ? L.wo->ne[0] : -1; d_out = L.wo ? L.wo->ne[1] : -1;
            } else if (strcmp(proj, "up_proj") == 0) {
                d_in = L.ffn_up ? L.ffn_up->ne[0] : -1; d_out = L.ffn_up ? L.ffn_up->ne[1] : -1;
            } else if (strcmp(proj, "down_proj") == 0) {
                d_in = L.ffn_down ? L.ffn_down->ne[0] : -1; d_out = L.ffn_down ? L.ffn_down->ne[1] : -1;
            }
            if (d_in < 0 || l.a->ne[0] != d_in || l.b->ne[1] != d_out || l.a->ne[1] != l.b->ne[0]) {
                LLAMA_LOG_WARN("%s: %s.%d %s.%s lora shapes [%lld,%lld]/[%lld,%lld] do not fit site dims [%lld, %lld] - skipping (not applied)\n",
                        __func__, prefix, idx, module_seg, proj,
                        (long long) l.a->ne[0], (long long) l.a->ne[1],
                        (long long) (l.b ? l.b->ne[0] : -1), (long long) (l.b ? l.b->ne[1] : -1),
                        (long long) d_in, (long long) d_out);
                continue;
            }
            l.scale = looped_lora_scale(rank, (int) l.a->ne[0], (int) l.b->ne[1], alpha);
            dst[proj] = l;
            if (proj_bits != nullptr) {
                *proj_bits |= loop_proj_bit_of(proj);
            }
        }
    }
}

void llama_model_qwen35_looped::load_arch_tensors(llama_model_loader & ml) {
    // stock trunk first (physical layers 0..n_layer-1). Pin n_layer_all to the
    // physical count during the stock call: stock loops [n_layer, n_layer_all)
    // as MTP blocks, but our expanded slots are loop cache slots (aliased from
    // physical weights below), not MTP blocks. n_layer_nextn is 0 here (no
    // nextn KV in a looped GGUF), so compute physical from the loop config.
    const uint32_t expanded = hparams.n_layer_all;
    // physical count from geometry (expanded = phys + loop slots + nextn slot)
    // pin must keep n_layer() (= n_layer_all - n_layer_nextn) == n_phys so the
    // stock trunk loop covers every physical layer: n_layer_all = phys + nextn
    const uint32_t n_phys_layers = expanded
            - (cfg.count - 1) * (cfg.end - cfg.start)
            - (hparams.n_layer_nextn > 0 ? 1u : 0u);
    hparams.n_layer_all = n_phys_layers + hparams.n_layer_nextn;
    LLAMA_LOG_INFO("%s: pin n_layer_all=%u n_layer=%u nextn=%u\n", __func__,
            hparams.n_layer_all, hparams.n_layer(), hparams.n_layer_nextn);
    llama_model_qwen35::load_arch_tensors(ml);
    LLAMA_LOG_INFO("%s: stock trunk done\n", __func__);
    hparams.n_layer_all = expanded;

    const int64_t n_embd = hparams.n_embd;
    const uint32_t n_phys = hparams.n_layer_all
            - (cfg.count - 1) * (cfg.end - cfg.start)
            - (hparams.n_layer_nextn > 0 ? 1u : 0u);
    const uint32_t span = cfg.end - cfg.start;
    const uint32_t n_pass_slots = cfg.count - 1;

    // workspace entry (C2 loop_ws.*) - enum-driven creation
    ws_entry_a     = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_ENTRY_A),          { 2*n_embd, (int64_t) cfg.entry_rank }, 0);
    ws_entry_b     = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_ENTRY_B),          { (int64_t) cfg.entry_rank, n_embd }, 0);
    ws_norm_a      = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_NORM_A),           { n_embd }, 0);
    ws_norm_s      = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_NORM_S),           { n_embd }, 0);
    ws_g_mix_base  = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_G_MIX_BASE),       { n_embd }, 0);
    ws_g_mix_pass  = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_G_MIX_PASS),       { n_embd, (int64_t) n_pass_slots }, 0);
    ws_g_mix_rem   = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_G_MIX_REM),        { n_embd, (int64_t) n_pass_slots }, 0);
    ws_g_state_base = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_G_STATE_BASE),  { n_embd }, 0);
    ws_g_state_pass = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_G_STATE_PASS),  { n_embd, (int64_t) n_pass_slots }, 0);
    ws_g_state_rem  = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_WS_G_STATE_REM),   { n_embd, (int64_t) n_pass_slots }, 0);

    // per core step mixer (C2 loop_core.N.mixer.*)
    core.resize(span);
    core_lora.resize(span);
    core_lora_projs.assign(span, 0);
    for (uint32_t i = 0; i < span; ++i) {
        auto & c = core[i];
        c.mix_a       = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_MIX_A, i),       { n_embd, (int64_t) cfg.mixer_rank }, 0);
        c.mix_b       = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_MIX_B, i),       { (int64_t) cfg.mixer_rank, n_embd }, 0);
        c.mix_norm    = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_NORM, i),        { n_embd }, 0);
        c.gamma       = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_GAMMA, i),       { n_embd }, 0);
        c.gamma_pass  = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_GAMMA_PASS, i),  { n_embd, (int64_t) n_pass_slots }, 0);
        c.gamma_rem   = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_GAMMA_REM, i),   { n_embd, (int64_t) n_pass_slots }, 0);
        c.delta_kappa = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_DELTA_KAPPA, i), { n_embd }, 0);
        c.dkappa_pass = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_DKAPPA_PASS, i), { n_embd, (int64_t) n_pass_slots }, 0);
        c.dkappa_rem  = create_tensor(ml, tn(LLM_TENSOR_QW35_LOOP_CORE_MIXER_DKAPPA_REM, i),  { n_embd, (int64_t) n_pass_slots }, 0);

        {
            const uint32_t phys = (uint32_t) cfg.start + i;
            const bool rec = phys < (uint32_t) hparams.n_layer_all && hparams.is_recr(phys);
            load_proj_lora(ml, "loop_core", core_lora[i], (int) i, true,
                    rec ? "linear_attn" : "self_attn", rec,
                    (int) cfg.lora_rank, cfg.lora_alpha, &core_lora_projs[i], (int) phys);
        }
    }

    // coda lora (C2 loop_coda.N.<proj>.*, NOT pass-gated). Reference clamps
    // the count to the coda length (looped_qwen38.py:657).
    const uint32_t n_exit = n_phys - cfg.end;
    const uint32_t coda_layers = std::min(cfg.coda_lora_layers, n_exit);
    coda_lora.resize(coda_layers);
    coda_lora_projs.assign(coda_layers, 0);
    for (uint32_t j = 0; j < coda_layers; ++j) {
        const uint32_t phys_exit = cfg.end + j;
        const bool rec_exit = phys_exit < (uint32_t) hparams.n_layer_all && hparams.is_recr(phys_exit);
        load_proj_lora(ml, "loop_coda", coda_lora[j], (int) j, false,
                rec_exit ? "linear_attn" : "self_attn", rec_exit,
                (int) cfg.coda_lora_rank, cfg.lora_alpha, &coda_lora_projs[j], (int) phys_exit);
    }

    // MTP/nextn block (GGUF qwen35_looped.nextn_predict_layers = 1 with sidecar):
    // stock load_block_mtp was skipped by the pin, so create its tensors here at
    // slot n_layer_all-1. Mirrors qwen35.cpp load_block_mtp with mtp_flags=0.
    if (hparams.n_layer_nextn > 0) {
        const int il = (int) hparams.n_layer_all - 1;
        auto & layer = layers[il];
        layer.attn_norm      = create_tensor(ml, tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, 0);
        layer.attn_post_norm = create_tensor(ml, tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, 0);
        layer.attn_q_norm    = create_tensor(ml, tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", il), { hparams.n_embd_head_k() }, 0);
        layer.attn_k_norm    = create_tensor(ml, tn(LLM_TENSOR_ATTN_K_NORM,    "weight", il), { hparams.n_embd_head_k() }, 0);
        // fused qkv like the base GGUF carries (sidecar has separate q/k/v but
        // they were mapped to attn_q/k/v names; the fused name is what stock
        // create_tensor_qkv probes first - provide separate via create_tensor_qkv
        // is not accessible here, so create the fused tensor explicitly)
        const int64_t n_embd_head_k = hparams.n_embd_head_k();
        const int64_t n_head        = hparams.n_head(il);
        const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa();
        const int64_t n_embd_v_gqa  = hparams.n_embd_v_gqa();
        create_tensor_qkv(layer, il, n_embd,
                n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(ml, tn(LLM_TENSOR_ATTN_OUT, "weight", il),
                { n_embd_head_k * n_head, n_embd }, 0);
        layer.ffn_gate    = create_tensor(ml, tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff() }, 0);
        layer.ffn_down    = create_tensor(ml, tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(), n_embd }, 0);
        layer.ffn_up      = create_tensor(ml, tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff() }, 0);
        layer.nextn.eh_proj = create_tensor(ml, tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, 0);
        layer.nextn.enorm   = create_tensor(ml, tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, 0);
        layer.nextn.hnorm   = create_tensor(ml, tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { n_embd }, 0);
        // vendor 15-tensor MTP head carries this; NOT_REQUIRED so 14-tensor files load
        layer.nextn.shared_head_norm = create_tensor(ml, tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd }, TENSOR_NOT_REQUIRED);
    }

    // share the physical weights into every virtual cache slot (inkling2
    // post_arch_tensors pattern): the stock per-layer builders then work
    // verbatim with il = virtual slot (weights aliased, cache per slot).
    // The nextn slot (last) is NOT aliased - it is its own block.
    const uint32_t n_slots_no_mtp = hparams.n_layer_all - hparams.n_layer_nextn;
    for (uint32_t il = n_phys; il < n_slots_no_mtp; ++il) {
        layers[il] = layers[looped_layer_phys(il, n_phys, cfg.start, cfg.end)];
    }

    // issue #19: activation proof log. The counters here are the loaded-family
    // census (what the graph MUST apply); the graph increments the applied
    // counters per build. disabled_env = kill-switch seen at load.
    loop_lora_disabled_env = getenv("LLAMA_LOOPED_DISABLE_LORA") != nullptr;
    int n_core_families = 0;
    int n_coda_families = 0;
    for (const auto & m : core_lora) {
        n_core_families += (int) m.size();
    }
    for (const auto & m : coda_lora) {
        n_coda_families += (int) m.size();
    }

    // issue #19 loaded-but-dead circuit part 2: cross-check the file census.
    // every *.lora_a in the file must be registered by a probe family above;
    // an unrecognised (slot, module, proj) name means no hook site covers it
    int n_unrecognised = 0;
    for (const auto & w : ml.weights_map) {
        const std::string & name = w.first;
        size_t la = name.rfind(".lora_a");
        if (la == std::string::npos) {
            continue;
        }
        int slot = -1;
        bool is_core = name.rfind("loop_core.", 0) == 0;
        bool is_coda = name.rfind("loop_coda.", 0) == 0;
        if (!is_core && !is_coda) {
            continue; // stock adapter lora - not a loop family
        }
        if (sscanf(name.c_str(), is_core ? "loop_core.%d." : "loop_coda.%d.", &slot) != 1
                || slot < 0 || slot >= (int) (is_core ? core_lora.size() : coda_lora.size())) {
            LLAMA_LOG_WARN("%s: file lora family '%s' outside the configured slots\n", __func__, name.c_str());
            n_unrecognised++;
            continue;
        }
        const std::string mid = name.substr(std::string(is_core ? "loop_core." : "loop_coda.").size());
        size_t dot = mid.find('.');                    // end of slot digits
        std::string rest = mid.substr(dot + 1);        // "layer.<mod>.<proj>.lora_a" or "<mod>.<proj>.lora_a"
        if (is_core && rest.rfind("layer.", 0) == 0) {
            rest = rest.substr(strlen("layer."));
        }
        rest = rest.substr(0, rest.size() - strlen(".lora_a"));
        const char * proj = strrchr(rest.c_str(), '.');
        proj = proj ? proj + 1 : rest.c_str();
        const auto & map = is_core ? core_lora[slot] : coda_lora[slot];
        if (map.find(proj) == map.end()) {
            LLAMA_LOG_WARN("%s: file lora family '%s' not registered (unknown proj or shape-rejected)\n",
                    __func__, name.c_str());
            n_unrecognised++;
        }
    }
    GGML_ASSERT(n_unrecognised == 0 && "loop lora coverage: file families not covered by any hook site (issue #19)");

    LLAMA_LOG_INFO("loop lora: core=%d coda=%d gated=%s disabled_env=%d\n",
            n_core_families, n_coda_families,
            cfg.count > 1 ? "yes" : "no", (int) loop_lora_disabled_env);

    static const char * bit_names[] = { "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_a", "in_proj_b", "out_proj", "up_proj", "down_proj" };
    for (uint32_t i = 0; i < core_lora.size(); ++i) {
        LLAMA_LOG_DEBUG("%s: core slot %u module=%s loaded projs:", __func__, i,
                cfg.start + i < (uint32_t) hparams.n_layer_all && hparams.is_recr(cfg.start + i) ? "linear_attn" : "self_attn");
        for (int b = 0; b < 10; ++b) {
            if (core_lora_projs[i] & (1 << b)) {
                LLAMA_LOG_DEBUG(" %s", bit_names[b]);
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
    for (uint32_t j = 0; j < coda_lora.size(); ++j) {
        LLAMA_LOG_DEBUG("%s: coda slot %u loaded projs:", __func__, j);
        for (int b = 0; b < 10; ++b) {
            if (coda_lora_projs[j] & (1 << b)) {
                LLAMA_LOG_DEBUG(" %s", bit_names[b]);
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }

    LLAMA_LOG_INFO("%s: loop overlay loaded: ws %d, core %d, coda %d\n",
            __func__, (int) (ws_entry_a != nullptr), (int) core.size(), (int) coda_lora.size());
}

// ---------------------------------------------------------------------------
// graph (master C4; formulas per spec sections 1-6)
// ---------------------------------------------------------------------------

std::unique_ptr<llm_graph_context> llama_model_qwen35_looped::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        // issue #21: staged-hidden draft (head consumes the looped final hidden
        // staged over embd_state, no nextn block re-run). ws73 measured draft
        // acceptance collapse on the ship model (tau 2.3 -> 1.18, tg -50%):
        // the published hidden was post output_norm, the head wants pre
        // (issue #37, fixed: STAGED=1 now publishes the pre-norm row). Default
        // stays legacy until the ws78 ship-model A/B clears the tau bar.
        // issue #37 round 2 (ws78): STAGED=1 still fails the bar (tau 1.36 vs
        // 3.19, p_pos2 0.000) - the blockless head is miscalibrated on the
        // block-trained ship sidecar and its feedback row was off-basis.
        // STAGED=2 keeps the trunk pre-norm publication but routes the draft
        // through the stock block graph (legacy math, calibrated feedback).
        // read per build, not static: the gate tests A/B both routes in-process
        const char * se = getenv("LLAMA_MTP_STAGED");
        const bool staged_on = se && atoi(se) == 1;
        if (staged_on) {
            return std::make_unique<graph_mtp>(*this, params, /*from_staged_hidden=*/ true);
        }
        if (se && atoi(se) == 2) {
            static bool logged2 = false;
            if (!logged2) {
                logged2 = true;
                LLAMA_LOG_INFO("%s: mtp draft: block graph on pre-norm staged hidden (issue #37 r2)\n", __func__);
            }
        }
        return llama_model_qwen35::build_arch_graph(params);
    }
    return std::make_unique<graph>(*this, params);
}

// no-build base ctor (protected shim in models.h): shared member init only
llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params, no_build) :
    llm_build_delta_net_base(params), model(model) {}

llama_model_qwen35_looped::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llama_model_qwen35::graph(model, params, no_build{}) {
    const auto & m = static_cast<const llama_model_qwen35_looped &>(model);

    // device scan for the GDN path choices (mirror of the stock ctor body)
    for (const auto & ldev : model.devices) {
        if (ldev.dev == nullptr) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ldev.dev);
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (reg_name == nullptr) {
            gdn_state_rows_dev_ok = false;
            gdn_raw_gates_dev_ok  = false;
            break;
        }
        const bool is_gpu = ggml_backend_dev_type(ldev.dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
            ggml_backend_dev_type(ldev.dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
        if (is_gpu && strcmp(reg_name, "MTL") != 0) {
            gdn_state_rows_dev_ok = false;
        }
        if (strcmp(reg_name, "MTL") != 0 && strcmp(reg_name, "CUDA") != 0 &&
                strcmp(reg_name, "ROCm") != 0 && strcmp(reg_name, "MUSA") != 0 &&
                strcmp(reg_name, "CPU") != 0) {
            gdn_raw_gates_dev_ok = false;
        }
    }

    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections_m);
    inp_pos_m = build_inp_pos();

    // runtime T knob (T8): env override, clamped per C03-2; hard cap 3 on ternary
    const bool ternary = model.tok_embd && model.tok_embd->type == GGML_TYPE_PTQ1_0;
    uint32_t t = looped_clamp_passes(m.cfg.count, m.cfg.count, ternary);
    if (const char * env = getenv("LLAMA_LOOPED_PASSES")) {
        const uint32_t req = (uint32_t) atoi(env);
        const uint32_t clamped = looped_clamp_passes(req, m.cfg.count, ternary);
        if (clamped == 0 && req != 0) {
            LLAMA_LOG_WARN("%s: LLAMA_LOOPED_PASSES=%u rejected, using %u\n", __func__, req, t);
        } else {
            t = clamped;
        }
    }
    passes = (int) t;
    LLAMA_LOG_INFO("%s: looped graph passes = %d\n", __func__, passes);

    // per spec section 3: max_slot = T_max - 2 when configured, pass slots clamp
    const uint32_t span = m.cfg.end - m.cfg.start;
    const int max_slot = m.cfg.count >= 2 ? (int) m.cfg.count - 2 : 0;
    const int m_loop_n_phys = hparams.n_layer() - (int) (m.cfg.count - 1) * (int) span;

    // issue #19: loop LoRA injection. Kill-switch (LLAMA_LOOPED_DISABLE_LORA,
    // presence-checked like LLAMA_ATTN_POS_MASK_DISABLE): env set -> ctx never
    // attached -> today's exact bits at any T. Reference activity windows
    // (looped_qwen38.py:1220-1257): core loras run only on extra passes p >= 1,
    // coda loras only when T > 1; pass 0 and T=1 stay lora-free, so the
    // T=1 == stock identity holds with loras live.
    const bool lora_disabled_env = m.loop_lora_disabled_env;
    const bool lora_live = !lora_disabled_env && passes > 1;

    // issue #2 O3: per-family LoRA gain. Read per build (LLAMA_MTP_STAGED
    // pattern) so gate tests A/B arms in-process. Global LLAMA_LOOPED_LORA_GAIN,
    // per-family LLAMA_LOOPED_LORA_GAIN_CORE/_CODA override it. 1.0 (unset or
    // unparseable) keeps the graph bit-identical to pre-O3; T=1 attaches no ctx
    // at all (lora_live requires passes > 1), so gain is T=1-invariant by
    // construction. Negative/zero rejected (0 duplicates the kill-switch).
    auto looped_lora_gain_env = [](const char * name) -> float {
        const char * e = getenv(name);
        if (e == nullptr) {
            return -1.0f; // absent sentinel
        }
        char * end = nullptr;
        const float v = strtof(e, &end);
        if (end == e || !std::isfinite(v) || v <= 0.0f) {
            LLAMA_LOG_WARN("%s: %s='%s' rejected, using 1.0\n", __func__, name, e);
            return 1.0f;
        }
        return v;
    };
    const float gain_global = looped_lora_gain_env("LLAMA_LOOPED_LORA_GAIN");
    float gain_core = looped_lora_gain_env("LLAMA_LOOPED_LORA_GAIN_CORE");
    float gain_coda = looped_lora_gain_env("LLAMA_LOOPED_LORA_GAIN_CODA");
    if (gain_core < 0.0f) {
        gain_core = gain_global > 0.0f ? gain_global : 1.0f;
    }
    if (gain_coda < 0.0f) {
        gain_coda = gain_global > 0.0f ? gain_global : 1.0f;
    }

    loop_lora_ctx core_ctx;
    loop_lora_ctx coda_ctx;
    if (lora_live) {
        core_ctx.max_slot = max_slot;
        core_ctx.counter = &m.core_lora_applied;
        core_ctx.gated_counter = &m.core_lora_deltas;
        coda_ctx.counter = &m.coda_lora_applied;
        core_ctx.gain = gain_core;
        coda_ctx.gain = gain_coda;
    }

    // thinking flag: off -> omega_eff 0 -> LoopCD short-circuits (spec section 4)
    bool thinking = getenv("LLAMA_LOOPED_THINKING") == nullptr ||
        strcmp(getenv("LLAMA_LOOPED_THINKING"), "0") != 0;

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    // issue #19: snapshot proof counters to log per-build applications at -v
    const int lora_ca0 = m.core_lora_applied;
    const int lora_cd0 = m.core_lora_deltas;
    const int lora_xa0 = m.coda_lora_applied;

    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    std::vector<ggml_tensor *> h_capture(cparams.n_capture_layers, nullptr);
    const bool narrow_last = crop_before_nextn(inp_out_ids);

    // one full decoder block at cache slot il (weights aliased to layer_phys);
    // mirrors the stock qwen35 graph body verbatim
    auto run_layer = [&](ggml_tensor * cur, int il) -> ggml_tensor * {
        res->t_layer_inp[il] = cur;
        ggml_tensor * inpSA = cur;

        ggml_tensor * tmp = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(tmp, "attn_norm", il);
        ggml_build_forward_expand(gf, tmp);

        ggml_tensor * out;
        if (hparams.is_recr(il)) {
            out = build_layer_attn_linear(inp->get_recr(), tmp, il);
        } else {
            out = build_layer_attn(inp->get_attn(), tmp, inp_pos_m, sections_m, il);
        }

        // NOTE: stock crops the last layer's output here (narrow_last). The looped
        // graph defers the crop to after result_norm so per-pass outputs keep full
        // token width (crop_after_nextn below).

        out = ggml_add(ctx0, out, inpSA);
        cb(out, "attn_residual", il);

        ggml_tensor * ffn_residual = out;
        ggml_tensor * attn_post_norm = build_norm(out, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        out = build_layer_ffn(attn_post_norm, il);
        cb(out, "ffn_out", il);

        out = ggml_add(ctx0, out, ffn_residual);
        cb(out, "post_ffn", il);

        out = build_cvec(out, il);
        cb(out, "l_out", il);

        for (uint32_t c = 0; c < cparams.n_capture_layers; ++c) {
            if (cparams.capture_layer_idx[c] == il) {
                h_capture[c] = out;
                cb(out, "h_capture", il);
            }
        }
        return out;
    };

    // per-token RMS ratio helper (eps 1e-6 inside the sqrt, per loop_guards):
    // returns x scaled to the RMS of ref. WS49: route via build_rms_match
    // (sum-of-squares form). The old inv_ref = rms_norm(ref)/ref divided by
    // each ref lane: 0/0 -> NaN on a zero lane, amplified by loop passes.
    auto rms_match = [&](ggml_tensor * x, ggml_tensor * ref) -> ggml_tensor * {
        return build_rms_match(x, ref);
    };

    // ---- prelude: layers 0..core_start-1 (physical slots) ----
    ggml_tensor * cur = inpL;
    for (int il = 0; il < (int) m.cfg.start; ++il) {
        cur = run_layer(cur, il);
    }
    ggml_tensor * anchor = cur; // spec: anchor = hidden after layer core_start-1

    // ---- pass 0: frozen core, no adapters/mixer/gate (spec section 3) ----
    for (uint32_t i = 0; i < span; ++i) {
        cur = run_layer(cur, (int) m.cfg.start + i);
    }
    ggml_tensor * m_0 = cur;
    ggml_tensor * m_prev = m_0;
    ggml_tensor * m_penult = m_0;

    // ---- extra passes p = 1..T-1 (spec sections 1-2) ----
    for (int p = 1; p < passes; ++p) {
        const int p_idx   = std::min(p - 1, max_slot);
        const int rem_idx = std::min(passes - 1 - p, max_slot);

        // workspace entry gate once per pass (spec section 1)
        cur = build_workspace_gate(anchor, m_prev, p_idx, rem_idx);

        // mixer before every core layer, then the shared-base layer (spec section 2)
        for (uint32_t i = 0; i < span; ++i) {
            cur = build_cross_pass_mixer(cur, m_prev, i, p_idx, rem_idx);

            // issue #19: core LoRA, pass-gated on this pass's (p_idx, rem_idx)
            loop_lora_ctx * ctx = nullptr;
            if (lora_live && !m.core_lora[i].empty()) {
                core_ctx.by_proj    = &m.core_lora[i];
                core_ctx.p_idx      = p_idx;
                core_ctx.rem_idx    = rem_idx;
                core_ctx.required_bits = m.core_lora_projs[i];
                core_ctx.applied_bits = 0;
                ctx = &core_ctx;
                loop_lora = ctx;
            }
            cur = run_layer(cur, (int) m_loop_n_phys + (p - 1) * (int) span + (int) i);
            if (ctx != nullptr) {
                GGML_ASSERT((ctx->applied_bits & ctx->required_bits) == ctx->required_bits
                        && "loop lora coverage: loaded family not applied (issue #19)");
                loop_lora = nullptr;
                ctx->p_idx = ctx->rem_idx = -1;
            }
        }
        m_penult = m_prev;
        m_prev = cur;
    }

    // ---- LoopCD-Hidden once after the last extra pass (spec section 4) ----
    if (passes >= 2) {
        float omega = passes == 2 ? m.cfg.omega_t2 : m.cfg.omega_t3;
        if (!thinking) {
            omega = 0.0f;
        }
        ggml_tensor * m_ref = passes == 2 ? m_0 : m_penult;
        cur = build_loopcd_hidden(m_prev, m_ref, omega);
    }

    // ---- exit layers core_end..n_phys-1 (physical slots; virtual loop slots
    // above n_phys are pass-internal and must NOT run as exit layers) ----
    {
        auto run_exit_layer = [&](ggml_tensor * cur, int il) -> ggml_tensor * {
            const int slot_j = il - (int) m.cfg.end;
            loop_lora_ctx * ctx = nullptr;
            if (lora_live && slot_j < (int) m.coda_lora.size() && !m.coda_lora[slot_j].empty()) {
                coda_ctx.by_proj = &m.coda_lora[slot_j];
                coda_ctx.required_bits = m.coda_lora_projs[slot_j];
                coda_ctx.applied_bits = 0;
                ctx = &coda_ctx;
                loop_lora = ctx;
            }
            ggml_tensor * out = run_layer(cur, il);
            if (ctx != nullptr) {
                GGML_ASSERT((ctx->applied_bits & ctx->required_bits) == ctx->required_bits
                        && "loop lora coverage: loaded family not applied (issue #19)");
                loop_lora = nullptr;
            }
            return out;
        };
        for (int il = (int) m.cfg.end; il < (int) m_loop_n_phys; ++il) {
            cur = run_exit_layer(cur, il);
        }
    }

    // capture concat (stock parity)
    if (cparams.n_capture_layers > 0) {
        ggml_tensor * cap = h_capture[0];
        GGML_ASSERT(cap && "capture layer 0 was not produced");
        for (uint32_t c = 1; c < cparams.n_capture_layers; ++c) {
            GGML_ASSERT(h_capture[c] && "a requested capture layer was not produced");
            cap = ggml_concat(ctx0, cap, h_capture[c], 0);
        }
        cb(cap, "h_capture_cat", -1);
        res->t_h_capture = cap;
        ggml_build_forward_expand(gf, cap);
    }

    // issue #37: the looped nextn head is calibrated on the pre-final-norm hidden
    // (reference plugin.zig mtp_pre_norm=true), while the default published row
    // stays post-norm for stock-compat consumers (upstream #24025 convention).
    // Flip the published basis only when the staged draft route is selected (same
    // env build_arch_graph uses), so the legacy route keeps today's bits.
    const char * pub_env = getenv("LLAMA_MTP_STAGED");
    const bool staged_pub = pub_env && atoi(pub_env) != 0;
    ggml_tensor * h_pre = cur;
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = staged_pub ? h_pre : cur;

    // the in-loop narrow_last crop was deferred to here (loop slots must keep
    // full token width through the core). narrows on both stock paths:
    // crop_before (no nextn reader or masked) and crop_after (unmasked nextn
    // reader, e.g. the MTP draft's target pass) - otherwise out_ids would be
    // an input with no consumer and no buffer (GGML_ASSERT(buffer) abort).
    if (crop_before_nextn(inp_out_ids) || crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    LLAMA_LOG_DEBUG("loop lora build: T=%d core_applied=%d core_gated=%d coda_applied=%d%s\n",
            passes, m.core_lora_applied - lora_ca0, m.core_lora_deltas - lora_cd0,
            m.coda_lora_applied - lora_xa0, lora_disabled_env ? " disabled_env=1" : "");
}

// f16 loop overlays met the f32 hidden stream; the mixed types abort the
// binary ops (no f32/f16 kernel). Upcast the overlay to f32 - the reference
// does all loop math in FP32. No-op when the overlay is already f32.
static ggml_tensor * looped_overlay_f32(ggml_context * ctx0, ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx0, t, GGML_TYPE_F32);
}

// issue #23: the three overlay weight-norms (ws norm_s / norm_a, mixer norm)
// normalize at 1e-5 like the reference (plugin.zig:668-669,699); build_norm's
// hparams.f_norm_rms_eps (1e-6) stays reserved for stock trunk/output norms.
// static_assert pins the value; flipping the constant breaks the build.
ggml_tensor * llama_model_qwen35_looped::graph::build_norm_overlay(ggml_tensor * cur, ggml_tensor * mw, int site) {
    static_assert(looped_overlay_eps_pin() == 1, "issue #23 overlay norm eps");
    // issue #23 probe: once-per-site line, so test-looped-lora can assert all
    // three overlay sites (0=norm_s, 1=norm_a, 2=mixer) route through the 1e-5
    // builder. Rerouting a site back to build_norm silences its line -> fails.
    static bool logged[3] = { false, false, false };
    if (site >= 0 && site < 3 && !logged[site]) {
        logged[site] = true;
        LLAMA_LOG_INFO("loop overlay norm site=%d eps=%.7g\n", site, (double) LOOPED_OVERLAY_NORM_EPS_VAL);
    }
    cur = ggml_rms_norm(ctx0, cur, LOOPED_OVERLAY_NORM_EPS_VAL);
    if (mw) {
        cb(cur, "norm", -1);
        cur = ggml_mul(ctx0, cur, mw);
    }
    return cur;
}

// per-token rms_match: out = x * rms_eps(ref) / rms_eps(x). Built from
// sum-of-squares so no channel is divided by itself; the direct div form is
// 0/0 when a ref channel is exactly zero.
ggml_tensor * llama_model_qwen35_looped::graph::build_rms_match(ggml_tensor * x, ggml_tensor * ref) {
    const float eps = 1e-6f;
    ggml_tensor * ss   = ggml_sum_rows(ctx0, ggml_sqr(ctx0, ref));         // [1, N]
    ggml_tensor * mean = ggml_scale(ctx0, ss, 1.0f / (float) ref->ne[0]);  // [1, N]
    ggml_tensor * e    = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), eps);
    ggml_tensor * rms  = ggml_sqrt(ctx0, ggml_add(ctx0, mean, e));         // [1, N]
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), rms);               // [S, N]
}

// spec section 1: workspace entry gate, once per extra pass p >= 1.
// concat [ns, na] STATE FIRST anchor SECOND; gs_eff = tanh(base+pass+rem);
// gm_eff = base+pass+rem; out = anchor + gs*(s_hat - anchor) + gm*delta.
ggml_tensor * llama_model_qwen35_looped::graph::build_workspace_gate(
        ggml_tensor * anchor, ggml_tensor * m_prev, int p_idx, int rem_idx) {
    const auto & m = static_cast<const llama_model_qwen35_looped &>(model);

    ggml_tensor * ns = build_norm_overlay(m_prev, looped_overlay_f32(ctx0, m.ws_norm_s), 0);
    ggml_tensor * na = build_norm_overlay(anchor, looped_overlay_f32(ctx0, m.ws_norm_a), 1);

    // s_hat = ns scaled to the per-token RMS of anchor (eps 1e-6)
    ggml_tensor * s_hat = build_rms_match(ns, anchor);

    ggml_tensor * cat = ggml_concat(ctx0, ns, na, 0); // [2S, N]: state first

    ggml_tensor * delta = ggml_mul_mat(ctx0, m.ws_entry_a, cat); // [R, N]
    delta = ggml_mul_mat(ctx0, m.ws_entry_b, delta);             // [S, N]

    ggml_tensor * gs = ggml_add(ctx0, m.ws_g_state_base, loop_cond_row(ctx0, m.ws_g_state_pass, p_idx));
    gs = ggml_add(ctx0, gs, loop_cond_row(ctx0, m.ws_g_state_rem, rem_idx));
    gs = ggml_tanh(ctx0, looped_overlay_f32(ctx0, gs));

    ggml_tensor * gm = ggml_add(ctx0, m.ws_g_mix_base, loop_cond_row(ctx0, m.ws_g_mix_pass, p_idx));
    gm = ggml_add(ctx0, gm, loop_cond_row(ctx0, m.ws_g_mix_rem, rem_idx));
    gm = looped_overlay_f32(ctx0, gm);

    ggml_tensor * out = ggml_sub(ctx0, s_hat, anchor);
    out = ggml_mul(ctx0, out, gs);
    out = ggml_add(ctx0, anchor, out);
    out = ggml_add(ctx0, out, ggml_mul(ctx0, delta, gm));
    cb(out, "loop_ws_gate", -1);
    return out;
}

// spec section 2: cross-pass mixer before every core layer of an extra pass.
// u = norm(m_prev) only; out = x*(1+dk_eff) + g_eff*delta; dk zero-init identity.
ggml_tensor * llama_model_qwen35_looped::graph::build_cross_pass_mixer(
        ggml_tensor * cur, ggml_tensor * m_prev, int core_i, int p_idx, int rem_idx) {
    const auto & m = static_cast<const llama_model_qwen35_looped &>(model);
    const auto & c = m.core[core_i];

    ggml_tensor * u = build_norm_overlay(m_prev, looped_overlay_f32(ctx0, c.mix_norm), 2);
    ggml_tensor * delta = ggml_mul_mat(ctx0, c.mix_a, u); // [R, N]
    delta = ggml_mul_mat(ctx0, c.mix_b, delta);           // [S, N]

    ggml_tensor * g_eff = ggml_add(ctx0, c.gamma, loop_cond_row(ctx0, c.gamma_pass, p_idx));
    g_eff = ggml_add(ctx0, g_eff, loop_cond_row(ctx0, c.gamma_rem, rem_idx));
    g_eff = looped_overlay_f32(ctx0, g_eff);

    ggml_tensor * dk_eff = ggml_add(ctx0, c.delta_kappa, loop_cond_row(ctx0, c.dkappa_pass, p_idx));
    dk_eff = ggml_add(ctx0, dk_eff, loop_cond_row(ctx0, c.dkappa_rem, rem_idx));
    dk_eff = looped_overlay_f32(ctx0, dk_eff);

    // out = x*(1 + dk) + g*delta. The "+1" must not be synthesised from dk_eff:
    // ggml_scale(t, 0.0f) yields zeros, not ones, so folding it into dk_eff
    // multiplies the residual stream by dk (|dk| < 0.1) instead of (1 + dk).
    ggml_tensor * out = ggml_add(ctx0, cur, ggml_mul(ctx0, cur, dk_eff));
    out = ggml_add(ctx0, out, ggml_mul(ctx0, delta, g_eff));
    cb(out, "loop_mixer", -1);
    return out;
}

// ---------------------------------------------------------------------------
// loopmax-fold 02: KV-conditioning bind (mechanism A, LLAMA_MTP_KVCOND)
// ---------------------------------------------------------------------------

// the copied prefix row width must match on both sides (02 3.2 pins f16 KV, no -ctk/-ctv)
static void kvcond_disable_once(const char * reason) {
    static bool logged = false;
    if (!logged) {
        logged = true;
        LLAMA_LOG_WARN("kvcond: disabled (%s)\n", reason);
    }
}

// runtime pass count, resolved exactly as build_arch_graph does (per-build env knob)
static uint32_t kvcond_passes(const llama_model_qwen35_looped & m) {
    const bool ternary = m.tok_embd && m.tok_embd->type == GGML_TYPE_PTQ1_0;
    uint32_t t = looped_clamp_passes(m.cfg.count, m.cfg.count, ternary);
    if (const char * env = getenv("LLAMA_LOOPED_PASSES")) {
        const uint32_t req     = (uint32_t) atoi(env);
        const uint32_t clamped = looped_clamp_passes(req, m.cfg.count, ternary);
        if (clamped != 0 || req == 0) {
            t = clamped;
        }
    }
    return t;
}

bool llama_kvcond_active(llama_context * ctx_tgt) {
    const char * e = getenv("LLAMA_MTP_KVCOND");
    if (!e || atoi(e) == 0) {
        return false;
    }
    const auto * m = dynamic_cast<const llama_model_qwen35_looped *>(&ctx_tgt->get_model());
    return m != nullptr && kvcond_passes(*m) >= 2;
}

int64_t llama_kvcond_bind(llama_context * ctx_tgt, llama_context * ctx_dft,
                          llama_seq_id seq_id, llama_pos pos0) {
    // env read per call, not static: A/B both gates in one process (LLAMA_MTP_STAGED style)
    const char * e = getenv("LLAMA_MTP_KVCOND");
    if (!e || atoi(e) == 0) {
        return -1;
    }

    const auto * m = dynamic_cast<const llama_model_qwen35_looped *>(&ctx_tgt->get_model());
    if (m == nullptr) {
        kvcond_disable_once("target model is not qwen35_looped");
        return -1;
    }

    const uint32_t t = kvcond_passes(*m);

    // state proof, logged once: env landed + independently-resolved T (the t<2 path below
    // is a silent no-op; without this a suppressed-verbosity run cannot distinguish it)
    static bool state_logged = false;
    if (!state_logged) {
        state_logged = true;
        const bool ternary = m->tok_embd && m->tok_embd->type == GGML_TYPE_PTQ1_0;
        LLAMA_LOG_INFO("kvcond: env seen, resolved t=%u ternary=%d cfg=[%u,%u)x%u\n",
                t, (int) ternary, m->cfg.start, m->cfg.end, m->cfg.count);
    }

    // hard no-op at T=1: extra-pass slots do not exist (looped_n_slots == n_phys)
    if (t < 2) {
        return -1;
    }

    auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx_tgt->get_memory());
    if (hyb == nullptr || hyb->get_mem_attn() == nullptr) {
        kvcond_disable_once("target memory is not hybrid");
        return -1;
    }
    auto * kv_tgt = hyb->get_mem_attn();

    auto * kv_dft = dynamic_cast<llama_kv_cache *>(ctx_dft->get_memory());
    if (kv_dft == nullptr || kv_dft->get_layer_ids().empty()) {
        kvcond_disable_once("draft memory is not a plain kv cache");
        return -1;
    }

    const uint32_t span = m->cfg.end - m->cfg.start;
    if (span == 0 || m->cfg.count < 2) {
        kvcond_disable_once("invalid loop config");
        return -1;
    }

    // final-pass deepest core slot (physical 39 -> virtual 79 at T=2, 95 at T=3);
    // step down while recurrent: only core attention layers keep per-pass rows
    const auto & hp = ctx_tgt->get_model().hparams;
    const int32_t n_phys = (int32_t) hp.n_layer() - (int32_t) (m->cfg.count - 1) * (int32_t) span;
    int32_t slot = n_phys + (int32_t) (t - 2) * (int32_t) span + (int32_t) span - 1;
    while (slot > n_phys && slot < (int32_t) hp.n_layer_all && hp.is_recr((uint32_t) slot)) {
        slot--;
    }
    if (slot < n_phys || slot >= (int32_t) hp.n_layer_all || hp.is_recr((uint32_t) slot)) {
        kvcond_disable_once("no attention slot in the final pass");
        return -1;
    }

    ggml_tensor * k_src = kv_tgt->get_k_storage(slot);
    ggml_tensor * v_src = kv_tgt->get_v_storage(slot);
    if (k_src == nullptr || v_src == nullptr) {
        kvcond_disable_once("target slot absent from the attn cache");
        return -1;
    }

    const int32_t il_dft = (int32_t) kv_dft->get_layer_ids().front();
    ggml_tensor * k_dst = kv_dft->get_k_storage(il_dft);
    ggml_tensor * v_dst = kv_dft->get_v_storage(il_dft);
    if (k_dst == nullptr || v_dst == nullptr) {
        kvcond_disable_once("draft kv storage missing");
        return -1;
    }

    // same model + same f16 pins: planes must match cell-for-cell (02 3.2)
    if (k_src->type != k_dst->type || v_src->type != v_dst->type ||
            k_src->ne[0] != k_dst->ne[0] || v_src->ne[0] != v_dst->ne[0] ||
            kv_tgt->get_v_trans() != kv_dft->get_v_trans() ||
            kv_tgt->get_size() != kv_dft->get_size()) {
        kvcond_disable_once("target/draft kv geometry mismatch");
        return -1;
    }

    const uint32_t kv_size  = kv_tgt->get_size();
    const uint32_t strm_src = kv_tgt->get_stream(seq_id);
    const uint32_t strm_dst = kv_dft->get_stream(seq_id);
    if ((int64_t) strm_src >= k_src->ne[2] || (int64_t) strm_dst >= k_dst->ne[2]) {
        kvcond_disable_once("stream out of range");
        return -1;
    }

    const bool v_trans = kv_tgt->get_v_trans();

    const size_t k_plane  = (size_t) kv_size * k_src->ne[0] * ggml_element_size(k_src);
    const size_t v_plane  = (size_t) kv_size * v_src->ne[0] * ggml_element_size(v_src);
    const size_t k_row    = (size_t) k_src->ne[0] * ggml_element_size(k_src);
    // cell-major (FA on): one contiguous row per cell. element-major (FA off,
    // v_trans): element j of every cell in a row of kv_size elements (see the
    // cpy_v / state_write offsets in llama-kv-cache.cpp)
    const size_t v_row    = v_trans ? ggml_element_size(v_src)
                                    : (size_t) v_src->ne[0] * ggml_element_size(v_src);
    const size_t v_stride = v_trans ? (size_t) kv_size * ggml_element_size(v_src) : v_row;
    const size_t v_dims   = v_trans ? (size_t) v_src->ne[0] : 1;

    const size_t k_base_src = (size_t) strm_src * k_plane;
    const size_t v_base_src = (size_t) strm_src * v_plane;
    const size_t k_base_dst = (size_t) strm_dst * k_plane;
    const size_t v_base_dst = (size_t) strm_dst * v_plane;

    // drop the draft's stale rows from pos0 up (same call shape as the re-draft reset)
    llama_memory_seq_rm(ctx_dft->get_memory(), seq_id, pos0, -1);

    const llama_kv_cells & cells_src = kv_tgt->get_cells(seq_id);
    const llama_kv_cells & cells_dst = kv_dft->get_cells(seq_id);

    const auto & sp_src = cells_src.seq_pos_get(seq_id);
    const auto & sp_dst = cells_dst.seq_pos_get(seq_id);

    // bulk path needs cell == position on both sides up to pos0 (monotonic fresh decode)
    bool identity = pos0 > 0;
    {
        int64_t k = 0;
        for (const auto & pc : sp_src) {
            if (pc.first >= pos0) {
                break;
            }
            if (pc.first != k || pc.second != (uint32_t) k) {
                identity = false;
            }
            k++;
        }
        int64_t j = 0;
        for (const auto & pc : sp_dst) {
            if (pc.first >= pos0) {
                break;
            }
            if (pc.first != j || pc.second != (uint32_t) j) {
                identity = false;
            }
            j++;
        }
        if (k == 0 || k != j) {
            identity = false;
        }
    }

    long long rows = 0;

    ggml_init_params ip = {
        /*.mem_size   =*/ 32*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_scratch = ggml_init(ip);

    auto copy_span = [&](ggml_tensor * src, size_t s_off, ggml_tensor * dst, size_t d_off, size_t nbytes) {
        if (nbytes == 0) {
            return;
        }
        if (s_off + nbytes > ggml_nbytes(src) || d_off + nbytes > ggml_nbytes(dst) || (nbytes % 4) != 0) {
            kvcond_disable_once("copy span exceeds storage");
            return;
        }
        // view sizes are f32 elements; the views carry raw bytes for the copy
        auto * sv = ggml_view_1d(ctx_scratch, src, nbytes / 4, s_off);
        ggml_backend_view_init(sv);
        auto * dv = ggml_view_1d(ctx_scratch, dst, nbytes / 4, d_off);
        ggml_backend_view_init(dv);
        ggml_backend_tensor_copy(sv, dv);
    };

    if (identity) {
        // cell == position on both sides. When the draft stream holds no used cell at or
        // beyond pos0 (single active sequence, the common case), the whole stream planes
        // transfer in one copy each - the dst cells >= pos0 are free and the draft decode
        // rewrites them. Otherwise fall through to the staged gather to spare other
        // sequences' cells.
        if (cells_dst.used_max_p1() <= (uint32_t) pos0) {
            copy_span(k_src, k_base_src, k_dst, k_base_dst, k_plane);
            copy_span(v_src, v_base_src, v_dst, v_base_dst, v_plane);
            rows = pos0;
        } else {
            identity = false;
        }
    }

    if (!identity) {
        // staged gather: read both stream planes, remap rows by position, write back
        std::vector<uint8_t> src_stage(k_plane + v_plane);
        std::vector<uint8_t> dst_stage(k_plane + v_plane);

        ggml_backend_tensor_get(k_src, src_stage.data(),             k_base_src, k_plane);
        ggml_backend_tensor_get(v_src, src_stage.data() + k_plane,   v_base_src, v_plane);
        ggml_backend_tensor_get(k_dst, dst_stage.data(),             k_base_dst, k_plane);
        ggml_backend_tensor_get(v_dst, dst_stage.data() + k_plane,   v_base_dst, v_plane);

        uint8_t * k_out = dst_stage.data();
        uint8_t * v_out = dst_stage.data() + k_plane;

        std::vector<int64_t> cell_at((size_t) (pos0 > 0 ? pos0 : 0), -1);
        for (const auto & pc : sp_dst) {
            if (pc.first >= pos0) {
                break;
            }
            if (pc.first >= 0) {
                cell_at[(size_t) pc.first] = pc.second;
            }
        }

        for (const auto & pc : sp_src) {
            if (pc.first >= pos0) {
                break;
            }
            const int64_t d = (pc.first >= 0 && (size_t) pc.first < cell_at.size()) ? cell_at[pc.first] : -1;
            if (d < 0 || d >= (int64_t) kv_size) {
                continue; // no draft cell at this position: the head recomputes that row
            }
            std::memcpy(k_out + (size_t) d * k_row,
                        src_stage.data() + (size_t) pc.second * k_row, k_row);

            for (size_t j = 0; j < v_dims; ++j) {
                std::memcpy(v_out + j * v_stride + (size_t) d * v_row,
                            src_stage.data() + k_plane + j * v_stride + (size_t) pc.second * v_row,
                            v_row);
            }
            rows++;
        }

        ggml_backend_tensor_set(k_dst, k_out, k_base_dst, k_plane);
        ggml_backend_tensor_set(v_dst, v_out, v_base_dst, v_plane);
    }

    ggml_free(ctx_scratch);

    // activation proof, deduped so a long generation logs once per state change
    static thread_local int64_t last_rows = -1;
    static thread_local int32_t last_slot = -1;
    if (rows != last_rows || slot != last_slot) {
        LLAMA_LOG_INFO("kvcond: bound pass=%d slot=%d rows=%d\n", (int) (t - 1), (int) slot, (int) rows);
        last_rows = rows;
        last_slot = slot;
    }

    return rows;
}

// spec section 4: LoopCD-Hidden; omega 0 short-circuits to m_prev unchanged.
ggml_tensor * llama_model_qwen35_looped::graph::build_loopcd_hidden(
        ggml_tensor * m_prev, ggml_tensor * m_ref, float omega) {
    const auto & m = static_cast<const llama_model_qwen35_looped &>(model);
    if (omega == 0.0f) {
        return m_prev; // guard short-circuit (loop_guards.py:274-280)
    }
    LLAMA_LOG_INFO("%s: m_prev=[%lld,%lld,%lld] m_ref=[%lld,%lld,%lld] omega=%f passes=%d\n", __func__,
            (long long) m_prev->ne[0], (long long) m_prev->ne[1], (long long) m_prev->ne[2],
            (long long) m_ref->ne[0], (long long) m_ref->ne[1], (long long) m_ref->ne[2],
            omega, passes);
    ggml_tensor * delta = ggml_sub(ctx0, m_prev, m_ref);
    ggml_tensor * h = ggml_add(ctx0, m_prev, ggml_scale(ctx0, delta, omega));
    if (m.cfg.rms_match) {
        h = build_rms_match(h, m_prev);
    }
    cb(h, "loop_cd_hidden", -1);
    return h;
}
