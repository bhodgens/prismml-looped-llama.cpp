// posmask stub declarations - leaf 00T test gate (plans/posmask/master.md).
//
// Declares the C1/C2/C3 contracts byte-exactly as ggml/llama will expose them
// after leaf 01/03 land. The real headers lack them today, so the posmask
// tests compile against these declarations and link RED: the symbols are
// referenced by the tests but undefined in libggml/libllama. Leaf 01 flips
// POSMASK_API_AVAILABLE once ggml_flash_attn_ext_set_posmask exists in
// ggml/include/ggml.h; then this header defers to the real declarations and
// the tests go green by assertion instead of RED by link.
//
// Included by tests only. Do NOT include from production code.

#pragma once

#include "ggml.h"        // GGML_API, ggml_tensor
#include "ggml-backend.h" // ggml_backend_dev_t

// C1b freeze marker. Leaf 01 records N_WINDOW_PARAM_INDEX in master.md and
// defines GGML_FLASH_ATTN_EXT_N_WINDOW_PARAM_INDEX in the real headers.
// While the macro is absent, the op_params-slot assertion in the FA test
// runs RED-BY-API.
#if defined(GGML_FLASH_ATTN_EXT_N_WINDOW_PARAM_INDEX)
#    define POSMASK_API_AVAILABLE
#endif

#ifndef POSMASK_API_AVAILABLE

#ifdef __cplusplus
extern "C" {
#endif

// ---- C1: ggml posmask API (byte-match master.md C1) ----
GGML_API void ggml_flash_attn_ext_set_posmask(
    struct ggml_tensor * a, struct ggml_tensor * kpos,
    struct ggml_tensor * qpos, int32_t n_window);
GGML_API bool ggml_flash_attn_ext_get_posmask(const struct ggml_tensor * a,
    struct ggml_tensor ** kpos, struct ggml_tensor ** qpos, int32_t * n_window);
// shapes: kpos I32 [n_kv], qpos I32 [n_tps]; n_window INT32_MAX = unbounded.
// Op slot layout: kpos = src[6], qpos = src[7].

// ---- C2: backend capability (byte-match master.md C2) ----
// true: CUDA, HIP. false: everything else (CPU stays FALSE).
GGML_API bool ggml_backend_dev_supports_flash_attn_posmask(ggml_backend_dev_t dev);

#ifdef __cplusplus
}
#endif

#endif // !POSMASK_API_AVAILABLE

// ---- C3: llama eligibility predicate (byte-match master.md C3) ----
// C3 uses C++ references, declared outside extern "C".
// Leaf 01 (C1/C2 in real ggml headers) does NOT satisfy C3: this block stays
// stubbed until leaf 03 lands it in src/llama-graph.h.
// src/llama-graph.h:
// = cparams.flash_attn && dev supports && !alibi_on_tokens &&
//   !model->hparams.use_mrope && cparams.n_seq_max == 1 &&
//   !getenv("LLAMA_ATTN_POS_MASK_DISABLE")
struct llama_cparams;
struct llama_model;
bool llama_graph_posmask_eligible(const llama_cparams & cparams,
                                  const llama_model & model,
                                  ggml_backend_dev_t dev);

