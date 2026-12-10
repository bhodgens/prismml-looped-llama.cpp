#pragma once

#include "common.cuh"

// Single-pass fused 11-bit radix histogram + in-SMEM radix-select Top-K for wide multi-row
// prefill workloads (issue #52). Returns true if handled; false falls through to the existing
// top-k dispatch untouched. Kill switch: TOP_K_HIST11=0.
bool ggml_cuda_top_k_hist11_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst);
