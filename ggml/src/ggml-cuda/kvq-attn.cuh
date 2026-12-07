// kvq two-tier attention, CUDA entry points + capability gate (plans/kvq leaf 02a)
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
//
// Kept header-light on purpose: ggml-cuda.cu includes this for the dispatch +
// supports_op wiring only. The kernel/launcher seam that leaf 02b consumes
// (kvq_args, kvq_src, the arch-neutral kernels, the launch helpers) lives in
// kvq-attn-launch.cuh - include that from the .cu files that need it.

#pragma once

#include "common.cuh"

// the C6 per-cc capability seam (plans/kvq leaf 02a): the ONE table entry for a cc family.
// Ampere and newer: the cp.async + mma path of kvq-attn.cu (02a). Volta (sm_70): the SIMT path of
// kvq-coarse-sm70.cu - flip the sm_70 branch when 02b lands green, never before (a true marker with
// an aborting kernel offloads kvq to the CPU reference = the posmask C3b silent-wrong-answer class).
// HIP (borg) declines here until leaf 06 ports the kernels (amd_wmma_available path).
static bool kvq_attn_supported_cc(const int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false; // HIP/MUSA: leaves 06/07
    }
    const int arch = ggml_cuda_highest_compiled_arch(cc);
    if (arch >= GGML_CUDA_CC_AMPERE) {
        return ampere_mma_available(cc); // sm_80+: the 02a kernels
    }
    return false; // sm_70 and older: until 02b fills ggml_cuda_op_kvq_attn_sm70
}

void ggml_cuda_op_kvq_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_kvq_attn_supported(int device, const ggml_tensor * op);

// the sm_70 execution seam, implemented by leaf 02b in kvq-coarse-sm70.cu. Only reached on a device
// whose cc is not in the supported table above (the supports_op gate declines it first); until 02b
// lands the stub aborts with a clear message instead of failing silently.
void ggml_cuda_op_kvq_attn_sm70(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
