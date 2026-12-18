// kvq two-tier attention, CUDA entry points + capability gate (plans/kvq leaf 02a)
//
// kvq design/impl excerpts (c) JetBrains s.r.o. / llama.cpp contributors, MIT
//
// Kept header-light on purpose: ggml-cuda.cu includes this for the dispatch +
// supports_op wiring only. The kernel/launcher seam that leaf 02b consumes
// (kvq_args, kvq_src, the arch-neutral kernels, the launch helpers) lives in
// kvq-attn-launch.cuh - include that from the .cu files that need it.

#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common.cuh"

// the C6 per-cc capability seam (plans/kvq leaf 02a): the ONE table entry for a cc family.
// Ampere and newer: the cp.async + mma path of kvq-attn.cu (02a). Volta (sm_70): the SIMT path of
// kvq-coarse-sm70.cu - flip the sm_70 branch when 02b lands green, never before (a true marker with
// an aborting kernel offloads kvq to the CPU reference = the posmask C3b silent-wrong-answer class).
// HIP (leaf 06): the mma path stays NVIDIA-only (its bodies are PTX asm: mma.sync/ldmatrix/cp.async);
// the HIP arm of the op gate is the SIMT fallback seam (kvq_attn_simt_ready_cc in kvq-coarse-sm70.cu),
// default-off until the F9 cells go green per gfx target on borg (C3b decline doctrine).

// the HIP analog of ampere_mma_available (CA-8 gap 2): mirrors the AMD_WMMA_AVAILABLE gating of
// common.cuh:310 (RDNA3 covers gfx110x + the gfx115x APUs incl. borg's gfx1151, RDNA4 covers gfx120x).
// NOT wired into kvq_attn_supported_cc: the WMMA fragment maps the three kernels would need are the
// R1 TODO (hand-derived per-arch register maps, hip-feasibility.md sections 1/3) - until they land
// and validate, the only HIP-executable path is the SIMT fallback.
[[maybe_unused]] static bool kvq_attn_amd_wmma_available_cc(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

// issue #67 round 3: the WMMA resident-tile scan (kvq-attn-wmma.cu). HIP + gfx12 only:
// the tile builtin is __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 (RDNA4, CA-12: the
// RDNA3 builtin fails to compile for gfx1201, ifdef pairs are load-bearing). The gate
// stays false until the tile kernel passes its nmse cells per gfx target (C3b doctrine).
[[maybe_unused]] static bool kvq_attn_tile_wmma_ready_cc(const int cc) {
#if defined(GGML_USE_HIP) && defined(KVQ_HIP_F16_TILES_PROVEN)
    return GGML_CUDA_CC_IS_RDNA4(cc);
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

// the cc arm of the op gate, split out of ggml_cuda_kvq_attn_supported (CA-29 item 2): what the
// device architecture allows, independent of the tensor shapes (kvq_attn_shape_ok).
static bool kvq_attn_supported_cc(const int cc) {
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        return false; // leaf 06: the mma kernels decline; HIP executes through the SIMT seam gate
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return false; // MUSA: leaf 07
    }
    const int arch = ggml_cuda_highest_compiled_arch(cc);
    if (arch >= GGML_CUDA_CC_AMPERE) {
        return ampere_mma_available(cc); // sm_80+: the 02a kernels
    }
    return false; // sm_70: the 02b SIMT path, gated separately (kvq_attn_simt_ready_cc) - CA-27(c)
}

// the shape arm of the op gate (CA-29 item 2): the tensor constraints both paths share - the mma
// kernels and the SIMT kernels decode/stage the same layouts, so the gates are identical. Defined
// in kvq-attn.cu; the sm_70 gate (kvq-coarse-sm70.cu) calls this instead of mirroring it.
bool kvq_attn_shape_ok(const ggml_tensor * op);

void ggml_cuda_op_kvq_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_kvq_attn_supported(int device, const ggml_tensor * op);

// the sm_70 execution seam, implemented by leaf 02b in kvq-coarse-sm70.cu. Only reached on a device
// whose cc is not in the supported table above (the supports_op gate declines it first); until 02b
// lands the stub aborts with a clear message instead of failing silently.
void ggml_cuda_op_kvq_attn_sm70(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the sm_70 arms of the op gate and the device marker, implemented in kvq-coarse-sm70.cu
// (CA-29 item 1: hoisted here from ggml-cuda.cu, beside the seam decl above).
bool ggml_cuda_kvq_attn_supported_sm70(int device, const ggml_tensor * op);
bool ggml_cuda_kvq_attn_sm70_ready(int device);

// issue #67 round 3: the HIP WMMA resident-tile scan seam, implemented in kvq-attn-wmma.cu.
// One flag drives both the op gate and the launcher policy selection: a tile-ready device
// with the flag and tiles attached runs the WMMA resident scan, everything else stays on
// the proven path of its own cc arm.
extern bool ggml_cuda_kvq_tile_wmma_enabled();
