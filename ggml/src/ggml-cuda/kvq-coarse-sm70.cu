// kvq sm_70 (Volta) fallback seam (plans/kvq leaf 02a stub, implemented by leaf 02b)
//
// 02a ports the vendor kernels which need cp.async + mma.sync m16n8k16 (sm_80+);
// the V100 (sm_70) has neither, so ggml_cuda_op_kvq_attn hands unsupported cc's
// here. supports_op declines sm < 800 via kvq_attn_supported_cc, so this stub is
// only reachable if a graph forces the node; 02b replaces the body with the SIMT
// coarse/precise kernels and flips the kvq_attn_supported_cc sm_70 branch.

#include "kvq-attn-launch.cuh" // kvq_args + the launch seam, for the 02b kernels

void ggml_cuda_op_kvq_attn_sm70(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("kvq_attn on sm_70 needs the SIMT kernels (plans/kvq leaf 02b); "
               "the device capability gate should have declined this node");
}
