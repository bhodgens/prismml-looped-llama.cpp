#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// raw-pointer entry shared with the kvq score-topk path (plans/kvq leaf 02a): the same
// kernels as the op, deterministic (no CUB: DeviceTopK does not guarantee output order)
void ggml_cuda_top_k_f32(ggml_cuda_pool & pool, const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream);
