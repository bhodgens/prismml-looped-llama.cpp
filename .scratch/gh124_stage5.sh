#!/bin/bash
# gh124 stage5: adjust the include order (shim before common-reduce.cuh) and rebuild.
# common-reduce.cuh needs: ggml_cuda_thread_mask_t + GGML_CUDA_FULL_THREAD_MASK (shim),
# WARP_SIZE, ggml_cuda_get_physical_warp_size, NO_DEVICE_CODE, __shfl_* (all in common.cuh).
set -x
cd ~/git/gh124-async
if [ ! -f ggml/src/ggml-cuda/common-reduce.cuh ]; then echo REDUCE_FILE_MISSING; exit 1; fi
if [ ! -f ggml/src/ggml-cuda/common-reduce-shim.cuh ]; then echo SHIM_MISSING; exit 1; fi
if ! grep -q 'common-reduce-shim.cuh' ggml/src/ggml-cuda/common.cuh; then
  sed -i 's|#include "common-reduce.cuh"|#include "common-reduce-shim.cuh"\n#include "common-reduce.cuh"|' ggml/src/ggml-cuda/common.cuh
fi
grep -n 'common-reduce' ggml/src/ggml-cuda/common.cuh
git log --oneline -1
cd build-cuda
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_CURL=OFF > /tmp/gh124-cmake.log 2>&1
RC=$?
if [ $RC -ne 0 ]; then tail -20 /tmp/gh124-cmake.log; echo "CONFIGURE_FAILED rc=$RC"; exit 1; fi
cmake --build . --config Release -j8 --target llama-cli llama-tokenize > /tmp/gh124-build.log 2>&1
RC=$?
if [ $RC -ne 0 ]; then grep -B5 -A10 -i "error" /tmp/gh124-build.log | head -60; echo "BUILD_FAILED rc=$RC"; exit 1; fi
./bin/llama-cli --version
echo "BUILD_OK"
df -h /home | tail -1
