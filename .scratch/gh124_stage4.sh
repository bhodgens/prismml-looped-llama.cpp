#!/bin/bash
# gh124 stage4: ship common-reduce.cuh (from upstream 1f073164f9's parent, which the cherry-picked
# mmvf.cu expects via warp_reduce_sum<width, only_lane0_is_used>), include it from common.cuh,
# then build. Idempotent: skips if the file already exists.
set -x
cd ~/git/gh124-async
if [ ! -f ggml/src/ggml-cuda/common-reduce.cuh ]; then
  echo REDUCE_FILE_MISSING; exit 1
fi
if ! grep -q 'common-reduce.cuh' ggml/src/ggml-cuda/common.cuh; then
  echo INCLUDE_MISSING; exit 1
fi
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
