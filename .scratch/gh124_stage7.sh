#!/bin/bash
# gh124 stage7: drop the full upstream common-reduce.cuh (conflicts with the fork's own reduce
# helpers), keep only the 2-arg warp_reduce_sum shim appended at EOF of common.cuh, rebuild.
set -x
cd ~/git/gh124-async
# remove the EOF includes added by stage6
sed -i '/#include "common-reduce-shim.cuh"/d; /#include "common-reduce.cuh"/d' ggml/src/ggml-cuda/common.cuh
# append the 2-arg-only shim at EOF (needs WARP_SIZE etc, defined above it)
printf '#include "common-reduce-2arg.cuh"\n' >> ggml/src/ggml-cuda/common.cuh
tail -2 ggml/src/ggml-cuda/common.cuh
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
