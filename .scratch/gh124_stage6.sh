#!/bin/bash
# gh124 stage6: correct the include placement - the fork's common.cuh defines WARP_SIZE etc AFTER
# line 42, so move both reduce includes to the END of common.cuh (after all defines/guards).
# Also drop the duplicate warp_reduce_sum half2/all/any/up/max definitions conflict by placing
# the upstream file after them (upstream versions win - the fork's versions are unused downstream
# only if signatures differ; upstream has the 2-arg template the mmvf.cu cherry-pick needs).
set -x
cd ~/git/gh124-async
if [ ! -f ggml/src/ggml-cuda/common-reduce.cuh ]; then echo REDUCE_FILE_MISSING; exit 1; fi
# remove the earlier include lines (42-43) then append at EOF
sed -i '/#include "common-reduce-shim.cuh"/d; /#include "common-reduce.cuh"/d' ggml/src/ggml-cuda/common.cuh
printf '#include "common-reduce-shim.cuh"\n#include "common-reduce.cuh"\n' >> ggml/src/ggml-cuda/common.cuh
tail -3 ggml/src/ggml-cuda/common.cuh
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
