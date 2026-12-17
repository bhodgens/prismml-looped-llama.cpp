#!/bin/bash
# gh124 stage8: reset the clone's mmvf.cu to clean, apply the combined patch
# (T_y gate fix + warp_reduce_sum_flag rename), refresh the 2-arg shim, rebuild.
set -x
cd ~/git/gh124-async
git checkout -- ggml/src/ggml-cuda/mmvf.cu
git apply --check ~/git/kvq-eval/jobs/gh124-mmvf-fix.patch || { echo PATCH_CHECK_FAILED; exit 1; }
git apply ~/git/kvq-eval/jobs/gh124-mmvf-fix.patch || { echo PATCH_APPLY_FAILED; exit 1; }
if ! grep -q 'warp_reduce_sum_flag' ggml/src/ggml-cuda/mmvf.cu; then echo FLAG_MISSING; exit 1; fi
if grep -q 'std::is_same_v<T_y, float>' ggml/src/ggml-cuda/mmvf.cu; then echo TY_STILL_PRESENT; exit 1; fi
# common.cuh must include ONLY the 2-arg shim at EOF (no common-reduce.cuh)
sed -i '/#include "common-reduce-shim.cuh"/d; /#include "common-reduce.cuh"/d' ggml/src/ggml-cuda/common.cuh
grep -c 'common-reduce-2arg.cuh' ggml/src/ggml-cuda/common.cuh
if ! grep -q 'common-reduce-2arg.cuh' ggml/src/ggml-cuda/common.cuh; then
  printf '#include "common-reduce-2arg.cuh"\n' >> ggml/src/ggml-cuda/common.cuh
fi
tail -1 ggml/src/ggml-cuda/common.cuh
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
