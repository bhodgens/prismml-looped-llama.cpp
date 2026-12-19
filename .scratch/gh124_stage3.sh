#!/bin/bash
# gh124 stage3: apply the sm_70 T_y build fix to the exclusive clone, then build
set -x
cd ~/git/gh124-async
# fix is staged as a unified diff from the Mac repo
if [ -f ~/git/kvq-eval/jobs/gh124-mmvf-fix.patch ]; then
  if grep -q "std::is_same_v<T_y, float>" ggml/src/ggml-cuda/mmvf.cu; then
    git apply --check ~/git/kvq-eval/jobs/gh124-mmvf-fix.patch || { echo PATCH_CHECK_FAILED; exit 1; }
    git apply ~/git/kvq-eval/jobs/gh124-mmvf-fix.patch || { echo PATCH_APPLY_FAILED; exit 1; }
    echo PATCH_APPLIED
  else
    echo PATCH_ALREADY_PRESENT
  fi
  if grep -n "std::is_same_v<T_y" ggml/src/ggml-cuda/mmvf.cu; then echo PATCH_DID_NOT_CLEAR_TY; exit 1; fi
fi
git log --oneline -1
rm -rf build-cuda
mkdir -p build-cuda && cd build-cuda
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_CURL=OFF > /tmp/gh124-cmake.log 2>&1
RC=$?
if [ $RC -ne 0 ]; then tail -20 /tmp/gh124-cmake.log; echo "CONFIGURE_FAILED rc=$RC"; exit 1; fi
cmake --build . --config Release -j8 --target llama-cli llama-tokenize > /tmp/gh124-build.log 2>&1
RC=$?
if [ $RC -ne 0 ]; then grep -B5 -A10 -i "error" /tmp/gh124-build.log | head -60; echo "BUILD_FAILED rc=$RC"; exit 1; fi
./bin/llama-cli --version
echo "BUILD_OK"
df -h /home | tail -1
