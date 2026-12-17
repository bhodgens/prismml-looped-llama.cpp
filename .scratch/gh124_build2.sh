#!/bin/bash
# gh124 build2: fresh CUDA build at sm_70, honest rc gates (build log kept, tail on fail)
set -x
cd ~/git/gh124-async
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
