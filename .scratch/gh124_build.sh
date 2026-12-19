#!/bin/bash
# gh124 build: fresh CUDA build dir at sm_70 on socrates V100 host, tip 6f20a5451
set -x
cd ~/git/gh124-async
mkdir -p build-cuda && cd build-cuda
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_CURL=OFF 2>&1 | tail -3
RC=$?
if [ $RC -ne 0 ]; then echo "CONFIGURE_FAILED rc=$RC"; exit 1; fi
cmake --build . --config Release -j8 --target llama-cli llama-tokenize 2>&1 | tail -5
RC=$?
if [ $RC -ne 0 ]; then echo "BUILD_FAILED rc=$RC"; exit 1; fi
./bin/llama-cli --version
echo "BUILD_OK"
df -h /home | tail -1
