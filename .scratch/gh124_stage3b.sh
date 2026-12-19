#!/bin/bash
# gh124 stage3b (LOCAL staging helper run via ssh): copy common-reduce.cuh into the clone and
# add the include to common.cuh. Idempotent.
set -x
cd ~/git/gh124-async
if [ ! -f ggml/src/ggml-cuda/common-reduce.cuh ]; then
  echo REDUCE_FILE_MISSING; exit 1
fi
if ! grep -q 'common-reduce.cuh' ggml/src/ggml-cuda/common.cuh; then
  sed -i 's|#include "vendors/cuda.h"|#include "vendors/cuda.h"\n#include "common-reduce.cuh"|' ggml/src/ggml-cuda/common.cuh
fi
grep -n 'common-reduce.cuh' ggml/src/ggml-cuda/common.cuh
echo STAGED_OK
