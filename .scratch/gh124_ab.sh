#!/bin/bash
# gh124 A/B: paired interleaved sync vs LLAMA_KVQ_ASYNC_PUBLISH=1 on packed tier-2, V100
# 23771-tok filler at -c 32768 crosses 2 publish boundaries (8192-row chunks).
# Each rep: sync arm then async arm (interleaved), 3 reps. Activation-proof gated.
set -x
cd /tmp/gh124
BIN=~/git/gh124-async/build-cuda/bin/llama-cli
MODEL=~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
FILLER=/tmp/gh124/filler.txt
NTHREADS=$(nproc)

run_arm () {
  local arm=$1
  local rep=$2
  local log=/tmp/gh124/${arm}-rep${rep}.log
  if [ "$arm" = "async" ]; then
    LLAMA_KVQ_ASYNC_PUBLISH=1 CUDA_VISIBLE_DEVICES=0 $BIN \
      -m $MODEL -f $FILLER --kvq --kvq-tier 2 -c 32768 -n 64 -t $NTHREADS -fa on \
      --temp 0 -lv 4 --no-warmup 2>&1 | grep -viE "draining|sampler" > $log
  else
    CUDA_VISIBLE_DEVICES=0 $BIN \
      -m $MODEL -f $FILLER --kvq --kvq-tier 2 -c 32768 -n 64 -t $NTHREADS -fa on \
      --temp 0 -lv 4 --no-warmup 2>&1 | grep -viE "draining|sampler" > $log
  fi
  echo "ARM=$arm REP=$rep rc=${PIPESTATUS[0]} log=$log"
  # activation proof
  grep -c "kvq: store enabled" $log || echo "NO_STORE_ENABLED"
  grep "published" $log || echo "NO_PUBLISH_LINE"
  grep "task.n_tokens\|n_tokens = " $log | head -2
  grep -E "tg|tokens/s|eval time" $log | head -3
}

for rep in 1 2 3; do
  run_arm sync  $rep
  run_arm async $rep
done
echo AB_DONE
ls -la /tmp/gh124/*.log
