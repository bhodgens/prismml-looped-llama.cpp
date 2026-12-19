#!/bin/bash
# gh124 ab2: rerun after host reboot - both arms fresh, 4 reps interleaved, more guard lines.
# Drops the noisy kvq-dbg spam only from the console view (kept in raw log).
set -x
cd /tmp/gh124
BIN=~/git/gh124-async/build-cuda/bin/llama-cli
MODEL=~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
FILLER=/tmp/gh124/filler.txt
NTHREADS=$(nproc)
mkdir -p /tmp/gh124/ab2

run_arm () {
  local arm=$1
  local rep=$2
  local log=/tmp/gh124/ab2/${arm}-rep${rep}.log
  if [ "$arm" = "async" ]; then
    LLAMA_KVQ_ASYNC_PUBLISH=1 CUDA_VISIBLE_DEVICES=0 $BIN \
      -m $MODEL -f $FILLER --kvq --kvq-tier 2 -c 32768 -n 64 -t $NTHREADS -fa on \
      --temp 0 -lv 4 --no-warmup > $log 2>&1
  else
    CUDA_VISIBLE_DEVICES=0 $BIN \
      -m $MODEL -f $FILLER --kvq --kvq-tier 2 -c 32768 -n 64 -t $NTHREADS -fa on \
      --temp 0 -lv 4 --no-warmup > $log 2>&1
  fi
  local rc=$?
  echo "ARM=$arm REP=$rep rc=$rc"
  grep -c "kvq: store enabled" $log
  grep "published" $log | head -2
  grep "chunks_fit" $log
  grep "prompt eval time\|eval time =\|total time" $log | head -3
}

for rep in 1 2 3; do
  run_arm sync  $rep
  run_arm async $rep
done
echo AB2_DONE
