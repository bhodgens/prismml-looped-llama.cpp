#!/bin/bash
# gh111/gh113 re-verify on CURRENT plan/loopres tip (post smem+engagement+wedge fixes).
# Three cells at 32K, 28K prompt, kvq-loopres 1,2:
#   A: default (sync, async env unset)
#   B: LLAMA_KVQ_ASYNC_PUBLISH=1
#   C: LLAMA_KVQ_ASYNC_PUBLISH=0 (explicit sync)
# Each cell: hard timeout 3000s; watchdog captures nvidia-smi + last-30-lines at 2960s if still alive.
set -x
HOST=$(hostname -s)
[ "$HOST" = "socrates" ] || { echo WRONG_HOST_ABORT; exit 42; }

REPO=/home/caimlas/lcb-gh/loopres/repo
cd $REPO || exit 43
git fetch origin plan/loopres || exit 44
git checkout -B plan/loopres origin/plan/loopres || exit 45
echo "CELL_SHA=$(git rev-parse HEAD)"

cmake --build build-clean --target llama-cli -j"$(nproc)" || exit 46
BIN=$REPO/build-clean/bin/llama-cli
ls -la $BIN || exit 47

MODEL=/home/caimlas/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
PROMPT=/home/caimlas/lcb-gh/prompt28k.txt
NT=$(nproc)
OUT=/tmp/gh111-verify
mkdir -p $OUT

run_cell () {
  local name=$1; shift
  local envs="$*"
  local log=$OUT/$name.log
  echo "CELL_${name}_START $(date -u +%FT%TZ)"
  ( export CUDA_VISIBLE_DEVICES=0; $envs timeout 3000 \
      $BIN -m $MODEL -sm none -ngl 999 -fa on -c 32768 -n 64 --temp 0 \
      -f $PROMPT --kvq --kvq-loopres 1,2 -t $NT </dev/null > $log 2>&1 ) &
  local pid=$!
  local start=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    local now=$(date +%s)
    if [ $((now-start)) -ge 2960 ]; then
      echo "CELL_${name}_STILL_ALIVE_AT_2960S"
      nvidia-smi > $OUT/$name.nvidia-smi.txt 2>&1
      tail -30 $log > $OUT/$name.last30.txt
      break
    fi
  done
  wait $pid
  local rc=$?
  echo "CELL_${name}_RC=$rc ELAPSED=$(( $(date +%s) - start ))s"
  if [ $rc -eq 124 ]; then
    nvidia-smi > $OUT/$name.nvidia-smi-after.txt 2>&1
    tail -30 $log > $OUT/$name.last30.txt
  fi
}

run_cell A-sync "env"
run_cell B-async "env LLAMA_KVQ_ASYNC_PUBLISH=1"
run_cell C-syncoff "env LLAMA_KVQ_ASYNC_PUBLISH=0"

for f in $OUT/*.log; do
  echo "===== $f ====="
  grep -E "prompt eval time|eval time|total time" $f | head -4
  grep -E "published|chunks_fit" $f | head -6
  echo "-- tail --"
  tail -6 $f
done
ls -la $OUT
echo GH111_VERIFY_DONE
