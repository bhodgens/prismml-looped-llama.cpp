#!/bin/bash
# gh111/gh113 FINAL verify at pinned tip e764d4875b, private build dir, guarded.
# Cell A: async-default (LLAMA_KVQ_SYNC_PUBLISH unset) - the new default handoff
# Cell B: LLAMA_KVQ_SYNC_PUBLISH=1 - explicit sync (old inline fit)
# Cells were previously (jobd 582) run at the same tip family with
# LLAMA_KVQ_ASYNC_PUBLISH=1 / =0 - those envs are no-ops on this tree (knob
# renamed); jobd 582 A/B therefore both measured async-default and C (=0) too.
set -x
HOST=$(hostname -s)
[ "$HOST" = "socrates" ] || { echo WRONG_HOST_ABORT; exit 42; }

REPO=/home/caimlas/lcb-gh/loopres/repo
BUILD=$REPO/build-gh111
cd $REPO || exit 43
git fetch origin plan/loopres || exit 44
PIN=e764d4875bc6b499f4e7f0c505e24bd1e19f66c1
git checkout -B plan/loopres origin/plan/loopres || exit 45
HEADSHA=$(git rev-parse HEAD)
echo "CELL_SHA=$HEADSHA"
[ "$HEADSHA" = "$PIN" ] || [ "${HEADSHA:0:10}" = "${PIN:0:10}" ] || echo "SHA_MOVED_TIP_IS=$HEADSHA"

cmake -B $BUILD -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF >/dev/null || exit 46
cmake --build $BUILD --target llama-cli -j"$(nproc)" || exit 47
BIN=$BUILD/bin/llama-cli
strings $BIN | grep -q "kvq: published" || { echo MARKER_MISSING; exit 48; }
ls -la $BIN

MODEL=/home/caimlas/models/bonsai-looped-f32-mtpfixed.gguf
PROMPT=/home/caimlas/lcb-gh/prompt28k.txt
NT=$(nproc)
OUT=/tmp/gh111-final
mkdir -p $OUT

run_cell () {
  local name=$1; shift
  local envs="$*"
  local log=$OUT/$name.log
  echo "CELL_${name}_START $(date -u +%FT%TZ)"
  ( export CUDA_VISIBLE_DEVICES=0; $envs timeout 3000 \
      $BIN -m $MODEL -sm none -ngl 999 -fa on -c 32768 -n 64 --temp 0 \
      -f $PROMPT --kvq --kvq-loopres 1,2 -t $NT -lv 4 --no-warmup </dev/null > $log 2>&1 ) &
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

run_cell A-asyncdefault "env"
run_cell B-syncexplicit "env LLAMA_KVQ_SYNC_PUBLISH=1"

for f in $OUT/*.log; do
  echo "===== $f ====="
  grep -E "prompt eval time|eval time =|total time" $f | tail -3
  grep -E "kvq: published|chunks_fit|reserve failed|graphs reused" $f | head -6
done
echo GH111_FINAL_DONE
