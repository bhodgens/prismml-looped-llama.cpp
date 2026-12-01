#!/bin/bash
# Run the LCB v6 five-problem spot check at T=1,2,3 for one GGUF.
# usage: run_matrix.sh <model.gguf> <tag-prefix> [T list]
set -u
BIN=/Users/caimlas/git/prismml-llama.cpp/build-looped/bin/llama-server
MODEL="$1"
PREFIX="$2"
TS="${3:-1 2 3}"
PORT=18081
OUT=/Users/caimlas/wk/harness/out
LOGS=/Users/caimlas/wk/harness/logs
PY=/Users/caimlas/venvs/loopedqwen-mlx/bin/python
mkdir -p "$OUT" "$LOGS"

for T in $TS; do
  pkill -f "port $PORT" 2>/dev/null
  sleep 2
  LLAMA_LOOPED_PASSES=$T "$BIN" -m "$MODEL" -ngl 999 \
    --host 127.0.0.1 --port $PORT -c 16384 --temp 0 -v \
    --jinja --reasoning-format deepseek \
    > "$LOGS/server_${PREFIX}_T$T.log" 2>&1 &
  SRV=$!
  ok=0
  for i in $(seq 1 150); do
    sleep 2
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then ok=1; break; fi
    if ! kill -0 $SRV 2>/dev/null; then break; fi
  done
  if [ "$ok" != 1 ]; then
    echo "[$PREFIX T=$T] SERVER FAILED"; tail -15 "$LOGS/server_${PREFIX}_T$T.log"; kill $SRV 2>/dev/null; continue
  fi
  grep -m1 "looped graph passes" "$LOGS/server_${PREFIX}_T$T.log" || echo "(no pass line)"
  "$PY" /Users/caimlas/wk/harness/run_lcb5.py --base-url "http://127.0.0.1:$PORT/v1" \
    --tag "${PREFIX}_T$T" --out "$OUT/${PREFIX}_T$T.json" 2>&1
  kill $SRV 2>/dev/null
  wait $SRV 2>/dev/null
  sleep 3
done
echo "MATRIX $PREFIX DONE"
