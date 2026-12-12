#!/usr/bin/env bash
# issue #68 phase 3: 128K residual-replay cells on the frozen cap128k.bin (#61 fair-128K capture).
# Same protocol as kv68-resid-p2.sh, depth 131072: loadcap replay + pass-2 rewrite vs the
# exact F1 pass-1 reference dump, double compare. Base config = F1's (sinks 4, v-wb 1, no
# bms/rht - the harness bars them with resid coding).
# usage: kv68-resid-p3.sh <cell-id> <extra flags...>
set -uo pipefail
WT=/Users/caimlas/git/prismml-looped-llama.cpp/.hermes/worktrees/sealkv
OUT=/private/tmp/loopres-p3
BIN="$WT/build/bin/test-kvq-fidelity"
MODEL=/Volumes/LLMs/prism-ml/looped-omega0-socrates.gguf
CAP=/private/tmp/sealkv128k/cap128k.bin
P1=/private/tmp/sealkv128k/F1_base_v1.ndjson.pass1
CELL=${1:?cell id}; shift
ST="$OUT/STATUS"
mkdir -p "$OUT"
BASE="--chunk 8192 --sinks 4 --v-writeback 1 --threads 12 --random-tokens 131072 --max-positions 131072 --ctx 131072"
mark(){ echo "$1 $CELL $(date)" >> "$ST"; }
mark START
nice -n 10 "$BIN" --sim --model "$MODEL" --loadcap "$CAP" --pass1 "$P1" \
    --out "$OUT/$CELL.ndjson" --bits-k 2 --bits-v 1 $BASE "$@" \
    > "$OUT/$CELL.run.log" 2>&1
rc=$?; mark "DONE rc=$rc"
if (( rc == 0 )); then
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-1.txt" 2>&1
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-2.txt" 2>&1
    mark COMPARE_DONE
fi
exit $rc
