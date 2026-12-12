#!/usr/bin/env bash
# issue #68 phase 2: residual KV coding cells at 32K whole-model sim (plan/sealkv).
# Frozen capture protocol: reuse /private/tmp/sealkv-cells/cap32k.bin (24 slots x
# 4 heads x 32768 pos, seed 42) + its pass-1 reference dump base-v0.ndjson.pass1.
# Each cell = offline fit over the capture + pass-2 replay (A1 pattern).
# usage: kv68-resid-p2.sh <cell-id> <extra flags...>
set -uo pipefail
WT=/Users/caimlas/git/prismml-looped-llama.cpp/.hermes/worktrees/sealkv
OUT=/private/tmp/loopres-p2
BIN="$WT/build/bin/test-kvq-fidelity"
MODEL=/Volumes/LLMs/prism-ml/looped-omega0-socrates.gguf
CAP=/private/tmp/sealkv-cells/cap32k.bin
P1=/private/tmp/sealkv-cells/base-v0.ndjson.pass1
CELL=${1:?cell id}; shift
ST="$OUT/STATUS"
BASE="--chunk 8192 --sinks 4 --v-writeback 1 --threads 8 --random-tokens 32768 --max-positions 32768 --ctx 32768"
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
