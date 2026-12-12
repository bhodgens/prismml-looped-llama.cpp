#!/usr/bin/env bash
# issue #68 phase 4 T2: G3-class residuals + anchor-table reuse (--resid-tab).
# G3 = anchor K2V1 + 1b/1b thin deltas, sinks 4, no shaping (phase-3 floor cell,
# 128K: 0.9741 / 3396 flips / 1.461 avg b/v). Reuse variants should drop avg b/v
# toward ~1.03-1.4 (tab1 refit rows charge) / lower (tab2 strict, anchor widths).
# usage: kv68-p4-tab.sh <cell-id> <depth: 32k|128k> <tab: 1|2> [extra flags...]
set -uo pipefail
WT=/Users/caimlas/git/prismml-looped-llama.cpp/.hermes/worktrees/sealkv
OUT=/private/tmp/loopres-p4
BIN="$WT/build/bin/test-kvq-fidelity"
MODEL=/Volumes/LLMs/prism-ml/looped-omega0-socrates.gguf
CELL=${1:?cell id}; DEPTH=${2:?32k|128k}; TAB=${3:?1|2}; shift 3
ST="$OUT/STATUS"
mkdir -p "$OUT"
if [[ "$DEPTH" == 128k ]]; then
    CAP=/private/tmp/sealkv128k/cap128k.bin
    P1=/private/tmp/sealkv128k/F1_base_v1.ndjson.pass1
    BASE="--chunk 8192 --sinks 4 --v-writeback 1 --threads 12 --random-tokens 131072 --max-positions 131072 --ctx 131072"
else
    CAP=/private/tmp/sealkv-cells/cap32k.bin
    P1=/private/tmp/sealkv-cells/base-v0.ndjson.pass1
    BASE="--chunk 8192 --sinks 4 --v-writeback 1 --threads 8 --random-tokens 32768 --max-positions 32768 --ctx 32768"
fi
mark(){ echo "$1 $CELL $(date)" >> "$ST"; }
mark START
nice -n 10 "$BIN" --sim --model "$MODEL" --loadcap "$CAP" --pass1 "$P1" \
    --out "$OUT/$CELL.ndjson" --bits-k 2 --bits-v 1 $BASE \
    --resid-k 1 --resid-v 1 --resid-tab "$TAB" "$@" \
    > "$OUT/$CELL.run.log" 2>&1
rc=$?; mark "DONE rc=$rc"
if (( rc == 0 )); then
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-1.txt" 2>&1
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-2.txt" 2>&1
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-3.txt" 2>&1
    mark COMPARE_DONE
fi
exit $rc
