#!/usr/bin/env bash
# issue #68 phase 4: G4b = G4 config + bms16 K-only (T1 bms-basis residuals).
# Same protocol as kv68-resid-p3.sh, with the phase-4 gate open: --bms now composes
# with --resid (shared anchor offsets cancel in the delta; anchor side pays once).
# F2's bms cell is K-only (--bms-v 0), so G4b uses --bms-v 0 to match it.
# usage: kv68-p4-g4b.sh <cell-id> <depth: 32k|128k> <extra flags...>
set -uo pipefail
WT=/Users/caimlas/git/prismml-looped-llama.cpp/.hermes/worktrees/sealkv
OUT=/private/tmp/loopres-p4
BIN="$WT/build/bin/test-kvq-fidelity"
MODEL=/Volumes/LLMs/prism-ml/looped-omega0-socrates.gguf
CELL=${1:?cell id}; DEPTH=${2:?32k|128k}; shift 2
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
    --resid-k 1 --resid-v 2 --sinks 128 --sink-exact --window 256 \
    --bms 16 --bms-v 0 "$@" \
    > "$OUT/$CELL.run.log" 2>&1
rc=$?; mark "DONE rc=$rc"
if (( rc == 0 )); then
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-1.txt" 2>&1
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-2.txt" 2>&1
    "$BIN" --compare "$P1" "$OUT/$CELL.ndjson" > "$OUT/$CELL-compare-3.txt" 2>&1
    mark COMPARE_DONE
fi
exit $rc
