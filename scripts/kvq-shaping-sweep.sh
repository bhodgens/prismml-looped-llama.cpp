#!/usr/bin/env bash
# kvq issue #27 codec-shaping A/B sweep (plans/sealkv, leaf 00).
#
# Roundtrip level first (cheap, replay over a frozen capture), then the
# whole-model cells (pass-2 only, same capture, same reference dump).
# Vacuity discipline: every cell passes the harness gates; a KLD delta <1e-4
# with unchanged flip anatomy is noise, the compare output is kept per cell.
#
# usage: scripts/kvq-shaping-sweep.sh <build-dir> <model.gguf> <cap.bin> <pass1.ndjson> <out-dir>
# env:   KVQ_THREADS (8), KVQ_CHUNK (8192), KVQ_CTX (32768)
#
# exit 0 = cells recorded; 2 = infra/gate failure.

set -uo pipefail

BUILD=${1:?build dir}; MODEL=${2:?model gguf}; CAP=${3:?capture bin}; PASS1=${4:?pass1 ndjson}; OUT=${5:?out dir}
BIN="$BUILD/bin/test-kvq-fidelity"
[[ -x "$BIN" ]] || { echo "missing $BIN" >&2; exit 2; }
[[ -f "$CAP" && -f "$PASS1" ]] || { echo "missing $CAP or $PASS1" >&2; exit 2; }
mkdir -p "$OUT"

TH=${KVQ_THREADS:-8}
CHUNK=${KVQ_CHUNK:-8192}
CTX=${KVQ_CTX:-32768}
BASE="--chunk $CHUNK --bits-k 2 --bits-v 1 --threads $TH --random-tokens $CTX --max-positions $CTX --ctx $CTX"

# name + extra flags per cell. A: C5b protocol (legacy K-only writeback).
# B: +BMS. C: +BMS + sink-exact(128) + window(256). D: C + RHT.
CELLS=(
    "A_base_k2v1|--sinks 4 --v-writeback 0"
    "A1_base_v1|--sinks 4"
    "B_bms|--sinks 4 --bms 16"
    "C_bms_sink_window|--sinks 128 --sink-exact --bms 16 --window 256"
    "D_bms_sink_window_rht|--sinks 128 --sink-exact --bms 16 --window 256 --rht"
    "E_full_legacy|--sinks 128 --sink-exact --bms 16 --bms-v 0 --window 256 --rht --v-writeback 0"
)

SUM="$OUT/shaping-sweep.summary.txt"
: > "$SUM"

echo "== roundtrip replay (frozen capture, no model) ==" | tee -a "$SUM"
for cell in "${CELLS[@]}"; do
    name=${cell%%|*}; flags=${cell#*|}
    echo "-- replay $name ($flags)" | tee -a "$SUM"
    "$BIN" --replay --loadcap "$CAP" $BASE $flags 2>&1 | \
        grep -E "replay:|bits-account|activation" | tee -a "$SUM"
    rc=${PIPESTATUS[0]}
    (( rc == 0 )) || { echo "replay $name failed rc=$rc" >&2; exit 2; }
done

echo "== whole-model cells (pass-2 over the frozen capture) ==" | tee -a "$SUM"
for cell in "${CELLS[@]}"; do
    name=${cell%%|*}; flags=${cell#*|}
    echo "-- cell $name ($flags)" | tee -a "$SUM"
    "$BIN" --sim --model "$MODEL" --loadcap "$CAP" --pass1 "$PASS1" \
        --out "$OUT/$name.ndjson" $BASE $flags > "$OUT/$name.run.log" 2>&1
    rc=$?
    (( rc == 0 )) || { echo "cell $name failed rc=$rc (see $OUT/$name.run.log)" >&2; exit 2; }
    grep -E "config:|offline fit:|loadcap fit:|activation|differing-dump" "$OUT/$name.run.log" | tee -a "$SUM"
    "$BIN" --compare "$PASS1" "$OUT/$name.ndjson" | tee -a "$SUM"
    echo "--" | tee -a "$SUM"
done

echo "shaping sweep cells recorded in $OUT" | tee -a "$SUM"
exit 0
