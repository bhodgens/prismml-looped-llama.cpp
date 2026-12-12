#!/usr/bin/env bash
# kvq issue #61 deliverable 2a: fair K2V1 128K cells on the Mac (plan/sealkv).
#
# F1 = full sim (pass-1 exact capture + offline fit + pass-2 rewrite), fair
#      base K2V1 (v-writeback ON), --savecap freezes the capture so every
#      future 128K shaping cell replays for free.
# F2 = pass-2 replay of the best fair shaping config over the F1 capture
#      (sink-exact 128 + BMS16 K-only + window 256), same f16 pass-1 reference.
#
# Protocol frozen per #61: seed 42 (in-source), 131072 random positions,
# chunk 8192, bits K2/V1. Vacuity gates run inside the harness.
#
# usage: scripts/kvq-fair128k.sh <build-dir> <model.gguf> <out-dir>
# env:   KVQ_CTX (131072), KVQ_THREADS (12), KVQ_CHUNK (8192)
#
# exit 0 = both cells recorded; 2 = infra/gate failure (STATUS marker has rc).

set -uo pipefail

BUILD=${1:?build dir}; MODEL=${2:?model gguf}; OUT=${3:?out dir}
BIN="$BUILD/bin/test-kvq-fidelity"
[[ -x "$BIN" ]] || { echo "missing $BIN" >&2; exit 2; }
[[ -f "$MODEL" ]] || { echo "missing $MODEL" >&2; exit 2; }
mkdir -p "$OUT"

CTX=${KVQ_CTX:-131072}
TH=${KVQ_THREADS:-12}
CHUNK=${KVQ_CHUNK:-8192}
CAP="$OUT/cap128k.bin"
BASE="--chunk $CHUNK --bits-k 2 --bits-v 1 --threads $TH --random-tokens $CTX --max-positions $CTX --ctx $CTX"
ST="$OUT/STATUS128K"
mark(){ echo "$1 $(date)" >> "$ST"; }

mark "F1_START"
"$BIN" --sim --model "$MODEL" --out "$OUT/F1_base_v1.ndjson" \
    --savecap "$CAP" $BASE --sinks 4 --v-writeback 1 \
    > "$OUT/F1_base_v1.run.log" 2>&1
rc=$?; mark "F1_DONE rc=$rc"
(( rc == 0 )) || exit 2
[[ -f "$CAP" ]] || { mark "F1_SAVECAP_MISSING"; exit 2; }

P1="$OUT/F1_base_v1.ndjson.pass1"
"$BIN" --compare "$P1" "$OUT/F1_base_v1.ndjson" > "$OUT/F1_base_v1-compare.txt" 2>&1

mark "F2_START"
"$BIN" --sim --model "$MODEL" --loadcap "$CAP" --pass1 "$P1" \
    --out "$OUT/F2_fair_shaping.ndjson" $BASE \
    --sinks 128 --sink-exact --bms 16 --bms-v 0 --window 256 --v-writeback 1 \
    > "$OUT/F2_fair_shaping.run.log" 2>&1
rc=$?; mark "F2_DONE rc=$rc"
(( rc == 0 )) || exit 2
"$BIN" --compare "$P1" "$OUT/F2_fair_shaping.ndjson" > "$OUT/F2_fair_shaping-compare.txt" 2>&1

# collect gate evidence: activation + differing-dump lines + compare tables
grep -E "config:|offline fit:|loadcap fit:|activation|differing-dump" \
    "$OUT/F1_base_v1.run.log" "$OUT/F2_fair_shaping.run.log" > "$OUT/gates.txt"
echo "== F1 compare ==" >> "$OUT/gates.txt"
cat "$OUT/F1_base_v1-compare.txt" >> "$OUT/gates.txt"
echo "== F2 compare ==" >> "$OUT/gates.txt"
cat "$OUT/F2_fair_shaping-compare.txt" >> "$OUT/gates.txt"
mark "ALL_DONE"
exit 0
