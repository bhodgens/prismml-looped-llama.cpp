#!/usr/bin/env bash
# gh90-verify.sh - same-seq prefix reuse gate verification on the V100 (socrates).
#
# Arms (ship flags copied from sharedprefix-phase0.sh boot_server; T via LLAMA_LOOPED_PASSES):
#   base2     bypass OFF, T=2 : reproduce #90 (C2 re-send -> forcing full prompt re-processing)
#                             + control: C6 append-continuation (gate should already pass), C2 IL
#   bypass2   bypass ON,  T=2 : the issue's proposed attn-only gate; expected outcome per static
#                             analysis is GGML_ABORT on the C2 cut (state rewind depth 33 > ring 2)
#                             or, if it survives, byte-identity vs base2 + IL contamination gate
#   base1 / bypass1           : same pair at T=1
# Per-request output sha comparison base vs bypass is the contamination gate (temp 0, seed 42).
# Never kills a foreign llama-server; waits the board.

set -uo pipefail

BUILD=${G9_BUILD:-$HOME/git/reprime/build-reprime}
MODEL=${G9_MODEL:-$HOME/models/looped-omega0-vendorhead.gguf}
OUT=${G9_OUT:-$HOME/llm-benchmarks/results/gh90-1211}
PORT=${G9_PORT:-45711}
CTX=${G9_CTX:-32768}
SERVER_BIN="$BUILD/bin/llama-server"
LCB=${G9_LCB:-$HOME/ws32-prompts/lcb_msgs.json}
PREFIX=${G9_PREFIX:-$HOME/llm-benchmarks/results/sharedprefix-1211c/prefix1_16000.txt}

# CUDA device resolution. The 2026-12 socrates reboot moved ordinals: GPU 0 is
# now an RTX 3090 and the V100 sits at GPU 1, so a blind CUDA_VISIBLE_DEVICES=0
# silently lands on the wrong card. SOCRATES_GPU=<ordinal|UUID> wins; else one
# cached nvidia-smi probe must find a Tesla V100, else hard fail.
if [[ -z "${SOCRATES_GPU:-}" ]]; then
    _SMI=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null) ||
        { echo "gh90-verify: SOCRATES_GPU unset and nvidia-smi unavailable; cannot locate the V100" >&2; exit 2; }
    SOCRATES_GPU=$(printf '%s\n' "$_SMI" | awk -F', ' 'tolower($2) ~ /v100/ {print $1; exit}')
    [[ -n "$SOCRATES_GPU" ]] || {
        echo "gh90-verify: no Tesla V100 found by nvidia-smi (found: $_SMI); set SOCRATES_GPU=<ordinal|UUID>" >&2
        exit 2
    }
fi
export SOCRATES_GPU

mkdir -p "$OUT/slots"
: > "$OUT/results.tsv"
note() { echo "gh90 $(date -u +%T): $*" >&2; }

kill_own() {
    [[ -f "$OUT/server.pid" ]] || return 0
    local p; p=$(cat "$OUT/server.pid")
    kill "$p" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
    kill -9 "$p" 2>/dev/null || true
    rm -f "$OUT/server.pid"
}

foreign() {
    local n=0 p
    for p in $(pgrep -x llama-server 2>/dev/null); do
        tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qF "$SERVER_BIN" || n=$((n+1))
    done
    echo $n
}

wait_board() {
    local waited=0
    while [[ $(foreign) -gt 0 ]]; do
        note "$(foreign) foreign llama-server(s) - waiting 120s"
        sleep 120; waited=$((waited+240))
        [[ $waited -ge 3600 ]] && return 1
    done
    return 0
}

# boot <arm> <passes> <bypass>
boot() {
    local arm=$1 passes=$2 bypass=$3
    wait_board || { row "$arm" status BOOTFAIL-BOARD; return 1; }
    : > "$OUT/server.$arm.log"
    note "boot arm=$arm T=$passes bypass=$bypass"
    env CUDA_VISIBLE_DEVICES="$SOCRATES_GPU" LLAMA_LOOPED_PASSES="$passes" LLAMA_HYBRID_REUSE_BYPASS="$bypass" \
        nohup "$SERVER_BIN" --model "$MODEL" -ngl 999 -fa off -c "$CTX" --parallel 1 \
        --spec-type draft-mtp --jinja --slots -lv 4 -b 2048 -ub 2048 \
        --host 127.0.0.1 --port "$PORT" --slot-save-path "$OUT/slots" \
        >> "$OUT/server.$arm.log" 2>&1 &
    echo $! > "$OUT/server.pid"
    for _ in $(seq 1 96); do
        curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        kill -0 "$(cat "$OUT/server.pid")" 2>/dev/null || { note "arm=$arm server died early"; return 1; }
        sleep 5
    done
    note "arm=$arm health timeout"
    kill_own
    return 1
}

row() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" "$3" "${4:-}" >> "$OUT/results.tsv"; }

cells() {
    local arm=$1
    G9_ARM="$arm" G9_PORT="$PORT" G9_OUT="$OUT" G9_LCB="$LCB" G9_PREFIX="$PREFIX" \
        python3 "$OUT/cells.py"
    note "arm=$arm cells rc=$?"
}

main() {
    echo "RUNNING" > "$OUT/STATUS"
    for spec in "base2 2 0" "bypass2 2 1" "base1 1 0" "bypass1 1 1"; do
        set -- $spec
        local arm=$1 passes=$2 bypass=$3
        if boot "$arm" "$passes" "$bypass"; then
            cells "$arm"
            if ! kill -0 "$(cat "$OUT/server.pid")" 2>/dev/null; then
                row "$arm" status "CRASH-DURING-CELLS"
                grep -m1 -oE "GGML_ABORT[^\"]*|failed to remove sequence[^\"]*" "$OUT/server.$arm.log" \
                    | head -c 200 | { read -r m; row "$arm" crash "$m"; } || true
            else
                row "$arm" status CLEAN-EXIT
            fi
            kill_own
        else
            row "$arm" status BOOTFAIL
        fi
        sleep 8
    done
    echo "DONE" > "$OUT/STATUS"
}

main "$@"
