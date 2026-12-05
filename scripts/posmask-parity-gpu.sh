#!/usr/bin/env bash
# posmask E2E parity gate, real-model GPU cells (leaf 04).
#
# Runs llama-cli greedy twice per config - LLAMA_ATTN_POS_MASK_DISABLE=1 (dense
# mask path) vs unset (posmask path) - and diffs token streams. Companion to
# scripts/posmask-parity.sh (tiny-GGUF cells); this one covers the ship configs.
#
# Run ON the GPU host (socrates CUDA or borg HIP). Designed to be re-runnable.
#
# usage: posmask-parity-gpu.sh <build-dir> <model.gguf> <tag> [--looped T] [--mtp] [--ngl N]
#   example (socrates): scripts/posmask-parity-gpu.sh build ~/models/looped-omega0-mtphead-fix-f32.gguf \
#       ws52-looped-T3-mtp --looped 3 --mtp
#
# Outputs: $LOGDIR/<tag>.<cell>.off.txt / .on.txt plus $LOGDIR/<tag>.summary.txt
# Exit 0 = every compared cell byte-identical; 1 = divergence; 2 = infra.

set -euo pipefail

BUILD_DIR="${1:?build dir}"; MODEL="${2:?model gguf}"; TAG="${3:?tag}"
shift 3
LOGDIR="${POSMASK_LOGDIR:-$HOME/llm-benchmarks/results}"
CLI="$BUILD_DIR/bin/llama-cli"
N_PREDICT="${POSMASK_N_PREDICT:-256}"
CTX="${POSMASK_CTX:-8192}"
PORT_BASE="${POSMASK_PORT_BASE:-45271}"   # unique band; kill by port
PROMPTS=("The quick brown fox jumps" "Explain KV cache batching in one paragraph." "def solve(n):" "Q: capital of France?")

LOOPED=""; T=""; MTP=0; NGL=999
while [[ $# -gt 0 ]]; do
    case "$1" in
        --looped) T="$2"; shift 2;;
        --mtp)    MTP=1; shift;;
        --ngl)    NGL="$2"; shift 2;;
        *) echo "unknown arg $1" >&2; exit 2;;
    esac
done
[[ -n "$T" ]] && LOOPED="$T"

[[ -x "$CLI" ]]   || { echo "missing $CLI" >&2; exit 2; }
[[ -f "$MODEL" ]] || { echo "missing $MODEL" >&2; exit 2; }
mkdir -p "$LOGDIR"

EXTRA=()
[[ $MTP -eq 1 ]] && EXTRA+=(--spec-type draft-mtp)
# looped depth T via env (docs/looped-deployment.md 0.2: LLAMA_LOOPED_PASSES, not a CLI flag)
if [[ -n "$LOOPED" ]]; then
    export LLAMA_LOOPED_PASSES="$LOOPED"
fi

run_cell() {
    local disable="$1" out="$2" prompt="$3" idx="$4"
    # C3 kill-switch is getenv-PRESENCE based: DISABLE=0 still disables.
    # on side must leave the var unset, not set it to 0.
    local envargs=(LLAMA_ATTN_POS_MASK_DISABLE=1)
    [[ "$disable" == "0" ]] && envargs=(-u LLAMA_ATTN_POS_MASK_DISABLE)
    env "${envargs[@]}" \
        "$CLI" -m "$MODEL" -p "$prompt" -ngl "$NGL" -c "$CTX" -n "$N_PREDICT" \
             --temp 0 --seed 42 -fa on --single-turn --no-display-prompt \
             --no-context-shift --port "$((PORT_BASE + idx))" \
             "${EXTRA[@]}" 2>"$out.log" \
        | tr -d '\r\b' | sed -e 's/\x1b\[[0-9;]*[a-zA-Z]//g' -e '/Loading model\.\.\./d' > "$out"
    # posmask on/off debug line (leaf 03): grep -v noise, record which path ran
    grep -o "posmask o[nf]*" "$out.log" | tail -1 > "$out.path" || echo "no-line" > "$out.path"
    pkill -f "port $((PORT_BASE + idx))" 2>/dev/null || true
}

FAILED=0; CELLS=0
SUM="$LOGDIR/$TAG.summary.txt"; : > "$SUM"
MTP_TAG=""; [[ $MTP -eq 1 ]] && MTP_TAG="mtp "
echo "== posmask GPU parity: $TAG (n=$N_PREDICT, ctx=$CTX, ${LOOPED:+looped T=$LOOPED }${MTP_TAG}-fa on) ==" | tee -a "$SUM"

for i in "${!PROMPTS[@]}"; do
    p="${PROMPTS[$i]}"
    run_cell 1 "$LOGDIR/$TAG.p$i.off.txt" "$p" "$((i*2))"
    run_cell 0 "$LOGDIR/$TAG.p$i.on.txt"  "$p" "$((i*2+1))"
    path_off=$(cat "$LOGDIR/$TAG.p$i.off.txt.path")
    path_on=$(cat "$LOGDIR/$TAG.p$i.on.txt.path")
    if cmp -s "$LOGDIR/$TAG.p$i.off.txt" "$LOGDIR/$TAG.p$i.on.txt"; then
        if [[ "$path_on" == "posmask on" ]]; then
            echo "  ok: p$i identical (posmask ON path active)" | tee -a "$SUM"
        else
            echo "  WARN: p$i identical BUT dense-fallback hit (path=$path_on) - investigate C3/C3b gate" | tee -a "$SUM"
        fi
    else
        # report first differing byte as divergence proxy for token ids
        div=$(cmp "$LOGDIR/$TAG.p$i.off.txt" "$LOGDIR/$TAG.p$i.on.txt" 2>&1 | grep -o "byte [0-9]*" | head -1 || true)
        echo "  FAIL: p$i streams differ ($div) off-path=$path_off on-path=$path_on" | tee -a "$SUM"
        FAILED=$((FAILED+1))
    fi
    CELLS=$((CELLS+1))
done

echo "parity $TAG: $((CELLS-FAILED))/$CELLS identical" | tee -a "$SUM"
[[ $FAILED -eq 0 ]] || exit 1
exit 0
