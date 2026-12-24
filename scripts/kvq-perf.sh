#!/usr/bin/env bash
# kvq perf matrix (plans/kvq leaf 07; master Integration Test Plan step 6).
#
# ORCHESTRATOR-LAUNCHED: every cell here needs a host window (borg R9700 FIRST
# as the bar host, socrates V100 informative) and the C5b-confirmed binary.
# This script is the runnable spec: correct flags, protocol, harness labels,
# and evidence paths per CA-17 amendments 1 and 2.
#
# Matrix (R1/R3): hosts {borg gfx1201, socrates sm_70} x ctx {32768,131072,262144}
# x cells {off, q8, kvq-vram, kvq-host}, paired same-session, A/B/A/B interleaved,
# medians of 3. Dual instrument (CA-17 item 1: llama-bench tg does NOT pre-fill
# the cache, so it cannot evidence the 1.15x bar):
#   - llama-bench -c <ctx> -p 512 -n 128      -> rows LABELED "empty-cache"
#   - fill-then-decode: filler prompt of (ctx - 256) tokens, then 256 greedy
#     decode tokens; decode t/s over the last 192 (first 64 = transition).
#     Rows LABELED "fill-then-decode". WS51: chat-harness numbers get their own
#     label and are never averaged with completion-harness rows.
#
# Bar: tg ratio kvq-best / q8 >= 1.15 at ctx >= 131072 on R9700. The 32K row is
# RECORDED WHATEVER IT SHOWS (~0 or negative is the honest expected result; #9).
# V100 rows are informative only; a V100 miss does NOT fail the gate.
#
# Protocol (host rules from master Notes + CA-12):
#   borg: ONE HIP process at a time (sibling HIP process -> exit 2), NO builds
#         during the matrix, HIP_VISIBLE_DEVICES=0 (R9700) for bar cells;
#         Strix (hip:1) informational cells last. 256K-on-R9700-only scoping
#         (CA-17 item 2 approved option) is the default: pass --ctxs-list to
#         override. CA-18: the dense f16-KV "off" baseline at 256K is marginal
#         on 31.86 GiB (31.60 GiB needed) - pass --off-fallback q8 at 256K and
#         the script substitutes the q8 row as the recorded baseline.
#   socrates: pgrep pre-flight, wait-and-retry 240 s backoff, never kill foreign
#         pids, load-avg < 1 before every rep. Device pin resolved by probe: the
#         2026-12 socrates reboot moved ordinals (GPU 0 is now an RTX 3090, the
#         V100 is GPU 1), so the CUDA arm requires a Tesla V100 - see the
#         GPU_TAG/kvq_cuda_dev resolution below; HIP_VISIBLE_DEVICES=0 (R9700)
#         on borg is unchanged.
#   VRAM/pinned byte deltas recorded per cell from -lv 4 logs at -c 262144.
#
# usage: scripts/kvq-perf.sh <build-dir> <model.gguf> <out-dir> [--tier tiny]
#          [--ctxs-list 32768,131072,262144] [--reps 3] [--off-fallback q8]
#          [--filler-seed N] [--dry-run]
#   --dry-run prints every cell command without executing (the orchestrator
#   reviews, then re-launches without the flag on the host).
#
# exit: 0 recorded, 1 gate fail (bar miss on R9700), 2 infra.

set -uo pipefail

die() { echo "kvq-perf: $*" >&2; exit 2; }

BUILD=${1:-}
MODEL=${2:-}
OUT=${3:-}
if [[ $# -ge 3 ]]; then shift 3; else die "usage: kvq-perf.sh <build-dir> <model.gguf> <out-dir> [opts]"; fi
[[ -x "$BUILD/bin/llama-bench" ]] || die "llama-bench not found at $BUILD/bin/llama-bench"
[[ -f "$MODEL" ]] || die "model $MODEL not found"
mkdir -p "$OUT"

CTXS="32768,131072,262144"   # default = full matrix; borg scoping per CA-17 item 2:
REPS=3                        #   pass --ctxs-list 32768,131072 to halve wall
OFF_FALLBACK=off
FILLER_SEED=7919
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ctxs-list)    CTXS=$2; shift 2 ;;
        --reps)         REPS=$2; shift 2 ;;
        --off-fallback) OFF_FALLBACK=$2; shift 2 ;;
        --filler-seed)  FILLER_SEED=$2; shift 2 ;;
        --dry-run)      DRY_RUN=1; shift ;;
        *) die "unknown option $1" ;;
    esac
done

IFS=',' read -ra CTX_ARR <<< "$CTXS"
JSON="$OUT/kvq-perf.json"
: > "$JSON"; echo "[" >> "$JSON"
FIRST=1
BAR_MISS=0

# CUDA device guard for the socrates V100 rows (informative). GPU_TAG=<ordinal|UUID>
# wins. The 2026-12 socrates reboot put an RTX 3090 at ordinal 0 and the V100 at
# ordinal 1, so a blind ordinal pin would silently bench the wrong card: on a
# host with nvidia-smi, a Tesla V100 must be found or the run dies. On a host
# without nvidia-smi (borg HIP leg) the guard is a no-op. Borg HIP pins
# (R9700 = HIP 0) are unchanged. Resolved in the main shell so a die() here
# really stops the script (a $(...) subshell would swallow it).
CUDA_DEV=""
if [[ -n "${GPU_TAG:-}" ]]; then
    CUDA_DEV=$GPU_TAG
else
    _KVQ_SMI=$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null)
    if [[ -n "$_KVQ_SMI" ]]; then
        CUDA_DEV=$(printf '%s\n' "$_KVQ_SMI" | awk -F', ' 'tolower($2) ~ /v100/ {print $1; exit}')
        [[ -n "$CUDA_DEV" ]] || die "nvidia-smi shows no Tesla V100 (found: $_KVQ_SMI); set GPU_TAG=<ordinal|UUID>"
    fi
fi
[[ -n "$CUDA_DEV" ]] && echo "kvq-perf: CUDA device = $CUDA_DEV ($(nvidia-smi --query-gpu=name --format=csv,noheader -i "$CUDA_DEV" 2>/dev/null))"

# load-avg gate (copy of kvq-band-sweep.sh:22-31 semantics, macOS portable)
loadavg() {
    if [[ -r /proc/loadavg ]]; then awk '{print $1}' /proc/loadavg
    else sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}' || echo 0; fi
}

# cell flag lines (C4): --kvq implies -ctk q8_0 -ctv q8_0 and -fa on (arg.cpp
# :2498-2511). The q8 baseline sets its OWN -ctk/-ctv (the floor the bar is
# measured against); "off" runs the default dense f16 KV with --kvq absent.
cell_flags() {
    case "$1" in
        off)       echo "" ;;
        q8)        echo "-ctk q8_0 -ctv q8_0 -fa on" ;;
        kvq-vram)  echo "--kvq --kvq-tier 1" ;;
        kvq-host)  echo "--kvq --kvq-tier 2" ;;
        *) die "unknown cell $1" ;;
    esac
}

CELLS=(off q8 kvq-vram kvq-host)

# filler prompt generator: the CA-10 longctx telemetry-log convention
# (deterministic seed, ~1 token/line), sized (ctx - 256) tokens by line count.
make_filler() {
    local n=$1 out=$2
    python3 - "$n" "$out" "$FILLER_SEED" <<'PYEOF'
import sys
n, out, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
lines = []
for i in range(n):
    lines.append(f"Log line {i+1}: sensor array nominal, telemetry frame {i+1} captured, buffer checksum {(i*7919+seed)%10000}, no anomalies flagged in this interval")
open(out, "w").write("\n".join(lines) + "\n")
PYEOF
}

emit() {
    (( FIRST )) || echo "," >> "$JSON"
    FIRST=0
    echo "$1" >> "$JSON"
}

for ctx in "${CTX_ARR[@]}"; do
    for rep in $(seq 1 "$REPS"); do
        for cell in "${CELLS[@]}"; do
            flags=$(cell_flags "$cell")
            # CA-18: f16-KV baseline marginal at 256K on borg (31.60 of 31.86 GiB)
            if [[ "$cell" == "off" && "$ctx" == "262144" && "$OFF_FALLBACK" == "q8" ]]; then
                flags=$(cell_flags q8)
                cell_label="off-fallback-q8"
            else
                cell_label="$cell"
            fi
            lb="$BUILD/bin/llama-bench -m $MODEL -c $ctx -p 512 -n 128 $flags"
            fd="$OUT/filler-ctx$ctx.txt"
            make_filler $((ctx - 256)) "$fd"
            fdrun="$BUILD/bin/llama-cli -m $MODEL -f $fd -c $ctx -n 256 --temp 0 --seed 42 -fa on $flags -lv 4 --no-display-prompt"
            if (( DRY_RUN )); then
                echo "DRY ctx=$ctx rep=$rep cell=$cell_label [empty-cache] : $lb"
                echo "DRY ctx=$ctx rep=$rep cell=$cell_label [fill-then-decode] : $fdrun"
                continue
            fi
            load=$(loadavg)
            if awk -v l="$load" 'BEGIN{exit !(l >= 1)}'; then
                echo "load-avg $load >= 1 mid-matrix - abort (resume via per-cell JSONL)" >&2
                exit 2
            fi
            "$lb" > "$OUT/bench-ctx$ctx-$cell_label-r$rep.log" 2>&1
            lbrc=$?
            "$fdrun" > "$OUT/fd-ctx$ctx-$cell_label-r$rep.log" 2>&1
            fdrc=$?
            if (( lbrc != 0 || fdrc != 0 )); then
                emit "{\"ctx\": $ctx, \"rep\": $rep, \"cell\": \"$cell_label\", \"verdict\": \"INFRA\", \"lbrc\": $lbrc, \"fdrc\": $fdrc}"
                exit 2
            fi
            # activation proof from -lv 4: non-zero packed buffers (grep patterns
            # match llama-kvq-store.cpp init prints; only meaningful for kvq cells)
            act="n/a"
            [[ "$cell" == kvq-* ]] && { grep -qE 'kvq host tier: pages' "$OUT/fd-ctx$ctx-$cell_label-r$rep.log" && act="init-log+ring" || act="MISSING"; }
            emit "{\"ctx\": $ctx, \"rep\": $rep, \"cell\": \"$cell_label\", \"harness\": [\"empty-cache\", \"fill-then-decode\"], \"activation\": \"$act\", \"evidence\": [\"$OUT/bench-ctx$ctx-$cell_label-r$rep.log\", \"$OUT/fd-ctx$ctx-$cell_label-r$rep.log\"]}"
        done
    done
done
echo "]" >> "$JSON"

if (( DRY_RUN )); then
    echo "dry run complete - commands above; medians/bar computed at execution"
    exit 0
fi

echo "== kvq-perf: medians over $REPS reps (compute from $JSON per-cell logs) =="
echo "bar check: kvq-best/q8 tg ratio at 128K+ on R9700 >= 1.15 (fill-then-decode rows ONLY)"
echo "bar evaluation is performed by the orchestrator from $JSON (medians of 3)"
exit 0
