#!/usr/bin/env bash
# kvq teacher-forcing fidelity harness driver (leaf 00T, T3). v3 - post-audit.
#
# usage: scripts/kvq-fidelity.sh --self-test
#        scripts/kvq-fidelity.sh --dump <mode> <build-dir> <model.gguf> <prompt.txt> <out.ndjson> [extra...]
#          mode: f16ref | q8kv | kvq-sim
#        scripts/kvq-fidelity.sh --compare <a.ndjson> <b.ndjson> [--max-kld V] [--min-top1 V]
# exit: 0 pass, 1 gate fail, 2 infra, 3 stop-recommended.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${KVQ_FIDELITY_BIN:-$SCRIPT_DIR/../build/bin/test-kvq-fidelity}"

die() { echo "kvq-fidelity: $*" >&2; exit 2; }

[[ -x "$BIN" ]] || die "harness not found at $BIN (build test-kvq-fidelity)"

mode=${1:-}
shift || true

case "$mode" in
--self-test)
    "$BIN" --self-test
    ;;
--compare)
    [[ $# -ge 2 ]] || die "compare needs two ndjson dumps"
    "$BIN" --compare "$@"
    ;;
--dump)
    [[ $# -ge 5 ]] || die "dump needs: <mode> <build-dir> <model.gguf> <prompt> <out>"
    m=$1; build=$2; model=$3; prompt=$4; out=$5
    shift 5
    [[ -x "$build/bin/test-kvq-fidelity" ]] && BIN="$build/bin/test-kvq-fidelity"
    [[ -f "$model" ]]  || die "missing model $model"
    [[ -f "$prompt" ]] || die "missing prompt $prompt"
    case "$m" in
        f16ref)  "$BIN" --dump --model "$model" --prompt-file "$prompt" --out "$out" "$@" ;;
        q8kv)    "$BIN" --dump --model "$model" --prompt-file "$prompt" --out "$out" \
                     --cache-k q8_0 --cache-v q8_0 "$@" ;;
        kvq-sim) "$BIN" --sim --model "$model" --prompt-file "$prompt" --out "$out" \
                     --chunk "${KVQ_CHUNK:-8192}" --bits-k "${KVQ_BITS_K:-2}" \
                     --bits-v "${KVQ_BITS_V:-1}" --sinks "${KVQ_SINKS:-4}" "$@" ;;
        *) die "unknown mode $m (f16ref|q8kv|kvq-sim)" ;;
    esac
    ;;
*) die "usage: --self-test | --dump <mode> ... | --compare <a> <b>" ;;
esac
