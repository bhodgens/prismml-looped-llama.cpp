#!/usr/bin/env bash
# kvq Phase-0 band measurement sweep (leaf 00T, T5). v3 - post-audit.
#
# C5b measurement matrix on ship qwen35_looped weights: simulated-kvq band
# (two-pass replay, query-Gram metric) vs a REAL q8-KV floor cell (--cache-k
# q8_0 --cache-v q8_0, honored by the harness), at the depths below.
# Evidence: $OUT/kvq-band.json + per-cell ndjson dumps.
#
# usage: scripts/kvq-band-sweep.sh <build-dir> <model.gguf> <prompt-dir> <out-dir>
#   prompt-dir: prompt-32k.txt / prompt-128k.txt / prompt-256k.txt
#
# exit 0 = band cells recorded; 3 = STOP-RECOMMENDED (top-1 < 0.90 at 128K).

set -uo pipefail

BUILD=${1:?build dir}; MODEL=${2:?model gguf}; PROMPTS=${3:?prompt dir}; OUT=${4:?out dir}
BIN="$BUILD/bin/test-kvq-fidelity"
[[ -x "$BIN" ]] || { echo "missing $BIN" >&2; exit 2; }
mkdir -p "$OUT"

# load-avg gate per the sweep protocol
LOAD=$(awk '{print int($1)}' /proc/loadavg 2>/dev/null || echo 0)
if (( LOAD >= 1 )); then
    echo "load-avg $LOAD >= 1 - refusing to start timing-sensitive cells" >&2
    exit 2
fi

CTXS=(32768 131072 262144)
declare -A PROMPT_FILE=( [32768]=prompt-32k.txt [131072]=prompt-128k.txt [262144]=prompt-256k.txt )

JSON="$OUT/kvq-band.json"
: > "$JSON"
echo "[" >> "$JSON"

FIRST=1
STOP_RECOMMEND=0

for ctx in "${CTXS[@]}"; do
    pf="$PROMPTS/${PROMPT_FILE[$ctx]}"
    [[ -f "$pf" ]] || { echo "missing $pf" >&2; exit 2; }
    tag="ctx$ctx"
    echo "== cell $tag =="

    "$BIN" --dump --model "$MODEL" --prompt-file "$pf" --out "$OUT/$tag.f16ref.ndjson" \
        --ctx "$ctx" --max-positions "$ctx"
    r1=$?
    "$BIN" --dump --model "$MODEL" --prompt-file "$pf" --out "$OUT/$tag.q8kv.ndjson" \
        --cache-k q8_0 --cache-v q8_0 --ctx "$ctx" --max-positions "$ctx"
    r2=$?
    "$BIN" --sim --model "$MODEL" --prompt-file "$pf" --out "$OUT/$tag.kvqsim.ndjson" \
        --chunk 8192 --bits-k 2 --bits-v 1 --sinks 4 --ctx "$ctx" --max-positions "$ctx"
    r3=$?
    if (( r1 != 0 || r2 != 0 || r3 != 0 )); then
        echo "cell $tag infra failure (rc $r1/$r2/$r3) - aborting sweep" >&2
        echo "]" >> "$JSON"
        exit 2
    fi

    q8=$("$BIN" --compare "$OUT/$tag.f16ref.ndjson" "$OUT/$tag.q8kv.ndjson" | grep -E 'mean KLD|top-1' | tr '\n' ' ')
    kv=$("$BIN" --compare "$OUT/$tag.f16ref.ndjson" "$OUT/$tag.kvqsim.ndjson" | grep -E 'mean KLD|top-1|flips' | tr '\n' ' ')
    kld_q8=$(echo "$q8"  | sed -E 's/.*KLD \(nats\): +([0-9.]+).*/\1/')
    top_q8=$(echo "$q8"  | sed -E 's/.*top-1 agreement: +([0-9.]+).*/\1/')
    kld_kv=$(echo "$kv"  | sed -E 's/.*KLD \(nats\): +([0-9.]+).*/\1/')
    top_kv=$(echo "$kv"  | sed -E 's/.*top-1 agreement: +([0-9.]+).*/\1/')
    margin_kv=$(echo "$kv" | sed -E 's/.*max pre-flip margin \(ref\) +([0-9.]+).*/\1/')

    # empty-field guard (audit minor): refuse to write invalid JSON rows
    [[ -n "$kld_q8" && -n "$top_q8" && -n "$kld_kv" && -n "$top_kv" && -n "$margin_kv" ]] || {
        echo "field extraction failed for $tag - aborting" >&2
        echo "]" >> "$JSON"
        exit 2
    }

    (( FIRST )) || echo "," >> "$JSON"
    FIRST=0
    printf '{"cell": "%s", "q8_floor": {"kld": %s, "top1": %s}, "kvq_sim": {"kld": %s, "top1": %s, "max_preflip_margin": %s}}\n' \
        "$tag" "$kld_q8" "$top_q8" "$kld_kv" "$top_kv" "$margin_kv" >> "$JSON"

    # STOP branch check at 128K; if-else form avoids the errexit AND-list trap
    if [[ "$ctx" == "131072" ]]; then
        if awk -v t="$top_kv" 'BEGIN{exit !(t < 0.90)}'; then
            STOP_RECOMMEND=1
        fi
    fi
done

echo "]" >> "$JSON"

{
    echo "== kvq-band sweep summary =="
    cat "$JSON"
    if (( STOP_RECOMMEND )); then
        echo "STOP-RECOMMENDED: simulated-kvq top-1 < 0.90 at 128K"
    else
        echo "band cells recorded; C5b authored from kvq-band.json"
    fi
} | tee "$OUT/kvq-band.summary.txt"

(( STOP_RECOMMEND )) && exit 3
exit 0
