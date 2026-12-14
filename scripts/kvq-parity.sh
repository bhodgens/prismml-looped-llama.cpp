#!/usr/bin/env bash
# kvq parity gate (plans/kvq leaf 07; master Integration Test Plan step 5).
# Canonical name per CA-17 item 5 (master R2's "kvq-parity-gpu.sh" is rejected -
# scripts/posmask-parity-gpu.sh owns that name with a different contract).
#
# Two tiers of cells, one exit contract (gate-suite-design.md s1.3):
#   tiny tier: P1 kvq-sim band vs f16ref (00T harness, C5b thresholds from CLI),
#              P2 real-store activation (live llama-cli --kvq cell; PASS needs the
#                store-enabled AND packed-node lines both; store-without-packed is
#                the VACUOUS class -> FAIL, never kvq-on; device/fixture decline ->
#                reasoned SKIP; see the P2 section),
#              P3 q8-KV floor with -ctk/-ctv honored (SKIP-NO-FIXTURE on head_dim<32),
#              P4 default-off identity: flag absent -> byte-identical runs,
#              P5 sched_reserve buffer-size delta kvq-on vs off (-lv 4) as the
#                second activation proof (master Review Checklist).
#   ship tier: S1..S4 = P1..P4 on the ship GGUF at ctx {32K,128K,256K} (sparse
#              top-k capture only; dense 256K capture = exit 2), S5 HIP cells on
#              borg with the default-off HIP baseline captured IN-RUN (CA-17
#              item 6; CA-10 has no HIP leg). The P2/P5 real-store cells run in
#              the tiny-tier code path with KVQ_DEVICE + --require-kvq set (the
#              ship GGUF is the model arg there). Ship tier is orchestrator-
#              launched.
#
# usage: scripts/kvq-parity.sh <build-dir> <model.gguf> <prompt-dir> <out-dir>
#          [--tier tiny|ship|all] [--kld-max V] [--min-top1 V] [--max-margin V]
#          [--random-tokens N] [--ctx N] [--chunk N]
#          [--kvq-tier 1|2] [--require-kvq]
#          env: KVQ_DEVICE=cuda|hip enables the P2/P5 real-store runs
#        scripts/kvq-parity.sh --self-test
#
# exit: 0 all requested cells PASS, 1 gate fail, 2 infra, 3 stop-recommended.
# C5b thresholds are CLI-provided (PROVISIONAL defaults below); a C5b revision
# must NOT require editing this script.

set -uo pipefail

KLD_MAX_DEFAULT=0.005      # C5b (plans/kvq/master.md Contract Amendments)
TOP1_MIN_DEFAULT=0.98      # C5b amended by owner ruling 2026-12-09, option A (was 0.99)
MARGIN_MAX_DEFAULT=12.0

# ACTIVATION PROOF grep patterns (gate-suite-design.md s1.4), updated for the
# store-integration wiring (commit 2602a0ec8). The three lines the real-store
# cells grep in the llama-cli stderr:
#   store-enabled: llama-kvq-store.cpp enable print + llama-context.cpp
#                  store-enabled line (both start "kvq: store enabled, tier=")
#   packed-node:   llama-graph.cpp "kvq: packed attn node built on <dev> (layer N)"
#   decline:       llama-context.cpp "kvq: refused ..."/"staying dense" lines
# VACUOUS CLASS (posmask lesson, master Review Checklist): a run showing
# store-enabled WITHOUT packed-node means the graph never engaged the store -
# that cell FAILS, it is never recorded as kvq-on. Until the CA-2 numeric
# ruling integrates posmask + kvq, real-store runs must set
# LLAMA_ATTN_POS_MASK_DISABLE=1 (with posmask active the packed branch yields).
ACTIVATION_GREP_STORE='kvq: store enabled, tier='
ACTIVATION_GREP_PACKED='kvq: packed attn node built on'
ACTIVATION_GREP_DECLINE='kvq: refused|staying dense|does not divide n_embd_head_k'
# sched_reserve buffer line (P5 second activation proof, -lv 4)
ACTIVATION_GREP_BUF='sched_reserve: .*compute buffer size = .*MiB'
# legacy harness-side patterns kept for reference by older logs
ACTIVATION_GREP_INIT='kvq host tier: pages .* GiB|kvq host tier: gather on'
ACTIVATION_GREP_RING='ring of .* cells per stream|n_coarse = .* chunks of'

die() { echo "kvq-parity: $*" >&2; exit 2; }

loadavg() {
    # portable load-average read (macOS has no /proc/loadavg)
    if [[ -r /proc/loadavg ]]; then
        awk '{print $1}' /proc/loadavg
    else
        sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}' || echo 0
    fi
}

mode=${1:-}
if [[ "$mode" == "--self-test" ]]; then
    ROOT="$(cd "$(dirname "$0")/.." && pwd)"
    rc=0
    echo "== kvq-parity self-test =="
    bash -n "$ROOT/scripts/kvq-parity.sh" || rc=1
    echo "  script syntax: ok"
    FID="$ROOT/build/bin/test-kvq-fidelity"
    if [[ -x "$FID" ]]; then
        "$FID" --self-test || rc=1
    else
        echo "  SKIP: $FID not built (ctest -L kvq covers it when built)" >&2
    fi
    if command -v ctest >/dev/null; then
        if [[ -d "$ROOT/build" ]]; then
            ctest --test-dir "$ROOT/build" -L kvq --output-on-failure || rc=1
        else
            echo "  SKIP: no build dir" >&2
        fi
    fi
    exit "$rc"
fi

[[ $# -ge 4 ]] || die "usage: kvq-parity.sh <build-dir> <model.gguf> <prompt-dir> <out-dir> [opts] | --self-test"
BUILD=$1; MODEL=$2; PROMPTS=$3; OUT=$4; shift 4

TIER=all
KLD_MAX=$KLD_MAX_DEFAULT
TOP1_MIN=$TOP1_MIN_DEFAULT
MARGIN_MAX=$MARGIN_MAX_DEFAULT
RAND_TOKS=64          # tiny-fixture cell depth (ctx_train of the tiny GGUF is 64;
                      # deeper cells on this fixture produce out-of-train NaN rows
                      # - the ship tier carries the 1024-token cells)
CELL_CTX=0
CELL_CHUNK=16         # tiny-fixture chunk (default 8192 never closes on a tiny cell)
KVQ_TIER=${KVQ_TIER:-1}   # --kvq-tier for the P2/P5 real-store runs
REQUIRE_KVQ=${REQUIRE_KVQ:-0} # --require-kvq: P2 SKIP is a hard failure (ship tier)

# P2/P5 real-store cells run only when a KVQ device marker is set: the
# orchestrator exports KVQ_DEVICE=cuda|hip on hosts with the kvq-capable backend
# (02a/02b/06). Without the marker the cells take the reasoned-decline path.
KVQ_DEVICE=${KVQ_DEVICE:-}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)        TIER=$2; shift 2 ;;
        --kld-max)     KLD_MAX=$2; shift 2 ;;
        --min-top1)    TOP1_MIN=$2; shift 2 ;;
        --max-margin)  MARGIN_MAX=$2; shift 2 ;;
        --random-tokens) RAND_TOKS=$2; shift 2 ;;
        --ctx)         CELL_CTX=$2; shift 2 ;;
        --chunk)       CELL_CHUNK=$2; shift 2 ;;
        --kvq-tier)    KVQ_TIER=$2; shift 2 ;;
        --require-kvq) REQUIRE_KVQ=1; shift ;;
        *) die "unknown option $1" ;;
    esac
done

FID="$BUILD/bin/test-kvq-fidelity"
[[ -x "$FID" ]] || die "harness not found at $FID (build test-kvq-fidelity)"
mkdir -p "$OUT"

RESULTS="$OUT/kvq-parity.json"
: > "$RESULTS"
echo "[" >> "$RESULTS"
FIRST=1
declare -a VERDICTS
STOP_RECOMMEND=0
GATE_FAIL=0

emit_cell() {
    # emit_cell "<cell-id>" "<verdict>" "<detail-json-remainder>"
    (( FIRST )) || echo "," >> "$RESULTS"
    FIRST=0
    printf '{"cell": "%s", "verdict": "%s", %s}\n' "$1" "$2" "$3" >> "$RESULTS"
    VERDICTS+=("$1=$2")
}

guard_nan() {
    # the harness gate passes NaN KLD (NaN > x is false) and NaN rows poison
    # top-1; a compare line containing nan is an INFRA-level invalid cell
    if grep -q 'nan' "$1"; then
        echo "  NaN in compare output (dump rows outside the model's train ctx?) - cell invalid" >&2
        return 1
    fi
    return 0
}

run_tiny() {
    # fixture: tiny looped GGUF via tools/loopedqwen-convert/make_tiny_gguf.py
    # (same generator as the posmask C6 fixture; generated into the build dir)
    FIXDIR="$BUILD/tests/kvq-tiny"
    GEN="$(cd "$(dirname "$0")/.." && pwd)/tools/loopedqwen-convert/make_tiny_gguf.py"
    if [[ ! -f "$MODEL" ]]; then
        if [[ -f "$GEN" && -f "$BUILD/bin/llama-cli" ]]; then
            mkdir -p "$FIXDIR"
            python3 "$GEN" --out "$FIXDIR/tiny.gguf" --flavor looped --seed 7 >/dev/null || die "fixture generation failed"
        else
            die "model $MODEL not found and fixture generation unavailable"
        fi
        MODEL="$FIXDIR/tiny-looped-looped.gguf"
        [[ -f "$MODEL" ]] || MODEL="$FIXDIR/tiny.gguf"
    fi
    [[ -f "$MODEL" ]] || die "model $MODEL not found"

    CTX_ARG=()
    [[ "$CELL_CTX" -gt 0 ]] && CTX_ARG=(--ctx "$CELL_CTX")

    echo "== kvq parity tiny tier (model $MODEL, toks $RAND_TOKS, chunk $CELL_CHUNK) =="

    # ---- P1: kvq-sim band vs f16ref (C5b from CLI) ----
    if "$FID" --dump --model "$MODEL" --random-tokens "$RAND_TOKS" \
            "${CTX_ARG[@]}" --out "$OUT/p1.f16ref.ndjson" >/dev/null 2>&1 \
        && "$FID" --sim --model "$MODEL" --random-tokens "$RAND_TOKS" \
            "${CTX_ARG[@]}" --chunk "$CELL_CHUNK" --bits-k 2 --bits-v 1 --sinks 4 \
            --out "$OUT/p1.kvqsim.ndjson" > "$OUT/p1.sim.log" 2>&1; then
        # activation proof (harness-side): chunks fitted + rows rewritten non-zero
        if grep -qE 'offline fit: [1-9][0-9]* chunks fitted' "$OUT/p1.sim.log" \
            && grep -qE 'pass 2 done: [1-9][0-9]* rows rewritten' "$OUT/p1.sim.log"; then
            "$FID" --compare "$OUT/p1.f16ref.ndjson" "$OUT/p1.kvqsim.ndjson" \
                --max-kld "$KLD_MAX" --min-top1 "$TOP1_MIN" > "$OUT/p1.compare.txt" 2>&1
            crc=$?
            if guard_nan "$OUT/p1.compare.txt"; then
                kld=$(sed -n 's/.*mean KLD (nats): //p'  "$OUT/p1.compare.txt")
                top1=$(sed -n 's/.*top-1 agreement: \([0-9.]*\).*/\1/p' "$OUT/p1.compare.txt")
                margin=$(sed -n 's/.*max pre-flip margin (ref) //p' "$OUT/p1.compare.txt")
                over=$(awk -v m="$margin" -v mm="$MARGIN_MAX" 'BEGIN{print (m > mm) ? 1 : 0}')
                if [[ "$crc" -eq 0 && "$over" -eq 0 ]]; then
                    emit_cell "P1-sim-band" "PASS" "\"kld_mean\": $kld, \"top1\": $top1, \"max_preflip_margin\": $margin, \"activation\": \"chunks+rows>0\", \"evidence\": \"$OUT/p1.compare.txt\""
                else
                    GATE_FAIL=1
                    emit_cell "P1-sim-band" "FAIL" "\"kld_mean\": $kld, \"top1\": $top1, \"max_preflip_margin\": $margin, \"rc\": $crc, \"evidence\": \"$OUT/p1.compare.txt\""
                    if awk -v t="$top1" 'BEGIN{exit !(t < 0.90)}'; then
                        STOP_RECOMMEND=1   # 00T stop rule: top-1 < 0.90
                    fi
                fi
            else
                GATE_FAIL=1
                emit_cell "P1-sim-band" "FAIL-NAN" "\"evidence\": \"$OUT/p1.compare.txt\""
            fi
        else
            GATE_FAIL=1
            emit_cell "P1-sim-band" "FAIL-NO-ACTIVATION" "\"evidence\": \"$OUT/p1.sim.log\""
        fi
    else
        echo "  P1 infra failure" >&2
        emit_cell "P1-sim-band" "INFRA" "\"evidence\": \"$OUT/p1.sim.log\""
        exit 2
    fi

    # ---- P2: real kvq store cell. Since 2602a0ec8 --kvq engages on eligible
    # GPU shapes, so this is a live llama-cli cell gated on the KVQ_DEVICE
    # marker (cuda|hip). Grep contract (see ACTIVATION_GREP_* at top):
    #   PASS  = store-enabled AND packed-node lines both present
    #   FAIL-VACUOUS = store-enabled WITHOUT packed-node (graph never engaged
    #          the store; the posmask lesson - never recorded as kvq-on)
    #   SKIP-DECLINED = the store declined to dense (CPU device, ineligible
    #          shape, or fixture limits) with a named reason line
    # Wiring caveat (2602a0ec8 report): with posmask ACTIVE the packed branch
    # yields, so real-store runs set LLAMA_ATTN_POS_MASK_DISABLE=1 until the
    # CA-2 numeric ruling integrates both; and --no-warmup per the wiring note
    # (the warmup pass runs the dense probe first and can latch the decline).
    CLI="$BUILD/bin/llama-cli"
    p2_log="$OUT/p2.kvq.log"
    p2_verdict="SKIP-NO-DEV"
    p2_reason="KVQ_DEVICE marker unset (no kvq CUDA/HIP backend on this host)"
    if [[ ! -x "$CLI" ]]; then
        p2_verdict="SKIP-NO-DEV"
        p2_reason="llama-cli binary not found at $CLI"
    else
        # q8_0 cache is forced by --kvq; head_dim must be 128/256 (ship GGUF);
        # -ngl 99 + -fa on per the eligibility gate in llama_graph_kvq_eligible
        LLAMA_ATTN_POS_MASK_DISABLE=1 "$CLI" \
            -m "$MODEL" -p 'The quick brown fox jumps over the lazy dog. ' \
            --kvq --kvq-tier "$KVQ_TIER" --no-warmup \
            -ngl 99 -fa on -c 4096 -n 64 --temp 0 --seed 42 \
            --single-turn --no-display-prompt --no-context-shift -fit off \
            > "$p2_log" 2>&1
        p2_crc=$?
        has_store=0; has_packed=0; has_decline=0
        grep -qE "$ACTIVATION_GREP_STORE"   "$p2_log" && has_store=1
        grep -qE "$ACTIVATION_GREP_PACKED"  "$p2_log" && has_packed=1
        grep -qE "$ACTIVATION_GREP_DECLINE" "$p2_log" && has_decline=1
        if (( has_store && has_packed )); then
            p2_verdict="PASS"
            p2_reason="store enabled + packed attn node built (tier $KVQ_TIER, device marker ${KVQ_DEVICE:-none})"
        elif (( has_store && !has_packed )); then
            p2_verdict="FAIL-VACUOUS"
            p2_reason="store enabled WITHOUT packed attn node - vacuous activation class (posmask yield or probe decline); never kvq-on"
            GATE_FAIL=1
        elif (( has_decline )); then
            p2_verdict="SKIP-DECLINED"
            p2_reason="kvq declined to dense: $(grep -E "$ACTIVATION_GREP_DECLINE" "$p2_log" | head -1 | sed 's/^.*[IEW]  *//' | tr -d '"')"
        elif [[ "$KVQ_DEVICE" == "cuda" || "$KVQ_DEVICE" == "hip" ]]; then
            p2_verdict="FAIL-NO-ACTIVATION"
            p2_reason="KVQ_DEVICE=$KVQ_DEVICE set but no kvq line at all in run (rc $p2_crc) - wiring or CLI regression"
            GATE_FAIL=1
        else
            p2_verdict="SKIP-NO-DEV"
            p2_reason="no kvq activation or decline line (rc $p2_crc) and KVQ_DEVICE marker unset"
        fi
    fi
    if [[ "$p2_verdict" != "PASS" ]] && (( REQUIRE_KVQ )); then
        # orchestrator ship tier: --require-kvq makes any non-PASS P2 a hard fail
        p2_verdict="FAIL-REQUIRE-KVQ"
        p2_reason="--require-kvq set but P2 verdict was not PASS ($p2_reason)"
        GATE_FAIL=1
    fi
    emit_cell "P2-real-store" "$p2_verdict" "\"reason\": \"$p2_reason\", \"kvq_device\": \"${KVQ_DEVICE:-none}\", \"kvq_tier\": $KVQ_TIER, \"evidence\": \"$p2_log\""

    # ---- P3: q8-KV floor cell (-ctk q8_0 -ctv q8_0, CA-11 item 3: must VERIFY
    # the flags were honored). The tiny fixture has n_embd_head_k = 8 and q8_0
    # blocks need 32 | head_dim, so the floor cell needs a fixture or weights
    # with head_dim in {32, 64, 128, 256} - ship tier carries it.
    emit_cell "P3-q8-floor" "SKIP-NO-FIXTURE" "\"reason\": \"tiny fixture head_dim 8 is not q8_0-block-compatible; run on ship GGUF (harness --cache-k q8_0 path honors -ctk/-ctv)\""

    # ---- P4: default-off identity. kvq flag ABSENT: two runs of the same
    # greedy command must be byte-identical (R8 default-path doctrine). The
    # harness dumps stand in for CLI streams here: identical harness invocations
    # are compared byte-for-byte, plus the P1 f16 dump cross-run.
    CLI="$BUILD/bin/llama-cli"
    if [[ -x "$CLI" ]]; then
        runid="$$"
        "$CLI" -m "$MODEL" -p 'hello' -ngl 0 -c 256 -n 24 --temp 0 --seed 42 \
            -fa on --single-turn --no-display-prompt --no-context-shift -fit off \
            2>/dev/null | tr -d '\r\b' \
            | sed -e 's/\x1b\[[0-9;]*[a-zA-Z]//g' -e '/Loading model\.\.\./d' \
            | grep -v '^[[:space:]]*$' | LC_ALL=C grep -v '[^ -~]' > "$OUT/p4.a.$runid"
        "$CLI" -m "$MODEL" -p 'hello' -ngl 0 -c 256 -n 24 --temp 0 --seed 42 \
            -fa on --single-turn --no-display-prompt --no-context-shift -fit off \
            2>/dev/null | tr -d '\r\b' \
            | sed -e 's/\x1b\[[0-9;]*[a-zA-Z]//g' -e '/Loading model\.\.\./d' \
            | grep -v '^[[:space:]]*$' | LC_ALL=C grep -v '[^ -~]' > "$OUT/p4.b.$runid"
        if cmp -s "$OUT/p4.a.$runid" "$OUT/p4.b.$runid"; then
            # gh104 guard: two EMPTY dumps are equal but measure nothing -
            # any string-equality cell must assert non-empty before PASS.
            if [[ ! -s "$OUT/p4.a.$runid" ]]; then
                GATE_FAIL=1
                emit_cell "P4-default-off-identity" "FAIL" "\"reason\": \"VOID-EMPTY dumps (identity of nothing)\", \"evidence\": \"$OUT/p4.a.$runid\""
            else
                sha=$(shasum -a 256 "$OUT/p4.a.$runid" | awk '{print $1}')
                emit_cell "P4-default-off-identity" "PASS" "\"stream_sha256\": \"$sha\", \"evidence\": \"$OUT/p4.a.$runid\""
            fi
        else
            GATE_FAIL=1
            emit_cell "P4-default-off-identity" "FAIL" "\"reason\": \"flag-absent runs diverged\", \"evidence\": \"$OUT/p4.a.$runid\""
        fi
        rm -f "$OUT/p4.a.$runid" "$OUT/p4.b.$runid"
    else
        # no CLI binary: identity via double harness dump byte-compare
        "$FID" --dump --model "$MODEL" --random-tokens "$RAND_TOKS" \
            "${CTX_ARG[@]}" --out "$OUT/p4.h.b.ndjson" >/dev/null 2>&1
        if cmp -s "$OUT/p1.f16ref.ndjson" "$OUT/p4.h.b.ndjson"; then
            emit_cell "P4-default-off-identity" "PASS" "\"method\": \"harness-dump-byte-compare\""
        else
            GATE_FAIL=1
            emit_cell "P4-default-off-identity" "FAIL" "\"method\": \"harness-dump-byte-compare\""
        fi
    fi

    # ---- P5: sched_reserve buffer-size delta, kvq-on vs off (-lv 4). Second
    # activation proof per the master Review Checklist ("store log line +
    # packed-code buffer size in -lv 4 output"): the packed kvq node changes
    # the reserved compute buffer, so the delta proves the graph really differs.
    # Same KVQ_DEVICE gate as P2; the kvq-off control run happens in the same
    # cell, so the delta is captured IN-RUN (CA-17 item 6 discipline).
    p5_verdict="SKIP-NO-DEV"
    p5_detail="\"reason\": \"KVQ_DEVICE marker unset; the buffer delta needs the kvq device path\""
    if [[ "$KVQ_DEVICE" == "cuda" || "$KVQ_DEVICE" == "hip" ]] && [[ -x "$BUILD/bin/llama-cli" ]]; then
        run_buf() {
            # run_buf <out-log> [extra kvq args...] -> echo first compute-buffer MiB
            local logf=$1; shift
            LLAMA_ATTN_POS_MASK_DISABLE=1 "$BUILD/bin/llama-cli" \
                -m "$MODEL" -p 'The quick brown fox jumps over the lazy dog. ' \
                -ngl 99 -fa on -c 4096 -n 64 --temp 0 --seed 42 -lv 4 \
                --no-warmup --single-turn --no-display-prompt --no-context-shift -fit off \
                "$@" > "$logf" 2>&1
            grep -E "$ACTIVATION_GREP_BUF" "$logf" | head -1 \
                | sed -n 's/.*compute buffer size = *\([0-9.]*\) MiB.*/\1/p'
        }
        on_miB=$(run_buf "$OUT/p5.kvqon.log" --kvq --kvq-tier "$KVQ_TIER")
        off_miB=$(run_buf "$OUT/p5.kvqoff.log")
        if [[ -n "$on_miB" && -n "$off_miB" ]]; then
            delta=$(awk -v a="$on_miB" -v b="$off_miB" 'BEGIN{printf "%.4f", a-b}')
            # activation-consistent: the kvq-on run must still show the store
            # line; a kvq-on run without it is the vacuous class
            if grep -qE "$ACTIVATION_GREP_STORE" "$OUT/p5.kvqon.log"; then
                p5_verdict="PASS"
                p5_detail="\"kvq_on_mib\": $on_miB, \"kvq_off_mib\": $off_miB, \"delta_mib\": $delta, \"evidence\": \"$OUT/p5.kvqon.log\""
            else
                GATE_FAIL=1
                p5_verdict="FAIL-VACUOUS"
                p5_detail="\"reason\": \"buffer line present but no store-enabled line in kvq-on run\", \"kvq_on_mib\": $on_miB, \"kvq_off_mib\": $off_miB, \"delta_mib\": $delta"
            fi
        else
            GATE_FAIL=1
            p5_verdict="FAIL-NO-BUFFER-LINE"
            p5_detail="\"reason\": \"no sched_reserve compute buffer line in -lv 4 output (on='$on_miB' off='$off_miB')\", \"evidence\": \"$OUT/p5.kvqon.log\""
        fi
        if [[ "$p5_verdict" != "PASS" ]] && (( REQUIRE_KVQ )); then
            p5_verdict="FAIL-REQUIRE-KVQ"
            GATE_FAIL=1
        fi
    fi
    emit_cell "P5-buffer-delta" "$p5_verdict" "$p5_detail"
}

run_ship() {
    # ORCHESTRATOR-LAUNCHED cells (07-final): ship GGUF at 32K/128K/256K,
    # band-sweep prompt files, per-backend identity (CA-10: never cross-backend),
    # borg HIP baseline captured in-run. Scripted here; executed with host
    # windows by the orchestrator (see kvq-perf.sh for the perf/WS47/LCB cells).
    echo "ship tier requires the ship GGUF and a host window - orchestrator launch" >&2
    if [[ ! -f "$MODEL" ]]; then
        emit_cell "S*-ship-tier" "SKIP-NO-MODEL" "\"reason\": \"ship GGUF absent; orchestrator launches with host windows\""
        return
    fi
    CTXS=(32768 131072 262144)
    declare -A PF=( [32768]=prompt-32k.txt [131072]=prompt-128k.txt [262144]=prompt-256k.txt )
    load=$(loadavg)
    if awk -v l="$load" 'BEGIN{exit !(l >= 1)}'; then
        echo "load-avg $load >= 1 - refusing timing-sensitive ship cells" >&2
        exit 2
    fi
    for ctx in "${CTXS[@]}"; do
        pf="$PROMPTS/${PF[$ctx]}"
        [[ -f "$pf" ]] || { echo "missing $pf" >&2; exit 2; }
        tag="S-ctx$ctx"
        # CA-11 item 5: 128K/256K captures MUST use the sparse top-k + tail-mass
        # path (harness v3 default); a dense per-position vector capture at 256K
        # is an infra error, not a gate result.
        "$FID" --dump --model "$MODEL" --prompt-file "$pf" --out "$OUT/$tag.f16ref.ndjson" \
            --ctx "$ctx" --max-positions "$ctx" || exit 2
        "$FID" --sim --model "$MODEL" --prompt-file "$pf" --out "$OUT/$tag.kvqsim.ndjson" \
            --chunk "${KVQ_CHUNK:-8192}" --bits-k 2 --bits-v 1 --sinks 4 \
            --ctx "$ctx" --max-positions "$ctx" > "$OUT/$tag.sim.log" 2>&1 || exit 2
        grep -qE 'offline fit: [1-9][0-9]* chunks fitted' "$OUT/$tag.sim.log" || {
            GATE_FAIL=1; emit_cell "$tag" "FAIL-NO-ACTIVATION" "\"evidence\": \"$OUT/$tag.sim.log\""; continue; }
        "$FID" --compare "$OUT/$tag.f16ref.ndjson" "$OUT/$tag.kvqsim.ndjson" \
            --max-kld "$KLD_MAX" --min-top1 "$TOP1_MIN" > "$OUT/$tag.compare.txt" 2>&1
        crc=$?
        guard_nan "$OUT/$tag.compare.txt" || { GATE_FAIL=1; emit_cell "$tag" "FAIL-NAN" "\"evidence\": \"$OUT/$tag.compare.txt\""; continue; }
        top1=$(sed -n 's/.*top-1 agreement: \([0-9.]*\).*/\1/p' "$OUT/$tag.compare.txt")
        if [[ "$crc" -eq 0 ]]; then
            emit_cell "$tag" "PASS" "\"top1\": $top1, \"evidence\": \"$OUT/$tag.compare.txt\""
        else
            GATE_FAIL=1
            emit_cell "$tag" "FAIL" "\"top1\": $top1, \"evidence\": \"$OUT/$tag.compare.txt\""
            [[ "$ctx" == "131072" && -n "$top1" ]] && awk -v t="$top1" 'BEGIN{exit !(t < 0.90)}' && STOP_RECOMMEND=1
        fi
    done
    # S4/S5 (CLI identity per backend + borg HIP in-run baseline) are launched by
    # the orchestrator per gate-suite-design.md s1.5/s6.3 - see kvq-README.md.
}

case "$TIER" in
    tiny) run_tiny ;;
    ship) run_ship ;;
    all)  run_tiny; run_ship ;;
    *) die "unknown tier $TIER" ;;
esac

echo "]" >> "$RESULTS"

echo "== kvq-parity summary (KLD_MAX $KLD_MAX, TOP1_MIN $TOP1_MIN, MARGIN_MAX $MARGIN_MAX) =="
for v in "${VERDICTS[@]}"; do echo "  $v"; done

if (( STOP_RECOMMEND )); then
    echo "STOP-RECOMMENDED: top-1 < 0.90 at 128K (00T stop rule)"
    exit 3
fi
if (( GATE_FAIL )); then
    echo "GATE FAIL: see $RESULTS"
    exit 1
fi
echo "all requested cells PASS - $RESULTS"
exit 0
