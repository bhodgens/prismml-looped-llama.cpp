#!/usr/bin/env bash
# MTP-wiring determinism + byte-equality harness (leaf 04, master C6).
#
# What this proves on the CPU box (no MTP sidecar needed):
#   1. determinism  : greedy decode on tiny-looped.gguf at T=1 and T=2 run
#                     twice each -> identical normalized output bytes.
#   2. regression   : T=1 looped vs T=1 stock with IDENTICAL flags -> identical
#                     bytes (the T=1 identity contract, branch 03).
#
# What is DEFERRED (real MTP byte-equality, drafting on vs off):
#   the tiny GGUF carries NO nextn tensors and the calibrated head sidecar
#   (model-mtp.safetensors, 810MB BF16) is a hardware-phase artifact. Without
#   nextn tensors graph_mtp cannot build (asserts n_layer_nextn > 0), so an
#   "--spec-type draft-mtp on vs off" leg cannot run here. Adding the sidecar
#   later is a data-only change; re-run this script on hardware to close it.
#   A converted GGUF WITH sidecar tensors can be handed in via
#   LOOPEDQWEN_MTP_GGUF=<path> to run the deferred leg when available.
#
# Usage: bash tools/loopedqwen-convert/tests/test_mtp_byte_equality.sh
# Env:   LOOPED_BUILD_DIR (default build-looped), LOOPEDQWEN_FIXTURE_DIR
#        (default /tmp), LOOPEDQWEN_MTP_GGUF (optional, enables the deferred
#        MTP leg).
#
# Exit code 0 = every non-SKIP leg passed.
set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

BUILD_DIR="${LOOPED_BUILD_DIR:-build-looped}"
CLI="$BUILD_DIR/bin/llama-cli"
FIXTURE_DIR="${LOOPEDQWEN_FIXTURE_DIR:-/tmp}"
LOG_DIR="/tmp/loopedqwen-mtp-harness"
MTP_GGUF="${LOOPEDQWEN_MTP_GGUF:-}"

PROMPT="1 2 3"
N_PRED=8
# identical flags across every leg: greedy, CPU, single seq
BASE_FLAGS=(-p "$PROMPT" -n "$N_PRED" --temp 0 -ngl 0 -st)

mkdir -p "$LOG_DIR"

pass() { echo "[PASS] $1"; }
fail() { echo "[FAIL] $1"; FAILS=$((FAILS+1)); }
skip() { echo "[SKIP] $1"; }
FAILS=0

# normalize llama-cli console output for byte comparison (same protocol as
# run_validation.sh stage 5): drop the model path line, timing lines, spinner
# frames, and squeeze blank-line runs
normalize() {
    tr -d '\b' < "$1" \
        | sed -e '/^model  *:/d' -e '/t\/s/d' \
        | sed -e 's/[|\\/-]//g' \
        | awk 'NF || !blank++'
}

run_looped() {  # run_looped <T> <outfile>
    LLAMA_LOOPED_PASSES="$1" "$CLI" -m "$LOOPED_GGUF" "${BASE_FLAGS[@]}" > "$2" 2>&1
}

# ---------------------------------------------------------------------------
# 0. prerequisites: binary + tiny fixtures (generated if missing)
# ---------------------------------------------------------------------------
if [ ! -x "$CLI" ]; then
    echo "llama-cli missing at $CLI - building (CPU lane)"
    cmake -B "$BUILD_DIR" -DGGML_NATIVE=ON > "$LOG_DIR/build.log" 2>&1 \
        && cmake --build "$BUILD_DIR" --target llama-cli -j8 >> "$LOG_DIR/build.log" 2>&1
fi
if [ ! -x "$CLI" ]; then
    echo "[FAIL] no llama-cli at $CLI (build log: $LOG_DIR/build.log)"
    exit 1
fi

LOOPED_GGUF="$FIXTURE_DIR/tiny-looped.gguf"
STOCK_GGUF="$FIXTURE_DIR/tiny-stock.gguf"
if [ ! -s "$LOOPED_GGUF" ] || [ ! -s "$STOCK_GGUF" ]; then
    echo "generating tiny fixtures via make_tiny_gguf.py"
    python3 tools/loopedqwen-convert/make_tiny_gguf.py --out "$FIXTURE_DIR/tiny.gguf" \
        > "$LOG_DIR/fixtures.log" 2>&1
fi
if [ ! -s "$LOOPED_GGUF" ] || [ ! -s "$STOCK_GGUF" ]; then
    echo "[FAIL] tiny fixtures missing (log: $LOG_DIR/fixtures.log)"
    exit 1
fi

# ---------------------------------------------------------------------------
# leg 1+2: determinism, T=1 and T=2, drafting OFF, each run twice
# ---------------------------------------------------------------------------
for T in 1 2; do
    R1="$LOG_DIR/looped_t${T}_run1.raw"
    R2="$LOG_DIR/looped_t${T}_run2.raw"
    run_looped "$T" "$R1"; RC1=$?
    run_looped "$T" "$R2"; RC2=$?
    if [ "$RC1" -ne 0 ] || [ "$RC2" -ne 0 ]; then
        fail "determinism T=$T rc!=0 (r1=$RC1 r2=$RC2)"
        continue
    fi
    normalize "$R1" > "$LOG_DIR/looped_t${T}_run1.norm"
    normalize "$R2" > "$LOG_DIR/looped_t${T}_run2.norm"
    if diff -q "$LOG_DIR/looped_t${T}_run1.norm" "$LOG_DIR/looped_t${T}_run2.norm" > /dev/null; then
        pass "determinism T=$T: byte-identical (normalized console)"
    else
        fail "determinism T=$T: outputs DIFFER"
        diff "$LOG_DIR/looped_t${T}_run1.norm" "$LOG_DIR/looped_t${T}_run2.norm" \
            | head -10 > "$LOG_DIR/looped_t${T}_det.diff"
        echo "   diff head saved: $LOG_DIR/looped_t${T}_det.diff"
    fi
done

# ---------------------------------------------------------------------------
# leg 3: regression - T=1 looped vs stock, identical flags
# ---------------------------------------------------------------------------
SR="$LOG_DIR/stock_run.raw"
"$CLI" -m "$STOCK_GGUF" "${BASE_FLAGS[@]}" > "$SR" 2>&1; SRC=$?
if [ "$SRC" -ne 0 ]; then
    fail "regression stock run rc=$SRC"
else
    normalize "$SR" > "$LOG_DIR/stock_run.norm"
    if [ -s "$LOG_DIR/looped_t1_run1.norm" ]; then
        if diff -q "$LOG_DIR/looped_t1_run1.norm" "$LOG_DIR/stock_run.norm" > /dev/null; then
            pass "regression T=1 looped == stock (identical flags)"
        else
            fail "regression T=1 looped != stock"
            diff "$LOG_DIR/looped_t1_run1.norm" "$LOG_DIR/stock_run.norm" \
                | head -10 > "$LOG_DIR/regression.diff"
            echo "   diff head saved: $LOG_DIR/regression.diff"
        fi
    else
        fail "regression skipped: no T=1 looped output (leg 1 failed)"
    fi
fi

# ---------------------------------------------------------------------------
# leg 4: real MTP byte-equality - DEFERRED unless a sidecar GGUF is provided
# ---------------------------------------------------------------------------
if [ -n "$MTP_GGUF" ] && [ -s "$MTP_GGUF" ]; then
    M1="$LOG_DIR/mtp_on.raw"
    M0="$LOG_DIR/mtp_off.raw"
    "$CLI" -m "$MTP_GGUF" "${BASE_FLAGS[@]}" --spec-type draft-mtp > "$M1" 2>&1; MRC1=$?
    "$CLI" -m "$MTP_GGUF" "${BASE_FLAGS[@]}" > "$M0" 2>&1; MRC0=$?
    if [ "$MRC1" -eq 0 ] && [ "$MRC0" -eq 0 ]; then
        normalize "$M1" > "$LOG_DIR/mtp_on.norm"
        normalize "$M0" > "$LOG_DIR/mtp_off.norm"
        # anti-vacuity: the unified CLI chat path can exit with 0 generated
        # tokens on tiny fixtures; an empty-vs-empty diff proves nothing.
        GEN="$(sed -n '/^> /,$p' "$M0" | tail -n +2 | grep -vE '^\[|^$|Exiting' | wc -l | tr -d ' ')"
        if [ "$GEN" -eq 0 ]; then
            skip "MTP byte-equality vacuous on this fixture: llama-cli generated 0 tokens (chat-turn stop); losslessness is proven by tests/test-looped-mtp.cpp gate G at the API level"
        elif diff -q "$LOG_DIR/mtp_on.norm" "$LOG_DIR/mtp_off.norm" > /dev/null; then
            pass "MTP byte-equality: drafting on == off"
        else
            fail "MTP byte-equality: drafting on != off"
        fi
    else
        fail "MTP leg rc!=0 (on=$MRC1 off=$MRC0)"
    fi
else
    skip "real MTP byte-equality deferred: tiny GGUF has no nextn tensors and the calibrated sidecar (model-mtp.safetensors, 810MB) is a hardware-phase artifact; hand LOOPEDQWEN_MTP_GGUF=<path> to run this leg"
fi

# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------
echo ""
if [ "$FAILS" -eq 0 ]; then
    echo "HARNESS OK: all executed legs byte-identical (skips listed above)"
    exit 0
fi
echo "HARNESS FAILED: $FAILS failing leg(s)"
exit 1
