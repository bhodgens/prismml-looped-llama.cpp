#!/usr/bin/env bash
# gate-suite.sh - build the test suite and run the suite gate cells.
#
# The gate fails when:
#   * a test source does not compile
#   * a run stops before its expected case count (abort, early exit, skipped cases)
#   * an op does not write its destination tensor
#
# Rules and rationale: docs/gate-integrity.md
#
# usage: scripts/gate-suite.sh
#   GATE_BUILD   build directory       (default: <repo>/build)
#   GATE_JOBS    parallel compile jobs (default: number of CPUs)
#   GATE_SEED    test-backend-ops seed (default: 20260101)
#   GATE_LOGDIR  log directory         (default: <repo>/.scratch/gate-suite/<utc stamp>)
#   GATE_CELLS   run only these cells, comma separated
#   GATE_SKIP    skip these cells, comma separated

set -uo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
BUILD=${GATE_BUILD:-$ROOT/build}
JOBS=${GATE_JOBS:-$( (sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4) )}
SEED=${GATE_SEED:-20260101}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOGDIR=${GATE_LOGDIR:-$ROOT/.scratch/gate-suite/$STAMP}

# Expected case counts. A filtered sweep must report exactly this count.
# Update a number only when the filter or the case list changes on purpose.
COUNT_BO_SSM_CONV=77
COUNT_BO_FA_MASK_SHARED=2
COUNT_BO_MUL_MAT_SMALL=297

mkdir -p "$LOGDIR"

FAILED=()
ROWS=()
CURRENT=""

note() { printf 'gate: %s\n' "$*" >&2; }

cell_selected() {
    local name=$1
    if [ -n "${GATE_CELLS:-}" ]; then
        case ",$GATE_CELLS," in *",$name,"*) ;; *) return 1 ;; esac
    fi
    if [ -n "${GATE_SKIP:-}" ]; then
        case ",$GATE_SKIP," in *",$name,"*) return 1 ;; esac
    fi
    return 0
}

pass() {
    ROWS+=("ok    $CURRENT")
    note "$CURRENT: ok"
}

fail() {
    local reason=$1
    FAILED+=("$CURRENT: $reason")
    ROWS+=("FAIL  $CURRENT: $reason")
    note "$CURRENT: FAIL: $reason"
    note "$CURRENT: log $LOGDIR/$CURRENT.log"
}

# first_error FILE - print the first compiler diagnostic with a file and line
first_error() {
    grep -m1 -E '(^|\.\./)[^ :]+\.(c|cc|cpp|cxx|h|hh|hpp|hxx):[0-9]+(:[0-9]+)?: (fatal )?error' "$1" 2>/dev/null ||
        grep -m1 -E '(fatal )?error:' "$1" 2>/dev/null ||
        echo "no diagnostic line in the log"
}

# first_failure FILE - print the first failing case line, with the cause
first_failure() {
    if grep -q 'dst not written' "$1" 2>/dev/null; then
        grep -m1 'dst not written' "$1" | cut -c1-160
        return 0
    fi
    grep -m1 -E 'compare failed|ERR =|NaN at index|not deterministic|FAIL' "$1" 2>/dev/null |
        sed 's/\x1b\[[0-9;]*m//g' | cut -c1-160
}

# ---------------------------------------------------------------------------
# stage 1: configure
#
# LLAMA_BUILD_EXAMPLES is off: the pocs/ directory is not in this tree, so a
# configure with examples on fails before the tests are reached. The app build
# is not part of the suite gate.
# ---------------------------------------------------------------------------
CURRENT=configure
if cell_selected "$CURRENT"; then
    LOG=$LOGDIR/$CURRENT.log
    if ! cmake -S "$ROOT" -B "$BUILD" \
            -DLLAMA_BUILD_TESTS=ON \
            -DLLAMA_BUILD_EXAMPLES=OFF \
            -DCMAKE_BUILD_TYPE=Release >"$LOG" 2>&1; then
        fail "cmake configure failed: $(first_error "$LOG")"
    elif ! grep -q '^LLAMA_BUILD_TESTS:BOOL=ON' "$BUILD/CMakeCache.txt" 2>/dev/null; then
        fail "LLAMA_BUILD_TESTS is not ON in $BUILD/CMakeCache.txt"
    else
        pass
    fi
fi

if [ ${#FAILED[@]} -ne 0 ]; then
    note "configure failed, no cell can run"
fi

# ---------------------------------------------------------------------------
# stage 2: build every test target
# ---------------------------------------------------------------------------
list_test_targets() {
    if [ -f "$BUILD/build.ninja" ]; then
        ninja -C "$BUILD" -t targets all 2>/dev/null | sed -n 's/^\(test-[A-Za-z0-9_.-]*\):.*/\1/p'
    else
        make -C "$BUILD" help 2>/dev/null | sed -n 's/^\.\.\. \(test-[A-Za-z0-9_.-]*\)$/\1/p'
    fi | sort -u
}

CURRENT=build
if [ ${#FAILED[@]} -eq 0 ] && cell_selected "$CURRENT"; then
    LOG=$LOGDIR/$CURRENT.log
    TARGETS=$(list_test_targets)
    if [ -z "$TARGETS" ]; then
        fail "no test targets found in $BUILD (configure did not create them)"
    else
        note "building $(printf '%s\n' "$TARGETS" | wc -l | tr -d ' ') test targets"
        # shellcheck disable=SC2086
        if ! cmake --build "$BUILD" --target $TARGETS -j "$JOBS" >"$LOG" 2>&1; then
            fail "compile error: $(first_error "$LOG")"
        else
            MISSING=""
            for t in $TARGETS; do
                if [ ! -x "$BUILD/bin/$t" ]; then
                    MISSING="$MISSING $t"
                fi
            done
            if [ -n "$MISSING" ]; then
                fail "targets built but no binary in $BUILD/bin:$MISSING"
            else
                pass
            fi
        fi
    fi
fi

# ---------------------------------------------------------------------------
# stage 3: cells
# ---------------------------------------------------------------------------

# run_logged NAME COMMAND... - run in the build dir, capture to the cell log
run_cell_log() {
    ( cd "$BUILD" && "$@" ) >"$LOG" 2>&1
}

# check_exit LOG STATUS - fail on a non-zero status, name the abort when seen
check_exit() {
    local log=$1 status=$2
    if [ "$status" -ne 0 ]; then
        local hint="exit $status"
        if [ "$status" -gt 128 ]; then
            hint="exit $status (signal $((status - 128)), the run did not finish)"
        fi
        if grep -q 'GGML_ASSERT\|GGML_ABORT' "$log"; then
            hint="$hint, GGML_ASSERT/GGML_ABORT: $(grep -m1 'GGML_ASSERT\|GGML_ABORT' "$log" | cut -c1-160)"
        fi
        echo "$hint"
        return 1
    fi
    return 0
}

# cell_backend_ops NAME EXPECTED ARGS... - parse the [gate] completion line
cell_backend_ops() {
    local name=$1 expected=$2
    shift 2
    CURRENT=$name
    cell_selected "$name" || return 0
    LOG=$LOGDIR/$name.log

    run_cell_log "$BUILD/bin/test-backend-ops" test -b CPU --seed "$SEED" "$@"
    local status=$?

    local marker
    marker=$(grep -m1 '^\[gate\] cases_run=' "$LOG")
    if [ -z "$marker" ]; then
        # no marker: the run stopped before the end, name the reason
        if ! REASON=$(check_exit "$LOG" "$status"); then
            fail "$REASON"
        else
            fail "no completion marker ([gate] cases_run=...) in the log: the run stopped early"
        fi
        return 0
    fi
    local run failedn
    run=$(printf '%s\n' "$marker" | sed -n 's/.*cases_run=\([0-9]*\).*/\1/p')
    failedn=$(printf '%s\n' "$marker" | sed -n 's/.*cases_failed=\([0-9]*\).*/\1/p')
    if [ "$run" != "$expected" ]; then
        fail "reported $run cases, expected $expected (exit $status)"
        return 0
    fi
    if [ "${failedn:-1}" -ne 0 ]; then
        fail "$failedn of $run cases failed: $(first_failure "$LOG")"
        return 0
    fi
    if [ "$status" -ne 0 ]; then
        fail "no case failed but the run exited $status"
        return 0
    fi
    pass
}

# cell_regex NAME PATTERN ARGS... - require exit 0 and the summary pattern
cell_regex() {
    local name=$1 pattern=$2
    shift 2
    CURRENT=$name
    cell_selected "$name" || return 0
    LOG=$LOGDIR/$name.log

    run_cell_log "$@"
    local status=$?
    if ! REASON=$(check_exit "$LOG" "$status"); then
        fail "$REASON"
        return 0
    fi
    if ! grep -Eq "$pattern" "$LOG"; then
        fail "no summary line matching '$pattern': the run stopped early"
        return 0
    fi
    pass
}

# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
finish() {
    printf '\n--- gate summary ---\n'
    if [ ${#ROWS[@]} -gt 0 ]; then
        for row in "${ROWS[@]}"; do printf '%s\n' "$row"; done
    fi

    if [ ${#FAILED[@]} -ne 0 ]; then
        printf '\nGATE FAIL: %d cell(s) failed\n' "${#FAILED[@]}"
        for f in "${FAILED[@]}"; do printf '  %s\n' "$f"; done
        printf 'logs: %s\n' "$LOGDIR"
        exit 1
    fi

    printf '\nGATE PASS: %d cells, logs %s\n' "${#ROWS[@]}" "$LOGDIR"
    exit 0
}

# a run that cannot build must not run cells: they would test a stale binary
if [ ${#FAILED[@]} -ne 0 ]; then
    note "build did not complete, cells are not run"
    ROWS+=("skip  cells (build did not complete)")
    finish
fi

# ggml backends: CPU only, so the sweep is deterministic and short
cell_backend_ops bo-ssm-conv            "$COUNT_BO_SSM_CONV"       -o SSM_CONV
cell_backend_ops bo-flash-attn-mask-shared "$COUNT_BO_FA_MASK_SHARED" -o FLASH_ATTN_EXT -p mask_shared
cell_backend_ops bo-mul-mat-small       "$COUNT_BO_MUL_MAT_SMALL"  -o MUL_MAT -p 'm=16,n=1,k=256'

cell_regex quantize-fns '^0 tests failed$' "$BUILD/bin/test-quantize-fns" -v
cell_regex flash-attn-posmask '^cases: [0-9]+, passed: [0-9]+, failed: 0$' "$BUILD/bin/test-flash-attn-posmask"
cell_regex looped-config '^[0-9]+ checks, 0 failures$' "$BUILD/bin/test-looped-config"
cell_regex looped-lora '^issue #19 loop-lora gates: [0-9]+ checks, 0 failures$' "$BUILD/bin/test-looped-lora" \
    tests/tiny-looped-nonzero.gguf tests/tiny-looped-mixer.gguf tests/tiny-looped.gguf tests/tiny-stock.gguf
cell_regex looped-mtp '^issue #21 staged-mtp gates: [0-9]+ checks, 0 failures$' "$BUILD/bin/test-looped-mtp" tests/mtp-looped.gguf
cell_regex kvq-codec '^cases: [0-9]+, passed: [0-9]+, failed: 0$' "$BUILD/bin/test-kvq-codec"
cell_regex kvq-store '^== [0-9]+ passed, 0 failed ==$' "$BUILD/bin/test-kvq-store"
cell_regex kvq-autobits '^kvq-auto-bits: PASS' "$BUILD/bin/test-kvq-autobits"
cell_regex kvq-f16tiles '^OK$' "$BUILD/bin/test-kvq-f16tiles"
# test-kvq-quality-band reads scripts/kvq-parity.sh through git rev-parse, so it
# needs the real checkout. Run it under ctest, not here.

finish
