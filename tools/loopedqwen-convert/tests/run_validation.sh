#!/usr/bin/env bash
# LoopedQwen full validation sweep (leaf 05-validation).
#
# One command that proves the tree end-to-end on the CPU lane:
#   configure -> build -> unit suite -> converter pytest -> tiny fixtures ->
#   looped parity T=1..4 (decode rc + determinism + T=1-vs-stock text
#   identity) -> MTP smoke -> corruption/scope greps -> validation_report.md
#
# Usage:
#   bash tools/loopedqwen-convert/tests/run_validation.sh           # incremental build
#   bash tools/loopedqwen-convert/tests/run_validation.sh --clean   # rm -rf build-looped first
#
# Exit code = overall verdict (0 = all stages PASS/SKIP, 1 = at least one FAIL).
# Full logs tee to /tmp/loopedqwen-validation/; only excerpts land in the report.
# Idempotent: safe to re-run; does not rebuild from scratch unless --clean.
set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

BUILD_DIR="build-looped"
LOG_DIR="/tmp/loopedqwen-validation"
REPORT="tools/loopedqwen-convert/tests/validation_report.md"
FIXTURE_DIR="/tmp"

PASSED_STAGES=()
FAILED_STAGES=()
SKIPPED_STAGES=()
declare -A STAGE_DETAIL
declare -A STAGE_TIME

if [ "${1:-}" = "--clean" ]; then
    echo "=== --clean: removing $BUILD_DIR for full rebuild ==="
    rm -rf "$BUILD_DIR"
fi

mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR"/*.log

stage_begin() {
    STAGE_NAME="$1"
    STAGE_T0=$(date +%s)
    echo ""
    echo "=== [STAGE] $STAGE_NAME ==="
}

stage_pass() {
    local detail="${1:-}"
    PASSED_STAGES+=("$STAGE_NAME")
    STAGE_DETAIL[$STAGE_NAME]="$detail"
    STAGE_TIME[$STAGE_NAME]=$(( $(date +%s) - STAGE_T0 ))
    echo "[PASS] $STAGE_NAME  $detail"
}

stage_fail() {
    local detail="${1:-}"
    FAILED_STAGES+=("$STAGE_NAME")
    STAGE_DETAIL[$STAGE_NAME]="$detail"
    STAGE_TIME[$STAGE_NAME]=$(( $(date +%s) - STAGE_T0 ))
    echo "[FAIL] $STAGE_NAME  $detail"
}

stage_skip() {
    local detail="${1:-}"
    SKIPPED_STAGES+=("$STAGE_NAME")
    STAGE_DETAIL[$STAGE_NAME]="$detail"
    STAGE_TIME[$STAGE_NAME]=0
    echo "[SKIP] $STAGE_NAME  $detail"
}

# Normalize llama-cli console output for byte-comparison:
#  - drop the "model :" line (paths differ looped vs stock)
#  - drop timing lines (rates are noisy)
#  - strip backspace spinner animation frames (console chrome, not model output)
#  - strip spinner glyph characters, squeeze blank-line runs
# Safe for these fixtures: generated text is digit tokens only.
normalize_cli_output() {
    tr -d '\b' < "$1" \
        | sed -e '/^model  *:/d' -e '/t\/s/d' \
        | sed -e 's/[|\\/-]//g' \
        | awk 'NF || !blank++'
}

# ---------------------------------------------------------------------------
# Stage 1: configure + build (CPU lane)
# ---------------------------------------------------------------------------
stage_begin "1-build"
CMAKE_LOG="$LOG_DIR/build.log"
if cmake -B "$BUILD_DIR" -DGGML_NATIVE=ON > "$CMAKE_LOG" 2>&1 \
   && cmake --build "$BUILD_DIR" --target llama-cli llama-perplexity test-looped-config -j8 >> "$CMAKE_LOG" 2>&1; then
    for bin in llama-cli llama-perplexity test-looped-config; do
        if [ ! -x "$BUILD_DIR/bin/$bin" ]; then
            stage_fail "binary missing: $BUILD_DIR/bin/$bin"
            break
        fi
    done
    if [ -x "$BUILD_DIR/bin/test-looped-config" ]; then
        stage_pass "targets llama-cli llama-perplexity test-looped-config built (log: $CMAKE_LOG)"
    fi
else
    stage_fail "cmake configure/build failed (log: $CMAKE_LOG)"
fi

# ---------------------------------------------------------------------------
# Stage 2: looped-config unit suite
# ---------------------------------------------------------------------------
stage_begin "2-unit-looped-config"
UNIT_LOG="$LOG_DIR/unit.log"
UNIT_OUT=$("$BUILD_DIR/bin/test-looped-config" 2>&1 | tee "$UNIT_LOG")
UNIT_FAILS=$(printf '%s\n' "$UNIT_OUT" | grep -oE '[0-9]+ failures' | grep -oE '[0-9]+' | tail -1)
UNIT_CHECKS=$(printf '%s\n' "$UNIT_OUT" | grep -oE '[0-9]+ checks' | grep -oE '[0-9]+' | tail -1)
if [ "${UNIT_FAILS:-1}" = "0" ] && [ -n "${UNIT_CHECKS:-}" ]; then
    stage_pass "$UNIT_CHECKS checks, $UNIT_FAILS failures"
else
    stage_fail "unit suite not clean (log: $UNIT_LOG)"
fi

# ---------------------------------------------------------------------------
# Stage 3: converter pytest suite
# ---------------------------------------------------------------------------
stage_begin "3-converter-pytest"
PYTEST_LOG="$LOG_DIR/pytest.log"
if pytest tools/loopedqwen-convert/tests/ -q > "$PYTEST_LOG" 2>&1; then
    PY_PASS=$(grep -oE '[0-9]+ passed' "$PYTEST_LOG" | tail -1)
    stage_pass "$PY_PASS (log: $PYTEST_LOG)"
else
    stage_fail "pytest failures (log: $PYTEST_LOG)"
fi

# ---------------------------------------------------------------------------
# Stage 4: tiny fixture generation
# ---------------------------------------------------------------------------
stage_begin "4-tiny-fixtures"
FIX_LOG="$LOG_DIR/fixtures.log"
if python3 tools/loopedqwen-convert/make_tiny_gguf.py --out "$FIXTURE_DIR/tiny.gguf" > "$FIX_LOG" 2>&1 \
   && [ -s "$FIXTURE_DIR/tiny-stock.gguf" ] && [ -s "$FIXTURE_DIR/tiny-looped.gguf" ]; then
    STOCK_BYTES=$(wc -c < "$FIXTURE_DIR/tiny-stock.gguf" | tr -d ' ')
    LOOPED_BYTES=$(wc -c < "$FIXTURE_DIR/tiny-looped.gguf" | tr -d ' ')
    stage_pass "tiny-stock.gguf ${STOCK_BYTES}B, tiny-looped.gguf ${LOOPED_BYTES}B"
else
    stage_fail "make_tiny_gguf.py failed (log: $FIX_LOG)"
fi

# ---------------------------------------------------------------------------
# Stage 5: looped parity T=1..4 (decode rc + determinism + T=1 vs stock)
# ---------------------------------------------------------------------------
stage_begin "5-parity-sweep"
PARITY_LOG="$LOG_DIR/parity.log"
: > "$PARITY_LOG"
CLI_ARGS=(-m "$FIXTURE_DIR/tiny-looped.gguf" -p "1 2 3" -n 8 --temp 0 -ngl 0 -st)
PARITY_OK=1
PARITY_SUMMARY=""

for T in 1 2 3 4; do
    OUT1="$LOG_DIR/looped_t${T}_run1.raw"
    OUT2="$LOG_DIR/looped_t${T}_run2.raw"
    LLAMA_LOOPED_PASSES=$T "$BUILD_DIR/bin/llama-cli" "${CLI_ARGS[@]}" > "$OUT1" 2>&1
    RC1=$?
    LLAMA_LOOPED_PASSES=$T "$BUILD_DIR/bin/llama-cli" "${CLI_ARGS[@]}" > "$OUT2" 2>&1
    RC2=$?
    if [ "$RC1" -ne 0 ] || [ "$RC2" -ne 0 ]; then
        echo "T=$T rc1=$RC1 rc2=$RC2" >> "$PARITY_LOG"
        PARITY_SUMMARY+="T=$T rc!=0(r1=$RC1,r2=$RC2); "
        PARITY_OK=0
        continue
    fi
    normalize_cli_output "$OUT1" > "$LOG_DIR/looped_t${T}_run1.norm"
    normalize_cli_output "$OUT2" > "$LOG_DIR/looped_t${T}_run2.norm"
    if diff -q "$LOG_DIR/looped_t${T}_run1.norm" "$LOG_DIR/looped_t${T}_run2.norm" > /dev/null; then
        echo "T=$T rc=0,0 determinism=IDENTICAL" >> "$PARITY_LOG"
        PARITY_SUMMARY+="T=$T rc=0 det=ok; "
    else
        echo "T=$T rc=0,0 determinism=DIFFERS" >> "$PARITY_LOG"
        diff "$LOG_DIR/looped_t${T}_run1.norm" "$LOG_DIR/looped_t${T}_run2.norm" >> "$PARITY_LOG" 2>&1
        PARITY_SUMMARY+="T=$T det=DIFFERS; "
        PARITY_OK=0
    fi
done

# stock baseline decode
STOCK_OUT="$LOG_DIR/stock_run1.raw"
"$BUILD_DIR/bin/llama-cli" -m "$FIXTURE_DIR/tiny-stock.gguf" -p "1 2 3" -n 8 --temp 0 -ngl 0 -st > "$STOCK_OUT" 2>&1
STOCK_RC=$?
if [ "$STOCK_RC" -eq 0 ]; then
    PARITY_SUMMARY+="stock rc=0; "
else
    PARITY_SUMMARY+="stock rc=$STOCK_RC; "
    PARITY_OK=0
fi

# T=1 vs stock text-level identity (looped T=1 must decode like the stock graph)
if [ "$STOCK_RC" -eq 0 ] && [ -s "$LOG_DIR/looped_t1_run1.norm" ]; then
    normalize_cli_output "$STOCK_OUT" > "$LOG_DIR/stock_run1.norm"
    if diff -q "$LOG_DIR/looped_t1_run1.norm" "$LOG_DIR/stock_run1.norm" > /dev/null; then
        echo "T1_vs_stock=IDENTICAL" >> "$PARITY_LOG"
        PARITY_SUMMARY+="T1-vs-stock=IDENTICAL; "
    else
        echo "T1_vs_stock=DIFFERS" >> "$PARITY_LOG"
        diff "$LOG_DIR/looped_t1_run1.norm" "$LOG_DIR/stock_run1.norm" >> "$PARITY_LOG" 2>&1
        PARITY_SUMMARY+="T1-vs-stock=DIFFERS; "
        PARITY_OK=0
    fi
fi

if [ "$PARITY_OK" -eq 1 ]; then
    stage_pass "$PARITY_SUMMARY(log: $PARITY_LOG)"
else
    stage_fail "$PARITY_SUMMARY(log: $PARITY_LOG)"
fi

# ---------------------------------------------------------------------------
# Stage 6: perplexity smoke (tiny fixture: tokenizes to ~0 tokens, rc check only)
# ---------------------------------------------------------------------------
stage_begin "6-perplexity-smoke"
PPL_LOG="$LOG_DIR/perplexity.log"
if "$BUILD_DIR/bin/llama-perplexity" -m "$FIXTURE_DIR/tiny-looped.gguf" -f "$LOG_DIR/parity.log" -ngl 0 > "$PPL_LOG" 2>&1; then
    stage_pass "llama-perplexity rc=0 on looped fixture (no real perplexity: tiny fixture tokenizes to 0 tokens)"
else
    stage_fail "llama-perplexity nonzero rc (log: $PPL_LOG)"
fi

# ---------------------------------------------------------------------------
# Stage 7: MTP byte-equality + acceptance smoke
# ---------------------------------------------------------------------------
stage_begin "7-mtp-byte-equality"
if ls "$FIXTURE_DIR"/tiny-mtp*.gguf >/dev/null 2>&1 || [ -f "$FIXTURE_DIR/model-mtp.safetensors" ]; then
    stage_fail "MTP fixtures present but MTP stage not implemented in this sweep - escalate"
else
    stage_skip "deferred to hardware phase: no real MTP sidecar fixture (model-mtp.safetensors 810MB) exists on CPU box; looped-graph MTP path covered by unit suite only"
fi

# ---------------------------------------------------------------------------
# Stage 8: corruption grep + scope diffs (Integration Test item 6, R8)
# ---------------------------------------------------------------------------
stage_begin "8-corruption-and-scope-greps"
GREP_LOG="$LOG_DIR/greps.log"
: > "$GREP_LOG"
GREP_HITS=$(grep -rIn '^[[:space:]]*[0-9]\+|' src/ tools/ 2>/dev/null | tee -a "$GREP_LOG" | wc -l | tr -d ' ')
Q35_DIFF=$(git diff -- src/models/qwen35.cpp | wc -l | tr -d ' ')
GATE_DIFF=$(git diff --name-only -- \
    tools/loopedqwen-convert/tests/conftest.py \
    tools/loopedqwen-convert/tests/test_convert_roundtrip.py \
    tools/loopedqwen-convert/make_tiny_gguf.py \
    src/models/qwen35-looped.cpp src/models/qwen35-looped.h \
    | tee -a "$GREP_LOG" | wc -l | tr -d ' ')
GATE_STATUS=$(git status --porcelain -- \
    tools/loopedqwen-convert/tests/conftest.py \
    tools/loopedqwen-convert/tests/test_convert_roundtrip.py \
    tools/loopedqwen-convert/make_tiny_gguf.py \
    src/models/qwen35-looped.cpp src/models/qwen35-looped.h \
    | grep -c '^??' | tr -d ' ')
SCOPE_OK=1
SCOPE_SUMMARY="corruption-hits=$GREP_HITS; qwen35.cpp-diff-lines=$Q35_DIFF; gate-test-diffs=$GATE_DIFF; gate-test-untracked=$GATE_STATUS"
if [ "$GREP_HITS" -ne 0 ]; then SCOPE_OK=0; fi
if [ "$Q35_DIFF" -ne 0 ]; then SCOPE_OK=0; fi
if [ "$GATE_DIFF" -ne 0 ] || [ "$GATE_STATUS" -ne 0 ]; then SCOPE_OK=0; fi
if [ "$SCOPE_OK" -eq 1 ]; then
    stage_pass "$SCOPE_SUMMARY"
else
    stage_fail "$SCOPE_SUMMARY (log: $GREP_LOG)"
fi

# ---------------------------------------------------------------------------
# Report emit
# ---------------------------------------------------------------------------
stage_begin "9-report-emit"
REPORT_TS=$(date '+%Y-%m-%d %H:%M:%S %Z')
GIT_HEAD=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
GIT_BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)

overall_ok=1
verdict_line() {
    local st="$1"
    case "$st" in
        PASS) echo "PASS" ;;
        FAIL) echo "**FAIL**"; overall_ok=0 ;;
        SKIP) echo "SKIPPED" ;;
    esac
}

{
    echo "# LoopedQwen Validation Report"
    echo ""
    echo "- Generated: $REPORT_TS"
    echo "- Tree: $GIT_BRANCH @ $GIT_HEAD (worktree: prismml-llama.cpp)"
    echo "- Build dir: $BUILD_DIR (incremental unless --clean)"
    echo "- Overall verdict: $(if [ ${#FAILED_STAGES[@]} -eq 0 ]; then echo 'ALL GREEN'; else echo 'FAILURES PRESENT'; fi)"
    echo ""
    echo "## Stage results"
    echo ""
    echo "| # | Stage | Verdict | Detail | Sec |"
    echo "|---|-------|---------|--------|-----|"
    local_i=0
    for name in "1-build" "2-unit-looped-config" "3-converter-pytest" "4-tiny-fixtures" "5-parity-sweep" "6-perplexity-smoke" "7-mtp-byte-equality" "8-corruption-and-scope-greps" "9-report-emit"; do
        local_i=$((local_i+1))
        if printf '%s\n' "${PASSED_STAGES[@]:-}" | grep -qx "$name"; then v=PASS
        elif printf '%s\n' "${SKIPPED_STAGES[@]:-}" | grep -qx "$name"; then v=SKIP
        elif printf '%s\n' "${FAILED_STAGES[@]:-}" | grep -qx "$name"; then v=FAIL
        else v=PROGRESS; fi
        if [ "$v" = PROGRESS ]; then verdict="wrote report (self-row)"; else verdict=$(verdict_line $v); fi
        echo "| $local_i | $name | $verdict | ${STAGE_DETAIL[$name]:-not run} | ${STAGE_TIME[$name]:-0} |"
    done
    echo ""
    echo "## Key numbers"
    echo ""
    echo "- Unit suite: ${STAGE_DETAIL[2-unit-looped-config]:-n/a}"
    echo "- Converter pytest: ${STAGE_DETAIL[3-converter-pytest]:-n/a}"
    echo "- Fixture sizes: ${STAGE_DETAIL[4-tiny-fixtures]:-n/a}"
    echo "- Parity sweep: ${STAGE_DETAIL[5-parity-sweep]:-n/a}"
    echo "- Corruption grep hits: ${GREP_HITS:-n/a} (must be 0)"
    echo "- git diff src/models/qwen35.cpp: $Q35_DIFF lines (R8: must be 0)"
    echo "- Gate-test file diffs: $GATE_DIFF modified, $GATE_STATUS untracked (must be 0)"
    echo ""
    echo "## Known limitations (CPU box)"
    echo ""
    echo "- Numeric golden-logit parity (max-abs-diff < 1e-3 / T=1 < 1e-6) NOT runnable here:"
    echo "  torch absent and the golden-harness leaf is deferred. The generator is"
    echo "  deterministic-seeded, so the sweep checks self-consistency instead:"
    echo "  decode rc, byte-identical determinism per T, and T=1 vs stock text identity."
    echo "- MTP byte-equality with the real v3.1.2 sidecar: hardware phase."
    echo "- Tiny fixture tokenizes to 0 tokens: perplexity stage is an rc smoke only."
    echo ""
    echo "Full logs: $LOG_DIR/"
} > "$REPORT" 2>&1

if [ ${#FAILED_STAGES[@]} -eq 0 ]; then
    stage_pass "wrote $REPORT"
else
    stage_fail "wrote $REPORT with FAIL stages"
fi

echo ""
echo "=== SWEEP VERDICT: $(if [ ${#FAILED_STAGES[@]} -eq 0 ]; then echo 'ALL GREEN'; else echo "FAILURES: ${FAILED_STAGES[*]}"; fi) ==="
echo "Report: $REPORT"
if [ ${#FAILED_STAGES[@]} -ne 0 ]; then exit 1; fi
exit 0
