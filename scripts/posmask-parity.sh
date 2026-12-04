#!/usr/bin/env bash
# posmask E2E parity gate (leaf 00T, issue #8, master.md Integration Test 2).
#
# Compares greedy token streams with LLAMA_ATTN_POS_MASK_DISABLE=1 (dense
# mask path, always) vs unset (posmask path when implemented). posmask is a
# representation change, not a math change: streams must be identical.
#
# While the tree predates leaf 01/03 the unset side also runs the dense path,
# so this trivially PASSES today. That is the correct gate state: the script
# is the harness, leaf 04 makes it meaningful by running it post-implementation.
#
# usage: scripts/posmask-parity.sh [build-dir]
#   build-dir: cmake build with bin/llama-cli (default: ./build)
#
# Model fixtures: tiny loopedqwen GGUFs via tools/loopedqwen-convert/
# make_tiny_gguf.py (stock + looped flavors), generated into
# build/tests/posmask-tiny/ if absent.

set -euo pipefail

BUILD_DIR="${1:-build}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLI="$BUILD_DIR/bin/llama-cli"
GEN="$ROOT/tools/loopedqwen-convert/make_tiny_gguf.py"
FIXDIR="$BUILD_DIR/tests/posmask-tiny"
PROMPTS=("The quick brown fox" "Once upon a time" "function fibonacci(n) {" "Q: What is the capital of France?")
N_PREDICT=64
TOLERANCE=token-id-equality

[[ -x "$CLI" ]] || { echo "parity: missing $CLI (build with -DLLAMA_BUILD_TESTS=ON first)" >&2; exit 2; }

# --- fixtures ---
if [[ ! -f "$FIXDIR/tiny-looped.gguf" ]]; then
    echo "parity: generating tiny gguf fixtures in $FIXDIR"
    command -v python3 >/dev/null || { echo "parity: python3 required for fixtures" >&2; exit 2; }
    mkdir -p "$FIXDIR"
    python3 "$GEN" --out "$FIXDIR/tiny.gguf" --flavor both --seed 7
fi
STOCK="$FIXDIR/tiny-stock.gguf"
LOOPED="$FIXDIR/tiny-looped.gguf"
[[ -f "$STOCK" ]] || { echo "parity: no stock fixture ($STOCK)" >&2; exit 2; }
[[ -f "$LOOPED" ]] || LOOPED=""

# --- one greedy run; prints raw generated text to a file ---
# llama-cli paints a "Loading model..." spinner on stdout with CR/backspaces
# that is timing-dependent. normalize before compare: strip CR/backspace/ANSI
# and drop the spinner line, so what remains is the token stream region only.
run_cli() {
    local model="$1" log="$2" prompt="$3"
    shift 3
    # C3 env check is getenv-presence: DISABLE=0 would still disable. unset for the on side.
    local pmenv=(LLAMA_ATTN_POS_MASK_DISABLE=1)
    [[ "$DISABLE_VAL" == "0" ]] && pmenv=(-u LLAMA_ATTN_POS_MASK_DISABLE)
    env "${pmenv[@]}" \
        "$CLI" -m "$model" -p "$prompt" -ngl 0 -c 512 -n "$N_PREDICT" \
             --temp 0 --seed 42 -fa on --single-turn --no-display-prompt \
             --no-context-shift "$@" 2>/dev/null \
        | tr -d '\r\b' \
        | sed -e 's/\x1b\[[0-9;]*[a-zA-Z]//g' -e '/Loading model\.\.\./d' > "$log"
}

FAILED=0
COMPARES=0

compare_config() {
    local model="$1" label="$2"
    shift 2
    local i
    for i in "${!PROMPTS[@]}"; do
        local prompt="${PROMPTS[$i]}"
        DISABLE_VAL=1 run_cli "$model" "$FIXDIR/${label}.off.$i" "$prompt" "$@"
        DISABLE_VAL=0 run_cli "$model" "$FIXDIR/${label}.on.$i"  "$prompt" "$@"
        if cmp -s "$FIXDIR/${label}.off.$i" "$FIXDIR/${label}.on.$i"; then
            echo "  ok: $label prompt$i"
        else
            echo "  FAIL: $label prompt$i token streams differ ($TOLERANCE)"
            diff "$FIXDIR/${label}.off.$i" "$FIXDIR/${label}.on.$i" | head -5 || true
            FAILED=$((FAILED + 1))
        fi
        COMPARES=$((COMPARES + 1))
    done
}

echo "== posmask parity (DISABLE=1 vs unset, greedy n=$N_PREDICT) =="

# --- graph-reuse kpos refresh probe (master Test Gate row 8) ---
# repeated identical requests against one llama-cli process are not possible;
# sequential identical runs on the same model file with context reuse OFF must
# still agree; the server-side reuse probe runs in leaf 04's integration pass.
probe_repeat() {
    local model="$1"
    DISABLE_VAL=0 run_cli "$model" "$FIXDIR/repeat.a" "${PROMPTS[0]}"
    DISABLE_VAL=0 run_cli "$model" "$FIXDIR/repeat.b" "${PROMPTS[0]}"
    if cmp -s "$FIXDIR/repeat.a" "$FIXDIR/repeat.b"; then
        echo "  ok: repeat-run determinism"
    else
        echo "  FAIL: repeat runs diverge (greedy must not)"
        FAILED=$((FAILED + 1))
    fi
    COMPARES=$((COMPARES + 1))
}

echo "[stock qwen35]"
compare_config "$STOCK" stock
probe_repeat "$STOCK"

if [[ -n "$LOOPED" ]]; then
    echo "[looped qwen35_looped]"
    compare_config "$LOOPED" looped
    probe_repeat "$LOOPED"
    # T=2/T=3 replay configs (looped pass counts) exercised by leaf 04 with
    # --mtp and looped T knobs once CLI flags are pinned; here the base
    # looped run is the smoke cell.
fi

echo
if [[ $FAILED -gt 0 ]]; then
    echo "parity: FAIL ($FAILED/$COMPARES comparisons diverged)"
    exit 1
fi
echo "parity: PASS ($COMPARES comparisons, token-id equality)"
