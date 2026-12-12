#!/usr/bin/env bash
# loopmax-kvspike.sh - paired A/B driver for the LoopMax KV-conditioning spike
# (plans/loopmax-fold/03-kv-conditioning-spike.md, issue #30).
#
# Question: does LLAMA_MTP_KVCOND=1 (draft attends on the target's final-pass KV
# rows, leaf 02 mechanism A) lift tau past 2.38 on the ship config?
#
# Runs ON the GPU host (socrates V100). Canonical chat harness only (WS51):
# POST /v1/chat/completions, temp 0, seed 42, 96 tokens, n>=5 prompts. Acceptance
# from the server "draft acceptance = ... mean len = ..." line only (tau = mean
# len); the statistics #acc line overcounts on the looped arch. Arms are paired
# and interleaved per rep (WS22); env gate reads per build, so one server per
# (arm, rep) with the gate set at launch is the pairing unit.
#
# Vacuity gates (03 section 5), enforced here:
#   G1 ON reps must log "kvcond: bound pass=... slot=... rows=..." rows>0
#   G2 T=1 control with KVCOND=1 must byte-match plain T=1 output, no bound line
#   G3 OFF reps must contain zero bound lines
#   G6 OFF-arm median tau within 2.28 +/- 0.15 or the run is NOT-COMPARABLE
#
# gh105 harness rules: failed chat calls are FAIL rows (G4-VOID-COUNT), counted
# and never averaged; G2 parses content OR reasoning_content (gh104 map) and
# voids on >20% empty-text rows so equality can never pass empty-vs-empty.
# Batch barriers, if added, must wait tracked client pids - a bare `wait` also
# waits for the backgrounded server and opens the barrier only when it dies.
#
# usage: loopmax-kvspike.sh <build-dir> <model.gguf> <tag> [--reps N] [--dry-run] [--check-impl]
#   --dry-run    print the full plan, touch no GPU (board-safe)
#   --check-impl assert the KVCOND gate exists in this build before burning a window
#
# Outputs: $KVSPIKE_LOGDIR/$TAG/{server.<arm>.<rep>.log, tau.<arm>.<rep>.txt,
#          responses.<arm>.<rep>.jsonl, gates.txt, summary.txt, STATUS}
# STATUS = DONE | DONE-GATES-FAILED | DONE-DRYRUN | FAILED:<reason>
# Exit: 0 complete with gates green, 1 gate voids, 2 infra.

set -uo pipefail

die() {
    echo "kvspike: $*" >&2
    [[ -d "${OUT:-}" ]] && echo "FAILED:$*" > "$OUT/STATUS"
    exit 2
}

BUILD=${1:-}
MODEL=${2:-}
TAG=${3:-}
if [[ $# -ge 3 ]]; then shift 3; else echo "usage: loopmax-kvspike.sh <build-dir> <model.gguf> <tag> [opts]" >&2; exit 2; fi
[[ -x "$BUILD/bin/llama-server" ]] || die "llama-server not found at $BUILD/bin/llama-server"
[[ -f "$MODEL" ]] || die "model $MODEL not found"

REPS=3
DRY_RUN=0
CHECK_IMPL=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --reps)       REPS=$2; shift 2 ;;
        --dry-run)    DRY_RUN=1; shift ;;
        --check-impl) CHECK_IMPL=1; shift ;;
        *) die "unknown option $1" ;;
    esac
done

KVSPIKE_LOGDIR=${KVSPIKE_LOGDIR:-$HOME/llm-benchmarks/results}
OUT="$KVSPIKE_LOGDIR/$TAG"
mkdir -p "$OUT"
echo "RUNNING" > "$OUT/STATUS"

PORT_BASE=${KVSPIKE_PORT_BASE:-45611}   # unique band; we kill only our own ports
CTX=${KVSPIKE_CTX:-4096}
N_PREDICT=${KVSPIKE_N_PREDICT:-96}
SERVER_WAIT=${KVSPIKE_SERVER_WAIT:-240}
# the kvcond bound line is library LLAMA_LOG_INFO = server verbosity 4
# (common_log_get_verbosity maps INFO to LOG_LEVEL_TRACE); the -lv 3 default hides it
LV=${KVSPIKE_LV:-4}
BAR_TAU=2.38                            # promote bar: 2.28 + 0.10 (issue #30)
BASE_LO=2.13; BASE_HI=2.43              # G6 band: 2.28 +/- 0.15

# 6 deterministic prompts (n>=5 rule), mixed prose/code
PROMPTS=(
    "Explain how a KV cache works in a transformer decoder, in one tight paragraph."
    "Write a Python function that buckets timestamps into hour-of-day bins, timezone-aware."
    "Summarize why speculative decoding helps decode latency and when it stops helping."
    "Refactor this: a nested if/else that assigns shipping tiers by weight and country."
    "What are the tradeoffs between bf16 and fp8 weights for a 27B model on 32GB VRAM?"
    "Draft three release notes bullets for a llama.cpp fork that added looped inference."
)

server_cmd() { # $1=T $2=kvcond(on|off) $3=port -> echo the launch line
    local t=$1 kc=$2 port=$3
    local -a envs=()
    # on/off split: presence-checked gate style; OFF must UNSET the var, not set 0
    # (env option order: -u must precede name=value operands)
    if [[ "$kc" == on ]]; then
        envs=(LLAMA_MTP_KVCOND=1)
    else
        envs=(-u LLAMA_MTP_KVCOND)
    fi
    envs+=(CUDA_VISIBLE_DEVICES=0 "LLAMA_LOOPED_PASSES=$t")
    printf 'env'
    for e in "${envs[@]}"; do printf ' %q' "$e"; done
    printf ' %q --model %q -ngl 999 -c %s --flash-attn off --spec-type draft-mtp --jinja -lv %s --host 127.0.0.1 --port %s\n' \
        "$BUILD/bin/llama-server" "$MODEL" "$CTX" "$LV" "$port"
}

arm_params() { # $1=arm -> sets global ARM_T ARM_KC
    case "$1" in
        T1off) ARM_T=1; ARM_KC=off ;;  # plain T=1: G2 comparison side
        T1ctl) ARM_T=1; ARM_KC=on ;;   # gate ON at T=1: must be a no-op (G2 control)
        T2off) ARM_T=2; ARM_KC=off ;;
        T2on)  ARM_T=2; ARM_KC=on ;;
        T3off) ARM_T=3; ARM_KC=off ;;
        T3on)  ARM_T=3; ARM_KC=on ;;
        *) die "unknown arm $1" ;;
    esac
}

chat_payload() { # $1=prompt $2=idx  (deterministic: temp 0, seed 42+idx)
    python3 - "$1" "$N_PREDICT" "$2" <<'PYEOF'
import json, sys
print(json.dumps({
    "messages": [{"role": "user", "content": sys.argv[1]}],
    "temperature": 0, "seed": 42 + int(sys.argv[3]),
    "max_tokens": int(sys.argv[2]), "stream": False,
}))
PYEOF
}

tau_of() { # mean len from the last draft-acceptance line in a server log
    grep -o "mean len = *[0-9.]*" "$1" | tail -1 | awk '{print $NF}'
}

median() { sort -n "$@" 2>/dev/null | awk '{a[NR]=$1} END{
    if (NR==0) print "NA"
    else if (NR%2) print a[(NR+1)/2]
    else print (a[NR/2]+a[NR/2+1])/2 }'; }

foreign_servers() { # count llama-server procs not launched from $BUILD
    local n=0 p
    for p in $(pgrep -x llama-server 2>/dev/null); do
        tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$BUILD/bin/llama-server" || n=$((n+1))
    done
    echo "$n"
}

wait_gpu_clear() {
    # board rule: never kill a foreign llama-server - wait it out, check every SERVER_WAIT
    local waited=0 other
    while true; do
        other=$(foreign_servers)
        (( other == 0 )) && return 0
        echo "kvspike: $other foreign llama-server proc(s) - waiting ${SERVER_WAIT}s (waited ${waited}s total), never killing" >&2
        sleep "$SERVER_WAIT"
        waited=$((waited + SERVER_WAIT))
    done
}

preflight() {
    wait_gpu_clear
}

run_cell() { # $1=arm $2=rep $3=port
    local arm=$1 rep=$2 port=$3
    arm_params "$arm"
    local slog="$OUT/server.$arm.$rep.log"
    local tfile="$OUT/tau.$arm.$rep.txt"
    local resp="$OUT/responses.$arm.$rep.jsonl"
    : > "$slog"; : > "$resp"

    # another lane may have grabbed the GPU since the last check (ws79/ws83 chains):
    # wait for a clear window before launching, never evict
    wait_gpu_clear

    # eval follows scripts/looped-run.sh (same %q-safe command-line shape)
    eval "nohup $(server_cmd "$ARM_T" "$ARM_KC" "$port") >> \"$slog\" 2>&1 &"
    local spid=$!
    local ready=0
    for _ in $(seq 1 60); do
        curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1 && { ready=1; break; }
        sleep 5
    done
    (( ready )) || { kill "$spid" 2>/dev/null; die "server $arm.$rep never got healthy"; }

    local i=0 fails=0 total=${#PROMPTS[@]}
    for p in "${PROMPTS[@]}"; do
        i=$((i+1))
        # gh105: a failed call is a FAIL row - counted, never silently averaged;
        # keep jsonl line alignment so G2 compares the same prompt indices
        if ! curl -sf "http://127.0.0.1:$port/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "$(chat_payload "$p" "$i")" >> "$resp"; then
            fails=$((fails+1))
        fi
        echo >> "$resp"
    done
    (( fails == 0 )) || echo "G4-VOID-COUNT $arm.$rep: $fails/$total chat calls failed (FAIL rows, not averaged)" >> "$OUT/gates.txt"

    kill -TERM "$spid" 2>/dev/null; wait "$spid" 2>/dev/null || true

    local tau; tau=$(tau_of "$slog")
    [[ -n "$tau" ]] || die "no 'draft acceptance' line in $slog (spec decode inactive?)"
    echo "$tau" > "$tfile"

    # per-cell gates (03 section 5)
    local nbound; nbound=$(grep -c "kvcond: bound" "$slog"); nbound=${nbound:-0}
    case "$arm" in
        T2on|T3on)
            (( nbound > 0 )) || echo "G1-VOID $arm.$rep: no bound line (run is vacuous)" >> "$OUT/gates.txt"
            grep -q "kvcond: bound pass=$((ARM_T-1))" "$slog" || echo "G1-VOID $arm.$rep: bound line pass index != T-1" >> "$OUT/gates.txt"
            ;;
        T1ctl)
            (( nbound == 0 )) || echo "G2-VOID $arm.$rep: bound line appeared at T=1" >> "$OUT/gates.txt"
            ;;
        T2off|T3off)
            (( nbound == 0 )) || echo "G3-VOID $arm.$rep: bound line on OFF arm" >> "$OUT/gates.txt"
            ;;
    esac
    if [[ "$arm" == T1ctl ]]; then
        # G2: compare the T1ctl responses (content only; server 'created' epoch fields
        # are noise) against the T1off cell of the SAME rep, via the rep-matched file
        local off="$OUT/responses.T1off.$rep.jsonl"
        python3 - "$resp" "$off" "$arm.$rep" >> "$OUT/gates.txt" <<'PYEOF'
import sys, json
ctl, off, tag = sys.argv[1:4]
def texts(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            ch = json.loads(line)["choices"][0]["message"]
            # gh104 map: think -> reasoning_content, answer -> content; mid-think
            # truncation leaves content empty, so equality on content alone is a
            # vacuous empty-vs-empty pass. Parse content OR reasoning_content.
            out.append((ch.get("content") or "") + "\n" + (ch.get("reasoning_content") or ""))
    return out
try:
    a, b = texts(ctl), texts(off)
    same = a == b
    # >20% empty-text rows void the cell; never pass on empty
    n = max(len(a), 1)
    empt = sum(1 for x in a if not x.strip())
except Exception as e:
    print(f"G2-ERR {tag}: {e}")
else:
    if empt * 5 > n:
        print(f"G2-VOID {tag}: {empt}/{len(a)} rows empty_text (vacuous equality guard, gh104)")
    else:
        print(f"G2 {'PASS' if same else 'VOID'} {tag}: T=1 KVCOND {'identical to' if same else 'DIFFERS from'} plain T=1")
PYEOF
    fi
}

ARMS=(T2off T2on T3off T3on T1off T1ctl)   # interleaved pair order within each rep (WS22); T1off before T1ctl for G2
port_of() { echo $((PORT_BASE + $1 * 10 + $2)); }

if (( DRY_RUN )); then
    {
        echo "# loopmax-kvspike DRY RUN tag=$TAG reps=$REPS"
        echo "# harness: POST /v1/chat/completions temp=0 seed=42+idx max_tokens=$N_PREDICT prompts=${#PROMPTS[@]} ctx=$CTX fa=off"
        echo "# model: $MODEL"
        ai=0
        for arm in "${ARMS[@]}"; do
            arm_params "$arm"
            for rep in $(seq 1 "$REPS"); do
                echo "$arm rep$rep: $(server_cmd "$ARM_T" "$ARM_KC" "$(port_of $ai $rep)")"
            done
            ai=$((ai+1))
        done
        echo "# verdict: median(T2on) or median(T3on) >= $BAR_TAU -> PROMOTE; else NEGATIVE on #30"
        echo "# gates: G1 bound-line / G2 T=1 identity / G3 off-purity / G6 off-arm band [$BASE_LO,$BASE_HI]"
    } | tee "$OUT/dryrun.txt"
    echo "DONE-DRYRUN" > "$OUT/STATUS"
    exit 0
fi

if (( CHECK_IMPL )); then
    # kvcond strings live in libllama.so on shared builds, llama-server on static ones
    # (socrates build-kvspike ships the .so under bin/, not src/)
    for cand in "$BUILD/bin/llama-server" "$BUILD/common/libllama.so" "$BUILD/src/libllama.so" "$BUILD/bin/libllama.so"; do
        # grep -q would exit early and SIGPIPE-kill strings -> pipefail false-negative
        if [[ -e "$cand" ]] && strings "$cand" | grep "kvcond: bound" > /dev/null; then
            echo "check-impl: kvcond gate found in $cand"; KVCOND_FOUND=1; break
        fi
    done
    [[ "${KVCOND_FOUND:-0}" == 1 ]] \
        || die "build lacks the LLAMA_MTP_KVCOND gate (impl from leaf 02 not merged); --dry-run only"
fi

preflight
: > "$OUT/gates.txt"
{
    echo "harness=chat /v1/chat/completions ctx=$CTX n_predict=$N_PREDICT prompts=${#PROMPTS[@]} reps=$REPS paired-interleaved fa=off lv=$LV"
    git -C "$BUILD/.." rev-parse HEAD 2>/dev/null || echo "build commit: unknown"
} > "$OUT/header.txt"

ai=0
for rep in $(seq 1 "$REPS"); do
    ai=0
    for arm in "${ARMS[@]}"; do
        run_cell "$arm" "$rep" "$(port_of $ai $rep)"
        ai=$((ai+1))
    done
done

# summary + verdict
# gh105 post-cell sanity assert: every cell must have exactly ${#PROMPTS[@]}
# response lines; short cells are PARTIAL, their tau is not silently trusted
NP=${#PROMPTS[@]}
PARTIAL=""
for arm in "${ARMS[@]}"; do
    for rep in $(seq 1 "$REPS"); do
        n=$(wc -l < "$OUT/responses.$arm.$rep.jsonl" 2>/dev/null || echo 0)
        (( n == NP )) || PARTIAL="$PARTIAL $arm.$rep(done=$n/$NP)"
    done
done
[[ -n "$PARTIAL" ]] && echo "CELL-PARTIAL:$PARTIAL" >> "$OUT/gates.txt"
{
    echo "== loopmax kvspike $TAG =="
    for arm in "${ARMS[@]}"; do
        printf "  arm %-6s median tau = %s\n" "$arm" "$(median "$OUT"/tau.$arm.*.txt)"
    done
    t2=$(median "$OUT"/tau.T2on.*.txt); t2o=$(median "$OUT"/tau.T2off.*.txt)
    t3=$(median "$OUT"/tau.T3on.*.txt); t3o=$(median "$OUT"/tau.T3off.*.txt)
    echo "  bar: >= $BAR_TAU ; G6 off-arm band [$BASE_LO,$BASE_HI] (ws73 legacy 2.28-2.31)"
    verdict="NEGATIVE"
    if ! awk -v a="$t2o" -v b="$t3o" 'BEGIN{exit !(a>='"$BASE_LO"' && a<='"$BASE_HI"' && b>='"$BASE_LO"' && b<='"$BASE_HI"')}'; then
        verdict="NOT-COMPARABLE (G6: off-arm tau drifted off the ws73 band; re-check host/build)"
    fi
    if [[ "$verdict" == NEGATIVE ]] && awk -v x="$t2" -v y="$t3" 'BEGIN{exit !(x>='"$BAR_TAU"' || y>='"$BAR_TAU"')}'; then
        verdict="PROMOTE"
    fi
    if grep -q VOID "$OUT/gates.txt"; then verdict="VOID (gates failed, see gates.txt)"; fi
    echo "  VERDICT: $verdict"
} | tee "$OUT/summary.txt"

if grep -q VOID "$OUT/gates.txt"; then echo "DONE-GATES-FAILED" > "$OUT/STATUS"; exit 1; fi
# gh105: a short cell is PARTIAL, never DONE (done==N else mark cell PARTIAL)
if grep -q CELL-PARTIAL "$OUT/gates.txt"; then echo "PARTIAL (see gates.txt CELL-PARTIAL)" > "$OUT/STATUS"; exit 1; fi
echo "DONE" > "$OUT/STATUS"
exit 0
