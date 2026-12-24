#!/usr/bin/env bash
# kvq LCB step-9 harness (plans/kvq master.md Integration Test Plan step 9).
#
# CA-17 item 3: step 9 as written is VACUOUS - LCB prompts are ~1-4K tokens and
# never fill an 8192-row chunk, so the kvq tier never activates. This harness
# prepends a FIXED deterministic filler preamble (~126K tokens, CA-10 telemetry
# convention, token count MEASURED with llama-tokenize, never assumed) to every
# problem prompt, IDENTICAL across both arms and both arms' server processes.
#
# Arms (gate-suite-design.md s4.1): kvq host-tier vs q8_0 KV baseline.
#   kvq:  --kvq --kvq-tier 2 -fa on   (implies q8 cache; host tier)
#   q8:   -ctk q8_0 -ctv q8_0 -fa on
# Same build, greedy (--temp 0 --seed 42), fixed budget, A/B paired per problem
# (default interleaved-restart: one server process at a time, the one-process
# rule; --pairing split runs arm A over all problems then arm B - weaker
# pairing, recorded as such).
#
# Grading: EXECUTED TESTS ONLY (lcb_runner codegen_metrics, the run_lcb5.py
# path; no LLM judges). Override with STEP9_GRADE_SCRIPT=<path> per the
# gate-suite s3.1 ws47_grade.py contract (jsonl records in, verdicts out).
#
# VACUITY GATE (per problem, kvq arm): the server log must show BOTH
#   'kvq: store enabled, tier='  AND  'kvq: published'
# or the problem's kvq verdict is VOID and no zero-diff quality claim may be
# made from it. These lines are INFO-level; the binary raises the verbosity
# floor to 4 under --kvq since commit 883469502 (gh #71 lesson) - this harness
# passes explicit -lv 5 anyway (explicit -lv wins per arg.cpp).
#
# Band: the C5b-adjacent LCB band decision is emitted as a REPORT line, NOT a
# gate (the band ruling is the owner's). Exit code reflects INFRA failures
# only, plus 1 if any graded cell was VOID (a vacuous cell is never a pass).
#
# usage: scripts/kvq-lcb-step9.sh <build-dir> <model.gguf> <out-dir> [opts]
#   --lcb-data DIR        LCB release shards (test*.jsonl); env LCB_FIXTURE
#   --lcb-repo DIR        LiveCodeBench checkout (lcb_runner); env LCB_REPO
#   --qids FILE           20-candidate qid list (json list or one per line);
#                         env QIDS_FILE (ws25-qids.json, remote-only fixture)
#   --reserve-qids FILE   reserve pool for saturation replacement
#   --ctx N               context (default 131072)
#   --max-tokens N        generation cap (default 2048)
#   --filler-target N     target filler tokens (default 125300; band
#                         [125000,127000] is ENFORCED on the measured count)
#   --filler-seed N       filler checksum seed (default 7919)
#   --pairing interleaved|split
#   --skip-screen         reuse existing screening/ results
#   --port N              server port (default 18391; unique band per host)
#   --dry-run             print commands, build+measure filler, run nothing
# env: LCB_FIXTURE LCB_REPO QIDS_FILE STEP9_GRADE_SCRIPT STEP9_PORT
#      KVQ_NGL (default 999)
# exit: 0 ok, 1 vacuity (VOID cell present), 2 infra.
#
#        scripts/kvq-lcb-step9.sh --self-test   (no GPU, no model needed)

set -uo pipefail

BAND_MIN=125000
BAND_MAX=127000

die() { echo "kvq-lcb-step9: $*" >&2; exit 2; }

loadavg() {
    if [[ -r /proc/loadavg ]]; then awk '{print $1}' /proc/loadavg
    else sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}' || echo 0; fi
}

# ---- vacuity classifier -------------------------------------------------
# classify_kvq_log <server-log> -> ACTIVATED | VOID_NO_STORE | VOID_NO_PUBLISH
# The two activation lines (INFO-level, visible at -lv >= 4; arg.cpp floor
# raise under --kvq since 883469502):
#   store-enabled: src/llama-kvq-store.cpp:1014
#   published:     src/llama-kvq-store.cpp:1953
classify_kvq_log() {
    local log=$1
    [[ -f "$log" ]] || { echo VOID_NO_STORE; return; }
    local has_store=0 has_pub=0
    grep -q 'kvq: store enabled, tier=' "$log" && has_store=1
    grep -q 'kvq: published' "$log" && has_pub=1
    if (( has_store && has_pub )); then echo ACTIVATED
    elif (( has_store )); then echo VOID_NO_PUBLISH
    else echo VOID_NO_STORE; fi
}

# ---- band report (REPORT ONLY, never a gate) ---------------------------
# band_report <kvq_count> <q8_count> <graded_n> <void_n>
# gate-suite-design.md s4.3 acceptance shape, emitted as a report line.
band_report() {
    local kvq=$1 q8=$2 n=$3 void=$4
    local delta=$((kvq - q8))
    local verdict
    if (( delta >= 1 )); then verdict="kvq STRICTLY BETTER (recorded, not required; #9 fidelity intent is parity)"
    elif (( delta >= -1 )); then verdict="parity-or-better within the one-problem band"
    else verdict="LCB-DEGRADED (cross-check parity.sh C5 cells at 128K before declaring gate failure; filler-scaffold suspect if C5 green)"; fi
    echo "LCB-BAND-REPORT: kvq=$kvq q8=$q8 n=$n delta=$delta -> $verdict"
    echo "LCB-BAND-REPORT: this is a REPORT, not a gate - the band ruling is the owner's."
    if (( n < 20 )); then
        echo "LCB-BAND-REPORT: n=$n < 20 graded -> INFO-ONLY, cannot pass or fail any band (gate-suite s4.2)."
    fi
    if (( void > 0 )); then
        echo "LCB-BAND-REPORT: $void kvq problem(s) VOID (missing activation lines) - NO zero-diff quality claim is supported while any VOID cell stands."
    fi
    return 0
}

# ---- summary table -----------------------------------------------------
# print_table <results.tsv>
# columns: qid, kvq verdict, q8 verdict, kvq t/s, q8 t/s
print_table() {
    local tsv=$1
    printf '%-12s %-6s %-6s %10s %10s\n' "problem" "kvq" "q8" "kvq_tok/s" "q8_tok/s"
    printf '%-12s %-6s %-6s %10s %10s\n' "------------" "------" "------" "----------" "----------"
    local kvq_pass=0 q8_pass=0 graded=0 void=0 kvq_both=0 q8_both=0
    local qid vk vq tks tqs
    while IFS=$'\t' read -r qid vk vq tks tqs; do
        [[ -z "$qid" ]] && continue
        printf '%-12s %-6s %-6s %10s %10s\n' "$qid" "$vk" "$vq" "$tks" "$tqs"
        [[ "$vk" == "VOID"* ]] && { void=$((void + 1)); continue; }
        graded=$((graded + 1))                 # valid kvq verdict = a graded problem
        [[ "$vk" == "pass" ]] && kvq_pass=$((kvq_pass + 1))
        [[ "$vq" == "pass" ]] && q8_pass=$((q8_pass + 1))
        [[ "$vk" == "pass" && "$vq" == "pass" ]] && kvq_both=$((kvq_both + 1))
        [[ "$vk" == "fail" && "$vq" == "fail" ]] && q8_both=$((q8_both + 1))
    done < "$tsv"
    echo "PASS-RATE: kvq $kvq_pass/20-format q8 $q8_pass/20-format (kvq==q8 both-pass problems: $kvq_both)"
    BAND_KVQ=$kvq_pass; BAND_Q8=$q8_pass; BAND_N=$graded; BAND_VOID=$void
    band_report "$BAND_KVQ" "$BAND_Q8" "$BAND_N" "$BAND_VOID"
}

# ---- self-test ---------------------------------------------------------
if [[ "${1:-}" == "--self-test" ]]; then
    ROOT="$(cd "$(dirname "$0")/.." && pwd)"
    rc=0
    echo "== kvq-lcb-step9 self-test =="
    bash -n "$ROOT/scripts/kvq-lcb-step9.sh" && echo "  script syntax: ok" || { echo "  script syntax: FAIL"; rc=1; }

    # drift check: the verbosity floor (commit 883469502) must still be in
    # common/arg.cpp or the activation lines go dark again
    if grep -q 'raising log verbosity to 4' "$ROOT/common/arg.cpp" 2>/dev/null; then
        echo "  arg.cpp verbosity floor (883469502): present"
    else
        echo "  WARN: arg.cpp verbosity floor NOT found - activation lines may be hidden (rebase drift?)"
    fi

    TMP=$(mktemp -d)
    # fake log A: fully activated kvq run
    cat > "$TMP/a.log" <<'EOF'
INFO kvq: store enabled, tier=2, pages=16, pinned=512 MiB
INFO kvq: published 15 chunk(s), n_coarse = 123000 of 126001 rows, 1340.0 ms (2.00 bits/row), fit on 8 thread(s)
EOF
    # fake log B: store enabled but never published = the vacuous class
    cat > "$TMP/b.log" <<'EOF'
INFO kvq: store enabled, tier=2, pages=16, pinned=512 MiB
EOF
    # fake log C: no kvq lines at all
    : > "$TMP/c.log"
    v_a=$(classify_kvq_log "$TMP/a.log")
    v_b=$(classify_kvq_log "$TMP/b.log")
    v_c=$(classify_kvq_log "$TMP/c.log")
    v_d=$(classify_kvq_log "$TMP/missing.log")
    [[ "$v_a" == "ACTIVATED" ]]      && echo "  classify store+published -> ACTIVATED: ok"      || { echo "  classify A: FAIL ($v_a)"; rc=1; }
    [[ "$v_b" == "VOID_NO_PUBLISH" ]] && echo "  classify store-only -> VOID_NO_PUBLISH: ok"   || { echo "  classify B: FAIL ($v_b)"; rc=1; }
    [[ "$v_c" == "VOID_NO_STORE" ]]   && echo "  classify empty -> VOID_NO_STORE: ok"          || { echo "  classify C: FAIL ($v_c)"; rc=1; }
    [[ "$v_d" == "VOID_NO_STORE" ]]   && echo "  classify missing file -> VOID_NO_STORE: ok"   || { echo "  classify D: FAIL ($v_d)"; rc=1; }

    # fake results: one pass/pass, one VOID (kvq), one fail/pass
    cat > "$TMP/results.tsv" <<'EOF'
1873_A	pass	pass	41.2	40.9
1873_B	VOID_NO_PUBLISH	pass	0	39.8
1873_D	fail	pass	40.1	40.2
EOF
    echo "  -- summary table render check --"
    print_table "$TMP/results.tsv" > "$TMP/table.txt" 2>&1
    grep -q "VOID_NO_PUBLISH" "$TMP/table.txt" || { echo "  table missing VOID row: FAIL"; rc=1; }
    grep -q "LCB-BAND-REPORT: kvq=1 q8=2 n=2 delta=-1" "$TMP/table.txt" \
        && echo "  band report counts (1 vs 2 over graded, VOID row excluded): ok" \
        || { echo "  band report counts: FAIL"; rc=1; }
    grep -q "INFO-ONLY" "$TMP/table.txt" || { echo "  INFO-ONLY line missing for n<20: FAIL"; rc=1; }
    grep -q "NO zero-diff quality claim" "$TMP/table.txt" \
        && echo "  zero-diff warning on VOID present: ok" \
        || { echo "  zero-diff warning: FAIL"; rc=1; }
    [[ "$BAND_VOID" == "1" ]] || { echo "  BAND_VOID count: FAIL ($BAND_VOID)"; rc=1; }

    # band verdict shapes
    b1=$(band_report 13 13 20 0 | head -1)
    b2=$(band_report 11 13 20 0 | head -1)
    b3=$(band_report 15 13 20 0 | head -1)
    [[ "$b1" == *"parity-or-better"* ]]     && echo "  band parity shape: ok"      || { echo "  band parity: FAIL ($b1)"; rc=1; }
    [[ "$b2" == *"LCB-DEGRADED"* ]]         && echo "  band degraded shape: ok"    || { echo "  band degraded: FAIL ($b2)"; rc=1; }
    [[ "$b3" == *"STRICTLY BETTER"* ]]      && echo "  band strictly-better: ok"   || { echo "  band strictly-better: FAIL ($b3)"; rc=1; }

    rm -rf "$TMP"
    if (( rc == 0 )); then echo "== self-test PASS =="; else echo "== self-test FAIL =="; fi
    exit "$rc"
fi

# ---- argument parsing ---------------------------------------------------
[[ $# -ge 3 ]] || die "usage: kvq-lcb-step9.sh <build-dir> <model.gguf> <out-dir> [opts] | --self-test"
BUILD=$1; MODEL=$2; OUT=$3; shift 3
[[ -d "$BUILD" ]] || die "build dir not found: $BUILD"
[[ -f "$MODEL" ]] || die "model not found: $MODEL"
[[ -x "$BUILD/bin/llama-server" ]] || die "llama-server not found at $BUILD/bin/llama-server"
mkdir -p "$OUT"

LCB_DATA=${LCB_FIXTURE:-}
LCB_REPO=${LCB_REPO:-/Users/caimlas/wk/lcb-repo}
QIDS_FILE=${QIDS_FILE:-$HOME/ws25-qids.json}
RESERVE_FILE=""
CTX=131072
MAXTOK=2048
FILLER_TARGET=125300
FILLER_SEED=7919
PAIRING=interleaved
SKIP_SCREEN=0
PORT=${STEP9_PORT:-18391}
NGL=${KVQ_NGL:-999}
DRY_RUN=0
GRADE_SCRIPT=${STEP9_GRADE_SCRIPT:-}
PY=python3

while [[ $# -gt 0 ]]; do
    case "$1" in
        --lcb-data)      LCB_DATA=$2; shift 2 ;;
        --lcb-repo)      LCB_REPO=$2; shift 2 ;;
        --qids)          QIDS_FILE=$2; shift 2 ;;
        --reserve-qids)  RESERVE_FILE=$2; shift 2 ;;
        --ctx)           CTX=$2; shift 2 ;;
        --max-tokens)    MAXTOK=$2; shift 2 ;;
        --filler-target) FILLER_TARGET=$2; shift 2 ;;
        --filler-seed)   FILLER_SEED=$2; shift 2 ;;
        --pairing)       PAIRING=$2; shift 2 ;;
        --skip-screen)   SKIP_SCREEN=1; shift ;;
        --port)          PORT=$2; shift 2 ;;
        --dry-run)       DRY_RUN=1; shift ;;
        *) die "unknown option $1" ;;
    esac
done
[[ "$PAIRING" == "interleaved" || "$PAIRING" == "split" ]] || die "--pairing must be interleaved|split"
BAND_KVQ=0; BAND_Q8=0; BAND_N=0; BAND_VOID=0

# ---- fixtures: LCB problem list (remote-only -> parameterized) ----------
if [[ -z "$LCB_DATA" ]]; then
    for cand in /Users/caimlas/wk/lcb_data "$HOME/git/kvq-eval/lcb_data"; do
        [[ -d "$cand" ]] && LCB_DATA=$cand && break
    done
fi
[[ -n "$LCB_DATA" && -d "$LCB_DATA" ]] || die "LCB fixture not set: export LCB_FIXTURE=<dir with test*.jsonl release shards> (the shards are remote-only; copy them per gate-suite-design.md s3.1)"
[[ -d "$LCB_REPO" ]] || die "LiveCodeBench checkout not found at $LCB_REPO (env LCB_REPO)"
[[ -f "$QIDS_FILE" ]] || die "qids file not found: $QIDS_FILE (env QIDS_FILE; the ws25 20-qid list lives on socrates at ~/ws25-qids.json - copy it per gate-suite-design.md s3.1)"

read -ra QIDS < <($PY - "$QIDS_FILE" <<'PYEOF'
import json, sys
raw = open(sys.argv[1]).read()
try:
    qids = json.loads(raw)
    if isinstance(qids, dict):
        qids = qids.get("qids", qids.get("qids", []))
except Exception:
    qids = [l.strip() for l in raw.splitlines() if l.strip()]
print(" ".join(str(q) for q in qids))
PYEOF
) || die "failed to parse $QIDS_FILE"
(( ${#QIDS[@]} >= 20 )) || echo "WARN: candidate pool ${#QIDS[@]} < 20; n>=20 graded is REQUIRED for the gate verdict (INFO-ONLY otherwise)" >&2

RESERVE_QIDS=()
if [[ -n "$RESERVE_FILE" ]]; then
    [[ -f "$RESERVE_FILE" ]] || die "reserve qids file not found: $RESERVE_FILE"
    read -ra RESERVE_QIDS < <($PY - "$RESERVE_FILE" <<'PYEOF'
import json, sys
raw = open(sys.argv[1]).read()
try:
    qids = json.loads(raw)
    if isinstance(qids, dict):
        qids = qids.get("qids", [])
except Exception:
    qids = [l.strip() for l in raw.splitlines() if l.strip()]
print(" ".join(str(q) for q in qids))
PYEOF
) || die "failed to parse reserve file"
fi

# ---- filler preamble (CA-17 item 3, CA-10 telemetry convention) --------
# Deterministic telemetry-log lines, one file reused for EVERY request in
# BOTH arms. Token count is MEASURED, never assumed:
#   1. llama-tokenize (vocab-only load, exact count), preferred
#   2. fallback: per-request 'task.n_tokens' from the -lv 5 server slot log
#      (server-context.cpp SLT_TRC line), recorded post-run
make_filler() { # <lines> <out-file>
    $PY - "$1" "$2" "$FILLER_SEED" <<'PYEOF'
import sys
n, out, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
lines = [f"Log line {i+1}: sensor array nominal, telemetry frame {i+1} captured, "
         f"buffer checksum {(i*7919+seed)%100000}, no anomalies flagged in this "
         f"interval, the pipeline continued processing scheduled batches normally."
         for i in range(n)]
open(out, "w").write("\n".join(lines) + "\n")
PYEOF
}

measure_tokens() { # <file> -> token count on stdout, empty if unmeasurable
    local f=$1
    if [[ -x "$BUILD/bin/llama-tokenize" ]]; then
        "$BUILD/bin/llama-tokenize" -m "$MODEL" --stdin --show-count < "$f" 2>/dev/null \
            | sed -n 's/^Total number of tokens: //p'
    fi
}

FILLER="$OUT/filler-preamble.txt"
TOKZ="$BUILD/bin/llama-tokenize"
if [[ ! -x "$TOKZ" ]]; then
    echo "WARN: llama-tokenize not built at $TOKZ - filler sized by line-estimate; the" >&2
    echo "      MEASURED count then comes from the slot log 'task.n_tokens' line (post-run)." >&2
fi

# tokens-per-line calibration (100 lines)
make_filler 100 "$OUT/filler.calib"
TPL=""
if [[ -x "$TOKZ" ]]; then
    cal=$(measure_tokens "$OUT/filler.calib")
    [[ -n "$cal" ]] && TPL=$($PY -c "print(max(1, int(round($cal / 100.0))))")
fi
[[ -n "$TPL" ]] || TPL=24   # measured range on this line shape is ~22-26 tok
echo "filler: tokens-per-line calibration = $TPL"

LINES=$(( FILLER_TARGET / TPL ))
best=""
for try in 1 2 3 4 5 6; do
    make_filler "$LINES" "$FILLER"
    cnt=$(measure_tokens "$FILLER")
    [[ -z "$cnt" ]] && { echo "WARN: filler token measure unavailable (try $try)"; break; }
    echo "filler: try $try lines=$LINES measured_tokens=$cnt"
    if (( cnt >= BAND_MIN && cnt <= BAND_MAX )); then best=$cnt; break; fi
    if (( cnt < BAND_MIN )); then
        LINES=$(( LINES + (BAND_MIN - cnt + TPL - 1) / TPL + 1 ))
    else
        LINES=$(( LINES - (cnt - BAND_MAX + TPL - 1) / TPL + 1 ))
    fi
done

FILLER_TOKENS=""
if [[ -x "$TOKZ" ]]; then
    FILLER_TOKENS=$(measure_tokens "$FILLER")
fi
if [[ -n "$FILLER_TOKENS" ]]; then
    if (( FILLER_TOKENS < BAND_MIN || FILLER_TOKENS > BAND_MAX )); then
        die "measured filler token count $FILLER_TOKENS outside [$BAND_MIN,$BAND_MAX] - CA-17 filler band violated"
    fi
    echo "filler: MEASURED $FILLER_TOKENS tokens in [$BAND_MIN,$BAND_MAX]: ok"
else
    echo "WARN: filler token count UNMEASURED pre-run - the slot log task.n_tokens check below is the only measure; do not report this cell as long-context without it"
    FILLER_TOKENS=0
fi

# ---- server control -----------------------------------------------------
SRV_PID=""
start_server() { # <flags...>
    local flags="$*"
    stop_server
    "$BUILD/bin/llama-server" -m "$MODEL" -ngl "$NGL" -c "$CTX" -np 1 \
        --host 127.0.0.1 --port "$PORT" -lv 5 --metrics \
        --jinja --reasoning-format deepseek \
        $flags > "$OUT/server.pending.log" 2>&1 &
    SRV_PID=$!
    echo "$SRV_PID" > "$OUT/step9.server.pid"
    local ok=0
    for i in $(seq 1 240); do
        sleep 2
        if curl -s "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then ok=1; break; fi
        kill -0 "$SRV_PID" 2>/dev/null || break
    done
    if (( ok != 1 )); then
        echo "step9: server failed to become healthy (flags: $flags)" >&2
        tail -20 "$OUT/server.pending.log" >&2
        stop_server
        return 1
    fi
    return 0
}
stop_server() {
    if [[ -n "$SRV_PID" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill "$SRV_PID" 2>/dev/null; wait "$SRV_PID" 2>/dev/null
    fi
    SRV_PID=""
    rm -f "$OUT/step9.server.pid"
}
trap stop_server EXIT

arm_flags() {
    case "$1" in
        kvq) echo "--kvq --kvq-tier 2 -fa on" ;;
        q8)  echo "-ctk q8_0 -ctv q8_0 -fa on" ;;
        *) die "unknown arm $1" ;;
    esac
}

# ---- one request (embedded LCB runner: executed-test grading) -----------
run_request() { # <arm> <qid> <out-json>
    local arm=$1 qid=$2 outj=$3
    $PY - "$PORT" "$LCB_REPO" "$LCB_DATA" "$qid" "$FILLER" "$outj" "$MAXTOK" <<'PYEOF'
import json, sys, time, types, urllib.request

# lcb_runner imports optional SDKs at package import time; stub the unused ones
if "datasets" not in sys.modules:
    _ds = types.ModuleType("datasets")
    _ds.load_dataset = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("datasets stub"))
    sys.modules["datasets"] = _ds
if "anthropic" not in sys.modules:
    _an = types.ModuleType("anthropic")
    _an.HUMAN_PROMPT = "\n\nHuman:"
    _an.AI_PROMPT = "\n\nAssistant:"
    sys.modules["anthropic"] = _an

port, repo, data_dir, qid, filler_path, outj, max_tokens = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]))
import os
sys.path.insert(0, repo)
os.chdir(repo)
from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations
from lcb_runner.evaluation.pass_k_utils import compute_metrics_from_results
from lcb_runner.lm_styles import LMStyle
from lcb_runner.prompts.code_generation import format_prompt_generation
from lcb_runner.utils.extraction_utils import extract_code

from pathlib import Path
row = None
for path in sorted(Path(data_dir).glob("test*.jsonl"), key=lambda p: (len(p.name), p.name)):
    with path.open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r.get("question_id") == qid:
                    row = r
                    break
    if row:
        break
if row is None:
    json.dump({"qid": qid, "error": "qid not found in shards"}, open(outj, "w"))
    sys.exit(0)

p = CodeGenerationProblem(**row)
msgs = format_prompt_generation(p, LMStyle.OpenAIChat)
filler = open(filler_path).read()
# FIXED preamble: prepended to the user message, identical across arms
for m in msgs:
    if m["role"] == "user":
        m["content"] = filler + "\n\n" + m["content"]
        break

body = json.dumps({"model": "local", "messages": msgs, "temperature": 0.0,
                   "top_p": 1.0, "n": 1, "max_tokens": max_tokens, "stream": False}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=7200) as resp:
        r = json.load(resp)
    ch = r["choices"][0]
    content = ch.get("message", {}).get("content") or ""
    reasoning = ch.get("message", {}).get("reasoning_content") or ""
    finish = ch.get("finish_reason")
    usage = r.get("usage") or {}
except Exception as exc:
    json.dump({"qid": qid, "error": f"{type(exc).__name__}: {exc}"}, open(outj, "w"))
    sys.exit(0)
# gh104 canonical parse (qwen35_looped/deepseek-think family): text inside
#  lands in reasoning_content, text after in content; truncation
# mid-think leaves content empty. Fall back to reasoning_content so grading
# sees real text; flag rows where BOTH fields are empty (vacuous class).
parsed = content if content.strip() else reasoning
empty_text = not (content.strip() or reasoning.strip())
dt = time.time() - t0
code = extract_code(parsed, LMStyle.OpenAIChat)
wall = finish == "length"
rec = {"qid": qid, "finish": finish, "wall": wall, "wall_position": usage.get("completion_tokens"),
       "completion_tokens": usage.get("completion_tokens"), "prompt_tokens_reported": usage.get("prompt_tokens"),
       "seconds": round(dt, 1), "code_chars": len(code), "code": code,
       "content_chars": len(content), "reasoning_chars": len(reasoning), "empty_text": empty_text,
       "content_tail": content[-400:]}
# EXECUTED-TEST grading (no LLM judges): run the problem's unit tests
if code:
    try:
        results, _ = evaluate_generations([p.get_evaluation_sample()], [[code]],
                                          num_process_evaluate=1, timeout=6)
        metrics = compute_metrics_from_results(results, k_list=[1])
        detail = metrics.get("detail", {}).get("pass@1", {})
        rec["pass"] = bool(detail.get(0, 0.0) == 1.0)
        gens = results.get(0, [])
        rec["eval_tests_passed"] = int(sum(1 for v in gens[0] if v > 0)) if gens and isinstance(gens[0], list) else None
        rec["eval_tests_total"] = len(gens[0]) if gens and isinstance(gens[0], list) else None
    except Exception as exc:
        rec["pass"] = False
        rec["grade_error"] = f"{type(exc).__name__}: {exc}"
else:
    rec["pass"] = False
json.dump(rec, open(outj, "w"))
print(f"  [{qid}] finish={finish} wall={wall} pass={rec.get('pass')} tok={rec.get('completion_tokens')} {dt:.0f}s", flush=True)
PYEOF
}

# slot-log prompt token check: the MEASURED per-request prompt size
slot_tokens() { # <server-log> -> first task.n_tokens value found, or empty
    grep -m1 -o 'task.n_tokens = [0-9]*' "$1" 2>/dev/null | grep -o '[0-9]*$'
}

# ---- screening pass (saturation trap, gate-suite s4.2) ------------------
echo "== step 9: screening pass (q8 arm, wall/no-code problems excluded) =="
SCREEN_TSV="$OUT/screening.tsv"
: > "$SCREEN_TSV"
selected=()
pool=("${QIDS[@]}" "${RESERVE_QIDS[@]}")
for qid in "${pool[@]}"; do
    if (( ${#selected[@]} >= 20 )); then break; fi
    sj="$OUT/screening/$qid.q8.json"
    mkdir -p "$OUT/screening"
    if (( SKIP_SCREEN )) && [[ -f "$sj" ]]; then
        echo "  [$qid] screening reused"
    else
        if (( DRY_RUN )); then
            echo "DRY screen q8 [$qid]: server flags '$(arm_flags q8)' then run_request"
            echo -e "$qid\tDRY" >> "$SCREEN_TSV"
            continue
        fi
        start_server "$(arm_flags q8)" || { echo "step9: INFRA - server down during screening"; exit 2; }
        mv "$OUT/server.pending.log" "$OUT/logs/screen.$qid.q8.log" 2>/dev/null || true
        run_request q8 "$qid" "$sj"
        stop_server
    fi
    verdict=ok
    if $PY -c "import json,sys; r=json.load(open('$sj')); sys.exit(0 if (r.get('code_chars',0)>0 and not r.get('wall') and 'error' not in r) else 1)" 2>/dev/null; then
        selected+=("$qid")
        echo -e "$qid\tselected" >> "$SCREEN_TSV"
    else
        verdict=excluded-saturated
        echo -e "$qid\texcluded-saturated" >> "$SCREEN_TSV"
        echo "  [$qid] EXCLUDED-SATURATED (wall or no extractable code in q8 arm); replaced from reserve"
    fi
done
n_sel=${#selected[@]}
echo "screening: $n_sel problems selected"
if (( n_sel < 20 )); then
    echo "WARN: only $n_sel of 20 graded problems after screening - the cell is INFO-ONLY per gate-suite s4.2 (report n with the shortfall; do not pad)"
fi

# ---- graded cells --------------------------------------------------------
echo "== step 9: graded cells ($PAIRING pairing) =="
RESULTS_TSV="$OUT/results.tsv"
: > "$RESULTS_TSV"
run_cell() { # <arm> <qid>
    # split the declaration: expanding $arm inside the same `local` list hits
    # set -u when arm was previously unset (all words expand before assignment)
    local arm=$1
    local qid=$2
    local log="$OUT/logs/server.$qid.$arm.log" rj="$OUT/requests/$qid.$arm.json"
    mkdir -p "$OUT/logs" "$OUT/requests"
    if [[ -f "$rj" && "$arm" == "q8" && "$SKIP_SCREEN" == "1" ]]; then
        :  # reuse allowed only for explicit re-runs; default always re-runs
    fi
    if (( DRY_RUN )); then
        echo "DRY cell $arm [$qid]: server flags '$(arm_flags "$arm")', request -> $rj"
        return
    fi
    start_server "$(arm_flags "$arm")" || { echo "step9: INFRA - server down (arm=$arm qid=$qid)"; exit 2; }
    mv "$OUT/server.pending.log" "$log"
    run_request "$arm" "$qid" "$rj"
    stop_server
    echo "$rj" > "$OUT/last-request-path"
}

emit_row() { # <qid> <kvq-verdict> <q8-verdict> <kvq t/s> <q8 t/s>
    echo -e "$1\t$2\t$3\t$4\t$5" >> "$RESULTS_TSV"
}

rate_of() { # <request-json> -> tok/s or 0
    $PY -c "
import json
try:
    r = json.load(open('$1'))
    t, s = r.get('completion_tokens') or 0, r.get('seconds') or 0
    print(round(t / s, 1) if s and t else 0)
except Exception:
    print(0)"
}

verdict_of() { # <arm> <qid> <server-log> -> pass|fail|VOID_*|ERR
    local arm=$1 qid=$2 log=$3 rj="$OUT/requests/$qid.$arm.json"
    if (( DRY_RUN )); then echo DRY; return; fi
    $PY -c "
import json, sys
try:
    r = json.load(open('$rj'))
except Exception:
    print('ERR'); sys.exit()
if 'error' in r or not r.get('finish'):
    print('ERR'); sys.exit()
# gh104 vacuity: parsed text (content OR reasoning_content) empty => the row
# measures nothing, never a silent pass/fail.
if r.get('empty_text'):
    print('VOID-EMPTY'); sys.exit()
print('pass' if r.get('pass') else 'fail')" > /tmp/step9.verdict.$$
    local v; v=$(cat /tmp/step9.verdict.$$); rm -f /tmp/step9.verdict.$$
    if [[ "$arm" == "kvq" && "$v" != "ERR" ]]; then
        local act; act=$(classify_kvq_log "$log")
        [[ "$act" != "ACTIVATED" ]] && v=$act   # vacuity gate overrides the grade
    fi
    echo "$v"
}

if [[ "$PAIRING" == "interleaved" ]]; then
    for qid in "${selected[@]}"; do
        run_cell kvq "$qid"; vkq=$(verdict_of kvq "$qid" "$OUT/logs/server.$qid.kvq.log")
        run_cell q8  "$qid"; vq8=$(verdict_of q8  "$qid" "$OUT/logs/server.$qid.q8.log")
        emit_row "$qid" "$vkq" "$vq8" "$(rate_of "$OUT/requests/$qid.kvq.json")" "$(rate_of "$OUT/requests/$qid.q8.json")"
        echo "  [$qid] kvq=$vkq q8=$vq8"
    done
else
    for arm in kvq q8; do
        for qid in "${selected[@]}"; do
            run_cell "$arm" "$qid"
        done
    done
    for qid in "${selected[@]}"; do
        vkq=$(verdict_of kvq "$qid" "$OUT/logs/server.$qid.kvq.log")
        vq8=$(verdict_of q8  "$qid" "$OUT/logs/server.$qid.q8.log")
        emit_row "$qid" "$vkq" "$vq8" "$(rate_of "$OUT/requests/$qid.kvq.json")" "$(rate_of "$OUT/requests/$qid.q8.json")"
        echo "  [$qid] kvq=$vkq q8=$vq8"
    done
    echo "NOTE: split pairing - arms ran in separate sessions; pairing is weaker than interleaved (recorded in the summary)"
fi

# per-request measured prompt sizes from the slot logs (-lv 5 SLT_TRC line)
: > "$OUT/prompt-tokens-measured.txt"
for qid in "${selected[@]}"; do
    for arm in kvq q8; do
        t=$(slot_tokens "$OUT/logs/server.$qid.$arm.log" 2>/dev/null)
        echo -e "$qid\t$arm\t${t:-UNMEASURED}" >> "$OUT/prompt-tokens-measured.txt"
    done
done

# ---- summary -------------------------------------------------------------
SUMMARY="$OUT/step9-summary.txt"
{
    echo "== kvq LCB step 9 summary =="
    echo "model: $MODEL"
    echo "ctx: $CTX  max_tokens: $MAXTOK  pairing: $PAIRING"
    echo "filler: $FILLER  measured_tokens: ${FILLER_TOKENS:-UNMEASURED} (band [$BAND_MIN,$BAND_MAX])"
    echo "screening: $(grep -c 'excluded-saturated' "$SCREEN_TSV" 2>/dev/null || echo 0) excluded-saturated, $n_sel selected"
    echo "grade_script: ${GRADE_SCRIPT:-embedded-lcb_runner-executed-tests}"
    echo
    print_table "$RESULTS_TSV"
    echo
    echo "per-request measured prompt tokens (slot-log task.n_tokens):"
    cat "$OUT/prompt-tokens-measured.txt"
} | tee "$SUMMARY"

echo
echo "artifacts: $RESULTS_TSV $SUMMARY $OUT/requests/ $OUT/logs/ $OUT/prompt-tokens-measured.txt"

# gh104 cell-level vacuity guard: if parsed text was empty for >20% of the
# cell rows, the whole cell is VOID (never a silent pass) - exit nonzero.
CONTENT_VOID=$($PY -c "
import json, glob
rows = [json.load(open(p)) for p in glob.glob('$OUT/requests/*.json')]
err = [r for r in rows if 'error' not in r]
if not err:
    print(0); raise SystemExit
bad = sum(1 for r in err if r.get('empty_text'))
print(1 if bad * 5 > len(err) else 0)")
if [[ "$CONTENT_VOID" == "1" ]]; then
    echo "gh104 GUARD: >20% of cell rows had EMPTY parsed text (content+reasoning_content) - cell VOID"
fi

# exit contract: 1 if any kvq cell is VOID (a vacuous cell is never a pass);
# band report itself is NOT a gate and never sets the exit code.
if (( BAND_VOID > 0 )); then exit 1; fi
if [[ "$CONTENT_VOID" == "1" ]]; then exit 1; fi
exit 0
