#!/usr/bin/env bash
# sharedprefix-phase0.sh - issue #74 phase 0: measure the cost of the status quo
# for repeated shared prefixes on qwen35_looped at the ship config (socrates V100).
#
# Arms (one server boot per context shape; 16K per slot needs n_ctx_slot>=16K):
#   p1        --parallel 1 -c 32768 : C1 cold x8, C2 reuse (in-slot LCP + prompt-cache
#             restore + diff-prefix slot logic), C4 session-file save/erase/restore +
#             byte-identity, C5 VRAM evidence
#   p2        --parallel 2 -c 32768 : C3 parallel mixed same-prefix vs all-different
#             at the real 16K scale (n_ctx_slot 16384 - 16K prefix fits)
#   p8        --parallel 8 -c 32768 : C3 at max-fit prefix (n_ctx_slot 4096)
#   p8x16k    --parallel 8 -c 131072: boot attempt only - documents that 8x16K slots
#             do not fit on V100 with tenants (gh26 D3 ceiling), failure is data
#
# Evidence greps run at -lv 4: SRV_TRC/SLT_TRC are INFO-level (verbosity 4) in this fork.
# Never kills a foreign llama-server; waits the board. Kills only its own pid.
#
# Outputs: $SP_OUT/{STATUS,results.tsv,prefix*.txt,server.<arm>.log,driver.<arm>.out,
#          slots/,nvsmi.<arm>.csv,provenance.txt}
# STATUS = RUNNING <phase> | DONE | FAILED:<reason>

set -uo pipefail

BUILD=${SP_BUILD:-$HOME/git/loopmax-eval/build-kvspike}
MODEL=${SP_MODEL:-$HOME/models/looped-omega0-vendorhead.gguf}
OUT=${SP_OUT:-$HOME/llm-benchmarks/results/sharedprefix-1211}
PORT=${SP_PORT_BASE:-45631}
CTX=${SP_CTX:-32768}

SERVER_BIN="$BUILD/bin/llama-server"
PIDFILE="$OUT/server.pid"
SAVE_DIR="$OUT/slots"
LOGFILE=""

mkdir -p "$SAVE_DIR"
: > "$OUT/results.tsv"
echo "RUNNING boot-checks" > "$OUT/STATUS"
note() { echo "phase0 $(date -u +%T): $*" >&2; }
fail() { echo "FAILED:$*" > "$OUT/STATUS"; note "FATAL: $*"; kill_own 2>/dev/null; exit 2; }

[[ -x "$SERVER_BIN" ]] || fail "no server binary $SERVER_BIN"
[[ -f "$MODEL" ]] || fail "no model $MODEL"

# ---------- provenance ----------
{
    echo "host=$(hostname) date=$(date -u +%FT%TZ)"
    echo "build_dir=$BUILD"
    echo "server_sha256=$(sha256sum "$SERVER_BIN" | cut -d' ' -f1)"
    ( cd "$BUILD/.." && echo "git_head=$(git rev-parse --short HEAD 2>/dev/null) git_branch=$(git branch --show-current 2>/dev/null)" )
    echo "model=$(basename "$MODEL") bytes=$(stat -c %s "$MODEL")"
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
} > "$OUT/provenance.txt" 2>&1

foreign_servers() {
    local n=0 p
    for p in $(pgrep -x llama-server 2>/dev/null); do
        tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qF "$SERVER_BIN" || n=$((n+1))
    done
    echo "$n"
}

kill_own() {
    [[ -f "$PIDFILE" ]] || return 0
    local p; p=$(cat "$PIDFILE" 2>/dev/null) || return 0
    [[ -n "$p" ]] && kill -TERM "$p" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
    kill -KILL "$p" 2>/dev/null || true
    rm -f "$PIDFILE"
}

wait_gpu_clear() {
    local waited=0 other
    while true; do
        other=$(foreign_servers)
        (( other == 0 )) && return 0
        [[ $waited -ge 14400 ]] && fail "deferred: foreign llama-server held GPU0 for 4h"
        note "$other foreign llama-server(s) running - waiting 240s (total ${waited}s), never killing"
        echo "RUNNING waiting-gpu ${waited}s" > "$OUT/STATUS"
        sleep 240; waited=$((waited + 240))
    done
}

# boot_server <arm> <parallel> <ctx>
boot_server() {
    local arm=$1 par=$2 ctx=$3
    wait_gpu_clear
    : > "$LOGFILE"
    note "boot arm=$arm parallel=$par ctx=$ctx"
    env CUDA_VISIBLE_DEVICES=0 LLAMA_LOOPED_PASSES=2 nohup "$SERVER_BIN" \
        --model "$MODEL" -ngl 999 -fa off -c "$ctx" --parallel "$par" \
        --spec-type draft-mtp -lv 4 -b 2048 -ub 2048 \
        --host 127.0.0.1 --port "$PORT" --slot-save-path "$SAVE_DIR" \
        >> "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    BOOT_OK=1; BOOT_REASON=""
    for _ in $(seq 1 96); do   # 8 min boot ceiling (model load + fit)
        if curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            note "arm=$arm healthy on :$PORT"
            return 0
        fi
        if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
            BOOT_OK=0
            BOOT_REASON=$(grep -m1 -oE "projected to use [0-9]+ MiB of device memory vs. [0-9]+ MiB|failed to [A-Za-z ]+|out of memory|error: [^\"]*" "$LOGFILE" | head -1)
            [[ -z "$BOOT_REASON" ]] && BOOT_REASON="server exited early, see $(basename "$LOGFILE")"
            note "arm=$arm boot FAILED: $BOOT_REASON"
            rm -f "$PIDFILE"
            return 1
        fi
        sleep 5
    done
    BOOT_OK=0; BOOT_REASON="health timeout 8min"
    kill_own
    return 1
}

# run_arm <arm> <parallel> <ctx> <target-tok> <cells-csv>
run_arm() {
    local arm=$1 par=$2 ctx=$3 tok=$4 cells=$5
    LOGFILE="$OUT/server.$arm.log"
    if ! boot_server "$arm" "$par" "$ctx"; then
        printf '%s\t%s\tstatus\t%s\n' "$(date -u +%FT%TZ)" "$arm" "BOOT-FAIL: $BOOT_REASON" >> "$OUT/results.tsv"
        echo "skip" > "$OUT/driver.$arm.rc"
        return 0
    fi
    ( while [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; do
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i 0
        sleep 15
      done ) >> "$OUT/nvsmi.$arm.csv" 2>/dev/null &
    local sampler=$!
    SP_PORT=$PORT SP_TARGET_TOK=$tok SP_CELLS=$cells SP_OUT=$OUT SP_ARM=$arm \
        python3 "$OUT/driver.py" > "$OUT/driver.$arm.out" 2>&1
    local rc=$?
    echo "$rc" > "$OUT/driver.$arm.rc"
    note "arm=$arm driver rc=$rc"
    kill "$sampler" 2>/dev/null || true
    kill_own
    sleep 8   # VRAM drain before the next boot
}

# ---------- embed the python driver ----------
cat > "$OUT/driver.py" <<'PYEOF'
import json, os, re, time, hashlib, subprocess, urllib.request, urllib.error

PORT   = int(os.environ["SP_PORT"])
TARGET = int(os.environ["SP_TARGET_TOK"])
CELLS  = os.environ["SP_CELLS"].split(",")
OUT    = os.environ["SP_OUT"]
ARM    = os.environ["SP_ARM"]
BASE   = f"http://127.0.0.1:{PORT}"
LOG    = f"{OUT}/server.{ARM}.log"
TSV    = f"{OUT}/results.tsv"

def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {ARM}: {msg}", flush=True)

def post(path, payload, timeout=1200):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

def get(path, timeout=90):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read())

def n_tokens(text):
    d, _ = post("/tokenize", {"content": text, "add_special": False}, timeout=120)
    return len(d["tokens"])

# deterministic literal blocks (no RNG) - seed-pinned by construction
A = ("The reservoir committee met again at dawn to review the seasonal inflow tables, "
     "and each member wrote one number down before speaking. Notes on pumping schedule: ")
B = ("During the calibration of the optical bench the engineer recorded drift in microns "
     "against the granite reference plate. Log of mirror coatings: ")
C = ("Shipping manifests for the northern terminals were audited line by line after the "
     "winter backlog cleared. Cargo handling notes, week by week: ")
D = ("The water treatment plant logged turbidity and chlorine residuals hourly through "
     "the summer season. Filtration cycle notes: ")
E = ("Field trials of the new barley cultivar ran across four test plots with matched "
     "controls. Harvest weight notes: ")
F = ("The museum conservation lab catalogued each canvas by varnish condition before "
     "scheduling cleaning. Frame inspection notes: ")
G = ("Municipal bond proceeds were tracked against milestone invoices for the bridge "
     "repair contract. Payment schedule notes: ")
H = ("The observatory maintenance crew recorded seeing conditions dome by dome during "
     "the survey season. Calibration log entries: ")

def entry(base, i):
    return (f"{base}entry-{i:05d}: "
            + " ".join(f"sample-{(i*31+j)%997:03d}" for j in range(20))
            + " end-of-entry. ")

def build_prefix(name, base):
    path = f"{OUT}/{name}_{TARGET}.txt"
    if os.path.exists(path):
        return open(path).read()
    text, n = "", 0
    while True:
        chunk = "".join(entry(base, n + k) for k in range(128))
        cand = text + chunk
        if n_tokens(cand) >= TARGET:
            lo, hi = 0, len(cand)
            while lo < hi:   # binary char-trim to <= TARGET tokens
                mid = (lo + hi + 1) // 2
                if n_tokens(cand[:mid]) <= TARGET:
                    lo = mid
                else:
                    hi = mid - 1
            text = cand[:lo]
            break
        text = cand
        n += 128
    open(path, "w").write(text)
    log(f"{name}: {n_tokens(text)} tokens, {len(text)} chars")
    return text

def logsize():
    try:
        return os.path.getsize(LOG)
    except OSError:
        return 0

def newlog(off):
    with open(LOG) as f:
        f.seek(off)
        return f.read()

def row(cell, metric, value, note=""):
    ts = time.strftime("%FT%TZ", time.gmtime())
    note = note.replace("\t", " ").replace("\n", " ")[:240]
    with open(TSV, "a") as f:
        f.write(f"{ts}\t{cell}\t{metric}\t{value}\t{note}\n")

def sha(txt):
    return hashlib.sha256(txt.encode("utf-8", "replace")).hexdigest()[:16]

PP_RE = re.compile(r"prompt eval time *= *([0-9.]+) ms */ *([0-9]+) tokens"
                   r" *\([0-9.]+ ms per token, *([0-9.]+) tokens per second\)")

def n_parallel():
    # parse boot line: "initializing, n_slots = %d"
    try:
        with open(LOG) as f:
            for line in f:
                m = re.search(r"initializing, n_slots = (\d+)", line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return 1

def erase_all():
    # cheap path: erase every slot id (idempotent), no /slots prompt dumps
    for sid in range(n_parallel()):
        try:
            post(f"/slots/{sid}?action=erase", {}, timeout=120)
        except Exception:
            pass

def completions(prompt, cache, tag, ngen=32):
    off = logsize()
    payload = {"prompt": prompt, "temperature": 0, "seed": 42,
               "max_tokens": ngen, "n_predict": ngen, "cache": cache, "stream": False}
    d, wall = post("/completion", payload)
    delta = newlog(off)
    text = d.get("content", "")
    m = None
    for line in delta.splitlines():
        mm = PP_RE.search(line)
        if mm:
            m = mm.group(1), mm.group(2), mm.group(3)
    pp_ms, pp_n, pp_tps = m if m else ("-", "-", "-")
    cached = d.get("tokens_cached", -1)
    evaluated = d.get("tokens_evaluated", -1)
    row(tag, "result", f"wall_s={wall:.1f}",
        f"pp_ms={pp_ms} pp_tokens={pp_n} pp_tps={pp_tps} tokens_cached={cached} "
        f"tokens_evaluated={evaluated} id_slot={d.get('id_slot','?')} out_sha={sha(text)}")
    for mk in ("selected slot", "found better prompt", "failed to load prompt",
               "clearing prompt", "reusing chunk", "selected slot by LRU",
               "prompt processing, n_tokens", "after context reuse"):
        for line in delta.splitlines():
            if mk in line:
                row(tag, "logmarker", "HIT", line.strip()[:220])
                break
    return text, d, wall

P1 = build_prefix("prefix1", A)
P2 = build_prefix("prefix2", B)
P3 = build_prefix("prefix3", C)
P4 = build_prefix("prefix4", D)
P5 = build_prefix("prefix5", E)
P6 = build_prefix("prefix6", F)
P7 = build_prefix("prefix7", G)
P8 = build_prefix("prefix8", H)
SUF = "\n\nGiven the records above, state in one short paragraph what was tracked. Answer:"

def c1_cold():
    for i in range(8):
        erase_all()
        time.sleep(1)
        completions(P1 + SUF, False, f"{ARM}.C1.cold{i}")

def c2_same_twice():
    erase_all()
    completions(P1 + SUF, True, f"{ARM}.C2.r1-first-cold")
    completions(P1 + SUF, True, f"{ARM}.C2.r2-same-again")

def c2_diff_prefix():
    completions(P2 + SUF, True, f"{ARM}.C2.r3-diff-prefix")
    completions(P3 + SUF, True, f"{ARM}.C2.r4-more-distinct")

def c4_session_file():
    prompt = P1 + SUF
    erase_all()
    ref_text, _, _ = completions(prompt, False, f"{ARM}.C4.inplace-ref")
    slots = get("/slots")
    filled = [s for s in slots if s.get("prompt")]
    if not filled:
        row(f"{ARM}.C4", "status", "NO-FILLED-SLOT", "restore cell skipped")
        return
    sid = filled[0]["id"]
    try:
        d, t_save = post(f"/slots/{sid}?action=save", {"filename": f"gh74p0-{ARM}.bin"})
        row(f"{ARM}.C4", "save", f"{t_save:.2f}s", json.dumps(d)[:200])
    except urllib.error.HTTPError as e:
        row(f"{ARM}.C4", "save", f"HTTP-{e.code}", e.read().decode()[:200])
        return
    fp = f"{OUT}/slots/gh74p0-{ARM}.bin"
    row(f"{ARM}.C4", "save_bytes", os.path.getsize(fp) if os.path.exists(fp) else -1, "")
    erase_all()
    time.sleep(1)
    try:
        d, t_restore = post(f"/slots/{sid}?action=restore", {"filename": f"gh74p0-{ARM}.bin"})
        row(f"{ARM}.C4", "restore", f"{t_restore:.2f}s", json.dumps(d)[:200])
    except urllib.error.HTTPError as e:
        row(f"{ARM}.C4", "restore", f"HTTP-{e.code}", e.read().decode()[:200])
        return
    slots2 = get("/slots")
    for s in slots2:
        if s.get("id") == sid:
            row(f"{ARM}.C4", "slot_after_restore", f"n_prompt={len(s.get('prompt',''))}",
                f"generated={len(s.get('generated',''))}")
    text, _, wall = completions(prompt, True, f"{ARM}.C4.post-restore-call")
    same = sha(text) == sha(ref_text)
    row(f"{ARM}.C4", "byte_identity", "PASS" if same else "FAIL",
        f"ref={sha(ref_text)} restored={sha(text)} call_wall={wall:.1f}s")
    if not same:
        open(f"{OUT}/C4-ref.txt", "w").write(ref_text)
        open(f"{OUT}/C4-restored.txt", "w").write(text)

def c3_parallel():
    if ARM == "p2":
        # P=2: same-prefix x2 vs two-distinct-prefix x2 (wall-time pair at 16K scale)
        sets = [("p2-all-same", [P1, P1]),
                ("p2-all-diff", [P1, P2])]
    elif ARM == "p8":
        sets = [("p8-mixed-4same4diff", [P1, P1, P1, P1, P2, P3, P4, P5]),
                ("p8-all-diff",         [P1, P2, P3, P4, P5, P6, P7, P8])]
    else:
        return
    for name, prompts in sets:
        erase_all()
        time.sleep(2)
        procs, t0 = [], time.time()
        for i, p in enumerate(prompts):
            payload = json.dumps({"prompt": p + SUF, "temperature": 0, "seed": 42,
                                  "max_tokens": 16, "cache": True, "stream": False})
            procs.append(subprocess.Popen(
                ["curl", "-s", "--max-time", "2400", "-H", "Content-Type: application/json",
                 "-d", payload, f"{BASE}/completion", "-o", f"{OUT}/c3.{ARM}.{name}.{i}.json"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for pr in procs:
            pr.wait()
        wall = time.time() - t0
        ok, shas = 0, []
        for i in range(len(prompts)):
            try:
                d = json.load(open(f"{OUT}/c3.{ARM}.{name}.{i}.json"))
                if "content" in d:
                    ok += 1
                    shas.append(sha(d["content"]))
            except Exception:
                pass
        row(f"{ARM}.C3.{name}", "wall_s", f"{wall:.1f}", f"ok={ok}/{len(prompts)} outs={','.join(shas)}")

RUNNERS = {
    "C1": c1_cold, "C2same": c2_same_twice, "C2diff": c2_diff_prefix,
    "C3": c3_parallel, "C4": c4_session_file,
}

log(f"cells: {CELLS} target_tokens={TARGET}")
for c in CELLS:
    if c not in RUNNERS:
        log(f"unknown cell {c}"); continue
    try:
        RUNNERS[c]()
    except Exception as e:
        log(f"cell {c} EXCEPTION: {type(e).__name__}: {e}")
        row(f"{ARM}.{c}", "status", f"EXC-{type(e).__name__}", str(e)[:200])
log("driver done")
PYEOF

# ---------- arms ----------
echo "RUNNING arm-p1" > "$OUT/STATUS"
run_arm p1 1 "$CTX" 16000 "C1,C2same,C2diff,C4"

echo "RUNNING arm-p2" > "$OUT/STATUS"
run_arm p2 2 "$CTX" 16000 "C3"

echo "RUNNING arm-p8x16k-bootattempt" > "$OUT/STATUS"
run_arm p8x16k 8 131072 16000 "NONE"      # expected OOM/fit-fail = capacity evidence

echo "RUNNING arm-p8" > "$OUT/STATUS"
run_arm p8 8 "$CTX" 3800 "C3"

# ---------- C5: post-hoc VRAM/checkpoint extraction ----------
{
    echo "== C5 vram/checkpoint evidence"
    for arm in p8x16k p1 p2 p8; do
        echo "-- arm=$arm"
        grep -m2 -A3 "memory breakdown" "$OUT/server.$arm.log" 2>/dev/null | head -8
        grep -m1 "initializing, n_slots" "$OUT/server.$arm.log" 2>/dev/null
        grep -m1 "context checkpoints disabled" "$OUT/server.$arm.log" 2>/dev/null
        grep -m2 -E "cache state: [0-9]+ prompts" "$OUT/server.$arm.log" 2>/dev/null | tail -1
    done
} >> "$OUT/results.tsv" 2>&1

if grep -qE "\.C1\.cold7" "$OUT/results.tsv"; then
    echo "DONE" > "$OUT/STATUS"
else
    echo "FAILED:core-cells-missing" > "$OUT/STATUS"
fi
note "STATUS=$(cat "$OUT/STATUS") rows=$(wc -l < "$OUT/results.tsv")"
