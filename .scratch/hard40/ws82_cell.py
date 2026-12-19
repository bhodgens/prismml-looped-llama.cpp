#!/usr/bin/env python3
"""WS82 hard-tier cell: clone of ws79h_cell.py (24576 wall, budget knob) with
hard40 dataset + ws82 tag/dir/port swap. Deltas vs ws79h:
  - results dir + tag prefix ws82, ports 4682x, prompts ~/ws82-prompts/lcb_msgs_hard40.json,
    qids lcb-harness/hard40.json.
  - --dry-run: validate config/paths and exit without touching the GPU.
  - WS82_HEALTH_WAIT env (default 480s) caps the server-health wait (test-only knob).
usage: ws82_cell.py <port> <tag> <passes:1|3> <think:on|off> <budget:-1|N> [gpu:0] [--dry-run]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

argv = sys.argv[1:]
DRY = "--dry-run" in argv
if DRY:
    argv.remove("--dry-run")
if len(argv) < 5 or "--help" in argv:
    print(__doc__.split("usage:")[-1].strip())
    sys.exit(2)

PORT = int(argv[0])
TAG = argv[1]
PASSES = argv[2]
THINK = argv[3]           # "on" / "off"
BUDGET = int(argv[4])     # -1 unset, else token cap for thinking
GPU = argv[5] if len(argv) > 5 else "0"

SEED = 42
BIN = os.environ.get("WS82_BIN", "/home/caimlas/git/posmask-eval/build/bin/llama-server")
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results/ws82"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/ws82-%s.jsonl" % (RES, TAG)
RF = "%s/ws82-%s-raw.jsonl" % (RES, TAG)
CF = "%s/ws82-%s-candidates.json" % (RES, TAG)
LOG = "%s/ws82-%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"
PROOF_LINE = "loop lora: core=96 coda=72 gated=yes disabled_env=0"
MAXTOK = 24576
HEALTH_WAIT = int(os.environ.get("WS82_HEALTH_WAIT", "480"))

MSGS_F = "/home/caimlas/ws82-prompts/lcb_msgs_hard40.json"
QIDS_F = "/home/caimlas/llm-benchmarks/scripts/lcb-harness/hard40.json"

def log(msg):
    print("%s %s" % (time.strftime("%F %T"), msg), flush=True)

def http(path, data=None, timeout=3600):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

def extract_code(text):
    outputlines = text.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])

def foreign_servers():
    try:
        r = subprocess.run(["pgrep", "-f", "build/bin/llama-server"],
                           capture_output=True, text=True, timeout=10)
        return [int(x) for x in r.stdout.split()]
    except Exception:
        return []

msgs = json.load(open(MSGS_F))
qids = json.load(open(QIDS_F))["picked"]
missing = [q for q in qids if q not in msgs]
assert not missing, "prompt file missing %d qids: %s" % (len(missing), missing[:5])

if DRY:
    print("DRYRUN OK port=%s tag=%s passes=%s think=%s budget=%s gpu=%s maxtok=%s seed=%s "
          "qids=%d msgs=%d res=%s bin=%s model=%s" % (
          PORT, TAG, PASSES, THINK, BUDGET, GPU, MAXTOK, SEED,
          len(qids), len(msgs), RES,
          "OK" if os.path.exists(BIN) else "MISSING",
          "OK" if os.path.exists(MODEL) else "MISSING"))
    sys.exit(0)

os.makedirs(RES, exist_ok=True)

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["LLAMA_LOOPED_PASSES"] = PASSES
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
env.pop("LLAMA_LOOPED_DISABLE_LORA", None)  # LoRA-live arm

srv_cmd = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "32768",
           "--parallel", "1", "--jinja", "--reasoning-format", "deepseek",
           "-lv", "5", "--metrics", "--host", "127.0.0.1", "--port", str(PORT)]
if BUDGET > 0:
    srv_cmd += ["--reasoning-budget", str(BUDGET)]
log("SRV CMD: " + " ".join(srv_cmd) + " (env LLAMA_LOOPED_PASSES=%s MAXTOK=%s SEED=%s)" % (PASSES, MAXTOK, SEED))

srv = subprocess.Popen(srv_cmd, stdout=open(LOG, "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(HEALTH_WAIT // 2):
        try:
            http("/health", timeout=5); break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("server never came up")

    # ---- VOID proof gate: exact loop-lora activation line ----
    time.sleep(3)
    blob = open(LOG).read()
    proof = re.findall(r"loop lora:.*", blob)
    if PROOF_LINE not in blob:
        raise RuntimeError("ARM VOID: activation line mismatch: %r" % proof)
    # budget-arg proof: full server cmdline recorded alongside activation
    with open("%s/ws82-%s.proof" % (RES, TAG), "w") as f:
        f.write("\n".join(proof) + "\n")
        f.write("CMD: " + " ".join(srv_cmd) + "\n")
        f.write("BUDGET: %s  THINK: %s  PASSES: %s  SEED: %s  DATASET: hard40  MAXTOK: %s\n" % (BUDGET, THINK, PASSES, SEED, MAXTOK))
    log("PROOF OK: " + PROOF_LINE)

    outj = open(JF, "w"); outr = open(RF, "w")
    cands = {}
    for qi, q in enumerate(qids):
        # ---- foreign-guard pause (never kill foreign procs) ----
        others = [p for p in foreign_servers() if p != srv.pid]
        if others:
            log("FOREIGN llama-server %s on host - pausing 15min x4" % others)
            for attempt in range(4):
                time.sleep(900)
                others = [p for p in foreign_servers() if p != srv.pid]
                if not others:
                    log("FOREIGN cleared after %d x15min" % (attempt + 1)); break
            else:
                log("FOREIGN still %s after 60min - continuing anyway" % others)
        body = {"messages": msgs[q], "max_tokens": MAXTOK, "seed": SEED,
                "temperature": 0.0, "stream": False, "cache_prompt": False}
        if THINK == "off":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]
        msg = ch["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        # ---- thinkoff VOID scan: any think token => kwarg no-op => VOID arm ----
        if THINK == "off" and (reasoning or "<think>" in content):
            raise RuntimeError("ARM VOID thinkoff: think token present on q=%s (kwarg no-op)" % q)
        raw = reasoning + "||" + content
        finish = ch.get("finish_reason", "")
        sha16 = hashlib.sha1(raw.encode()).hexdigest()[:16]
        m = re.search(r"(.)\1{40,}", raw)
        code = extract_code(raw)
        cands[q] = [code]
        outj.write(json.dumps({"q": q, "tag": TAG, "seed": SEED, "finish": finish,
                               "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
                               "poison_sha": (sha16 == POISON_SHA),
                               "pos0_poison": bool(m and m.start() < 8),
                               "sha16": sha16, "sec": round(time.time() - t0, 1),
                               "tok": r.get("usage", {}).get("completion_tokens", 0)}) + "\n")
        outr.write(json.dumps({"q": q, "text": raw, "finish": finish, "sha16": sha16}) + "\n")
        outj.flush(); outr.flush()
        if qi == 0 and BUDGET > 0:
            # budget-arg sampled proof: first-cell usage line (non-error generation)
            log("BUDGET-PROOF first cell ok q=%s tok=%s finish=%s" %
                (q, r.get("usage", {}).get("completion_tokens", 0), finish))
    json.dump(cands, open(CF, "w"))
finally:
    srv.terminate()
    try:
        srv.wait(timeout=30)
    except Exception:
        srv.kill()
print("DONE", TAG, "passes=%s think=%s budget=%s seed=42 dataset=hard40" % (PASSES, THINK, BUDGET))
